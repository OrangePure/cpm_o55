import os, sys, time, json, ctypes, struct, gc, types, subprocess
from pathlib import Path
sys.path.insert(0, "/workspace/work/minicpmo55_opt")

import torch
import torch.nn.functional as F
import torch_npu
torch_npu.npu.set_compile_mode(jit_compile=False)
torch.npu.config.allow_internal_format = False

from safetensors.torch import load_file
from t2w_loader import load_flow_model, load_hift_model

MODEL_DIR   = "/workspace/MiniCPM-o-5_5"
DSPARK_DIR  = "/workspace/MiniCPM-o-5_5-VL-only-DSpark"
VOCODER_DIR = Path(MODEL_DIR) / "assets" / "token2wav_causal_vocoder"
device = torch.device("npu:0")

pkg = types.ModuleType("minicpmo_local")
pkg.__path__ = [MODEL_DIR]
sys.modules["minicpmo_local"] = pkg

from minicpmo_local.configuration_minicpmo import MiniCPMOConfig
from minicpmo_local.modeling_minicpmo import MiniCPMO

def hbm_gb():
    return torch.npu.memory_allocated() / (1024**3)
def max_hbm_gb():
    return torch.npu.max_memory_allocated() / (1024**3)
def sync():
    torch.npu.synchronize()

def get_npu_temp():
    try:
        out = subprocess.check_output("npu-smi info -t temp -i 0", shell=True).decode()
        for line in out.splitlines():
            if "Temperature" in line:
                return int(line.split(":")[-1].strip())
    except Exception:
        pass
    return -1

def thermal_guard(max_temp=92, max_wait_s=45):
    t0 = time.perf_counter()
    temp = get_npu_temp()
    while temp > max_temp and (time.perf_counter() - t0) < max_wait_s:
        time.sleep(3)
        temp = get_npu_temp()
    return temp

print("=" * 84, flush=True)
print("  MiniCPM-o 5.5 Full-Duplex ALL-IN-ONE OMOK Engine Benchmark on 1x Ascend 950PR", flush=True)
print("  Thermal-Guarded Full-Clock (1650 MHz) Co-Resident Sweep: B = 1 .. 64 (RTF < 1.0)", flush=True)
print("=" * 84, flush=True)
print(f"[Init] Starting NPU Temp = {get_npu_temp()} C", flush=True)

t_load = time.perf_counter()
cfg = MiniCPMOConfig.from_pretrained(MODEL_DIR)
cfg.init_vision = True; cfg.init_audio = True; cfg.init_tts = True
cfg._attn_implementation = "sdpa"
with torch.device("meta"):
    model = MiniCPMO(cfg)

index = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"]
all_shards = sorted(set(index.values()))
sd = {}
for sh in all_shards:
    sh_sd = load_file(os.path.join(MODEL_DIR, sh), device="cpu")
    for k, v in sh_sd.items():
        sd[k] = v.to(device=device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
model.load_state_dict(sd, strict=False, assign=True)
for name, buf in list(model.named_buffers()):
    if buf.device.type == "meta":
        parts = name.split(".")
        mod = model
        for p in parts[:-1]: mod = getattr(mod, p)
        mod.register_buffer(parts[-1], torch.zeros_like(buf, device=device), persistent=False)
for name, m in model.named_modules():
    if hasattr(m, "inv_freq"):
        if hasattr(m, "rope_init_fn"):
            inv_freq, attn_sc = m.rope_init_fn(m.config, device=device)
            m.register_buffer("inv_freq", inv_freq, persistent=False)
            m.attention_scaling = attn_sc
        else:
            dim = m.inv_freq.numel() * 2
            base = float(model.llm.config.rope_parameters.get("rope_theta", 10000000.0)) if name.startswith("llm.") and hasattr(model.llm.config, "rope_parameters") else getattr(m, "base", 10000.0)
            inv_f = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
            m.register_buffer("inv_freq", inv_f, persistent=False)
del sd; gc.collect(); sync()
model.eval()
llm = model.llm.eval()
tts = model.tts.eval()
print(f"[Load] MiniCPM-o 5.5 loaded in {time.perf_counter()-t_load:.1f}s | HBM={hbm_gb():.2f} GB | Temp={get_npu_temp()} C", flush=True)

# Stage 1: Patch VPM Batched SDPA
def patch_vpm_batched_sdpa(vpm):
    targets = [layer.self_attn for layer in vpm.encoder.layers]
    if hasattr(vpm, "vit_merger") and hasattr(vpm.vit_merger, "self_attn"):
        targets.append(vpm.vit_merger.self_attn)
    for attn in targets:
        orig_fwd = attn.forward
        def make_fast_fwd(mod, fallback):
            def fast_fwd(hidden_states, cu_seqlens, max_seqlen, attention_mask=None, **kwargs):
                if hidden_states.shape[0] == 1 and cu_seqlens is not None and cu_seqlens.numel() >= 2:
                    B_win = cu_seqlens.numel() - 1
                    total_L = hidden_states.shape[1]
                    if total_L % B_win == 0:
                        L = total_L // B_win
                        H = mod.num_heads; Dh = mod.head_dim
                        q = mod.q_proj(hidden_states).view(B_win, L, H, Dh).transpose(1, 2)
                        k = mod.k_proj(hidden_states).view(B_win, L, H, Dh).transpose(1, 2)
                        v = mod.v_proj(hidden_states).view(B_win, L, H, Dh).transpose(1, 2)
                        out = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=mod.scaling)
                        out = out.transpose(1, 2).reshape(1, total_L, H * Dh)
                        return mod.out_proj(out), None
                return fallback(hidden_states, cu_seqlens, max_seqlen, attention_mask=attention_mask, **kwargs)
            return fast_fwd
        attn.forward = make_fast_fwd(attn, orig_fwd)

patch_vpm_batched_sdpa(model.vpm)

def run_perception(pix, tgt, mel_in):
    vo = model.vpm(pix, target_sizes=tgt).last_hidden_state
    ve = model.resampler(vo, tgt // 2)
    ao = model.apm(mel_in, return_dict=False)[0]
    ae = model.audio_avg_pooler(model.audio_projection_layer(ao).transpose(1, 2)).transpose(1, 2)
    return ve, ae

# Stage 2: Quantize Thinker 40L MoE -> Per-Channel Int8
t_q = time.perf_counter()
B_MAX = 64
MAX_SEQ = 256
think_keep = []; think_meta = []; desc_bytes = bytearray()
gdn_cnt = 0; fa_cnt = 0

def quant_per_channel_i8(w_bf16):
    amax = w_bf16.abs().amax(dim=-1).float().clamp(min=1e-8)
    scale = (amax / 127.0).contiguous()
    w_i8 = torch.round(w_bf16.float() / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    return w_i8, scale

for layer in llm.model.layers:
    is_fa = 1 if hasattr(layer, "self_attn") else 0
    sub_idx = fa_cnt if is_fa else gdn_cnt
    if is_fa: fa_cnt += 1
    else: gdn_cnt += 1

    norm_in = (1.0 + layer.input_layernorm.weight.float()).contiguous()
    norm_post = (1.0 + layer.post_attention_layernorm.weight.float()).contiguous()
    think_keep.extend([norm_in, norm_post])

    if not is_fa:
        la = layer.linear_attn
        W_in = torch.cat([la.in_proj_qkv.weight, la.in_proj_z.weight, la.in_proj_a.weight, la.in_proj_b.weight], dim=0).contiguous()
        W_out = la.out_proj.weight.contiguous()
        conv_w_omok = la.conv1d.weight.squeeze(1).transpose(0, 1).float().contiguous()
        conv_w_pf = la.conv1d.weight.contiguous()
        A_neg_exp = (-la.A_log.float().exp()).contiguous()
        dt_bias = la.dt_bias.float().contiguous()
        gdn_norm_w = la.norm.weight.float().contiguous()
        gdn_norm_w_bf16 = la.norm.weight.contiguous()
        think_keep.extend([W_in, W_out, conv_w_omok, conv_w_pf, A_neg_exp, dt_bias, gdn_norm_w, gdn_norm_w_bf16])
        q_norm_ptr = k_norm_ptr = 0
        conv_ptr, A_ptr, dt_ptr, gnw_ptr = conv_w_omok.data_ptr(), A_neg_exp.data_ptr(), dt_bias.data_ptr(), gdn_norm_w.data_ptr()
        meta = {"is_fa": False, "sub_idx": sub_idx, "W_in": W_in, "W_out": W_out,
                "conv_w_pf": conv_w_pf, "A_neg_exp": A_neg_exp, "dt_bias": dt_bias,
                "gdn_norm_w_bf16": gdn_norm_w_bf16, "norm_in": norm_in, "norm_post": norm_post}
    else:
        sa = layer.self_attn
        W_in = torch.cat([sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight], dim=0).contiguous()
        W_out = sa.o_proj.weight.contiguous()
        q_norm_w = (1.0 + sa.q_norm.weight.float()).contiguous()
        k_norm_w = (1.0 + sa.k_norm.weight.float()).contiguous()
        think_keep.extend([W_in, W_out, q_norm_w, k_norm_w])
        q_norm_ptr, k_norm_ptr = q_norm_w.data_ptr(), k_norm_w.data_ptr()
        conv_ptr = A_ptr = dt_ptr = gnw_ptr = 0
        meta = {"is_fa": True, "sub_idx": sub_idx, "W_in": W_in, "W_out": W_out,
                "q_norm_w": q_norm_w, "k_norm_w": k_norm_w, "norm_in": norm_in, "norm_post": norm_post}

    mlp = layer.mlp
    W_router = torch.zeros(320, 2048, dtype=torch.bfloat16, device=device)
    W_router[:256] = mlp.gate.weight
    W_router[256:257] = mlp.shared_expert_gate.weight
    W_gate_pf = mlp.gate.weight.contiguous()
    W_sh_gate_pf = mlp.shared_expert_gate.weight.contiguous()
    W_sh_gu = torch.cat([mlp.shared_expert.gate_proj.weight, mlp.shared_expert.up_proj.weight], dim=0).contiguous()
    W_sh_down = mlp.shared_expert.down_proj.weight.contiguous()

    W_gu_i8_nk, S_gu = quant_per_channel_i8(mlp.experts.gate_up_proj.data)
    mlp.experts.gate_up_proj = None
    W_gu_i8_pk = W_gu_i8_nk.view(256, 16, 64, 4, 512).permute(0, 1, 3, 2, 4).contiguous()
    S_gu_bf16 = S_gu.to(torch.bfloat16).contiguous()

    W_dn_i8, S_dn = quant_per_channel_i8(mlp.experts.down_proj.data)
    mlp.experts.down_proj = None
    S_dn_bf16 = S_dn.to(torch.bfloat16).contiguous()

    think_keep.extend([W_router, W_gate_pf, W_sh_gate_pf, W_sh_gu, W_sh_down,
                       W_gu_i8_nk, W_gu_i8_pk, S_gu, S_gu_bf16, W_dn_i8, S_dn, S_dn_bf16])
    meta.update({
        "W_gate_pf": W_gate_pf, "W_sh_gate_pf": W_sh_gate_pf,
        "W_sh_gu": W_sh_gu, "W_sh_down": W_sh_down,
        "w1_i8_t": W_gu_i8_nk.transpose(1, 2), "s1_bf16": S_gu_bf16,
        "w2_i8_t": W_dn_i8.transpose(1, 2),    "s2_bf16": S_dn_bf16,
    })
    think_meta.append(meta)

    desc_bytes += struct.pack(
        "<iiQQQQQQQQQQQQQQQQQ",
        is_fa, sub_idx,
        norm_in.data_ptr(), norm_post.data_ptr(),
        W_in.data_ptr(), W_out.data_ptr(),
        conv_ptr, A_ptr, dt_ptr, gnw_ptr,
        q_norm_ptr, k_norm_ptr,
        W_router.data_ptr(), W_gu_i8_pk.data_ptr(), S_gu.data_ptr(),
        W_dn_i8.data_ptr(), S_dn.data_ptr(),
        W_sh_gu.data_ptr(), W_sh_down.data_ptr(),
    )

gc.collect(); torch.npu.empty_cache(); sync()
print(f"[Thinker] Quantized 40L W8A16 in {time.perf_counter()-t_q:.2f}s | HBM={hbm_gb():.2f} GB", flush=True)

descs_dev = torch.frombuffer(bytearray(desc_bytes), dtype=torch.uint8).to(device).contiguous()
final_norm_w = (1.0 + llm.model.norm.weight.float()).contiguous()
rope_theta = float(llm.config.rope_parameters.get("rope_theta", 10000000.0)) if hasattr(llm.config, "rope_parameters") else 10000000.0
inv_freq = 1.0 / (rope_theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
pos_t = torch.arange(MAX_SEQ, dtype=torch.float32, device=device)
freqs = torch.outer(pos_t, inv_freq)
emb_r = torch.cat([freqs, freqs], dim=-1)
cos_table = emb_r.cos().contiguous(); sin_table = emb_r.sin().contiguous()

conv_states = torch.zeros(30, B_MAX, 4, 8192, dtype=torch.float32, device=device)
rec_states  = torch.zeros(30, B_MAX, 32, 128, 128, dtype=torch.float32, device=device)
K_cache     = torch.zeros(10, B_MAX, 2, MAX_SEQ, 256, dtype=torch.bfloat16, device=device)
V_cache     = torch.zeros(10, B_MAX, 2, MAX_SEQ, 256, dtype=torch.bfloat16, device=device)

ws_hidden      = torch.zeros(B_MAX, 2048, dtype=torch.bfloat16, device=device)
ws_xnorm       = torch.zeros(B_MAX, 2048, dtype=torch.bfloat16, device=device)
ws_proj_in     = torch.zeros(B_MAX, 12352, dtype=torch.float32, device=device)
ws_attn_out    = torch.zeros(B_MAX, 4096, dtype=torch.bfloat16, device=device)
ws_delta       = torch.zeros(B_MAX, 2048, dtype=torch.float32, device=device)
ws_router      = torch.zeros(B_MAX, 320, dtype=torch.float32, device=device)
ws_num_active  = torch.zeros(16, dtype=torch.int32, device=device)
ws_active_eids = torch.zeros(256, dtype=torch.int32, device=device)
ws_exp_offsets = torch.zeros(256, dtype=torch.int32, device=device)
ws_exp_counts  = torch.zeros(256, dtype=torch.int32, device=device)
ws_tok_eids    = torch.zeros(B_MAX, 8, dtype=torch.int32, device=device)
ws_tok_slots   = torch.zeros(B_MAX, 8, dtype=torch.int32, device=device)
ws_tok_weights = torch.zeros(B_MAX, 8, dtype=torch.float32, device=device)
ws_slot_eids   = torch.zeros(B_MAX * 8, dtype=torch.int32, device=device)
ws_moe_in      = torch.zeros(B_MAX * 8, 2048, dtype=torch.bfloat16, device=device)
ws_moe_gu      = torch.zeros(B_MAX * 8, 1024, dtype=torch.float32, device=device)
ws_moe_mid     = torch.zeros(B_MAX * 8, 512, dtype=torch.bfloat16, device=device)
ws_moe_down    = torch.zeros(B_MAX * 8, 2048, dtype=torch.float32, device=device)
ws_sh_gu       = torch.zeros(B_MAX, 1024, dtype=torch.float32, device=device)
ws_sh_mid      = torch.zeros(B_MAX, 512, dtype=torch.bfloat16, device=device)
ws_sh_down     = torch.zeros(B_MAX, 2048, dtype=torch.float32, device=device)
ws_dq_b        = torch.zeros(28, 2, 64, 512, dtype=torch.bfloat16, device=device)

lib_think = ctypes.CDLL("/workspace/work/minicpmo55_opt/cce/libomok_thinker_40l_w8a16.so")
lib_think.launch_omok_thinker_40l_w8a16.argtypes = [ctypes.c_void_p]*30 + [ctypes.c_int32]*6 + [ctypes.c_void_p]
lib_think.launch_omok_thinker_40l_w8a16.restype = ctypes.c_int

def run_thinker_omok_step(x_emb, cur_pos):
    B = x_emb.shape[0]
    M_pad = ((B + 15) // 16) * 16
    ws_hidden[:B].copy_(x_emb)
    stream = torch.npu.current_stream().npu_stream
    lib_think.launch_omok_thinker_40l_w8a16(
        descs_dev.data_ptr(), final_norm_w.data_ptr(), cos_table.data_ptr(), sin_table.data_ptr(),
        conv_states.data_ptr(), rec_states.data_ptr(), K_cache.data_ptr(), V_cache.data_ptr(),
        ws_hidden.data_ptr(), ws_xnorm.data_ptr(), ws_proj_in.data_ptr(), ws_attn_out.data_ptr(),
        ws_delta.data_ptr(), ws_router.data_ptr(),
        ws_num_active.data_ptr(), ws_active_eids.data_ptr(), ws_exp_offsets.data_ptr(), ws_exp_counts.data_ptr(),
        ws_tok_eids.data_ptr(), ws_tok_slots.data_ptr(), ws_tok_weights.data_ptr(), ws_slot_eids.data_ptr(),
        ws_moe_in.data_ptr(), ws_moe_gu.data_ptr(), ws_moe_mid.data_ptr(), ws_moe_down.data_ptr(),
        ws_sh_gu.data_ptr(), ws_sh_mid.data_ptr(), ws_sh_down.data_ptr(), ws_dq_b.data_ptr(),
        B, M_pad, B_MAX, MAX_SEQ, cur_pos, 40, stream)
    return ws_xnorm[:B]

_mask_u32   = torch.triu(torch.ones(32, 32, dtype=torch.bool, device=device), diagonal=0)
_mask_u32_1 = torch.triu(torch.ones(32, 32, dtype=torch.bool, device=device), diagonal=1)
_eye32      = torch.eye(32, dtype=torch.float32, device=device)

def rmsnorm_z(x, w_plus1):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * w_plus1).to(x.dtype)

def fast_chunk_gdn_prefill(q, k, v, g, beta):
    B, H, T, D = q.shape
    cs = 32
    pad = (cs - T % cs) % cs
    if pad > 0:
        q = F.pad(q, (0, 0, 0, pad)); k = F.pad(k, (0, 0, 0, pad)); v = F.pad(v, (0, 0, 0, pad))
        g = F.pad(g, (0, pad)); beta = F.pad(beta, (0, pad))
    T_pad = q.shape[2]; C = T_pad // cs
    q_c = q.view(B, H, C, cs, D); k_c = k.view(B, H, C, cs, D); v_c = v.view(B, H, C, cs, D)
    g_c = g.view(B, H, C, cs).cumsum(dim=-1); beta_c = beta.view(B, H, C, cs)
    v_beta = v_c * beta_c.unsqueeze(-1); k_beta = k_c * beta_c.unsqueeze(-1)
    decay_mat = (g_c.unsqueeze(-1) - g_c.unsqueeze(-2)).masked_fill(_mask_u32, 0.0).exp().tril()
    L = (-(k_beta @ k_c.transpose(-1, -2)) * decay_mat).masked_fill(_mask_u32, 0.0)
    inv = _eye32 + L
    Lp = L
    for _ in range(4):
        Lp = Lp @ Lp; inv = inv + inv @ Lp
    value_u = inv @ v_beta
    k_cumdecay = inv @ (k_beta * g_c.exp().unsqueeze(-1))
    S = torch.zeros(B, H, D, D, dtype=torch.float32, device=q.device)
    out_c = torch.empty_like(v_c)
    decay_causal = (g_c.unsqueeze(-1) - g_c.unsqueeze(-2)).masked_fill(_mask_u32_1, -1e9).exp().masked_fill(_mask_u32_1, 0.0)
    for c in range(C):
        q_i, k_i, v_i, g_i = q_c[:, :, c], k_c[:, :, c], value_u[:, :, c], g_c[:, :, c]
        attn = (q_i @ k_i.transpose(-1, -2)) * decay_causal[:, :, c]
        v_new = v_i - k_cumdecay[:, :, c] @ S
        out_c[:, :, c] = (q_i * g_i.exp().unsqueeze(-1)) @ S + attn @ v_new
        g_last = g_i[:, :, -1]
        S = S * g_last.exp()[:, :, None, None] + (k_i * (g_last.unsqueeze(-1) - g_i).exp().unsqueeze(-1)).transpose(-1, -2) @ v_new
    return out_c.reshape(B, H, T_pad, D)[:, :, :T, :], S

def fast_moe_prefill_w8a16(x_2d, meta):
    N_tok, H = x_2d.shape
    sh_out = F.linear(torch_npu.npu_swiglu(F.linear(x_2d, meta["W_sh_gu"]), dim=-1), meta["W_sh_down"]) * torch.sigmoid(F.linear(x_2d, meta["W_sh_gate_pf"]))
    r_log = F.linear(x_2d, meta["W_gate_pf"])
    weights, expert_idx, _ = torch_npu.npu_moe_gating_top_k_softmax(r_log.float(), k=8)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    expanded_x, expanded_row_idx, expert_tokens_count, _ = torch_npu.npu_moe_init_routing_v2(
        x_2d, expert_idx, active_num=N_tok * 8, expert_capacity=0, expert_num=256,
        drop_pad_mode=0, expert_tokens_num_type=1, expert_tokens_num_flag=True,
        active_expert_range=[0, 256], quant_mode=-1)
    gl = expert_tokens_count.to(torch.int64)
    gu = torch_npu.npu_grouped_matmul(
        [expanded_x], [meta["w1_i8_t"]], bias=None, antiquant_scale=[meta["s1_bf16"]],
        group_list=gl, split_item=3, group_type=0, group_list_type=1)[0]
    mid = torch_npu.npu_swiglu(gu, dim=-1)
    dn = torch_npu.npu_grouped_matmul(
        [mid], [meta["w2_i8_t"]], bias=None, antiquant_scale=[meta["s2_bf16"]],
        group_list=gl, split_item=3, group_type=0, group_list_type=1)[0]
    return torch_npu.npu_moe_finalize_routing(
        dn, skip1=sh_out, skip2=None, bias=None, scales=weights.to(dn.dtype),
        expanded_src_to_dst_row=expanded_row_idx, export_for_source_row=expert_idx, drop_pad_mode=2)

def run_thinker_prefill_w8a16(h_in, start_pos=0, write_cache=True):
    B, T, _ = h_in.shape
    h = h_in
    cos_t = cos_table[start_pos:start_pos+T][None, None, :, :]
    sin_t = sin_table[start_pos:start_pos+T][None, None, :, :]
    for meta in think_meta:
        x = rmsnorm_z(h, meta["norm_in"])
        if not meta["is_fa"]:
            proj = F.linear(x, meta["W_in"])
            qkv = proj[..., :8192].transpose(1, 2)
            z = proj[..., 8192:12288]; a = proj[..., 12288:12320]; b = proj[..., 12320:12352]
            cs_pad = F.pad(qkv, (3, 0))
            if write_cache:
                conv_states[meta["sub_idx"], :B].copy_(cs_pad[:, :, -4:].transpose(1, 2).float())
            qkv_conv = F.silu(F.conv1d(cs_pad, meta["conv_w_pf"], groups=8192)).transpose(1, 2)
            q = F.normalize(qkv_conv[..., :2048].view(B, T, 16, 128).transpose(1, 2).float(), dim=-1, eps=1e-6) * (128.0 ** -0.5)
            k = F.normalize(qkv_conv[..., 2048:4096].view(B, T, 16, 128).transpose(1, 2).float(), dim=-1, eps=1e-6)
            v = qkv_conv[..., 4096:].view(B, T, 32, 128).transpose(1, 2).float()
            q = q.repeat_interleave(2, dim=1); k = k.repeat_interleave(2, dim=1)
            g = (meta["A_neg_exp"][None, None, :] * F.softplus(a.float() + meta["dt_bias"][None, None, :])).transpose(1, 2)
            beta = torch.sigmoid(b.float()).transpose(1, 2)
            ao, S_new = fast_chunk_gdn_prefill(q, k, v, g, beta)
            if write_cache:
                rec_states[meta["sub_idx"], :B].copy_(S_new)
            ao = ao.transpose(1, 2).reshape(B, T, 32, 128)
            ao_norm = ao * torch.rsqrt(ao.pow(2).mean(-1, keepdim=True) + 1e-6)
            ao_gated = (ao_norm.to(x.dtype) * meta["gdn_norm_w_bf16"] * F.silu(z.view(B, T, 32, 128).float())).to(x.dtype).reshape(B, T, 4096)
            delta = F.linear(ao_gated, meta["W_out"])
        else:
            proj = F.linear(x, meta["W_in"])
            qg = proj[..., :8192].view(B, T, 16, 512)
            q, gate = qg[..., :256], qg[..., 256:]
            k = proj[..., 8192:8704].view(B, T, 2, 256)
            v = proj[..., 8704:9216].view(B, T, 2, 256).transpose(1, 2)
            q = rmsnorm_z(q, meta["q_norm_w"]).transpose(1, 2)
            k = rmsnorm_z(k, meta["k_norm_w"]).transpose(1, 2)
            def apply_r(t):
                tr, tp = t[..., :64].float(), t[..., 64:]
                r0, r1 = tr[..., :32], tr[..., 32:]
                rot = torch.cat([r0 * cos_t[..., :32] - r1 * sin_t[..., :32],
                                 r1 * cos_t[..., 32:] + r0 * sin_t[..., 32:]], dim=-1).to(t.dtype)
                return torch.cat([rot, tp], dim=-1)
            q = apply_r(q); k = apply_r(k)
            if write_cache:
                K_cache[meta["sub_idx"], :B, :, start_pos:start_pos+T, :].copy_(k)
                V_cache[meta["sub_idx"], :B, :, start_pos:start_pos+T, :].copy_(v)
            ao = F.scaled_dot_product_attention(q, k.repeat_interleave(8, dim=1), v.repeat_interleave(8, dim=1),
                                                is_causal=True, scale=256.0**-0.5)
            ao = ao.transpose(1, 2).reshape(B, T, 4096) * torch.sigmoid(gate.reshape(B, T, 4096))
            delta = F.linear(ao, meta["W_out"])
        h = h + delta
        x2 = rmsnorm_z(h, meta["norm_post"])
        h = h + fast_moe_prefill_w8a16(x2.view(-1, 2048), meta).view(B, T, 2048)
    return rmsnorm_z(h, final_norm_w)

# Stage 3: Pack Talker 20L OMOK
T_L = 20; T_H = 768; T_I = 3072; T_V = 6562; T_VPAD = 6592
W_qkv_l, W_o_l, W_gu_l, W_dn_l, n_in_l, n_post_l = [], [], [], [], [], []
for layer in tts.model.layers:
    W_qkv_l.append(torch.cat([layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight], dim=0))
    W_o_l.append(layer.self_attn.o_proj.weight)
    W_gu_l.append(torch.cat([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight], dim=0))
    W_dn_l.append(layer.mlp.down_proj.weight)
    n_in_l.append(layer.input_layernorm.weight.float())
    n_post_l.append(layer.post_attention_layernorm.weight.float())

t_W_qkv_all   = torch.stack(W_qkv_l, dim=0).contiguous()
t_W_o_all     = torch.stack(W_o_l, dim=0).contiguous()
t_W_gu_all    = torch.stack(W_gu_l, dim=0).contiguous()
t_W_dn_all    = torch.stack(W_dn_l, dim=0).contiguous()
t_W_dn_packed = t_W_dn_all.view(T_L, 48, 16, 4, 768).permute(0, 1, 3, 2, 4).contiguous()
t_norm_in     = torch.stack(n_in_l, dim=0).contiguous()
t_norm_post   = torch.stack(n_post_l, dim=0).contiguous()
t_final_norm  = tts.model.norm.weight.float().contiguous()
t_W_head      = torch.zeros(T_VPAD, T_H, dtype=torch.bfloat16, device=device)
t_W_head[:T_V] = tts.head_code[0].weight.detach().to(torch.bfloat16).contiguous()
t_emb_code    = tts.emb_code[0].weight.detach().to(torch.bfloat16).contiguous()

t_inv_f = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
t_frq = torch.outer(torch.arange(MAX_SEQ, dtype=torch.float32, device=device), t_inv_f)
t_emb_r = torch.cat([t_frq, t_frq], dim=-1)
t_cos = t_emb_r.cos().contiguous(); t_sin = t_emb_r.sin().contiguous()

t_K_cache = torch.zeros(T_L, B_MAX, 12, MAX_SEQ, 64, dtype=torch.bfloat16, device=device)
t_V_cache = torch.zeros(T_L, B_MAX, 12, MAX_SEQ, 64, dtype=torch.bfloat16, device=device)
t_ws_h    = torch.zeros(B_MAX, T_H, dtype=torch.bfloat16, device=device)
t_ws_xn   = torch.zeros(B_MAX, T_H, dtype=torch.bfloat16, device=device)
t_ws_qkv  = torch.zeros(B_MAX, 2304, dtype=torch.float32, device=device)
t_ws_attn = torch.zeros(B_MAX, T_H, dtype=torch.bfloat16, device=device)
t_ws_o    = torch.zeros(B_MAX, T_H, dtype=torch.float32, device=device)
t_ws_gu   = torch.zeros(B_MAX, 6144, dtype=torch.float32, device=device)
t_ws_mid  = torch.zeros(B_MAX, T_I, dtype=torch.bfloat16, device=device)
t_ws_dn   = torch.zeros(B_MAX, T_H, dtype=torch.float32, device=device)
t_logits  = torch.zeros(B_MAX, T_VPAD, dtype=torch.float32, device=device)
t_tokens  = torch.zeros(B_MAX, 25, dtype=torch.int32, device=device)

lib_talk = ctypes.CDLL("/workspace/work/minicpmo55_opt/cce/libomok_talker_20l.so")
lib_talk.launch_omok_talker_20l.argtypes = [ctypes.c_void_p]*23 + [ctypes.c_int32]*7 + [ctypes.c_void_p]
lib_talk.launch_omok_talker_20l.restype = ctypes.c_int

def fast_talker_prefill(emb_10):
    B, T, _ = emb_10.shape
    h = emb_10
    cs = t_cos[:T][None, None, :, :]; sn = t_sin[:T][None, None, :, :]
    for l in range(T_L):
        xf = h.float()
        x = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * t_norm_in[l]).to(torch.bfloat16)
        qkv = F.linear(x, t_W_qkv_all[l])
        q = qkv[..., :768].view(B, T, 12, 64).transpose(1, 2).float()
        k = qkv[..., 768:1536].view(B, T, 12, 64).transpose(1, 2).float()
        v = qkv[..., 1536:].view(B, T, 12, 64).transpose(1, 2)
        q = torch.cat([q[..., :32]*cs[..., :32] - q[..., 32:]*sn[..., :32], q[..., 32:]*cs[..., 32:] + q[..., :32]*sn[..., 32:]], dim=-1).to(torch.bfloat16)
        k = torch.cat([k[..., :32]*cs[..., :32] - k[..., 32:]*sn[..., :32], k[..., 32:]*cs[..., 32:] + k[..., :32]*sn[..., 32:]], dim=-1).to(torch.bfloat16)
        t_K_cache[l, :B, :, :T, :].copy_(k)
        t_V_cache[l, :B, :, :T, :].copy_(v)
        ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=64.0**-0.5)
        h = h + F.linear(ao.transpose(1, 2).reshape(B, T, 768), t_W_o_all[l])
        xf = h.float()
        x2 = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * t_norm_post[l]).to(torch.bfloat16)
        h = h + F.linear(torch_npu.npu_swiglu(F.linear(x2, t_W_gu_all[l]), dim=-1), t_W_dn_all[l])
    return h

def run_talker_omok_25(x_init, start_pos=10, num_steps=25):
    B = x_init.shape[0]
    M_pad = ((B + 15) // 16) * 16
    t_ws_h[:B].copy_(x_init)
    stream = torch.npu.current_stream().npu_stream
    lib_talk.launch_omok_talker_20l(
        t_W_qkv_all.data_ptr(), t_W_o_all.data_ptr(), t_W_gu_all.data_ptr(), t_W_dn_packed.data_ptr(),
        t_norm_in.data_ptr(), t_norm_post.data_ptr(), t_final_norm.data_ptr(),
        t_W_head.data_ptr(), t_emb_code.data_ptr(), t_cos.data_ptr(), t_sin.data_ptr(),
        t_K_cache.data_ptr(), t_V_cache.data_ptr(),
        t_ws_h.data_ptr(), t_ws_xn.data_ptr(), t_ws_qkv.data_ptr(), t_ws_attn.data_ptr(),
        t_ws_o.data_ptr(), t_ws_gu.data_ptr(), t_ws_mid.data_ptr(), t_ws_dn.data_ptr(),
        t_logits.data_ptr(), t_tokens.data_ptr(),
        B, M_pad, B_MAX, MAX_SEQ, start_pos, num_steps, 25, stream)
    return t_tokens[:B]

# Stage 4 + DSpark
flow_bf16 = load_flow_model(VOCODER_DIR, device=device, dtype=torch.bfloat16)
hift = load_hift_model(VOCODER_DIR, device=device)

ds_sd = load_file(os.path.join(DSPARK_DIR, "model.safetensors"), device="cpu")
ds_w = {k: v.to(device=device, dtype=torch.bfloat16) for k, v in ds_sd.items()}
del ds_sd
ds_inv_f = 1.0 / (10000000.0 ** (torch.arange(0, 256, 2, dtype=torch.float32, device=device) / 256.0))
ds_frq = torch.outer(torch.arange(256, dtype=torch.float32, device=device), ds_inv_f)
cos_ds = torch.cat([ds_frq, ds_frq], dim=-1).cos().to(torch.bfloat16)
sin_ds = torch.cat([ds_frq, ds_frq], dim=-1).sin().to(torch.bfloat16)
ds_layers = []
for l in range(5):
    p = f"layers.{l}."
    ds_layers.append({
        "in_ln": ds_w[p + "input_layernorm.weight"],
        "post_ln": ds_w[p + "post_attention_layernorm.weight"],
        "w_qkv": torch.cat([ds_w[p + "self_attn.q_proj.weight"], ds_w[p + "self_attn.k_proj.weight"], ds_w[p + "self_attn.v_proj.weight"]], dim=0).contiguous(),
        "w_o": ds_w[p + "self_attn.o_proj.weight"],
        "q_ln": ds_w[p + "self_attn.q_norm.weight"],
        "k_ln": ds_w[p + "self_attn.k_norm.weight"],
        "w_gu": torch.cat([ds_w[p + "mlp.gate_proj.weight"], ds_w[p + "mlp.up_proj.weight"]], dim=0).contiguous(),
        "w_dn": ds_w[p + "mlp.down_proj.weight"],
    })
sync()
print(f"[ALL CO-RESIDENT LOADED] HBM = {hbm_gb():.2f} GB / 132.24 GB | Temp = {get_npu_temp()} C", flush=True)

e2e_results = {"steady_hbm_gb": hbm_gb(), "duplex_sweep": {}, "dspark": {}}
spk_base = torch.randn(1, 192, dtype=torch.bfloat16, device=device)
ptok_base = torch.randint(0, 6561, (1, 25), dtype=torch.long, device=device)
pfeat_base = torch.randn(1, 50, 80, dtype=torch.bfloat16, device=device)

print("\n=== GRAND CO-RESIDENT E2E FULL-DUPLEX SWEEP (B = 1..64, Thermal Guard <= 92C) ===", flush=True)
with torch.inference_mode():
    for B in [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]:
        temp_pre = thermal_guard(max_temp=92, max_wait_s=45)
        torch.npu.reset_peak_memory_stats()

        pix = torch.randn(1, 3, 448, 448 * B, dtype=torch.bfloat16, device=device)
        tgt = torch.tensor([[32, 32]] * B, dtype=torch.int64, device=device)
        mel_in = torch.randn(B, 80, 100, dtype=torch.bfloat16, device=device)
        pf_emb = llm.model.embed_tokens(torch.randint(100, 10000, (B, 88), dtype=torch.long, device=device))
        talk_pf_emb = torch.randn(B, 10, 768, dtype=torch.bfloat16, device=device) * 0.5
        talk_init_e = t_emb_code[torch.randint(0, 6560, (B,), device=device)]
        spk = spk_base.expand(B, -1).contiguous()
        ptok = ptok_base.expand(B, -1).contiguous()
        pfeat = pfeat_base.expand(B, -1, -1).contiguous()
        tl = torch.full((B,), 28, dtype=torch.long, device=device)
        ptl = torch.full((B,), 25, dtype=torch.long, device=device)
        pad3 = torch.zeros(B, 3, dtype=torch.long, device=device)

        def run_stage1():
            return run_perception(pix, tgt, mel_in)

        def run_stage2_pf():
            h = run_thinker_prefill_w8a16(pf_emb, start_pos=0, write_cache=True)
            return llm.lm_head(h[:, -1, :]).argmax(dim=-1)

        def run_stage2_dec10(tok0):
            tok = tok0
            for step in range(10):
                emb = llm.model.embed_tokens(tok)
                hn = run_thinker_omok_step(emb, cur_pos=88 + step)
                tok = llm.lm_head(hn).argmax(dim=-1)
            return tok

        def run_stage3():
            _ = fast_talker_prefill(talk_pf_emb)
            return run_talker_omok_25(talk_init_e, start_pos=10, num_steps=25)

        def run_stage4(toks_25, n_steps):
            c28 = torch.cat([toks_25.long().clamp(0, 6560), pad3], dim=1)
            mel = flow_bf16.inference(c28, tl, ptok, ptl, pfeat, spk, n_timesteps=n_steps)
            wav, _ = hift(mel[:, :, :50].float().contiguous())
            return wav

        # 1 clean warmup cycle
        _ = run_stage1()
        t0_tok = run_stage2_pf()
        _ = run_stage2_dec10(t0_tok)
        t25 = run_stage3()
        _ = run_stage4(t25, 10)
        _ = run_stage4(t25, 5)
        sync()

        reps = 3
        t0 = time.perf_counter()
        for _ in range(reps): _ = run_stage1()
        sync(); t_perc = (time.perf_counter() - t0) * 1000.0 / reps

        t0 = time.perf_counter()
        for _ in range(reps): t0_tok = run_stage2_pf()
        sync(); t_tpf = (time.perf_counter() - t0) * 1000.0 / reps

        t0 = time.perf_counter()
        for _ in range(reps): _ = run_stage2_dec10(t0_tok)
        sync(); t_tdec = (time.perf_counter() - t0) * 1000.0 / reps

        t0 = time.perf_counter()
        for _ in range(reps): _ = fast_talker_prefill(talk_pf_emb)
        sync(); t_talk_pf = (time.perf_counter() - t0) * 1000.0 / reps

        t0 = time.perf_counter()
        for _ in range(reps): t25 = run_talker_omok_25(talk_init_e, start_pos=10, num_steps=25)
        sync(); t_talk_omok = (time.perf_counter() - t0) * 1000.0 / reps

        c28_fix = torch.cat([t25.long().clamp(0, 6560), pad3], dim=1)
        t0 = time.perf_counter()
        for _ in range(reps): m10 = flow_bf16.inference(c28_fix, tl, ptok, ptl, pfeat, spk, n_timesteps=10)
        sync(); t_flow10 = (time.perf_counter() - t0) * 1000.0 / reps

        t0 = time.perf_counter()
        for _ in range(reps): m5 = flow_bf16.inference(c28_fix, tl, ptok, ptl, pfeat, spk, n_timesteps=5)
        sync(); t_flow5 = (time.perf_counter() - t0) * 1000.0 / reps

        mel50 = m10[:, :, :50].float().contiguous()
        t0 = time.perf_counter()
        for _ in range(reps): _ = hift(mel50)
        sync(); t_hift = (time.perf_counter() - t0) * 1000.0 / reps

        t_t2w10 = t_flow10 + t_hift
        t_t2w5  = t_flow5 + t_hift

        # REAL Measured Strict Serial E2E Wall Time (n=10 & n=5)
        t0 = time.perf_counter()
        for _ in range(reps):
            _ = run_stage1()
            tk = run_stage2_pf()
            _ = run_stage2_dec10(tk)
            t25_s = run_stage3()
            _ = run_stage4(t25_s, 10)
        sync(); t_serial10 = (time.perf_counter() - t0) * 1000.0 / reps

        t0 = time.perf_counter()
        for _ in range(reps):
            _ = run_stage1()
            tk = run_stage2_pf()
            _ = run_stage2_dec10(tk)
            t25_s = run_stage3()
            _ = run_stage4(t25_s, 5)
        sync(); t_serial5 = (time.perf_counter() - t0) * 1000.0 / reps

        temp_post = get_npu_temp()
        pk_hbm = max_hbm_gb()
        e2e_results["duplex_sweep"][str(B)] = {
            "temp_pre_c": temp_pre, "temp_post_c": temp_post,
            "perc_ms": t_perc,
            "think_pf_ms": t_tpf,
            "think_dec10_ms": t_tdec, "think_tpot_ms": t_tdec / 10.0,
            "talk_pf_ms": t_talk_pf, "talk_omok25_ms": t_talk_omok,
            "flow10_ms": t_flow10, "flow5_ms": t_flow5, "hift_ms": t_hift,
            "t2w10_ms": t_t2w10, "t2w5_ms": t_t2w5,
            "serial10_ms": t_serial10, "serial5_ms": t_serial5,
            "rtf_serial10": t_serial10 / 1000.0, "rtf_serial5": t_serial5 / 1000.0,
            "peak_hbm_gb": pk_hbm,
        }
        f10 = "PASS" if t_serial10 < 1000.0 else "OVER"
        f5  = "PASS" if t_serial5  < 1000.0 else "OVER"
        print(f"  B={B:2d} [{temp_pre:2d}->{temp_post:2d}C] | Perc={t_perc:5.1f} | ThPF={t_tpf:5.1f} ThDec10={t_tdec:5.1f}({t_tdec/10:4.1f}/t) | TkPF={t_talk_pf:4.1f} TkOMOK={t_talk_omok:4.1f} | Flw10={t_flow10:5.1f} Flw5={t_flow5:5.1f} HiFT={t_hift:4.1f} | Ser10={t_serial10:6.1f} (RTF={t_serial10/1000:.3f} {f10}) | Ser5={t_serial5:6.1f} (RTF={t_serial5/1000:.3f} {f5}) | HBM={pk_hbm:.1f}G", flush=True)

        del pix, tgt, mel_in, pf_emb, talk_pf_emb, talk_init_e, spk, ptok, pfeat, tl, ptl, pad3, c28_fix, m10, m5, mel50
        torch.npu.empty_cache()

# Simplex VL/Text + DSpark Benchmark
print("\n=== SIMPLEX VL/TEXT + DSPARK (5L Draft block=15 + 40L W8A16 Target 16-tok Verify) ===", flush=True)
def rms_n(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).to(x.dtype)
def rope_256(x, cs, sn):
    x1, x2 = x[..., :128], x[..., 128:]
    return torch.cat([x1 * cs[..., :128] - x2 * sn[..., :128], x2 * cs[..., 128:] + x1 * sn[..., 128:]], dim=-1)

with torch.inference_mode():
    thermal_guard(max_temp=90, max_wait_s=45)
    for B in [1, 2, 4, 8]:
        blk = 15; cur_len = 128
        t5h = torch.randn(B, blk, 10240, dtype=torch.bfloat16, device=device)
        d_emb = torch.randn(B, blk, 2048, dtype=torch.bfloat16, device=device)
        kv_k = torch.zeros(5, B, 2, 256, 256, dtype=torch.bfloat16, device=device)
        kv_v = torch.zeros(5, B, 2, 256, 256, dtype=torch.bfloat16, device=device)
        verify_emb = llm.model.embed_tokens(torch.randint(100, 10000, (B, 16), dtype=torch.long, device=device))

        def run_dspark_draft():
            _ = rms_n(F.linear(t5h, ds_w["fc.weight"]), ds_w["hidden_norm.weight"])
            h = d_emb
            cq = cos_ds[cur_len:cur_len+blk][None, None, :, :]
            sq = sin_ds[cur_len:cur_len+blk][None, None, :, :]
            for l, lw in enumerate(ds_layers):
                x = rms_n(h, lw["in_ln"])
                qkv = F.linear(x, lw["w_qkv"])
                q = rope_256(rms_n(qkv[..., :2048].view(B, blk, 8, 256), lw["q_ln"]).transpose(1, 2), cq, sq)
                k = rope_256(rms_n(qkv[..., 2048:2560].view(B, blk, 2, 256), lw["k_ln"]).transpose(1, 2), cq, sq)
                v = qkv[..., 2560:].view(B, blk, 2, 256).transpose(1, 2)
                kv_k[l, :, :, cur_len:cur_len+blk, :].copy_(k); kv_v[l, :, :, cur_len:cur_len+blk, :].copy_(v)
                ao = F.scaled_dot_product_attention(q, kv_k[l, :, :, :cur_len+blk, :].repeat_interleave(4, dim=1),
                                                    kv_v[l, :, :, :cur_len+blk, :].repeat_interleave(4, dim=1), is_causal=False, scale=256.0**-0.5)
                h = h + F.linear(ao.transpose(1, 2).reshape(B, blk, 2048), lw["w_o"])
                h = h + F.linear(torch_npu.npu_swiglu(F.linear(rms_n(h, lw["post_ln"]), lw["w_gu"]), dim=-1), lw["w_dn"])
            hn = rms_n(h, ds_w["norm.weight"])
            return llm.lm_head(hn).argmax(dim=-1)

        for _ in range(2):
            _ = run_dspark_draft()
            hv = run_thinker_prefill_w8a16(verify_emb, start_pos=128, write_cache=False)
            _ = llm.lm_head(hv)
        sync()
        iters = 5
        t0 = time.perf_counter()
        for _ in range(iters): _ = run_dspark_draft()
        sync(); t_draft = (time.perf_counter() - t0) * 1000.0 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            hv = run_thinker_prefill_w8a16(verify_emb, start_pos=128, write_cache=False)
            _ = llm.lm_head(hv)
        sync(); t_verify16_pf = (time.perf_counter() - t0) * 1000.0 / iters

        t_verify16_omok = None
        if B * 16 <= B_MAX:
            v_flat = verify_emb.reshape(B * 16, 2048)
            for _ in range(2):
                hv2 = run_thinker_omok_step(v_flat, cur_pos=128)
                _ = llm.lm_head(hv2)
            sync()
            t0 = time.perf_counter()
            for _ in range(iters):
                hv2 = run_thinker_omok_step(v_flat, cur_pos=128)
                _ = llm.lm_head(hv2)
            sync(); t_verify16_omok = (time.perf_counter() - t0) * 1000.0 / iters

        t_omok_1tok = e2e_results["duplex_sweep"][str(B)]["think_tpot_ms"]
        t_cycle_omok = (t_draft + t_verify16_omok) if t_verify16_omok is not None else None
        e2e_results["dspark"][str(B)] = {
            "draft15_ms": t_draft,
            "verify16_prefill_w8a16_ms": t_verify16_pf,
            "verify16_omok_w8a16_ms": t_verify16_omok,
            "cycle_omok_ms": t_cycle_omok,
            "omok_nonspec_tpot_ms": t_omok_1tok,
            "omok_nonspec_tok_s": B * 1000.0 / t_omok_1tok,
            "dspark_omok_tok_s_tau6": (B * 6000.0 / t_cycle_omok) if t_cycle_omok else None,
            "dspark_omok_tok_s_tau8": (B * 8000.0 / t_cycle_omok) if t_cycle_omok else None,
        }
        omok_str = f"Ver16_OMOK={t_verify16_omok:5.2f}ms -> Cyc={t_cycle_omok:5.2f}ms (tau6={B*6000/t_cycle_omok:6.1f}, tau8={B*8000/t_cycle_omok:6.1f} tok/s)" if t_cycle_omok else "Ver16_OMOK=N/A"
        print(f"  B={B:2d}: DSpark15={t_draft:5.2f}ms | Ver16_PF={t_verify16_pf:6.2f}ms | {omok_str} | NonSpec={1000*B/t_omok_1tok:6.1f} tok/s", flush=True)

with open("/workspace/work/minicpmo55_opt/e2e_clean_results.json", "w") as f:
    json.dump(e2e_results, f, indent=2)
print(f"\nDone! Final Temp={get_npu_temp()} C | Saved /workspace/work/minicpmo55_opt/e2e_clean_results.json", flush=True)
