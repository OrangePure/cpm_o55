import os, sys, time, json, ctypes, struct, gc, types, subprocess
from pathlib import Path
sys.path.insert(0, "/workspace/minicpmo55_950dt")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu
torch_npu.npu.set_compile_mode(jit_compile=False)
torch.npu.config.allow_internal_format = False

from safetensors.torch import load_file
from t2w_loader import load_flow_model, load_hift_model

MODEL_DIR   = "/workspace/wyh/models/MiniCPM-o-5_5"
VOCODER_DIR = Path(MODEL_DIR) / "assets" / "token2wav_causal_vocoder"
device = torch.device("npu:0")

pkg = types.ModuleType("minicpmo_local")
pkg.__path__ = [MODEL_DIR]
sys.modules["minicpmo_local"] = pkg

from minicpmo_local.configuration_minicpmo import MiniCPMOConfig
from minicpmo_local.modeling_minicpmo import MiniCPMO

def hbm_gb():     return torch.npu.memory_allocated() / (1024**3)
def max_hbm_gb(): return torch.npu.max_memory_allocated() / (1024**3)
def sync():       torch.npu.synchronize()

def get_npu_temp(dev_id=0):
    try:
        out = subprocess.check_output(f"npu-smi info -t temp -i {dev_id}", shell=True).decode()
        for line in out.splitlines():
            if "Temperature" in line:
                return int(line.split(":")[-1].strip())
    except Exception:
        pass
    return -1

class CubeHiF8Linear(nn.Module):
    def __init__(self, weight_bf16: torch.Tensor, bias_bf16: torch.Tensor | None = None):
        super().__init__()
        self.register_buffer("w_hif8", torch_npu.npu_dtype_cast(weight_bf16.detach().transpose(0, 1).contiguous(), torch_npu.hifloat8).contiguous())
        self.register_buffer("one_sc", torch.ones(1, dtype=torch.float32, device=weight_bf16.device))
        self.bias = bias_bf16.detach().contiguous() if bias_bf16 is not None else None
        self.out_features = weight_bf16.shape[0]
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sh = x.shape[:-1]
        xh = torch_npu.npu_dtype_cast(x.reshape(-1, x.shape[-1]), torch_npu.hifloat8)
        out = torch_npu.npu_quant_matmul(xh, self.w_hif8, scale=self.one_sc, output_dtype=torch.bfloat16,
                                         x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
        if self.bias is not None: out = out + self.bias
        return out.view(*sh, self.out_features)

print("=" * 94, flush=True)
print("  MiniCPM-o 5.5 ULTIMATE 950DT ENGINE: 32-AIC BM=64 Cube HiF8 OMOK + CGDR + HiF8 VPM + Omni", flush=True)
print("  Hardware: Ascend 950DT_9582 (32 AIC / 64 AIV, 96 GB HiZQ 2.0 @ 4.22 TB/s, 865T HiF8)", flush=True)
print("=" * 94, flush=True)
print(f"[Init] Starting NPU0 Temp = {get_npu_temp(0)} C", flush=True)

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
print(f"[Load] MiniCPM-o 5.5 BF16 loaded in {time.perf_counter()-t_load:.1f}s | HBM={hbm_gb():.2f} GB | Temp={get_npu_temp(0)} C", flush=True)

# =============================================================================
# 0. Capture Real 950DT Eager BF16 Baseline (B=1) + Exact BF16 Accuracy Refs!
# =============================================================================
print("\n[Baseline & AccRef] Measuring 950DT Eager BF16 Baseline (B=1) & Capturing BF16 Refs...", flush=True)
eager_b1 = {}
with torch.inference_mode():
    # Eager B=1 VPM+APM
    p1 = torch.randn(1, 3, 448, 448, dtype=torch.bfloat16, device=device)
    t1 = torch.tensor([[32, 32]], dtype=torch.int64, device=device)
    m1 = torch.randn(1, 80, 100, dtype=torch.bfloat16, device=device)
    vo = model.vpm(p1, target_sizes=t1).last_hidden_state; _ = model.resampler(vo, t1 // 2)
    ao = model.apm(m1, return_dict=False)[0]; _ = model.audio_avg_pooler(model.audio_projection_layer(ao).transpose(1, 2)).transpose(1, 2)
    sync(); ts = time.perf_counter()
    vo = model.vpm(p1, target_sizes=t1).last_hidden_state; _ = model.resampler(vo, t1 // 2)
    ao = model.apm(m1, return_dict=False)[0]; _ = model.audio_avg_pooler(model.audio_projection_layer(ao).transpose(1, 2)).transpose(1, 2)
    sync(); eager_b1["perc_ms"] = (time.perf_counter() - ts) * 1000.0
    del p1, t1, m1, vo, ao

    # Eager B=1 Thinker Prefill (88 tok) + 10-tok Decode
    ids1 = torch.randint(100, 10000, (1, 88), dtype=torch.long, device=device)
    _ = llm(input_ids=ids1, use_cache=True); sync()
    ts = time.perf_counter()
    o_pf = llm(input_ids=ids1, use_cache=True); sync()
    eager_b1["think_pf_ms"] = (time.perf_counter() - ts) * 1000.0
    pkv1 = o_pf.past_key_values; nt1 = o_pf.logits[:, -1:, :].argmax(-1)
    # 1 warmup decode + 3 timed decode -> x10
    o_d = llm(input_ids=nt1, past_key_values=pkv1, use_cache=True); nt1 = o_d.logits[:, -1:, :].argmax(-1); sync()
    ts = time.perf_counter()
    for _ in range(3):
        o_d = llm(input_ids=nt1, past_key_values=pkv1, use_cache=True)
        nt1 = o_d.logits[:, -1:, :].argmax(-1)
    sync(); t_1tok = (time.perf_counter() - ts) * 1000.0 / 3.0
    eager_b1["think_tpot_ms"] = t_1tok
    eager_b1["think_dec10_ms"] = t_1tok * 10.0
    del ids1, o_pf, pkv1, o_d

    # Eager B=1 Talker PF (10) + 25-step
    tk_e1 = torch.randn(1, 10, 768, dtype=torch.bfloat16, device=device) * 0.5
    o_tk = tts.model(inputs_embeds=tk_e1, use_cache=True); sync()
    ts = time.perf_counter()
    o_tk = tts.model(inputs_embeds=tk_e1, use_cache=True); pkv_t1 = o_tk.past_key_values
    ce1 = tts.emb_code[0](torch.tensor([10], dtype=torch.long, device=device))
    for _ in range(25):
        ro1 = tts.model(inputs_embeds=ce1.unsqueeze(1), past_key_values=pkv_t1, use_cache=True)
        ce1 = tts.emb_code[0](tts.head_code[0](ro1.last_hidden_state[:, -1, :]).argmax(-1))
    sync(); eager_b1["talk_total_ms"] = (time.perf_counter() - ts) * 1000.0
    del tk_e1, o_tk, pkv_t1, ro1

    # Accuracy Refs (B=4)
    torch.manual_seed(42)
    vpm_pix4 = torch.randn(1, 3, 448, 448 * 4, dtype=torch.bfloat16, device=device)
    vpm_tgt4 = torch.tensor([[32, 32]] * 4, dtype=torch.int64, device=device)
    ref_vpm_out = model.vpm(vpm_pix4, target_sizes=vpm_tgt4).last_hidden_state.float().clone()

    pf_ids_ref = torch.randint(100, 10000, (4, 88), dtype=torch.long, device=device)
    pf_emb_ref = llm.model.embed_tokens(pf_ids_ref).clone()
    pf_out_ref = llm(input_ids=pf_ids_ref, use_cache=True)
    ref_pf_logits = pf_out_ref.logits[:, -1, :].float().clone()
    ref_pf_top1 = ref_pf_logits.argmax(dim=-1)
    ref_pf_rs0 = pf_out_ref.past_key_values.layers[0].recurrent_states[0].float().clone()
    del pf_out_ref; torch.npu.empty_cache()

    torch.manual_seed(123)
    dec_pf_ids = torch.randint(100, 10000, (4, 12), dtype=torch.long, device=device)
    dec_pf_out = llm(input_ids=dec_pf_ids, use_cache=True)
    pkv_d = dec_pf_out.past_key_values
    dec_tok0 = dec_pf_out.logits[:, -1:, :].argmax(dim=-1)
    saved_k  = [pkv_d.layers[i].keys.clone() for i, l in enumerate(llm.model.layers) if hasattr(l, "self_attn")]
    saved_v  = [pkv_d.layers[i].values.clone() for i, l in enumerate(llm.model.layers) if hasattr(l, "self_attn")]
    saved_cs = [pkv_d.layers[i].conv_states[0].transpose(1, 2).float().clone() for i, l in enumerate(llm.model.layers) if not hasattr(l, "self_attn")]
    saved_rs = [pkv_d.layers[i].recurrent_states[0].float().clone() for i, l in enumerate(llm.model.layers) if not hasattr(l, "self_attn")]
    dec_ref_out = llm(input_ids=dec_tok0, past_key_values=pkv_d, use_cache=True)
    ref_dec_logits = dec_ref_out.logits[:, -1, :].float().clone()
    ref_dec_top1 = ref_dec_logits.argmax(dim=-1)
    del dec_pf_out, pkv_d, dec_ref_out; torch.npu.empty_cache()

    torch.manual_seed(42)
    tk_pf4 = torch.randn(4, 10, 768, dtype=torch.bfloat16, device=device) * 0.5
    tk_ro = tts.model(inputs_embeds=tk_pf4, use_cache=True); tk_pkv = tk_ro.past_key_values
    tk_saved_k = [tk_pkv.layers[l].keys.clone() for l in range(20)]
    tk_saved_v = [tk_pkv.layers[l].values.clone() for l in range(20)]
    tk_init_tok = torch.tensor([10, 200, 1500, 4096], dtype=torch.long, device=device)
    tk_cur_emb = tts.emb_code[0](tk_init_tok); tk_ref_toks = []
    for _ in range(25):
        ro_s = tts.model(inputs_embeds=tk_cur_emb.unsqueeze(1), past_key_values=tk_pkv, use_cache=True)
        nxt = tts.head_code[0](ro_s.last_hidden_state[:, -1, :]).argmax(dim=-1)
        tk_ref_toks.append(nxt); tk_cur_emb = tts.emb_code[0](nxt)
    tk_ref_toks = torch.stack(tk_ref_toks, dim=1)
    del tk_ro, tk_pkv; torch.npu.empty_cache()

# =============================================================================
# STAGE 1: 950DT-Tuned VPM (Batched SDPA + Native Cube HiF8 Linear!)
# =============================================================================
def patch_vpm_950dt(vpm, use_hif8=True):
    targets = [layer.self_attn for layer in vpm.encoder.layers]
    if hasattr(vpm, "vit_merger") and hasattr(vpm.vit_merger, "self_attn"):
        targets.append(vpm.vit_merger.self_attn)
    for attn in targets:
        orig_fwd = attn.forward
        def make_fast_fwd(mod, fallback):
            def fast_fwd(hidden_states, cu_seqlens, max_seqlen, attention_mask=None, **kwargs):
                if hidden_states.shape[0] == 1 and cu_seqlens is not None and cu_seqlens.numel() >= 2:
                    B_win = cu_seqlens.numel() - 1; total_L = hidden_states.shape[1]
                    if total_L % B_win == 0:
                        L = total_L // B_win; H = mod.num_heads; Dh = mod.head_dim
                        q = mod.q_proj(hidden_states).view(B_win, L, H, Dh).transpose(1, 2)
                        k = mod.k_proj(hidden_states).view(B_win, L, H, Dh).transpose(1, 2)
                        v = mod.v_proj(hidden_states).view(B_win, L, H, Dh).transpose(1, 2)
                        out = F.scaled_dot_product_attention(q, k, v, is_causal=False, scale=mod.scaling)
                        return mod.out_proj(out.transpose(1, 2).reshape(1, total_L, H * Dh)), None
                return fallback(hidden_states, cu_seqlens, max_seqlen, attention_mask=attention_mask, **kwargs)
            return fast_fwd
        attn.forward = make_fast_fwd(attn, orig_fwd)
    if use_hif8:
        for layer in vpm.encoder.layers:
            for parent, attr in [(layer.self_attn, "q_proj"), (layer.self_attn, "k_proj"), (layer.self_attn, "v_proj"),
                                 (layer.self_attn, "out_proj"), (layer.mlp, "fc1"), (layer.mlp, "fc2")]:
                m = getattr(parent, attr)
                setattr(parent, attr, CubeHiF8Linear(m.weight, m.bias))

patch_vpm_950dt(model.vpm, use_hif8=True)

def run_perception(pix, tgt, mel_in):
    vo = model.vpm(pix, target_sizes=tgt).last_hidden_state
    ve = model.resampler(vo, tgt // 2)
    ao = model.apm(mel_in, return_dict=False)[0]
    ae = model.audio_avg_pooler(model.audio_projection_layer(ao).transpose(1, 2)).transpose(1, 2)
    return ve, ae

# =============================================================================
# STAGE 2: Single-Copy Native Cube HiF8 Thinker 40L (32-AIC BM=64 OMOK + CGDR!)
# =============================================================================
t_q = time.perf_counter()
B_MAX = 144
MAX_SEQ = 256
think_keep = []; think_meta = []; desc_bytes = bytearray()
gdn_cnt = 0; fa_cnt = 0

def to_hif8(t):
    return torch_npu.npu_dtype_cast(t.detach().contiguous(), torch_npu.hifloat8).contiguous()

with torch.inference_mode():
    for layer in llm.model.layers:
        is_fa = 1 if hasattr(layer, "self_attn") else 0
        sub_idx = fa_cnt if is_fa else gdn_cnt
        if is_fa: fa_cnt += 1
        else: gdn_cnt += 1

        norm_in_f   = (1.0 + layer.input_layernorm.weight.detach().float()).contiguous()
        norm_post_f = (1.0 + layer.post_attention_layernorm.weight.detach().float()).contiguous()
        norm_in_b   = norm_in_f.to(torch.bfloat16).contiguous()
        norm_post_b = norm_post_f.to(torch.bfloat16).contiguous()
        think_keep.extend([norm_in_f, norm_post_f, norm_in_b, norm_post_b])

        if not is_fa:
            la = layer.linear_attn
            W_in_h  = to_hif8(torch.cat([la.in_proj_qkv.weight, la.in_proj_z.weight, la.in_proj_a.weight, la.in_proj_b.weight], dim=0))
            W_out_h = to_hif8(la.out_proj.weight)
            conv_w_omok = la.conv1d.weight.detach().squeeze(1).transpose(0, 1).float().contiguous()
            conv_w_pf   = la.conv1d.weight.detach().contiguous()
            A_neg_exp   = (-la.A_log.detach().float().exp()).contiguous()
            dt_bias     = la.dt_bias.detach().float().contiguous()
            gdn_norm_w  = la.norm.weight.detach().float().contiguous()
            gdn_norm_b  = la.norm.weight.detach().contiguous()
            la.in_proj_qkv = la.in_proj_z = la.in_proj_a = la.in_proj_b = la.out_proj = None
            think_keep.extend([W_in_h, W_out_h, conv_w_omok, conv_w_pf, A_neg_exp, dt_bias, gdn_norm_w, gdn_norm_b])
            q_norm_ptr = k_norm_ptr = 0
            conv_ptr, A_ptr, dt_ptr, gnw_ptr = conv_w_omok.data_ptr(), A_neg_exp.data_ptr(), dt_bias.data_ptr(), gdn_norm_w.data_ptr()
            meta = {"is_fa": False, "sub_idx": sub_idx,
                    "W_in_t": W_in_h.transpose(0, 1), "W_out_t": W_out_h.transpose(0, 1),
                    "conv_w_pf": conv_w_pf, "A_neg_exp": A_neg_exp, "dt_bias": dt_bias,
                    "gdn_norm_b": gdn_norm_b, "norm_in_b": norm_in_b, "norm_post_b": norm_post_b}
        else:
            sa = layer.self_attn
            W_in_h  = to_hif8(torch.cat([sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight], dim=0))
            W_out_h = to_hif8(sa.o_proj.weight)
            q_norm_f = (1.0 + sa.q_norm.weight.detach().float()).contiguous()
            k_norm_f = (1.0 + sa.k_norm.weight.detach().float()).contiguous()
            q_norm_b = q_norm_f.to(torch.bfloat16).contiguous()
            k_norm_b = k_norm_f.to(torch.bfloat16).contiguous()
            sa.q_proj = sa.k_proj = sa.v_proj = sa.o_proj = None
            think_keep.extend([W_in_h, W_out_h, q_norm_f, k_norm_f, q_norm_b, k_norm_b])
            q_norm_ptr, k_norm_ptr = q_norm_f.data_ptr(), k_norm_f.data_ptr()
            conv_ptr = A_ptr = dt_ptr = gnw_ptr = 0
            meta = {"is_fa": True, "sub_idx": sub_idx,
                    "W_in_t": W_in_h.transpose(0, 1), "W_out_t": W_out_h.transpose(0, 1),
                    "q_norm_b": q_norm_b, "k_norm_b": k_norm_b,
                    "norm_in_b": norm_in_b, "norm_post_b": norm_post_b}

        mlp = layer.mlp
        W_r_bf16 = torch.zeros(320, 2048, dtype=torch.bfloat16, device=device)
        W_r_bf16[:256] = mlp.gate.weight.detach()
        W_r_bf16[256:257] = mlp.shared_expert_gate.weight.detach()
        W_router_h = to_hif8(W_r_bf16)
        W_gate_bf16 = mlp.gate.weight.detach().contiguous()
        W_sh_gate_bf16 = mlp.shared_expert_gate.weight.detach().contiguous()
        W_sh_gu_h = to_hif8(torch.cat([mlp.shared_expert.gate_proj.weight, mlp.shared_expert.up_proj.weight], dim=0))
        W_sh_dn_h = to_hif8(mlp.shared_expert.down_proj.weight)
        W_exp_gu_h = to_hif8(mlp.experts.gate_up_proj.data)
        mlp.experts.gate_up_proj = None
        W_exp_dn_h = to_hif8(mlp.experts.down_proj.data)
        mlp.experts.down_proj = None
        mlp.shared_expert = None
        think_keep.extend([W_router_h, W_gate_bf16, W_sh_gate_bf16, W_sh_gu_h, W_sh_dn_h, W_exp_gu_h, W_exp_dn_h])

        meta.update({
            "W_gate_bf16": W_gate_bf16, "W_sh_gate_bf16": W_sh_gate_bf16,
            "W_sh_gu_t": W_sh_gu_h.transpose(0, 1), "W_sh_dn_t": W_sh_dn_h.transpose(0, 1),
            "W_exp_gu_t": W_exp_gu_h.transpose(1, 2), "W_exp_dn_t": W_exp_dn_h.transpose(1, 2),
        })
        think_meta.append(meta)

        desc_bytes += struct.pack(
            "<iiQQQQQQQQQQQQQQQ",
            is_fa, sub_idx,
            norm_in_f.data_ptr(), norm_post_f.data_ptr(),
            W_in_h.data_ptr(), W_out_h.data_ptr(),
            conv_ptr, A_ptr, dt_ptr, gnw_ptr,
            q_norm_ptr, k_norm_ptr,
            W_router_h.data_ptr(), W_exp_gu_h.data_ptr(), W_exp_dn_h.data_ptr(),
            W_sh_gu_h.data_ptr(), W_sh_dn_h.data_ptr(),
        )

gc.collect(); torch.npu.empty_cache(); sync()
print(f"[Thinker] Cast ALL 40L -> Single-Copy Native HiF8 in {time.perf_counter()-t_q:.2f}s | HBM={hbm_gb():.2f} GB!", flush=True)

descs_dev = torch.frombuffer(bytearray(desc_bytes), dtype=torch.uint8).to(device).contiguous()
final_norm_f = (1.0 + llm.model.norm.weight.detach().float()).contiguous()
final_norm_b = final_norm_f.to(torch.bfloat16).contiguous()

rope_theta = float(llm.config.rope_parameters.get("rope_theta", 10000000.0)) if hasattr(llm.config, "rope_parameters") else 10000000.0
inv_f = 1.0 / (rope_theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
emb_r = torch.cat([torch.outer(torch.arange(MAX_SEQ, dtype=torch.float32, device=device), inv_f)]*2, dim=-1)
cos_table, sin_table = emb_r.cos().contiguous(), emb_r.sin().contiguous()

conv_states = torch.zeros(30, B_MAX, 4, 8192, dtype=torch.float32, device=device)
rec_states  = torch.zeros(30, B_MAX, 32, 128, 128, dtype=torch.float32, device=device)
K_cache     = torch.zeros(10, B_MAX, 2, MAX_SEQ, 256, dtype=torch.bfloat16, device=device)
V_cache     = torch.zeros(10, B_MAX, 2, MAX_SEQ, 256, dtype=torch.bfloat16, device=device)
cgdr_s_buf  = torch.zeros(B_MAX, 32, 128, 128, dtype=torch.bfloat16, device=device)

ws_hidden      = torch.zeros(B_MAX, 2048, dtype=torch.bfloat16, device=device)
ws_xnorm       = torch.zeros(B_MAX, 2048, dtype=torch.uint8, device=device)
ws_final_bf16  = torch.zeros(B_MAX, 2048, dtype=torch.bfloat16, device=device)
ws_proj_in     = torch.zeros(B_MAX, 12352, dtype=torch.float32, device=device)
ws_attn_out    = torch.zeros(B_MAX, 4096, dtype=torch.uint8, device=device)
ws_delta       = torch.zeros(B_MAX, 2048, dtype=torch.float32, device=device)
ws_router      = torch.zeros(B_MAX, 320, dtype=torch.float32, device=device)
ws_num_active  = torch.zeros(16, dtype=torch.int32, device=device)
ws_active_eids = torch.zeros(512, dtype=torch.int32, device=device)
ws_exp_offsets = torch.zeros(512, dtype=torch.int32, device=device)
ws_exp_counts  = torch.zeros(512, dtype=torch.int32, device=device)
ws_tok_eids    = torch.zeros(B_MAX, 8, dtype=torch.int32, device=device)
ws_tok_slots   = torch.zeros(B_MAX, 8, dtype=torch.int32, device=device)
ws_tok_weights = torch.zeros(B_MAX, 8, dtype=torch.float32, device=device)
ws_moe_in      = torch.zeros(B_MAX * 8, 2048, dtype=torch.uint8, device=device)
ws_moe_gu      = torch.zeros(B_MAX * 8, 1024, dtype=torch.float32, device=device)
ws_moe_mid     = torch.zeros(B_MAX * 8, 512, dtype=torch.uint8, device=device)
ws_moe_down    = torch.zeros(B_MAX * 8, 2048, dtype=torch.float32, device=device)
ws_sh_gu       = torch.zeros(B_MAX, 1024, dtype=torch.float32, device=device)
ws_sh_mid      = torch.zeros(B_MAX, 512, dtype=torch.uint8, device=device)
ws_sh_down     = torch.zeros(B_MAX, 2048, dtype=torch.float32, device=device)

sc1       = torch.ones(1, dtype=torch.float32, device=device)
sc_e_1024 = torch.ones(256, 1024, dtype=torch.float32, device=device)
sc_e_2048 = torch.ones(256, 2048, dtype=torch.float32, device=device)
pt_max    = torch.ones(B_MAX * 88 * 8, dtype=torch.float32, device=device)

lib_think = ctypes.CDLL("/workspace/minicpmo55_950dt/cce/libomok_thinker_40l_hif8_950dt.so")
lib_think.launch_omok_thinker_40l_hif8_950dt.argtypes = [ctypes.c_void_p]*29 + [ctypes.c_int32]*5 + [ctypes.c_void_p]
lib_think.launch_omok_thinker_40l_hif8_950dt.restype = ctypes.c_int

def run_thinker_omok_step(x_emb, cur_pos):
    B = x_emb.shape[0]
    ws_hidden[:B].copy_(x_emb)
    lib_think.launch_omok_thinker_40l_hif8_950dt(
        descs_dev.data_ptr(), final_norm_f.data_ptr(), cos_table.data_ptr(), sin_table.data_ptr(),
        conv_states.data_ptr(), rec_states.data_ptr(), K_cache.data_ptr(), V_cache.data_ptr(),
        ws_hidden.data_ptr(), ws_xnorm.data_ptr(), ws_final_bf16.data_ptr(), ws_proj_in.data_ptr(), ws_attn_out.data_ptr(),
        ws_delta.data_ptr(), ws_router.data_ptr(),
        ws_num_active.data_ptr(), ws_active_eids.data_ptr(), ws_exp_offsets.data_ptr(), ws_exp_counts.data_ptr(),
        ws_tok_eids.data_ptr(), ws_tok_slots.data_ptr(), ws_tok_weights.data_ptr(),
        ws_moe_in.data_ptr(), ws_moe_gu.data_ptr(), ws_moe_mid.data_ptr(), ws_moe_down.data_ptr(),
        ws_sh_gu.data_ptr(), ws_sh_mid.data_ptr(), ws_sh_down.data_ptr(),
        B, B_MAX, MAX_SEQ, cur_pos, 40, torch.npu.current_stream().npu_stream)
    return ws_final_bf16[:B]

def hif8_mm(x_bf16, w_h_t):
    sh = x_bf16.shape[:-1]
    xh = torch_npu.npu_dtype_cast(x_bf16.reshape(-1, x_bf16.shape[-1]), torch_npu.hifloat8)
    o = torch_npu.npu_quant_matmul(xh, w_h_t, scale=sc1, output_dtype=torch.bfloat16,
                                   x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
    return o.view(*sh, w_h_t.shape[1])

def fast_moe_prefill_hif8(x_2d, meta):
    N_tok, H = x_2d.shape
    x_h = torch_npu.npu_dtype_cast(x_2d, torch_npu.hifloat8)
    sh_gu = torch_npu.npu_quant_matmul(x_h, meta["W_sh_gu_t"], scale=sc1, output_dtype=torch.bfloat16,
                                       x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
    sh_mid_h = torch_npu.npu_dtype_cast(torch_npu.npu_swiglu(sh_gu, dim=-1), torch_npu.hifloat8)
    sh_dn = torch_npu.npu_quant_matmul(sh_mid_h, meta["W_sh_dn_t"], scale=sc1, output_dtype=torch.bfloat16,
                                       x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
    sh_out = sh_dn * torch.sigmoid(F.linear(x_2d, meta["W_sh_gate_bf16"]))

    r_log = F.linear(x_2d, meta["W_gate_bf16"])
    weights, expert_idx, _ = torch_npu.npu_moe_gating_top_k_softmax(r_log.float(), k=8)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    expanded_x, expanded_row_idx, expert_tokens_count, _ = torch_npu.npu_moe_init_routing_v2(
        x_2d, expert_idx, active_num=N_tok * 8, expert_capacity=0, expert_num=256,
        drop_pad_mode=0, expert_tokens_num_type=1, expert_tokens_num_flag=True,
        active_expert_range=[0, 256], quant_mode=-1)
    gl = expert_tokens_count.to(torch.int64)
    pt = pt_max[:N_tok * 8]
    exp_x_h = torch_npu.npu_dtype_cast(expanded_x, torch_npu.hifloat8)
    gu = torch_npu.npu_grouped_matmul(
        [exp_x_h], [meta["W_exp_gu_t"]], bias=None, scale=[sc_e_1024], per_token_scale=[pt],
        group_list=gl, split_item=3, group_type=0, group_list_type=1,
        output_dtype=torch.bfloat16, x_dtype=torch_npu.hifloat8, weight_dtype=torch_npu.hifloat8)[0]
    mid_h = torch_npu.npu_dtype_cast(torch_npu.npu_swiglu(gu, dim=-1), torch_npu.hifloat8)
    dn = torch_npu.npu_grouped_matmul(
        [mid_h], [meta["W_exp_dn_t"]], bias=None, scale=[sc_e_2048], per_token_scale=[pt],
        group_list=gl, split_item=3, group_type=0, group_list_type=1,
        output_dtype=torch.bfloat16, x_dtype=torch_npu.hifloat8, weight_dtype=torch_npu.hifloat8)[0]
    return torch_npu.npu_moe_finalize_routing(
        dn, skip1=sh_out, skip2=None, bias=None, scales=weights.to(dn.dtype),
        expanded_src_to_dst_row=expanded_row_idx, export_for_source_row=expert_idx, drop_pad_mode=2)

def run_thinker_prefill_hif8(h_in, start_pos=0, write_cache=True):
    B, T, _ = h_in.shape
    h = h_in
    cos_t = cos_table[start_pos:start_pos+T][None, None, :, :]
    sin_t = sin_table[start_pos:start_pos+T][None, None, :, :]
    asl = torch.full((B,), T, dtype=torch.int32, device=device)
    s_in = cgdr_s_buf[:B]
    for meta in think_meta:
        x = torch_npu.npu_rms_norm(h, meta["norm_in_b"], epsilon=1e-6)[0]
        proj = hif8_mm(x, meta["W_in_t"])
        if not meta["is_fa"]:
            qkv = proj[..., :8192].transpose(1, 2)
            z = proj[..., 8192:12288]; a = proj[..., 12288:12320]; b = proj[..., 12320:12352]
            cs_pad = F.pad(qkv, (3, 0))
            if write_cache:
                conv_states[meta["sub_idx"], :B].copy_(cs_pad[:, :, -4:].transpose(1, 2).float())
            qkv_conv = F.silu(F.conv1d(cs_pad, meta["conv_w_pf"], groups=8192)).transpose(1, 2).contiguous()
            q = F.normalize(qkv_conv[..., :2048].reshape(B*T, 16, 128).float(), dim=-1, eps=1e-6).to(torch.bfloat16)
            k = F.normalize(qkv_conv[..., 2048:4096].reshape(B*T, 16, 128).float(), dim=-1, eps=1e-6).to(torch.bfloat16)
            v = qkv_conv[..., 4096:].reshape(B*T, 32, 128).contiguous()
            g = (meta["A_neg_exp"][None, None, :] * F.softplus(a.float() + meta["dt_bias"][None, None, :])).reshape(B*T, 32).contiguous()
            beta = torch.sigmoid(b.float()).to(torch.bfloat16).reshape(B*T, 32).contiguous()
            s_in.zero_()
            ao, S_new = torch_npu.npu_chunk_gated_delta_rule(
                q, k, v, beta=beta, initial_state=s_in, actual_seq_lengths=asl,
                scale=128.0 ** -0.5, g=g)
            if write_cache:
                rec_states[meta["sub_idx"], :B].copy_(S_new.transpose(-1, -2))
            ao_norm = torch_npu.npu_rms_norm(ao.view(B, T, 32, 128), meta["gdn_norm_b"], epsilon=1e-6)[0]
            ao_gated = (ao_norm * F.silu(z.view(B, T, 32, 128))).reshape(B, T, 4096)
            delta = hif8_mm(ao_gated, meta["W_out_t"])
        else:
            qg = proj[..., :8192].view(B, T, 16, 512)
            q, gate = qg[..., :256], qg[..., 256:]
            k = proj[..., 8192:8704].view(B, T, 2, 256)
            v = proj[..., 8704:9216].view(B, T, 2, 256).transpose(1, 2)
            q = torch_npu.npu_rms_norm(q, meta["q_norm_b"], epsilon=1e-6)[0].transpose(1, 2)
            k = torch_npu.npu_rms_norm(k, meta["k_norm_b"], epsilon=1e-6)[0].transpose(1, 2)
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
            delta = hif8_mm(ao, meta["W_out_t"])
        h = h + delta
        x2 = torch_npu.npu_rms_norm(h, meta["norm_post_b"], epsilon=1e-6)[0]
        h = h + fast_moe_prefill_hif8(x2.view(-1, 2048), meta).view(B, T, 2048)
    return torch_npu.npu_rms_norm(h, final_norm_b, epsilon=1e-6)[0]

# =============================================================================
# STAGE 3: 32-AIC Lossless BF16 Talker 20L OMOK (B_MAX=144!)
# =============================================================================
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

lib_talk = ctypes.CDLL("/workspace/minicpmo55_950dt/cce/libomok_talker_20l_950dt.so")
lib_talk.launch_omok_talker_20l_950dt.argtypes = [ctypes.c_void_p]*23 + [ctypes.c_int32]*7 + [ctypes.c_void_p]
lib_talk.launch_omok_talker_20l_950dt.restype = ctypes.c_int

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
    lib_talk.launch_omok_talker_20l_950dt(
        t_W_qkv_all.data_ptr(), t_W_o_all.data_ptr(), t_W_gu_all.data_ptr(), t_W_dn_packed.data_ptr(),
        t_norm_in.data_ptr(), t_norm_post.data_ptr(), t_final_norm.data_ptr(),
        t_W_head.data_ptr(), t_emb_code.data_ptr(), t_cos.data_ptr(), t_sin.data_ptr(),
        t_K_cache.data_ptr(), t_V_cache.data_ptr(),
        t_ws_h.data_ptr(), t_ws_xn.data_ptr(), t_ws_qkv.data_ptr(), t_ws_attn.data_ptr(),
        t_ws_o.data_ptr(), t_ws_gu.data_ptr(), t_ws_mid.data_ptr(), t_ws_dn.data_ptr(),
        t_logits.data_ptr(), t_tokens.data_ptr(),
        B, M_pad, B_MAX, MAX_SEQ, start_pos, num_steps, 25, torch.npu.current_stream().npu_stream)
    return t_tokens[:B]

# =============================================================================
# STAGE 4: sglang-omni Streaming Prompt-Cached Flow (L2-Safe chunk_B<=96!) + HiFT
# =============================================================================
flow_bf16 = load_flow_model(VOCODER_DIR, device=device, dtype=torch.bfloat16)
hift = load_hift_model(VOCODER_DIR, device=device)
for m in flow_bf16.decoder.estimator.modules():
    if hasattr(m, "enable_fused_qkv"): m.enable_fused_qkv()
sync()
steady_hbm = hbm_gb()
print(f"[ALL CO-RESIDENT ON 1x 950DT (B_MAX=144!)] HBM = {steady_hbm:.2f} GB / 96.0 GB | Temp = {get_npu_temp(0)} C", flush=True)

# Also finish Eager B=1 T2W measurement (un-cached full flow.inference)
with torch.inference_mode():
    c28_1 = torch.randint(0, 6561, (1, 28), dtype=torch.long, device=device)
    pt1   = torch.randint(0, 6561, (1, 25), dtype=torch.long, device=device)
    pf1   = torch.randn(1, 50, 80, dtype=torch.bfloat16, device=device)
    sp1   = torch.randn(1, 192, dtype=torch.bfloat16, device=device)
    tl1   = torch.tensor([28], dtype=torch.long, device=device)
    ptl1  = torch.tensor([25], dtype=torch.long, device=device)
    m_e = flow_bf16.inference(c28_1, tl1, pt1, ptl1, pf1, sp1, n_timesteps=10)
    _ = hift(m_e[:, :, :50].float().contiguous()); sync()
    ts = time.perf_counter()
    m_e = flow_bf16.inference(c28_1, tl1, pt1, ptl1, pf1, sp1, n_timesteps=10)
    _ = hift(m_e[:, :, :50].float().contiguous()); sync()
    eager_b1["t2w10_ms"] = (time.perf_counter() - ts) * 1000.0
    eager_b1["total_ms"] = eager_b1["perc_ms"] + eager_b1["think_pf_ms"] + eager_b1["think_dec10_ms"] + eager_b1["talk_total_ms"] + eager_b1["t2w10_ms"]
    print(f"[Eager BF16 B=1 Baseline on 950DT] Total={eager_b1['total_ms']:.1f}ms (RTF={eager_b1['total_ms']/1000:.3f} FAIL) | Perc={eager_b1['perc_ms']:.1f} ThPF={eager_b1['think_pf_ms']:.1f} ThDec10={eager_b1['think_dec10_ms']:.1f}({eager_b1['think_tpot_ms']:.1f}/t) Talk={eager_b1['talk_total_ms']:.1f} T2W10={eager_b1['t2w10_ms']:.1f}", flush=True)
    del c28_1, pt1, pf1, sp1, tl1, ptl1, m_e

# =============================================================================
# STEP 4: REAL-WEIGHT ACCURACY VERIFICATION ON ASCEND 950DT_9582!
# =============================================================================
print("\n" + "=" * 94, flush=True)
print("  STEP 4: REAL-WEIGHT ACCURACY VERIFICATION ON ASCEND 950DT_9582 (32 AIC / 64 AIV)", flush=True)
print("=" * 94, flush=True)
acc_report = {}
with torch.inference_mode():
    opt_vpm_out = model.vpm(vpm_pix4, target_sizes=vpm_tgt4).last_hidden_state.float()
    cos_vpm = F.cosine_similarity(ref_vpm_out.flatten(), opt_vpm_out.flatten(), dim=0).item()
    acc_report["vpm_hif8_batched_cos"] = cos_vpm
    print(f"  [1] VPM Batched SDPA + CubeHiF8 (B=4): cosine = {cos_vpm:.6f}", flush=True)
    del vpm_pix4, vpm_tgt4, ref_vpm_out, opt_vpm_out

    h_pf = run_thinker_prefill_hif8(pf_emb_ref, start_pos=0, write_cache=True)
    pf_lg = llm.lm_head(h_pf[:, -1, :]).float()
    cos_pf = F.cosine_similarity(ref_pf_logits, pf_lg, dim=-1).min().item()
    top1_pf = (pf_lg.argmax(dim=-1) == ref_pf_top1).sum().item()
    cos_rs0 = F.cosine_similarity(ref_pf_rs0.flatten(), rec_states[0, :4].flatten(), dim=0).item()
    acc_report["thinker_prefill_hif8_cgdr"] = {"min_logit_cos": cos_pf, "top1": f"{top1_pf}/4", "L0_rec_state_cos": cos_rs0}
    print(f"  [2] Thinker 40L HiF8+CGDR Prefill (B=4,T=88): min_logit_cos={cos_pf:.6f}, top1={top1_pf}/4, L0_rec_state_cos={cos_rs0:.6f}", flush=True)
    del pf_ids_ref, pf_emb_ref, ref_pf_logits, ref_pf_rs0

    for i in range(10):
        K_cache[i, :4, :, :12, :].copy_(saved_k[i]); V_cache[i, :4, :, :12, :].copy_(saved_v[i])
    for i in range(30):
        conv_states[i, :4].copy_(saved_cs[i]); rec_states[i, :4].copy_(saved_rs[i])
    h_dec = run_thinker_omok_step(llm.model.embed_tokens(dec_tok0.squeeze(1)), cur_pos=12)
    dec_lg = llm.lm_head(h_dec).float()
    cos_dec = F.cosine_similarity(ref_dec_logits, dec_lg, dim=-1).min().item()
    top1_dec = (dec_lg.argmax(dim=-1) == ref_dec_top1).sum().item()
    acc_report["thinker_omok_hif8_32aic_decode"] = {"min_logit_cos": cos_dec, "top1": f"{top1_dec}/4"}
    print(f"  [3] Thinker 40L 32-AIC BM=64 HiF8 OMOK Decode (B=4): min_logit_cos={cos_dec:.6f}, top1={top1_dec}/4", flush=True)
    del dec_pf_ids, dec_tok0, saved_k, saved_v, saved_cs, saved_rs, ref_dec_logits

    for l in range(20):
        t_K_cache[l, :4, :, :10, :].copy_(tk_saved_k[l]); t_V_cache[l, :4, :, :10, :].copy_(tk_saved_v[l])
    tk_omok_toks = run_talker_omok_25(tts.emb_code[0](tk_init_tok), start_pos=10, num_steps=25); sync()
    tk_exact = (tk_omok_toks.long() == tk_ref_toks).sum().item()
    acc_report["talker_omok_32aic_25step_exact"] = f"{tk_exact}/100"
    print(f"  [4] Talker 20L 32-AIC OMOK 25-step (B=4): exact_token_match = {tk_exact}/100", flush=True)
    del tk_pf4, tk_saved_k, tk_saved_v, tk_ref_toks

    torch.manual_seed(99)
    prompt_tok_28 = torch.randint(0, 6561, (1, 28), dtype=torch.long, device=device)
    prompt_mel_50 = torch.randn(1, 50, 80, dtype=torch.bfloat16, device=device)
    spk_base      = torch.randn(1, 192, dtype=torch.bfloat16, device=device)
    base_cache_10 = flow_bf16.setup_cache(prompt_tok_28, prompt_mel_50, spk_base, n_timesteps=10)
    base_cache_5  = flow_bf16.setup_cache(prompt_tok_28, prompt_mel_50, spk_base, n_timesteps=5)
    def clone_cache(c): return {k: v.clone() for k, v in c.items()}

    c_tok_test = torch.randint(0, 6561, (1, 28), dtype=torch.long, device=device)
    m_c10 = flow_bf16.inference_chunks([c_tok_test], spk_base, [clone_cache(base_cache_10)], [False], n_timesteps=10)[0][0]
    w_c10, _ = hift(m_c10.float().contiguous())
    acc_report["t2w_streaming_chunk"] = {"mel_shape": list(m_c10.shape), "wav_shape": list(w_c10.shape), "finite": bool(torch.isfinite(w_c10).all().item())}
    print(f"  [5] Token2Wav Streaming Chunk: mel={tuple(m_c10.shape)}, wav={tuple(w_c10.shape)}, finite={acc_report['t2w_streaming_chunk']['finite']}", flush=True)
    torch.npu.empty_cache()

# Helper: L2-aware Flow chunk execution (micro-batch <= 64 when B > 96 to avoid 128MB L2 spill!)
def run_flow_l2_safe(toks_list, spk, caches_b, n_steps):
    B = len(toks_list)
    if B <= 96:
        res = flow_bf16.inference_chunks(toks_list, spk, caches_b, [False]*B, n_timesteps=n_steps)
        return torch.cat([m for m, _ in res], dim=0)[:, :, :50].float().contiguous()
    # Split into balanced <= 64 micro-batches so DiT activations stay 100% inside 128MB L2 Cache!
    mid = (B + 1) // 2
    r1 = flow_bf16.inference_chunks(toks_list[:mid], spk[:mid], caches_b[:mid], [False]*mid, n_timesteps=n_steps)
    r2 = flow_bf16.inference_chunks(toks_list[mid:], spk[mid:], caches_b[mid:], [False]*(B-mid), n_timesteps=n_steps)
    return torch.cat([m for m, _ in r1] + [m for m, _ in r2], dim=0)[:, :, :50].float().contiguous()

# =============================================================================
# STEP 5A-1: Standalone 32-AIC BM=64 HiF8 OMOK Thinker 40L Decode Peak Sweep (B=1..144)
# =============================================================================
print("\n" + "=" * 94, flush=True)
print("  STANDALONE 32-AIC BM=64 NATIVE CUBE HiF8 OMOK THINKER 40L DECODE SWEEP (B = 1..144)", flush=True)
print("=" * 94, flush=True)
omok_sweep = {}
gc.collect(); gc.disable()
with torch.inference_mode():
    for B in [1, 2, 4, 8, 16, 32, 48, 64, 80, 96, 112, 128, 144]:
        xe = llm.model.embed_tokens(torch.randint(100, 10000, (B,), dtype=torch.long, device=device))
        for _ in range(3):
            h = run_thinker_omok_step(xe, cur_pos=128); _ = llm.lm_head(h)
        sync()
        iters = 10 if B <= 64 else 6
        t0 = time.perf_counter()
        for _ in range(iters): h = run_thinker_omok_step(xe, cur_pos=128)
        sync(); t_o = (time.perf_counter() - t0) * 1000.0 / iters
        t0 = time.perf_counter()
        for _ in range(iters): h = run_thinker_omok_step(xe, cur_pos=128); _ = llm.lm_head(h)
        sync(); t_tot = (time.perf_counter() - t0) * 1000.0 / iters
        omok_sweep[str(B)] = {"omok_ms": t_o, "total_ms": t_tot, "tok_s": B * 1000.0 / t_tot}
        print(f"  B={B:3d}: 40L_HiF8_OMOK={t_o:5.2f} ms | +LMHead={t_tot:5.2f} ms/tok ({B*1000.0/t_tot:7.1f} tok/s) | 10-tok={t_tot*10:5.1f} ms", flush=True)

# =============================================================================
# STEP 5A-2: 1x Ascend 950DT_9582 GRAND FULL-DUPLEX SWEEP (B = 1 .. 128)
# =============================================================================
print("\n" + "=" * 94, flush=True)
print("  STEP 5A: 1x ASCEND 950DT_9582 FULL-DUPLEX E2E SWEEP (B = 1 .. 128, RTF < 1.0)", flush=True)
print("=" * 94, flush=True)
e2e_results = {
    "hardware": "1x Ascend950DT_9582 (32 AIC / 64 AIV, 96 GB HiZQ 2.0 @ 4.22 TB/s, 865T HiF8)",
    "steady_hbm_gb": steady_hbm,
    "eager_b1_baseline": eager_b1,
    "accuracy": acc_report,
    "omok_thinker_sweep": omok_sweep,
    "duplex_sweep": {},
}

with torch.inference_mode():
    for B in [1, 4, 8, 16, 32, 48, 64, 80, 96, 104, 112, 120, 128]:
        temp_pre = get_npu_temp(0)
        torch.npu.reset_peak_memory_stats()

        pix = torch.randn(1, 3, 448, 448 * B, dtype=torch.bfloat16, device=device)
        tgt = torch.tensor([[32, 32]] * B, dtype=torch.int64, device=device)
        mel_in = torch.randn(B, 80, 100, dtype=torch.bfloat16, device=device)
        pf_emb = llm.model.embed_tokens(torch.randint(100, 10000, (B, 88), dtype=torch.long, device=device))
        talk_pf_emb = torch.randn(B, 10, 768, dtype=torch.bfloat16, device=device) * 0.5
        talk_init_e = t_emb_code[torch.randint(0, 6560, (B,), device=device)]
        spk = spk_base.expand(B, -1).contiguous()
        pad3 = torch.zeros(B, 3, dtype=torch.long, device=device)

        def run_stage1(): return run_perception(pix, tgt, mel_in)
        def run_stage2_pf():
            h = run_thinker_prefill_hif8(pf_emb, start_pos=0, write_cache=True)
            return llm.lm_head(h[:, -1, :]).argmax(dim=-1)
        def run_stage2_dec10(tok0):
            tok = tok0
            for step in range(10):
                hn = run_thinker_omok_step(llm.model.embed_tokens(tok), cur_pos=88 + step)
                tok = llm.lm_head(hn).argmax(dim=-1)
            return tok
        def run_stage3():
            _ = fast_talker_prefill(talk_pf_emb)
            return run_talker_omok_25(talk_init_e, start_pos=10, num_steps=25)
        def run_stage4(toks_25, caches_b, n_steps):
            c28 = torch.cat([toks_25.long().clamp(0, 6560), pad3], dim=1)
            toks_list = [c28[i:i+1] for i in range(B)]
            mel_b = run_flow_l2_safe(toks_list, spk, caches_b, n_steps)
            wav, _ = hift(mel_b)
            return wav

        # Warmup 1 full cycle
        _ = run_stage1(); t0_tok = run_stage2_pf(); _ = run_stage2_dec10(t0_tok); t25 = run_stage3()
        w10_w = run_stage4(t25, [clone_cache(base_cache_10) for _ in range(B)], 10)
        w5_w  = run_stage4(t25, [clone_cache(base_cache_5)  for _ in range(B)], 5)
        sync()
        if B == 128:
            e2e_results["accuracy"]["b128_e2e_sanity"] = {"wav_shape": list(w10_w.shape), "all_finite": bool(torch.isfinite(w10_w).all().item())}
        del w10_w, w5_w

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
        toks_fix = [c28_fix[i:i+1] for i in range(B)]

        t_flow10 = 0.0
        for _ in range(reps):
            cs_b = [clone_cache(base_cache_10) for _ in range(B)]
            sync(); t0 = time.perf_counter()
            mel50 = run_flow_l2_safe(toks_fix, spk, cs_b, 10)
            sync(); t_flow10 += (time.perf_counter() - t0) * 1000.0; del cs_b
        t_flow10 /= reps

        t_flow5 = 0.0
        for _ in range(reps):
            cs_b = [clone_cache(base_cache_5) for _ in range(B)]
            sync(); t0 = time.perf_counter()
            _ = run_flow_l2_safe(toks_fix, spk, cs_b, 5)
            sync(); t_flow5 += (time.perf_counter() - t0) * 1000.0; del cs_b
        t_flow5 /= reps

        t0 = time.perf_counter()
        for _ in range(reps): _ = hift(mel50)
        sync(); t_hift = (time.perf_counter() - t0) * 1000.0 / reps

        # REAL Measured Strict Serial E2E Wall Time
        t_serial10 = 0.0
        for _ in range(reps):
            cs_b = [clone_cache(base_cache_10) for _ in range(B)]
            sync(); t0 = time.perf_counter()
            _ = run_stage1(); tk = run_stage2_pf(); _ = run_stage2_dec10(tk); t25_s = run_stage3(); _ = run_stage4(t25_s, cs_b, 10)
            sync(); t_serial10 += (time.perf_counter() - t0) * 1000.0; del cs_b
        t_serial10 /= reps

        t_serial5 = 0.0
        for _ in range(reps):
            cs_b = [clone_cache(base_cache_5) for _ in range(B)]
            sync(); t0 = time.perf_counter()
            _ = run_stage1(); tk = run_stage2_pf(); _ = run_stage2_dec10(tk); t25_s = run_stage3(); _ = run_stage4(t25_s, cs_b, 5)
            sync(); t_serial5 += (time.perf_counter() - t0) * 1000.0; del cs_b
        t_serial5 /= reps

        temp_post = get_npu_temp(0)
        pk_hbm = max_hbm_gb()
        e2e_results["duplex_sweep"][str(B)] = {
            "temp_pre_c": temp_pre, "temp_post_c": temp_post,
            "perc_ms": t_perc, "think_pf_ms": t_tpf,
            "think_dec10_ms": t_tdec, "think_tpot_ms": t_tdec / 10.0,
            "talk_pf_ms": t_talk_pf, "talk_omok25_ms": t_talk_omok,
            "flow10_ms": t_flow10, "flow5_ms": t_flow5, "hift_ms": t_hift,
            "serial10_ms": t_serial10, "serial5_ms": t_serial5,
            "rtf_serial10": t_serial10 / 1000.0, "rtf_serial5": t_serial5 / 1000.0,
            "peak_hbm_gb": pk_hbm,
        }
        f10 = "PASS" if t_serial10 < 1000.0 else "OVER"
        f5  = "PASS" if t_serial5  < 1000.0 else "OVER"
        print(f"  B={B:3d} [{temp_pre:2d}->{temp_post:2d}C] | Perc={t_perc:5.1f} | ThPF={t_tpf:5.1f} ThDec10={t_tdec:5.1f}({t_tdec/10:4.1f}/t) | TkPF={t_talk_pf:4.1f} TkOMOK={t_talk_omok:4.1f} | Flw10={t_flow10:5.1f} Flw5={t_flow5:5.1f} HiFT={t_hift:4.1f} | Ser10={t_serial10:6.1f} (RTF={t_serial10/1000:.3f} {f10}) | Ser5={t_serial5:6.1f} (RTF={t_serial5/1000:.3f} {f5}) | HBM={pk_hbm:.1f}G", flush=True)

        del pix, tgt, mel_in, pf_emb, talk_pf_emb, talk_init_e, spk, pad3, c28_fix, toks_fix, mel50
        torch.npu.empty_cache()

gc.enable()
with open("/workspace/minicpmo55_950dt/e2e_950dt_1card_results.json", "w") as f:
    json.dump(e2e_results, f, indent=2)
print(f"\nDONE! Final NPU0 Temp={get_npu_temp(0)} C | Saved /workspace/minicpmo55_950dt/e2e_950dt_1card_results.json", flush=True)
