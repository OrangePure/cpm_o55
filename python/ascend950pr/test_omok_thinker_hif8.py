import os, sys, time, json, ctypes, struct, gc, types
sys.path.insert(0, "/workspace/work/minicpmo55_opt")
import torch, torch_npu
import torch.nn.functional as F
torch_npu.npu.set_compile_mode(jit_compile=False)
torch.npu.config.allow_internal_format = False
from safetensors.torch import load_file

MODEL_DIR = "/workspace/MiniCPM-o-5_5"
device = torch.device("npu:0")
pkg = types.ModuleType("minicpmo_local"); pkg.__path__ = [MODEL_DIR]; sys.modules["minicpmo_local"] = pkg
from minicpmo_local.configuration_minicpmo import MiniCPMOConfig
from minicpmo_local.modeling_minicpmo import MiniCPMO

def hbm_gb(): return torch.npu.memory_allocated() / (1024**3)
def sync(): torch.npu.synchronize()

print("=== Loading REAL MiniCPM-o 5.5 Thinker 40L for Native Cube HiF8 OMOK ===", flush=True)
t0 = time.perf_counter()
cfg = MiniCPMOConfig.from_pretrained(MODEL_DIR)
cfg.init_vision = False; cfg.init_audio = False; cfg.init_tts = False
cfg._attn_implementation = "sdpa"
with torch.device("meta"):
    model = MiniCPMO(cfg)
index = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"]
sd = {}
for sh in sorted(set(v for k, v in index.items() if k.startswith("llm."))):
    for k, v in load_file(os.path.join(MODEL_DIR, sh), device="cpu").items():
        if k.startswith("llm."):
            sd[k] = v.to(device=device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
model.load_state_dict(sd, strict=False, assign=True)
for name, buf in list(model.named_buffers()):
    if buf.device.type == "meta":
        parts = name.split("."); mod = model
        for p in parts[:-1]: mod = getattr(mod, p)
        mod.register_buffer(parts[-1], torch.zeros_like(buf, device=device), persistent=False)
for m in model.modules():
    if hasattr(m, "inv_freq"):
        rope_theta = float(model.llm.config.rope_parameters.get("rope_theta", 10000000.0)) if hasattr(model.llm.config, "rope_parameters") else 10000000.0
        inv_f = 1.0 / (rope_theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
        m.register_buffer("inv_freq", inv_f, persistent=False)
        if hasattr(m, "attention_scaling"): m.attention_scaling = 1.0
del sd; gc.collect(); sync()
llm = model.llm.eval()
print(f"Loaded Thinker 40L BF16 in {time.perf_counter()-t0:.1f}s | HBM={hbm_gb():.2f} GB", flush=True)

# Capture BF16 Reference (B=4)
B_test = 4
with torch.inference_mode():
    torch.manual_seed(123)
    pf_ids = torch.randint(100, 10000, (B_test, 12), dtype=torch.long, device=device)
    pf_out = llm(input_ids=pf_ids, use_cache=True)
    pkv = pf_out.past_key_values
    dec_id = pf_out.logits[:, -1:, :].argmax(dim=-1)
    saved_k = [pkv.layers[i].keys.clone() for i, l in enumerate(llm.model.layers) if hasattr(l, "self_attn")]
    saved_v = [pkv.layers[i].values.clone() for i, l in enumerate(llm.model.layers) if hasattr(l, "self_attn")]
    saved_cs = [pkv.layers[i].conv_states[0].transpose(1, 2).float().clone() for i, l in enumerate(llm.model.layers) if not hasattr(l, "self_attn")]
    saved_rs = [pkv.layers[i].recurrent_states[0].float().clone() for i, l in enumerate(llm.model.layers) if not hasattr(l, "self_attn")]
    ref_out0 = llm(input_ids=dec_id, past_key_values=pkv, use_cache=True)
    ref_logits0 = ref_out0.logits[:, -1, :].float().clone()
    ref_next0 = ref_logits0.argmax(dim=-1)
    del pf_out, pkv, ref_out0; torch.npu.empty_cache()

# Cast ALL 40 layers (Dense + MoE) -> Native HiFloat8 (ZERO scales, ZERO repacking!)
print("=== Casting ALL 40L Thinker Weights (Dense + MoE) -> Native HiFloat8 ===", flush=True)
t_q = time.perf_counter()
keep_alive = []
desc_bytes = bytearray()
gdn_cnt = 0; fa_cnt = 0

def to_hif8(t):
    return torch_npu.npu_dtype_cast(t.detach().contiguous(), torch_npu.hifloat8).contiguous()

with torch.inference_mode():
    for layer in llm.model.layers:
        is_fa = 1 if hasattr(layer, "self_attn") else 0
        sub_idx = fa_cnt if is_fa else gdn_cnt
        if is_fa: fa_cnt += 1
        else: gdn_cnt += 1

        norm_in = (1.0 + layer.input_layernorm.weight.detach().float()).contiguous()
        norm_post = (1.0 + layer.post_attention_layernorm.weight.detach().float()).contiguous()
        keep_alive.extend([norm_in, norm_post])

        if not is_fa:
            la = layer.linear_attn
            W_in = to_hif8(torch.cat([la.in_proj_qkv.weight, la.in_proj_z.weight, la.in_proj_a.weight, la.in_proj_b.weight], dim=0))
            W_out = to_hif8(la.out_proj.weight)
            conv_w = la.conv1d.weight.detach().squeeze(1).transpose(0, 1).float().contiguous()
            A_neg_exp = (-la.A_log.detach().float().exp()).contiguous()
            dt_bias = la.dt_bias.detach().float().contiguous()
            gdn_norm_w = la.norm.weight.detach().float().contiguous()
            keep_alive.extend([W_in, W_out, conv_w, A_neg_exp, dt_bias, gdn_norm_w])
            q_norm_ptr = k_norm_ptr = 0
            conv_ptr, A_ptr, dt_ptr, gnw_ptr = conv_w.data_ptr(), A_neg_exp.data_ptr(), dt_bias.data_ptr(), gdn_norm_w.data_ptr()
            la.in_proj_qkv = la.in_proj_z = la.in_proj_a = la.in_proj_b = la.out_proj = None
        else:
            sa = layer.self_attn
            W_in = to_hif8(torch.cat([sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight], dim=0))
            W_out = to_hif8(sa.o_proj.weight)
            q_norm_w = (1.0 + sa.q_norm.weight.detach().float()).contiguous()
            k_norm_w = (1.0 + sa.k_norm.weight.detach().float()).contiguous()
            keep_alive.extend([W_in, W_out, q_norm_w, k_norm_w])
            q_norm_ptr, k_norm_ptr = q_norm_w.data_ptr(), k_norm_w.data_ptr()
            conv_ptr = A_ptr = dt_ptr = gnw_ptr = 0
            sa.q_proj = sa.k_proj = sa.v_proj = sa.o_proj = None

        mlp = layer.mlp
        W_r_bf16 = torch.zeros(320, 2048, dtype=torch.bfloat16, device=device)
        W_r_bf16[:256] = mlp.gate.weight.detach()
        W_r_bf16[256:257] = mlp.shared_expert_gate.weight.detach()
        W_router = to_hif8(W_r_bf16)
        W_sh_gu = to_hif8(torch.cat([mlp.shared_expert.gate_proj.weight, mlp.shared_expert.up_proj.weight], dim=0))
        W_sh_dn = to_hif8(mlp.shared_expert.down_proj.weight)
        W_exp_gu = to_hif8(mlp.experts.gate_up_proj.data)
        mlp.experts.gate_up_proj = None
        W_exp_dn = to_hif8(mlp.experts.down_proj.data)
        mlp.experts.down_proj = None
        mlp.shared_expert = None
        keep_alive.extend([W_router, W_sh_gu, W_sh_dn, W_exp_gu, W_exp_dn])

        desc_bytes += struct.pack(
            "<iiQQQQQQQQQQQQQQQ",
            is_fa, sub_idx,
            norm_in.data_ptr(), norm_post.data_ptr(),
            W_in.data_ptr(), W_out.data_ptr(),
            conv_ptr, A_ptr, dt_ptr, gnw_ptr,
            q_norm_ptr, k_norm_ptr,
            W_router.data_ptr(), W_exp_gu.data_ptr(), W_exp_dn.data_ptr(),
            W_sh_gu.data_ptr(), W_sh_dn.data_ptr(),
        )

gc.collect(); torch.npu.empty_cache(); sync()
print(f"Cast ALL 40L -> Native HiF8 in {time.perf_counter()-t_q:.2f}s | HBM={hbm_gb():.2f} GB!!", flush=True)

descs_dev = torch.frombuffer(bytearray(desc_bytes), dtype=torch.uint8).to(device).contiguous()
final_norm_w = (1.0 + llm.model.norm.weight.detach().float()).contiguous()

MAX_SEQ = 256; B_MAX = 80
rope_theta = float(llm.config.rope_parameters.get("rope_theta", 10000000.0)) if hasattr(llm.config, "rope_parameters") else 10000000.0
inv_f = 1.0 / (rope_theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
emb_r = torch.cat([torch.outer(torch.arange(MAX_SEQ, dtype=torch.float32, device=device), inv_f)]*2, dim=-1)
cos_table, sin_table = emb_r.cos().contiguous(), emb_r.sin().contiguous()

conv_states = torch.zeros(30, B_MAX, 4, 8192, dtype=torch.float32, device=device)
rec_states  = torch.zeros(30, B_MAX, 32, 128, 128, dtype=torch.float32, device=device)
K_cache     = torch.zeros(10, B_MAX, 2, MAX_SEQ, 256, dtype=torch.bfloat16, device=device)
V_cache     = torch.zeros(10, B_MAX, 2, MAX_SEQ, 256, dtype=torch.bfloat16, device=device)

ws_hidden      = torch.zeros(B_MAX, 2048, dtype=torch.bfloat16, device=device)
ws_xnorm       = torch.zeros(B_MAX, 2048, dtype=torch.uint8, device=device)
ws_final_bf16  = torch.zeros(B_MAX, 2048, dtype=torch.bfloat16, device=device)
ws_proj_in     = torch.zeros(B_MAX, 12352, dtype=torch.float32, device=device)
ws_attn_out    = torch.zeros(B_MAX, 4096, dtype=torch.uint8, device=device)
ws_delta       = torch.zeros(B_MAX, 2048, dtype=torch.float32, device=device)
ws_router      = torch.zeros(B_MAX, 320, dtype=torch.float32, device=device)
ws_num_active  = torch.zeros(16, dtype=torch.int32, device=device)
ws_active_eids = torch.zeros(256, dtype=torch.int32, device=device)
ws_exp_offsets = torch.zeros(256, dtype=torch.int32, device=device)
ws_exp_counts  = torch.zeros(256, dtype=torch.int32, device=device)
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
sync()
print(f"Total HBM with B_MAX=80 Caches = {hbm_gb():.2f} GB / 132.24 GB!!", flush=True)

lib = ctypes.CDLL("/workspace/work/minicpmo55_opt/cce/libomok_thinker_40l_hif8.so")
lib.launch_omok_thinker_40l_hif8.argtypes = [ctypes.c_void_p]*29 + [ctypes.c_int32]*5 + [ctypes.c_void_p]
lib.launch_omok_thinker_40l_hif8.restype = ctypes.c_int

def run_omok_hif8(x_emb, cur_pos):
    B = x_emb.shape[0]
    ws_hidden[:B].copy_(x_emb)
    lib.launch_omok_thinker_40l_hif8(
        descs_dev.data_ptr(), final_norm_w.data_ptr(), cos_table.data_ptr(), sin_table.data_ptr(),
        conv_states.data_ptr(), rec_states.data_ptr(), K_cache.data_ptr(), V_cache.data_ptr(),
        ws_hidden.data_ptr(), ws_xnorm.data_ptr(), ws_final_bf16.data_ptr(), ws_proj_in.data_ptr(), ws_attn_out.data_ptr(),
        ws_delta.data_ptr(), ws_router.data_ptr(),
        ws_num_active.data_ptr(), ws_active_eids.data_ptr(), ws_exp_offsets.data_ptr(), ws_exp_counts.data_ptr(),
        ws_tok_eids.data_ptr(), ws_tok_slots.data_ptr(), ws_tok_weights.data_ptr(),
        ws_moe_in.data_ptr(), ws_moe_gu.data_ptr(), ws_moe_mid.data_ptr(), ws_moe_down.data_ptr(),
        ws_sh_gu.data_ptr(), ws_sh_mid.data_ptr(), ws_sh_down.data_ptr(),
        B, B_MAX, MAX_SEQ, cur_pos, 40, torch.npu.current_stream().npu_stream)
    return ws_final_bf16[:B]

print("\n=== Accuracy Verification: Native Cube HiF8 OMOK 40L vs BF16 PyTorch (B=4) ===", flush=True)
with torch.inference_mode():
    for i in range(10):
        K_cache[i, :B_test, :, :12, :].copy_(saved_k[i])
        V_cache[i, :B_test, :, :12, :].copy_(saved_v[i])
    for i in range(30):
        conv_states[i, :B_test].copy_(saved_cs[i])
        rec_states[i, :B_test].copy_(saved_rs[i])
    h_norm = run_omok_hif8(llm.model.embed_tokens(dec_id.squeeze(1)), cur_pos=12)
    hif_logits = llm.lm_head(h_norm).float()
    sync()
    cos = F.cosine_similarity(ref_logits0, hif_logits, dim=-1).min().item()
    hif_next = hif_logits.argmax(dim=-1)
    print(f"  Native Cube HiF8 OMOK 40L (B=4): min_logit_cosine={cos:.6f}, top1={(ref_next0==hif_next).sum().item()}/4 (ref={ref_next0.tolist()} vs hif8={hif_next.tolist()})", flush=True)

    print("\n=== Performance Sweep: Native Cube HiF8 OMOK 40L Decode (seq_len=128, B=1..80!) ===", flush=True)
    perf = {}
    for B in [1, 2, 4, 8, 16, 24, 32, 48, 64, 80]:
        x_emb = llm.model.embed_tokens(torch.randint(100, 10000, (B,), dtype=torch.long, device=device))
        for _ in range(3):
            h = run_omok_hif8(x_emb, cur_pos=128)
            _ = llm.lm_head(h)
        sync()
        iters = 10 if B <= 32 else 6
        t0 = time.perf_counter()
        for _ in range(iters):
            h = run_omok_hif8(x_emb, cur_pos=128)
        sync(); t_omok = (time.perf_counter() - t0) * 1000.0 / iters
        t0 = time.perf_counter()
        for _ in range(iters):
            h = run_omok_hif8(x_emb, cur_pos=128)
            _ = llm.lm_head(h)
        sync(); t_tot = (time.perf_counter() - t0) * 1000.0 / iters
        perf[str(B)] = {"omok_ms": t_omok, "total_ms": t_tot, "tok_s": B * 1000.0 / t_tot}
        print(f"  B={B:2d}: 40L_HiF8_OMOK={t_omok:6.2f} ms | +LMHead={t_tot:6.2f} ms/tok ({B*1000.0/t_tot:7.1f} tok/s) | 10-tok={t_tot*10:6.1f} ms", flush=True)

with open("/workspace/work/minicpmo55_opt/omok_thinker_hif8_results.json", "w") as f:
    json.dump(perf, f, indent=2)
print("Saved /workspace/work/minicpmo55_opt/omok_thinker_hif8_results.json", flush=True)
