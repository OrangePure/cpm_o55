import os, sys, time, json, ctypes, types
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

cfg = MiniCPMOConfig.from_pretrained(MODEL_DIR)
cfg.init_vision = False; cfg.init_audio = False; cfg.init_tts = True
cfg._attn_implementation = "sdpa"
with torch.device("meta"):
    model = MiniCPMO(cfg)
model.llm = torch.nn.Identity()
index = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"]
sd = {}
for sh in sorted(set(v for k, v in index.items() if k.startswith("tts."))):
    for k, v in load_file(os.path.join(MODEL_DIR, sh), device="cpu").items():
        if k.startswith("tts."):
            sd[k] = v.to(device=device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
model.load_state_dict(sd, strict=False, assign=True)
for m in model.modules():
    if hasattr(m, "inv_freq"):
        dim = m.inv_freq.numel() * 2; base = getattr(m, "base", 10000.0)
        m.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)), persistent=False)
tts = model.tts.eval()

L, H, I, V, V_PAD = 20, 768, 3072, 6562, 6592
W_qkv_l, W_o_l, W_gu_l, W_dn_l, ni_l, np_l = [], [], [], [], [], []
for layer in tts.model.layers:
    W_qkv_l.append(torch.cat([layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight], dim=0))
    W_o_l.append(layer.self_attn.o_proj.weight)
    W_gu_l.append(torch.cat([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight], dim=0))
    W_dn_l.append(layer.mlp.down_proj.weight)
    ni_l.append(layer.input_layernorm.weight.float())
    np_l.append(layer.post_attention_layernorm.weight.float())

def to_hif8(t): return torch_npu.npu_dtype_cast(t.detach().contiguous(), torch_npu.hifloat8).contiguous()

W_qkv_h = to_hif8(torch.stack(W_qkv_l, dim=0))
W_o_h   = to_hif8(torch.stack(W_o_l, dim=0))
W_gu_h  = to_hif8(torch.stack(W_gu_l, dim=0))
W_dn_h  = to_hif8(torch.stack(W_dn_l, dim=0).view(L, 48, 16, 3, 1024).permute(0, 1, 3, 2, 4).contiguous())
norm_in_all   = torch.stack(ni_l, dim=0).contiguous()
norm_post_all = torch.stack(np_l, dim=0).contiguous()
final_norm    = tts.model.norm.weight.float().contiguous()
W_head_bf16 = torch.zeros(V_PAD, H, dtype=torch.bfloat16, device=device)
W_head_bf16[:V] = tts.head_code[0].weight.detach().to(torch.bfloat16)
W_head_h = to_hif8(W_head_bf16)
emb_code = tts.emb_code[0].weight.detach().to(torch.bfloat16).contiguous()

MAX_SEQ, B_MAX = 256, 80
inv_f = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
emb_r = torch.cat([torch.outer(torch.arange(MAX_SEQ, dtype=torch.float32, device=device), inv_f)]*2, dim=-1)
cos_table, sin_table = emb_r.cos().contiguous(), emb_r.sin().contiguous()

K_cache = torch.zeros(L, B_MAX, 12, MAX_SEQ, 64, dtype=torch.bfloat16, device=device)
V_cache = torch.zeros(L, B_MAX, 12, MAX_SEQ, 64, dtype=torch.bfloat16, device=device)
ws_hidden  = torch.zeros(B_MAX, H, dtype=torch.bfloat16, device=device)
ws_xnorm   = torch.zeros(B_MAX, H, dtype=torch.uint8, device=device)
ws_qkv     = torch.zeros(B_MAX, 2304, dtype=torch.float32, device=device)
ws_attn    = torch.zeros(B_MAX, H, dtype=torch.uint8, device=device)
ws_o       = torch.zeros(B_MAX, H, dtype=torch.float32, device=device)
ws_gu      = torch.zeros(B_MAX, 6144, dtype=torch.float32, device=device)
ws_mid     = torch.zeros(B_MAX, I, dtype=torch.uint8, device=device)
ws_down    = torch.zeros(B_MAX, H, dtype=torch.float32, device=device)
out_logits = torch.zeros(B_MAX, V_PAD, dtype=torch.float32, device=device)
out_tokens = torch.zeros(B_MAX, 25, dtype=torch.int32, device=device)

lib = ctypes.CDLL("/workspace/work/minicpmo55_opt/cce/libomok_talker_20l_hif8.so")
lib.launch_omok_talker_20l_hif8.argtypes = [ctypes.c_void_p]*23 + [ctypes.c_int32]*7 + [ctypes.c_void_p]
lib.launch_omok_talker_20l_hif8.restype = ctypes.c_int

def run_hif8(x_init, start_pos, num_steps):
    B = x_init.shape[0]; M_pad = ((B + 15) // 16) * 16
    ws_hidden[:B].copy_(x_init)
    lib.launch_omok_talker_20l_hif8(
        W_qkv_h.data_ptr(), W_o_h.data_ptr(), W_gu_h.data_ptr(), W_dn_h.data_ptr(),
        norm_in_all.data_ptr(), norm_post_all.data_ptr(), final_norm.data_ptr(),
        W_head_h.data_ptr(), emb_code.data_ptr(), cos_table.data_ptr(), sin_table.data_ptr(),
        K_cache.data_ptr(), V_cache.data_ptr(),
        ws_hidden.data_ptr(), ws_xnorm.data_ptr(), ws_qkv.data_ptr(), ws_attn.data_ptr(),
        ws_o.data_ptr(), ws_gu.data_ptr(), ws_mid.data_ptr(), ws_down.data_ptr(),
        out_logits.data_ptr(), out_tokens.data_ptr(),
        B, M_pad, B_MAX, MAX_SEQ, start_pos, num_steps, 25, torch.npu.current_stream().npu_stream)

print("=== Accuracy Check: Native Cube HiF8 OMOK Talker 20L vs BF16 PyTorch (B=4) ===", flush=True)
with torch.inference_mode():
    B_t = 4
    torch.manual_seed(42)
    pf = torch.randn(B_t, 10, H, dtype=torch.bfloat16, device=device) * 0.5
    ro = tts.model(inputs_embeds=pf, use_cache=True)
    pkv = ro.past_key_values
    for l in range(L):
        K_cache[l, :B_t, :, :10, :].copy_(pkv.layers[l].keys)
        V_cache[l, :B_t, :, :10, :].copy_(pkv.layers[l].values)
    init_tok = torch.tensor([10, 200, 1500, 4096], dtype=torch.long, device=device)
    init_emb = tts.emb_code[0](init_tok)
    ref0 = tts.head_code[0](tts.model(inputs_embeds=init_emb.unsqueeze(1), past_key_values=pkv, use_cache=True).last_hidden_state[:, -1, :]).float()
    run_hif8(init_emb, start_pos=10, num_steps=1)
    torch.npu.synchronize()
    hif0 = out_logits[:B_t, :V]
    cos0 = F.cosine_similarity(ref0, hif0, dim=-1).min().item()
    print(f"  Step 0 (1-step): min_logit_cosine={cos0:.6f}, top1_match={(ref0.argmax(-1)==out_tokens[:B_t,0].long()).sum().item()}/4 (ref={ref0.argmax(-1).tolist()} vs hif8={out_tokens[:B_t,0].tolist()})", flush=True)

    print("\n=== Performance Sweep: Native Cube HiF8 OMOK Talker 20L (25 steps, 1 Launch!) ===", flush=True)
    for B in [1, 4, 8, 16, 32, 48, 64, 80]:
        xe = emb_code[torch.randint(0, 6560, (B,), device=device)]
        for _ in range(3): run_hif8(xe, start_pos=10, num_steps=25)
        torch.npu.synchronize()
        iters = 10 if B <= 32 else 6
        t0 = time.perf_counter()
        for _ in range(iters): run_hif8(xe, start_pos=10, num_steps=25)
        torch.npu.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0 / iters
        bw = (193.8e6 * 25) / (dt / 1000.0) / 1e9
        print(f"  B={B:2d}: 25-step HiF8 OMOK = {dt:6.2f} ms ({dt/25:5.3f} ms/step, eff_BW={bw:6.1f} GB/s)", flush=True)
