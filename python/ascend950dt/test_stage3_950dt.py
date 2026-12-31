import os, sys, time, json, ctypes, types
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
def sync(): torch.npu.synchronize()

pkg = types.ModuleType("minicpmo_local"); pkg.__path__ = [MODEL_DIR]; sys.modules["minicpmo_local"] = pkg
from minicpmo_local.configuration_minicpmo import MiniCPMOConfig
from minicpmo_local.modeling_minicpmo import MiniCPMO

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

class CubeFP8Linear(nn.Module):
    def __init__(self, weight_bf16: torch.Tensor, bias_bf16: torch.Tensor | None = None):
        super().__init__()
        wt = weight_bf16.detach().transpose(0, 1).contiguous()
        w_sc = (wt.float().abs().amax(dim=0).clamp(min=1e-8) / 448.0).contiguous()
        w_fp8 = (wt.float() / w_sc[None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        self.register_buffer("w_fp8", w_fp8); self.register_buffer("w_sc", w_sc)
        self.bias = bias_bf16.detach().contiguous() if bias_bf16 is not None else None
        self.out_features = weight_bf16.shape[0]
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sh = x.shape[:-1]
        xf, xs = torch_npu.npu_dynamic_quant(x.reshape(-1, x.shape[-1]), dst_type=torch.float8_e4m3fn)
        out = torch_npu.npu_quant_matmul(xf, self.w_fp8, scale=self.w_sc, pertoken_scale=xs, output_dtype=torch.bfloat16)
        if self.bias is not None: out = out + self.bias
        return out.view(*sh, self.out_features)

print("=== Loading VPM + APM + Talker + Flow + HiFT on Ascend 950DT_9582 ===", flush=True)
cfg = MiniCPMOConfig.from_pretrained(MODEL_DIR)
cfg.init_vision = True; cfg.init_audio = True; cfg.init_tts = True
cfg._attn_implementation = "sdpa"
with torch.device("meta"):
    model = MiniCPMO(cfg)
model.llm = torch.nn.Identity()
index = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"]
sd = {}
for sh in sorted(set(v for k, v in index.items() if not k.startswith("llm."))):
    for k, v in load_file(os.path.join(MODEL_DIR, sh), device="cpu").items():
        if not k.startswith("llm."):
            sd[k] = v.to(device=device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
model.load_state_dict(sd, strict=False, assign=True)
for name, buf in list(model.named_buffers()):
    if buf.device.type == "meta":
        parts = name.split("."); mod = model
        for p in parts[:-1]: mod = getattr(mod, p)
        mod.register_buffer(parts[-1], torch.zeros_like(buf, device=device), persistent=False)
for m in model.modules():
    if hasattr(m, "inv_freq"):
        dim = m.inv_freq.numel() * 2; base = getattr(m, "base", 10000.0)
        m.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)), persistent=False)
model.eval(); tts = model.tts.eval()

# 1. Verify 32-AIC Talker OMOK accuracy (B=4 x 25 steps) & latency up to B=144!
print("\n=== 1. 32-AIC Lossless BF16 Talker 20L OMOK (Accuracy + B=1..144) ===", flush=True)
T_L, T_H, T_I, T_V, T_VPAD = 20, 768, 3072, 6562, 6592
B_MAX, MAX_SEQ = 144, 256
W_qkv_l, W_o_l, W_gu_l, W_dn_l, ni_l, np_l = [], [], [], [], [], []
for layer in tts.model.layers:
    W_qkv_l.append(torch.cat([layer.self_attn.q_proj.weight, layer.self_attn.k_proj.weight, layer.self_attn.v_proj.weight], dim=0))
    W_o_l.append(layer.self_attn.o_proj.weight)
    W_gu_l.append(torch.cat([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight], dim=0))
    W_dn_l.append(layer.mlp.down_proj.weight)
    ni_l.append(layer.input_layernorm.weight.float()); np_l.append(layer.post_attention_layernorm.weight.float())
t_W_qkv = torch.stack(W_qkv_l).contiguous(); t_W_o = torch.stack(W_o_l).contiguous()
t_W_gu = torch.stack(W_gu_l).contiguous(); t_W_dn = torch.stack(W_dn_l).contiguous()
t_W_dn_pk = t_W_dn.view(T_L, 48, 16, 4, 768).permute(0, 1, 3, 2, 4).contiguous()
t_ni = torch.stack(ni_l).contiguous(); t_np = torch.stack(np_l).contiguous()
t_fn = tts.model.norm.weight.float().contiguous()
t_Wh = torch.zeros(T_VPAD, T_H, dtype=torch.bfloat16, device=device); t_Wh[:T_V] = tts.head_code[0].weight.detach().to(torch.bfloat16)
t_ec = tts.emb_code[0].weight.detach().to(torch.bfloat16).contiguous()
t_inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
t_er = torch.cat([torch.outer(torch.arange(MAX_SEQ, dtype=torch.float32, device=device), t_inv)]*2, dim=-1)
t_cos, t_sin = t_er.cos().contiguous(), t_er.sin().contiguous()
t_K = torch.zeros(T_L, B_MAX, 12, MAX_SEQ, 64, dtype=torch.bfloat16, device=device)
t_V = torch.zeros(T_L, B_MAX, 12, MAX_SEQ, 64, dtype=torch.bfloat16, device=device)
t_wh = torch.zeros(B_MAX, T_H, dtype=torch.bfloat16, device=device)
t_wx = torch.zeros(B_MAX, T_H, dtype=torch.bfloat16, device=device)
t_wq = torch.zeros(B_MAX, 2304, dtype=torch.float32, device=device)
t_wa = torch.zeros(B_MAX, T_H, dtype=torch.bfloat16, device=device)
t_wo = torch.zeros(B_MAX, T_H, dtype=torch.float32, device=device)
t_wg = torch.zeros(B_MAX, 6144, dtype=torch.float32, device=device)
t_wm = torch.zeros(B_MAX, T_I, dtype=torch.bfloat16, device=device)
t_wd = torch.zeros(B_MAX, T_H, dtype=torch.float32, device=device)
t_lg = torch.zeros(B_MAX, T_VPAD, dtype=torch.float32, device=device)
t_tk = torch.zeros(B_MAX, 25, dtype=torch.int32, device=device)

lib_t = ctypes.CDLL("/workspace/minicpmo55_950dt/cce/libomok_talker_20l_950dt.so")
lib_t.launch_omok_talker_20l_950dt.argtypes = [ctypes.c_void_p]*23 + [ctypes.c_int32]*7 + [ctypes.c_void_p]
lib_t.launch_omok_talker_20l_950dt.restype = ctypes.c_int

def run_talk(xe, sp=10, ns=25):
    B = xe.shape[0]; mp = ((B + 15) // 16) * 16
    t_wh[:B].copy_(xe)
    lib_t.launch_omok_talker_20l_950dt(
        t_W_qkv.data_ptr(), t_W_o.data_ptr(), t_W_gu.data_ptr(), t_W_dn_pk.data_ptr(),
        t_ni.data_ptr(), t_np.data_ptr(), t_fn.data_ptr(), t_Wh.data_ptr(), t_ec.data_ptr(),
        t_cos.data_ptr(), t_sin.data_ptr(), t_K.data_ptr(), t_V.data_ptr(),
        t_wh.data_ptr(), t_wx.data_ptr(), t_wq.data_ptr(), t_wa.data_ptr(),
        t_wo.data_ptr(), t_wg.data_ptr(), t_wm.data_ptr(), t_wd.data_ptr(),
        t_lg.data_ptr(), t_tk.data_ptr(), B, mp, B_MAX, MAX_SEQ, sp, ns, 25, torch.npu.current_stream().npu_stream)
    return t_tk[:B]

with torch.inference_mode():
    torch.manual_seed(42)
    pf4 = torch.randn(4, 10, 768, dtype=torch.bfloat16, device=device) * 0.5
    ro = tts.model(inputs_embeds=pf4, use_cache=True); pkv = ro.past_key_values
    for l in range(20):
        t_K[l, :4, :, :10, :].copy_(pkv.layers[l].keys); t_V[l, :4, :, :10, :].copy_(pkv.layers[l].values)
    itok = torch.tensor([10, 200, 1500, 4096], dtype=torch.long, device=device)
    cur_e = tts.emb_code[0](itok); refs = []
    for _ in range(25):
        rs = tts.model(inputs_embeds=cur_e.unsqueeze(1), past_key_values=pkv, use_cache=True)
        nt = tts.head_code[0](rs.last_hidden_state[:, -1, :]).argmax(-1)
        refs.append(nt); cur_e = tts.emb_code[0](nt)
    refs = torch.stack(refs, dim=1)
    got = run_talk(tts.emb_code[0](itok), 10, 25); sync()
    print(f"  32-AIC Talker OMOK 25-step accuracy: {(got.long()==refs).sum().item()}/100 EXACT!", flush=True)
    for B in [1, 16, 32, 64, 96, 128, 144]:
        xe = t_ec[torch.randint(0, 6560, (B,), device=device)]
        for _ in range(2): run_talk(xe, 10, 25)
        sync(); t0 = time.perf_counter()
        for _ in range(6): run_talk(xe, 10, 25)
        sync(); dt = (time.perf_counter()-t0)*1000/6
        print(f"  Talker OMOK B={B:3d}: {dt:5.2f} ms ({dt/25:.3f} ms/step)", flush=True)

    # 2. Test 950DT Roofline on VPM (BF16 vs Cube HiF8 vs Cube FP8 at B=64, 96, 128!)
    print("\n=== 2. 950DT VPM Roofline Test: Batched BF16 vs Cube HiF8 vs Cube FP8 ===", flush=True)
    def patch_vpm_batched_sdpa(vpm):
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
    patch_vpm_batched_sdpa(model.vpm)

    pix4 = torch.randn(1, 3, 448, 448 * 4, dtype=torch.bfloat16, device=device)
    tgt4 = torch.tensor([[32, 32]] * 4, dtype=torch.int64, device=device)
    ref_vpm = model.vpm(pix4, target_sizes=tgt4).last_hidden_state.float().clone()

    def bench_vpm(tag):
        out4 = model.vpm(pix4, target_sizes=tgt4).last_hidden_state.float()
        cos = F.cosine_similarity(ref_vpm.flatten(), out4.flatten(), dim=0).item()
        parts = []
        for B in [1, 32, 64, 96, 128]:
            pix = torch.randn(1, 3, 448, 448 * B, dtype=torch.bfloat16, device=device)
            tgt = torch.tensor([[32, 32]] * B, dtype=torch.int64, device=device)
            _ = model.vpm(pix, target_sizes=tgt)
            sync(); t0 = time.perf_counter()
            for _ in range(3): _ = model.vpm(pix, target_sizes=tgt)
            sync(); dt = (time.perf_counter()-t0)*1000/3
            parts.append(f"B={B}:{dt:5.1f}ms")
            del pix, tgt; torch.npu.empty_cache()
        print(f"  [{tag:14s}] cos={cos:.6f} | " + " | ".join(parts), flush=True)

    bench_vpm("VPM BF16")

    # Save BF16 linear weights, replace with CubeHiF8Linear -> test!
    saved_vpm = []
    for layer in model.vpm.encoder.layers:
        for parent, attr in [(layer.self_attn, "q_proj"), (layer.self_attn, "k_proj"), (layer.self_attn, "v_proj"), (layer.self_attn, "out_proj"), (layer.mlp, "fc1"), (layer.mlp, "fc2")]:
            m = getattr(parent, attr)
            saved_vpm.append((parent, attr, m))
            setattr(parent, attr, CubeHiF8Linear(m.weight, m.bias))
    bench_vpm("VPM CubeHiF8")
    for parent, attr, m in saved_vpm:
        setattr(parent, attr, CubeFP8Linear(m.weight, m.bias))
    bench_vpm("VPM CubeFP8")
    for parent, attr, m in saved_vpm:
        setattr(parent, attr, m)

    # 3. Test Token2Wav Streaming Chunk BF16 vs HiF8 on 950DT (B=1, 32, 64, 96, 128)!
    print("\n=== 3. 950DT Token2Wav Streaming Chunk (sglang-omni setup_cache + inference_chunks) ===", flush=True)
    flow = load_flow_model(VOCODER_DIR, device=device, dtype=torch.bfloat16)
    hift = load_hift_model(VOCODER_DIR, device=device)
    for m in flow.decoder.estimator.modules():
        if hasattr(m, "enable_fused_qkv"): m.enable_fused_qkv()
    ptok = torch.randint(0, 6561, (1, 28), dtype=torch.long, device=device)
    pmel = torch.randn(1, 50, 80, dtype=torch.bfloat16, device=device)
    spk1 = torch.randn(1, 192, dtype=torch.bfloat16, device=device)
    bc10 = flow.setup_cache(ptok, pmel, spk1, n_timesteps=10)
    bc5  = flow.setup_cache(ptok, pmel, spk1, n_timesteps=5)
    def cc(c): return {k: v.clone() for k, v in c.items()}
    for B in [1, 32, 64, 96, 128]:
        tlist = [torch.randint(0, 6561, (1, 28), dtype=torch.long, device=device) for _ in range(B)]
        spkb = spk1.expand(B, -1).contiguous()
        _ = flow.inference_chunks(tlist, spkb, [cc(bc10) for _ in range(B)], [False]*B, n_timesteps=10)
        sync()
        dt10 = 0.0
        for _ in range(3):
            cs = [cc(bc10) for _ in range(B)]; sync(); t0 = time.perf_counter()
            r10 = flow.inference_chunks(tlist, spkb, cs, [False]*B, n_timesteps=10); sync()
            dt10 += (time.perf_counter()-t0)*1000; del cs
        dt10 /= 3
        dt5 = 0.0
        for _ in range(3):
            cs = [cc(bc5) for _ in range(B)]; sync(); t0 = time.perf_counter()
            _ = flow.inference_chunks(tlist, spkb, cs, [False]*B, n_timesteps=5); sync()
            dt5 += (time.perf_counter()-t0)*1000; del cs
        dt5 /= 3
        m50 = torch.cat([m for m, _ in r10], dim=0)[:, :, :50].float().contiguous()
        _ = hift(m50); sync(); t0 = time.perf_counter()
        for _ in range(3): _ = hift(m50)
        sync(); dth = (time.perf_counter()-t0)*1000/3
        print(f"  T2W B={B:3d}: Flow10={dt10:5.1f}ms Flow5={dt5:5.1f}ms HiFT={dth:4.1f}ms -> Total10={dt10+dth:5.1f}ms Total5={dt5+dth:5.1f}ms", flush=True)
