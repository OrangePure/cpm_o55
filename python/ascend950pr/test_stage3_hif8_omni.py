import os, sys, time, json, types
from pathlib import Path
sys.path.insert(0, "/workspace/work/minicpmo55_opt")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu
torch_npu.npu.set_compile_mode(jit_compile=False)
torch.npu.config.allow_internal_format = False

from safetensors.torch import load_file
from t2w_loader import load_flow_model, load_hift_model

MODEL_DIR   = "/workspace/MiniCPM-o-5_5"
VOCODER_DIR = Path(MODEL_DIR) / "assets" / "token2wav_causal_vocoder"
device = torch.device("npu:0")

pkg = types.ModuleType("minicpmo_local"); pkg.__path__ = [MODEL_DIR]; sys.modules["minicpmo_local"] = pkg
from minicpmo_local.configuration_minicpmo import MiniCPMOConfig
from minicpmo_local.modeling_minicpmo import MiniCPMO

def sync(): torch.npu.synchronize()

# =============================================================================
# Reusable Ascend 950PR Native Cube HiF8 & Cube FP8 Linear Modules!
# =============================================================================
class CubeHiF8Linear(nn.Module):
    def __init__(self, weight_bf16: torch.Tensor, bias_bf16: torch.Tensor | None = None):
        super().__init__()
        # weight_bf16: [N, K] -> w_t_hif8: [K, N] hifloat8 (ZERO scale!)
        self.register_buffer("w_hif8", torch_npu.npu_dtype_cast(weight_bf16.detach().transpose(0, 1).contiguous(), torch_npu.hifloat8).contiguous())
        self.register_buffer("one_sc", torch.ones(1, dtype=torch.float32, device=weight_bf16.device))
        self.bias = bias_bf16.detach().contiguous() if bias_bf16 is not None else None
        self.out_features = weight_bf16.shape[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        xh = torch_npu.npu_dtype_cast(x2, torch_npu.hifloat8)
        out = torch_npu.npu_quant_matmul(
            xh, self.w_hif8, scale=self.one_sc, output_dtype=torch.bfloat16,
            x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8
        )
        if self.bias is not None:
            out = out + self.bias
        return out.view(*orig_shape, self.out_features)

class CubeFP8Linear(nn.Module):
    def __init__(self, weight_bf16: torch.Tensor, bias_bf16: torch.Tensor | None = None):
        super().__init__()
        wt = weight_bf16.detach().transpose(0, 1).contiguous() # [K, N]
        w_sc = (wt.float().abs().amax(dim=0).clamp(min=1e-8) / 448.0).contiguous() # [N] fp32
        w_fp8 = (wt.float() / w_sc[None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        self.register_buffer("w_fp8", w_fp8)
        self.register_buffer("w_sc", w_sc)
        self.bias = bias_bf16.detach().contiguous() if bias_bf16 is not None else None
        self.out_features = weight_bf16.shape[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        xf, xs = torch_npu.npu_dynamic_quant(x2, dst_type=torch.float8_e4m3fn)
        out = torch_npu.npu_quant_matmul(
            xf, self.w_fp8, scale=self.w_sc, pertoken_scale=xs, output_dtype=torch.bfloat16
        )
        if self.bias is not None:
            out = out + self.bias
        return out.view(*orig_shape, self.out_features)

# =============================================================================
# 1. Load VPM + APM + Flow + HiFT
# =============================================================================
print("=== Loading REAL VPM + APM + Flow + HiFT ===", flush=True)
cfg = MiniCPMOConfig.from_pretrained(MODEL_DIR)
cfg.init_vision = True; cfg.init_audio = True; cfg.init_tts = False
cfg._attn_implementation = "sdpa"
with torch.device("meta"):
    model = MiniCPMO(cfg)
model.llm = torch.nn.Identity()
index = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"]
sd = {}
for sh in sorted(set(v for k, v in index.items() if not k.startswith("llm.") and not k.startswith("tts."))):
    for k, v in load_file(os.path.join(MODEL_DIR, sh), device="cpu").items():
        if not k.startswith("llm.") and not k.startswith("tts."):
            sd[k] = v.to(device=device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
model.load_state_dict(sd, strict=False, assign=True)
for name, buf in list(model.named_buffers()):
    if buf.device.type == "meta":
        parts = name.split("."); mod = model
        for p in parts[:-1]: mod = getattr(mod, p)
        mod.register_buffer(parts[-1], torch.zeros_like(buf, device=device), persistent=False)
model.eval()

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
                        L = total_L // B_win; H = mod.num_heads; Dh = mod.head_dim
                        if hasattr(mod, "qkv_proj_fused"):
                            qkv = mod.qkv_proj_fused(hidden_states).view(B_win, L, 3, H, Dh)
                            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
                        else:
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

with torch.inference_mode():
    print("\n=== 1. Profile Perception Sub-Stages at B=48 ===", flush=True)
    B48 = 48
    pix48 = torch.randn(1, 3, 448, 448 * B48, dtype=torch.bfloat16, device=device)
    tgt48 = torch.tensor([[32, 32]] * B48, dtype=torch.int64, device=device)
    mel48 = torch.randn(B48, 80, 100, dtype=torch.bfloat16, device=device)
    # Warmup
    vo = model.vpm(pix48, target_sizes=tgt48).last_hidden_state
    _ = model.resampler(vo, tgt48 // 2)
    ao = model.apm(mel48, return_dict=False)[0]
    sync()
    t0 = time.perf_counter(); h_emb = model.vpm.embeddings(pix48, target_sizes=tgt48); sync(); t_emb = (time.perf_counter()-t0)*1000
    t0 = time.perf_counter(); vo = model.vpm(pix48, target_sizes=tgt48).last_hidden_state; sync(); t_vpm = (time.perf_counter()-t0)*1000
    t0 = time.perf_counter(); ve = model.resampler(vo, tgt48 // 2); sync(); t_res = (time.perf_counter()-t0)*1000
    t0 = time.perf_counter(); ao = model.apm(mel48, return_dict=False)[0]; ae = model.audio_avg_pooler(model.audio_projection_layer(ao).transpose(1, 2)).transpose(1, 2); sync(); t_apm = (time.perf_counter()-t0)*1000
    print(f"  B=48 Breakdown: vpm.embeddings={t_emb:.1f}ms | vpm_total={t_vpm:.1f}ms | resampler={t_res:.1f}ms | apm={t_apm:.1f}ms | total={t_vpm+t_res+t_apm:.1f}ms", flush=True)
    # Also time pre-merger (layers 0..ins_id), merger, post-merger
    ins_id = model.vpm.config.insert_layer_id
    cu_pre = torch.arange(0, B48+1, dtype=torch.int32, device=device) * 1024
    cu_post = torch.arange(0, B48+1, dtype=torch.int32, device=device) * 256
    h = h_emb.clone(); sync(); t0 = time.perf_counter()
    for idx in range(ins_id + 1): h = model.vpm.encoder.layers[idx](h, cu_seqlens=cu_pre, max_seqlen=1024, attention_mask=None)
    sync(); t_pre = (time.perf_counter()-t0)*1000
    t0 = time.perf_counter(); h = model.vpm.vit_merger(h, tgt48); sync(); t_mrg = (time.perf_counter()-t0)*1000
    t0 = time.perf_counter()
    for idx in range(ins_id + 1, len(model.vpm.encoder.layers)): h = model.vpm.encoder.layers[idx](h, cu_seqlens=cu_post, max_seqlen=256, attention_mask=None)
    sync(); t_post = (time.perf_counter()-t0)*1000
    print(f"  VPM Internal (B=48, ins_id={ins_id}): pre_enc(0..{ins_id})={t_pre:.1f}ms | vit_merger={t_mrg:.1f}ms | post_enc={t_post:.1f}ms", flush=True)

    # =========================================================================
    # 2. Token2Wav: sglang-omni setup_cache + inference_chunks + enable_fused_qkv + Cube HiF8/FP8 DiT!
    # =========================================================================
    print("\n=== 2. Token2Wav: Streaming Prompt Cache (sglang-omni/llama.cpp-omni) + Cube HiF8/FP8 DiT ===", flush=True)
    flow = load_flow_model(VOCODER_DIR, device=device, dtype=torch.bfloat16)
    hift = load_hift_model(VOCODER_DIR, device=device)
    def enable_dit_fused_qkv(fl_mod):
        cnt = 0
        for m in fl_mod.decoder.estimator.modules():
            if hasattr(m, "enable_fused_qkv"):
                m.enable_fused_qkv(); cnt += 1
        return cnt
    print(f"  Enabled fused_qkv on {enable_dit_fused_qkv(flow)} DiT Attention blocks", flush=True)

    # Check single-stream setup_cache + inference_chunks correctness!
    torch.manual_seed(99)
    prompt_tok_28 = torch.randint(0, 6561, (1, 28), dtype=torch.long, device=device) # 25 + 3 lookahead -> 50 mel frames
    prompt_mel_50 = torch.randn(1, 50, 80, dtype=torch.bfloat16, device=device)
    spk_1 = torch.randn(1, 192, dtype=torch.bfloat16, device=device)
    chunk_tok_28 = torch.randint(0, 6561, (1, 28), dtype=torch.long, device=device)

    base_cache = flow.setup_cache(prompt_tok_28, prompt_mel_50, spk_1, n_timesteps=10)
    def clone_cache(c): return {k: v.clone() for k, v in c.items()}

    # Reference BF16 chunk mel
    ref_mel_c = flow.inference_chunks([chunk_tok_28], spk_1, [clone_cache(base_cache)], [False], n_timesteps=10)[0][0].clone()
    sync()
    print(f"  Streaming chunk output mel shape={tuple(ref_mel_c.shape)} (50 frames = 1.0s audio!)", flush=True)

    # Check HiFT latency up to B=80!
    hift_ms = {}
    for B in [1, 16, 32, 48, 64, 80]:
        m50 = torch.randn(B, 80, 50, dtype=torch.float32, device=device)
        for _ in range(2): _ = hift(m50)
        sync()
        t0 = time.perf_counter()
        for _ in range(5): _ = hift(m50)
        sync()
        hift_ms[B] = (time.perf_counter() - t0) * 200.0

    def bench_flow_chunks(tag, fl_mod):
        # Accuracy check on chunk 1
        c_test = fl_mod.setup_cache(prompt_tok_28, prompt_mel_50, spk_1, n_timesteps=10)
        out_mel = fl_mod.inference_chunks([chunk_tok_28], spk_1, [c_test], [False], n_timesteps=10)[0][0]
        cos = F.cosine_similarity(ref_mel_c.float().flatten(), out_mel.float().flatten(), dim=0).item()
        wav_c, _ = hift(out_mel.float().contiguous())
        w_ok = torch.isfinite(wav_c).all().item()
        for n_steps in [10, 5]:
            parts = []
            for B in [1, 16, 32, 48, 64, 80]:
                toks_list = [torch.randint(0, 6561, (1, 28), dtype=torch.long, device=device) for _ in range(B)]
                spk_b = spk_1.expand(B, -1).contiguous()
                # Pre-build fresh caches (note: inference_chunks pops estimator_attention_cache, so clone per iter!)
                caches_tpl = [clone_cache(base_cache) for _ in range(B)]
                # Warmup 1
                _ = fl_mod.inference_chunks(toks_list, spk_b, [clone_cache(c) for c in caches_tpl], [False]*B, n_timesteps=n_steps)
                sync()
                iters = 3
                tot_ms = 0.0
                for _ in range(iters):
                    cs = [clone_cache(c) for c in caches_tpl]
                    sync()
                    t0 = time.perf_counter()
                    res = fl_mod.inference_chunks(toks_list, spk_b, cs, [False]*B, n_timesteps=n_steps)
                    sync()
                    tot_ms += (time.perf_counter() - t0) * 1000.0
                dt = tot_ms / iters
                parts.append(f"B={B}:{dt:5.1f}(+{hift_ms[B]:4.1f}={dt+hift_ms[B]:5.1f})")
            print(f"  [{tag:18s} n={n_steps:2d}] cos={cos:.5f} wav={w_ok} | " + " | ".join(parts), flush=True)

    bench_flow_chunks("Flow Chunk BF16", flow)

    # Now replace DiT transformer block Linear layers (qkv, proj, ff.net) with CubeHiF8Linear & CubeFP8Linear!
    def quantize_dit(fl_mod, linear_cls):
        replaced = 0
        for blk in fl_mod.decoder.estimator.transformer_blocks:
            for attr in ["qkv", "to_q", "to_k", "to_v", "to_out"]:
                if hasattr(blk.attn, attr):
                    m = getattr(blk.attn, attr)
                    if isinstance(m, nn.Linear) and m.in_features >= 256 and m.out_features >= 256:
                        setattr(blk.attn, attr, linear_cls(m.weight, m.bias)); replaced += 1
                    elif isinstance(m, nn.ModuleList) and len(m) > 0 and isinstance(m[0], nn.Linear):
                        m[0] = linear_cls(m[0].weight, m[0].bias); replaced += 1
            for name, sub in list(blk.ff.named_modules()):
                if isinstance(sub, nn.Linear) and sub.in_features >= 256 and sub.out_features >= 256:
                    parts = name.split(".")
                    parent = blk.ff
                    for p in parts[:-1]: parent = getattr(parent, p)
                    setattr(parent, parts[-1], linear_cls(sub.weight, sub.bias)); replaced += 1
        return replaced

    flow_hif8 = load_flow_model(VOCODER_DIR, device=device, dtype=torch.bfloat16)
    enable_dit_fused_qkv(flow_hif8)
    n_rep = quantize_dit(flow_hif8, CubeHiF8Linear)
    print(f"  Replaced {n_rep} DiT Linears with CubeHiF8Linear", flush=True)
    bench_flow_chunks("Flow Chunk HiF8", flow_hif8)
    del flow_hif8; torch.npu.empty_cache()

    flow_fp8 = load_flow_model(VOCODER_DIR, device=device, dtype=torch.bfloat16)
    enable_dit_fused_qkv(flow_fp8)
    n_rep2 = quantize_dit(flow_fp8, CubeFP8Linear)
    print(f"  Replaced {n_rep2} DiT Linears with CubeFP8Linear", flush=True)
    bench_flow_chunks("Flow Chunk FP8", flow_fp8)
