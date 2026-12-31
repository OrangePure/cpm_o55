import os, sys, time, json, gc, types
sys.path.insert(0, "/workspace/work/minicpmo55_opt")
import torch, torch_npu
import torch.nn.functional as F
torch_npu.npu.set_compile_mode(jit_compile=False)
torch.npu.config.allow_internal_format = False
from safetensors.torch import load_file

MODEL_DIR = "/workspace/MiniCPM-o-5_5"
device = torch.device("npu:0")
def sync(): torch.npu.synchronize()
def hbm_gb(): return torch.npu.memory_allocated() / (1024**3)

pkg = types.ModuleType("minicpmo_local"); pkg.__path__ = [MODEL_DIR]; sys.modules["minicpmo_local"] = pkg
from minicpmo_local.configuration_minicpmo import MiniCPMOConfig
from minicpmo_local.modeling_minicpmo import MiniCPMO

t0 = time.perf_counter()
cfg = MiniCPMOConfig.from_pretrained(MODEL_DIR)
cfg.init_vision = True; cfg.init_audio = False; cfg.init_tts = False
cfg._attn_implementation = "sdpa"
with torch.device("meta"):
    model = MiniCPMO(cfg)
index = json.load(open(os.path.join(MODEL_DIR, "model.safetensors.index.json")))["weight_map"]
sd = {}
for sh in sorted(set(v for k, v in index.items() if k.startswith("llm.") or k.startswith("vpm.") or k.startswith("resampler."))):
    for k, v in load_file(os.path.join(MODEL_DIR, sh), device="cpu").items():
        if k.startswith("llm.") or k.startswith("vpm.") or k.startswith("resampler."):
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
print(f"[Load] VPM + Thinker 40L in {time.perf_counter()-t0:.1f}s | HBM={hbm_gb():.2f} GB", flush=True)

# 1. Test VPM Batched SDPA vs Batched SDPA + Fused QKV!
def patch_vpm_batched_sdpa(vpm, fuse_qkv=False):
    targets = [layer.self_attn for layer in vpm.encoder.layers]
    if hasattr(vpm, "vit_merger") and hasattr(vpm.vit_merger, "self_attn"):
        targets.append(vpm.vit_merger.self_attn)
    for attn in targets:
        if fuse_qkv:
            w = torch.cat([attn.q_proj.weight.detach(), attn.k_proj.weight.detach(), attn.v_proj.weight.detach()], dim=0).contiguous()
            b = torch.cat([attn.q_proj.bias.detach(), attn.k_proj.bias.detach(), attn.v_proj.bias.detach()], dim=0).contiguous() if attn.q_proj.bias is not None else None
            attn.qkv_w = w; attn.qkv_b = b
        orig_fwd = attn.forward
        def make_fast_fwd(mod, fallback, use_qkv):
            def fast_fwd(hidden_states, cu_seqlens, max_seqlen, attention_mask=None, **kwargs):
                if hidden_states.shape[0] == 1 and cu_seqlens is not None and cu_seqlens.numel() >= 2:
                    B_win = cu_seqlens.numel() - 1
                    total_L = hidden_states.shape[1]
                    if total_L % B_win == 0:
                        L = total_L // B_win; H = mod.num_heads; Dh = mod.head_dim
                        if use_qkv:
                            qkv = F.linear(hidden_states, mod.qkv_w, mod.qkv_b).view(B_win, L, 3, H, Dh)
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
        attn.forward = make_fast_fwd(attn, orig_fwd, fuse_qkv)

with torch.inference_mode():
    print("\n=== 1. VPM Batched SDPA vs Fused-QKV Batched SDPA ===", flush=True)
    pix64 = torch.randn(1, 3, 448, 448 * 64, dtype=torch.bfloat16, device=device)
    tgt64 = torch.tensor([[32, 32]] * 64, dtype=torch.int64, device=device)
    patch_vpm_batched_sdpa(model.vpm, fuse_qkv=False)
    ref_vpm = model.vpm(pix64[:, :, :, :448*4], target_sizes=tgt64[:4]).last_hidden_state.clone()
    _ = model.vpm(pix64, target_sizes=tgt64)
    sync(); t0 = time.perf_counter()
    for _ in range(3): _ = model.vpm(pix64, target_sizes=tgt64)
    sync(); t_sep = (time.perf_counter()-t0)*1000/3

    patch_vpm_batched_sdpa(model.vpm, fuse_qkv=True)
    fqkv_vpm = model.vpm(pix64[:, :, :, :448*4], target_sizes=tgt64[:4]).last_hidden_state.clone()
    cos_vpm = F.cosine_similarity(ref_vpm.float().flatten(), fqkv_vpm.float().flatten(), dim=0).item()
    _ = model.vpm(pix64, target_sizes=tgt64)
    sync(); t0 = time.perf_counter()
    for _ in range(3): _ = model.vpm(pix64, target_sizes=tgt64)
    sync(); t_fqkv = (time.perf_counter()-t0)*1000/3
    print(f"  VPM B=64: SepQKV={t_sep:.1f}ms -> FusedQKV={t_fqkv:.1f}ms (cos={cos_vpm:.6f})", flush=True)
    del pix64, tgt64, ref_vpm, fqkv_vpm; torch.npu.empty_cache()

    # 2. Capture BF16 Reference Logits & States (B=4, T=88)
    torch.manual_seed(42)
    ref_ids = torch.randint(100, 10000, (4, 88), dtype=torch.long, device=device)
    ref_emb = llm.model.embed_tokens(ref_ids).clone()
    ref_out = llm(input_ids=ref_ids, use_cache=True)
    ref_logits = ref_out.logits[:, -1, :].float().clone()
    ref_top1 = ref_logits.argmax(dim=-1)
    pkv = ref_out.past_key_values
    ref_rs0 = pkv.layers[0].recurrent_states[0].float().clone()
    del ref_out, pkv; torch.npu.empty_cache()

    # Cast ALL 40L -> SINGLE-COPY Native HiF8!
    def to_hif8(t): return torch_npu.npu_dtype_cast(t.detach().contiguous(), torch_npu.hifloat8).contiguous()
    think_meta = []
    gdn_cnt = 0; fa_cnt = 0
    for layer in llm.model.layers:
        is_fa = 1 if hasattr(layer, "self_attn") else 0
        sub_idx = fa_cnt if is_fa else gdn_cnt
        if is_fa: fa_cnt += 1
        else: gdn_cnt += 1
        norm_in_f = (1.0 + layer.input_layernorm.weight.detach().float()).contiguous()
        norm_post_f = (1.0 + layer.post_attention_layernorm.weight.detach().float()).contiguous()
        norm_in_b = norm_in_f.to(torch.bfloat16).contiguous()
        norm_post_b = norm_post_f.to(torch.bfloat16).contiguous()
        if not is_fa:
            la = layer.linear_attn
            W_in_bf16 = torch.cat([la.in_proj_qkv.weight, la.in_proj_z.weight, la.in_proj_a.weight, la.in_proj_b.weight], dim=0).detach().contiguous()
            W_in_h = to_hif8(W_in_bf16)
            W_ab_bf16 = W_in_bf16[12288:].contiguous() # tiny [64, 2048] = 256 KB!
            W_out_h = to_hif8(la.out_proj.weight)
            conv_w_pf = la.conv1d.weight.detach().contiguous()
            A_neg_exp = (-la.A_log.detach().float().exp()).contiguous()
            dt_bias = la.dt_bias.detach().float().contiguous()
            gdn_norm_w_bf16 = la.norm.weight.detach().contiguous()
            la.in_proj_qkv = la.in_proj_z = la.in_proj_a = la.in_proj_b = la.out_proj = None
            meta = {"is_fa": False, "sub_idx": sub_idx,
                    "W_in_t": W_in_h.transpose(0, 1), "W_ab_bf16": W_ab_bf16, "W_out_t": W_out_h.transpose(0, 1),
                    "conv_w_pf": conv_w_pf, "A_neg_exp": A_neg_exp, "dt_bias": dt_bias,
                    "gdn_norm_w_bf16": gdn_norm_w_bf16,
                    "norm_in_b": norm_in_b, "norm_post_b": norm_post_b}
        else:
            sa = layer.self_attn
            W_in_h = to_hif8(torch.cat([sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight], dim=0))
            W_out_h = to_hif8(sa.o_proj.weight)
            q_norm_b = (1.0 + sa.q_norm.weight.detach().float()).to(torch.bfloat16).contiguous()
            k_norm_b = (1.0 + sa.k_norm.weight.detach().float()).to(torch.bfloat16).contiguous()
            sa.q_proj = sa.k_proj = sa.v_proj = sa.o_proj = None
            meta = {"is_fa": True, "sub_idx": sub_idx,
                    "W_in_t": W_in_h.transpose(0, 1), "W_out_t": W_out_h.transpose(0, 1),
                    "q_norm_b": q_norm_b, "k_norm_b": k_norm_b,
                    "norm_in_b": norm_in_b, "norm_post_b": norm_post_b}
        mlp = layer.mlp
        W_gate_bf16 = mlp.gate.weight.detach().contiguous()
        W_sh_gate_bf16 = mlp.shared_expert_gate.weight.detach().contiguous()
        W_sh_gu_h = to_hif8(torch.cat([mlp.shared_expert.gate_proj.weight, mlp.shared_expert.up_proj.weight], dim=0))
        W_sh_dn_h = to_hif8(mlp.shared_expert.down_proj.weight)
        W_exp_gu_h = to_hif8(mlp.experts.gate_up_proj.data)
        mlp.experts.gate_up_proj = None
        W_exp_dn_h = to_hif8(mlp.experts.down_proj.data)
        mlp.experts.down_proj = None
        mlp.shared_expert = None
        meta.update({
            "W_gate_bf16": W_gate_bf16, "W_sh_gate_bf16": W_sh_gate_bf16,
            "W_sh_gu_t": W_sh_gu_h.transpose(0, 1), "W_sh_dn_t": W_sh_dn_h.transpose(0, 1),
            "W_exp_gu_t": W_exp_gu_h.transpose(1, 2), "W_exp_dn_t": W_exp_dn_h.transpose(1, 2),
        })
        think_meta.append(meta)
    final_norm_b = (1.0 + llm.model.norm.weight.detach().float()).to(torch.bfloat16).contiguous()
    gc.collect(); torch.npu.empty_cache(); sync()

    MAX_SEQ = 256; B_MAX = 80
    rope_theta = float(llm.config.rope_parameters.get("rope_theta", 10000000.0)) if hasattr(llm.config, "rope_parameters") else 10000000.0
    inv_f = 1.0 / (rope_theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))
    emb_r = torch.cat([torch.outer(torch.arange(MAX_SEQ, dtype=torch.float32, device=device), inv_f)]*2, dim=-1)
    cos_table, sin_table = emb_r.cos().contiguous(), emb_r.sin().contiguous() # FP32!

    conv_states = torch.zeros(30, B_MAX, 4, 8192, dtype=torch.float32, device=device)
    rec_states  = torch.zeros(30, B_MAX, 32, 128, 128, dtype=torch.float32, device=device)
    K_cache     = torch.zeros(10, B_MAX, 2, MAX_SEQ, 256, dtype=torch.bfloat16, device=device)
    V_cache     = torch.zeros(10, B_MAX, 2, MAX_SEQ, 256, dtype=torch.bfloat16, device=device)
    zero_init_s = torch.zeros(B_MAX, 32, 128, 128, dtype=torch.float32, device=device)

    sc1 = torch.ones(1, dtype=torch.float32, device=device)
    sc_e_1024 = torch.ones(256, 1024, dtype=torch.float32, device=device)
    sc_e_2048 = torch.ones(256, 2048, dtype=torch.float32, device=device)
    pt_max    = torch.ones(B_MAX * 88 * 8, dtype=torch.float32, device=device)

    def hif8_mm(x_bf16, w_h_t):
        sh = x_bf16.shape[:-1]
        xh = torch_npu.npu_dtype_cast(x_bf16.reshape(-1, x_bf16.shape[-1]), torch_npu.hifloat8)
        o = torch_npu.npu_quant_matmul(xh, w_h_t, scale=sc1, output_dtype=torch.bfloat16,
                                       x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
        return o.view(*sh, w_h_t.shape[1])

    def fast_moe_hif8(x_2d, meta):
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

    def run_prefill_cgdr_hif8(h_in, start_pos=0, write_cache=True, ab_bf16=False, profile=False):
        B, T, _ = h_in.shape
        h = h_in
        cos_t = cos_table[start_pos:start_pos+T][None, None, :, :]
        sin_t = sin_table[start_pos:start_pos+T][None, None, :, :]
        asl = torch.full((B,), T, dtype=torch.int32, device=device)
        t_prof = {"norm": 0.0, "dense_in": 0.0, "conv1d": 0.0, "cgdr": 0.0, "gdn_post": 0.0, "fa_core": 0.0, "dense_out": 0.0, "moe": 0.0}
        for meta in think_meta:
            if profile: sync(); ts = time.perf_counter()
            x = torch_npu.npu_rms_norm(h, meta["norm_in_b"], epsilon=1e-6)[0]
            if profile: sync(); t_prof["norm"] += (time.perf_counter()-ts)*1000; ts = time.perf_counter()
            proj = hif8_mm(x, meta["W_in_t"])
            if profile: sync(); t_prof["dense_in"] += (time.perf_counter()-ts)*1000; ts = time.perf_counter()
            if not meta["is_fa"]:
                qkv = proj[..., :8192].transpose(1, 2)
                z = proj[..., 8192:12288]
                if ab_bf16:
                    ab = F.linear(x, meta["W_ab_bf16"])
                    a, b = ab[..., :32], ab[..., 32:]
                else:
                    a, b = proj[..., 12288:12320], proj[..., 12320:12352]
                cs_pad = F.pad(qkv, (3, 0))
                if write_cache:
                    conv_states[meta["sub_idx"], :B].copy_(cs_pad[:, :, -4:].transpose(1, 2).float())
                qkv_conv = F.silu(F.conv1d(cs_pad, meta["conv_w_pf"], groups=8192)).transpose(1, 2).contiguous()
                if profile: sync(); t_prof["conv1d"] += (time.perf_counter()-ts)*1000; ts = time.perf_counter()
                q = F.normalize(qkv_conv[..., :2048].reshape(B*T, 16, 128).float(), dim=-1, eps=1e-6).to(torch.bfloat16)
                k = F.normalize(qkv_conv[..., 2048:4096].reshape(B*T, 16, 128).float(), dim=-1, eps=1e-6).to(torch.bfloat16)
                v = qkv_conv[..., 4096:].reshape(B*T, 32, 128).contiguous()
                g = (meta["A_neg_exp"][None, None, :] * F.softplus(a.float() + meta["dt_bias"][None, None, :])).reshape(B*T, 32).contiguous()
                beta = torch.sigmoid(b.float()).to(torch.bfloat16).reshape(B*T, 32).contiguous()
                init_s = zero_init_s[:B].clone()
                ao, S_new = torch_npu.npu_chunk_gated_delta_rule(
                    q, k, v, beta=beta, initial_state=init_s, actual_seq_lengths=asl,
                    scale=128.0 ** -0.5, g=g)
                if write_cache:
                    rec_states[meta["sub_idx"], :B].copy_(S_new.transpose(-1, -2))
                if profile: sync(); t_prof["cgdr"] += (time.perf_counter()-ts)*1000; ts = time.perf_counter()
                ao_norm = torch_npu.npu_rms_norm(ao.view(B, T, 32, 128), meta["gdn_norm_w_bf16"], epsilon=1e-6)[0]
                ao_gated = (ao_norm * F.silu(z.view(B, T, 32, 128))).reshape(B, T, 4096)
                if profile: sync(); t_prof["gdn_post"] += (time.perf_counter()-ts)*1000; ts = time.perf_counter()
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
                if profile: sync(); t_prof["fa_core"] += (time.perf_counter()-ts)*1000; ts = time.perf_counter()
                delta = hif8_mm(ao, meta["W_out_t"])
            if profile: sync(); t_prof["dense_out"] += (time.perf_counter()-ts)*1000; ts = time.perf_counter()
            h = h + delta
            x2 = torch_npu.npu_rms_norm(h, meta["norm_post_b"], epsilon=1e-6)[0]
            if profile: sync(); t_prof["norm"] += (time.perf_counter()-ts)*1000; ts = time.perf_counter()
            h = h + fast_moe_hif8(x2.view(-1, 2048), meta).view(B, T, 2048)
            if profile: sync(); t_prof["moe"] += (time.perf_counter()-ts)*1000
        out = torch_npu.npu_rms_norm(h, final_norm_b, epsilon=1e-6)[0]
        return (out, t_prof) if profile else out

    print("\n=== 2. Accuracy Verification: Single-Copy HiF8 + Native CGDR 40L Prefill (B=4, T=88) ===", flush=True)
    for ab_bf16 in [False, True]:
        h_out = run_prefill_cgdr_hif8(ref_emb, ab_bf16=ab_bf16)
        logits = llm.lm_head(h_out[:, -1, :]).float()
        cos = F.cosine_similarity(ref_logits, logits, dim=-1).min().item()
        cos_s0 = F.cosine_similarity(ref_rs0.flatten(), rec_states[0, :4].flatten(), dim=0).item()
        top1 = (logits.argmax(dim=-1) == ref_top1).sum().item()
        print(f"  HiF8+CGDR Prefill (ab_bf16={str(ab_bf16):5s}): min_logit_cos={cos:.6f}, top1={top1}/4 (ref={ref_top1.tolist()} vs got={logits.argmax(dim=-1).tolist()}), L0_rec_state_cos={cos_s0:.6f}", flush=True)

    print("\n=== 3. Breakdown Profile at B=64, T=88 (5,632 tok x 40L) ===", flush=True)
    emb64 = llm.model.embed_tokens(torch.randint(100, 10000, (64, 88), dtype=torch.long, device=device))
    _ = run_prefill_cgdr_hif8(emb64)
    sync()
    _, tp = run_prefill_cgdr_hif8(emb64, profile=True)
    print(f"  Total={sum(tp.values()):6.1f}ms | " + " | ".join(f"{k}={v:.1f}" for k, v in tp.items()), flush=True)
    del emb64; torch.npu.empty_cache()

    print("\n=== 4. Full Sweep: Single-Copy HiF8 + Native CGDR 40L Prefill + LMHead (T=88, B=1..80) ===", flush=True)
    for B in [1, 16, 32, 48, 64, 72, 80]:
        emb = llm.model.embed_tokens(torch.randint(100, 10000, (B, 88), dtype=torch.long, device=device))
        _ = run_prefill_cgdr_hif8(emb)
        sync()
        iters = 3
        t0 = time.perf_counter()
        for _ in range(iters):
            h_o = run_prefill_cgdr_hif8(emb)
            _ = llm.lm_head(h_o[:, -1, :])
        sync()
        dt = (time.perf_counter() - t0) * 1000.0 / iters
        print(f"  B={B:2d} (T=88, {B*88:4d} tok): HiF8+CGDR_Prefill40L+LMHead = {dt:6.1f} ms", flush=True)
        del emb; torch.npu.empty_cache()
