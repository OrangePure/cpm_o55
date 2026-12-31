import time, torch, torch_npu
import torch.nn.functional as F
torch_npu.npu.set_compile_mode(jit_compile=False)
torch.npu.config.allow_internal_format = False
dev = torch.device("npu:0")
def sync(): torch.npu.synchronize()

print("=== Ascend 950DT_9582 (32 AIC / 64 AIV, 96GB HiZQ 2.0) Hardware Roofline Probe ===", flush=True)
with torch.inference_mode():
    # 1. HBM Bandwidth (vector copy 512 MB = 1 GB R+W)
    a = torch.randn(128 * 1024 * 1024, dtype=torch.float32, device=dev) # 512 MB
    b = torch.empty_like(a)
    for _ in range(3): b.copy_(a)
    sync()
    t0 = time.perf_counter()
    for _ in range(20): b.copy_(a)
    sync()
    dt = (time.perf_counter() - t0) / 20.0
    print(f"  [HBM HiZQ 2.0 Copy BW]  512MB R+W = {dt*1000:.3f} ms -> {1.07374 / dt:.1f} GB/s (theo 4,224 GB/s)", flush=True)
    del a, b; torch.npu.empty_cache()

    # 2. Dense GEMM [8192 x 2048 x 12352] (BF16 vs Cube FP8 vs Cube HiF8 Zero-Copy!)
    M, K, N = 8192, 2048, 12352
    x = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5
    w = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02
    for _ in range(3): ref = F.linear(x, w)
    sync()
    t0 = time.perf_counter()
    for _ in range(10): _ = F.linear(x, w)
    sync()
    dt_bf16 = (time.perf_counter() - t0) * 100.0
    print(f"  [Dense BF16  8192x2048x12352] {dt_bf16:.3f} ms ({2*M*K*N/dt_bf16/1e9:.1f} TFLOPS / 432.5T)", flush=True)

    xh = torch_npu.npu_dtype_cast(x, torch_npu.hifloat8)
    wh = torch_npu.npu_dtype_cast(w, torch_npu.hifloat8)
    sc1 = torch.ones(1, dtype=torch.float32, device=dev)
    for _ in range(3):
        oh = torch_npu.npu_quant_matmul(xh, wh.transpose(0, 1), scale=sc1, output_dtype=torch.bfloat16,
                                        x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
    sync()
    cos_h = F.cosine_similarity(ref.float().flatten(), oh.float().flatten(), dim=0).item()
    t0 = time.perf_counter()
    for _ in range(10):
        _ = torch_npu.npu_quant_matmul(xh, wh.transpose(0, 1), scale=sc1, output_dtype=torch.bfloat16,
                                       x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
    sync()
    dt_h = (time.perf_counter() - t0) * 100.0
    t0 = time.perf_counter()
    for _ in range(10):
        xh2 = torch_npu.npu_dtype_cast(x, torch_npu.hifloat8)
        _ = torch_npu.npu_quant_matmul(xh2, wh.transpose(0, 1), scale=sc1, output_dtype=torch.bfloat16,
                                       x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
    sync()
    dt_h_full = (time.perf_counter() - t0) * 100.0
    print(f"  [Dense HiF8  8192x2048x12352] mm={dt_h:.3f} ms ({2*M*K*N/dt_h/1e9:.1f} TFLOPS / 865.0T), cast+mm={dt_h_full:.3f} ms, cos={cos_h:.6f}", flush=True)

    # 3. Cube FP8 E4M3
    w_sc = (w.float().abs().amax(dim=-1).clamp(min=1e-8) / 448.0).contiguous()
    w_fp8 = (w.float() / w_sc[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    xf, xs = torch_npu.npu_dynamic_quant(x, dst_type=torch.float8_e4m3fn)
    for _ in range(3):
        of = torch_npu.npu_quant_matmul(xf, w_fp8.transpose(0, 1), scale=w_sc, pertoken_scale=xs, output_dtype=torch.bfloat16)
    sync()
    cos_f = F.cosine_similarity(ref.float().flatten(), of.float().flatten(), dim=0).item()
    t0 = time.perf_counter()
    for _ in range(10):
        xf2, xs2 = torch_npu.npu_dynamic_quant(x, dst_type=torch.float8_e4m3fn)
        _ = torch_npu.npu_quant_matmul(xf2, w_fp8.transpose(0, 1), scale=w_sc, pertoken_scale=xs2, output_dtype=torch.bfloat16)
    sync()
    dt_f_full = (time.perf_counter() - t0) * 100.0
    print(f"  [Dense FP8   8192x2048x12352] quant+mm={dt_f_full:.3f} ms ({2*M*K*N/dt_f_full/1e9:.1f} TFLOPS), cos={cos_f:.6f}", flush=True)

    # 4. MoE Grouped Matmul HiF8 Zero-Copy at B=96 (96*88*8 = 67584 tokens)
    E, Ke, Ne, Me = 256, 2048, 1024, 96 * 88 * 8
    xm = torch.randn(Me, Ke, dtype=torch.bfloat16, device=dev) * 0.5
    wm = torch_npu.npu_dtype_cast(torch.randn(E, Ne, Ke, dtype=torch.bfloat16, device=dev) * 0.02, torch_npu.hifloat8)
    gl = torch.full((E,), Me // E, dtype=torch.int64, device=dev)
    sc_e = torch.ones(E, Ne, dtype=torch.float32, device=dev)
    pt_m = torch.ones(Me, dtype=torch.float32, device=dev)
    for _ in range(2):
        xmh = torch_npu.npu_dtype_cast(xm, torch_npu.hifloat8)
        _ = torch_npu.npu_grouped_matmul([xmh], [wm.transpose(1, 2)], bias=None, scale=[sc_e], per_token_scale=[pt_m],
                                         group_list=gl, split_item=3, group_type=0, group_list_type=1,
                                         output_dtype=torch.bfloat16, x_dtype=torch_npu.hifloat8, weight_dtype=torch_npu.hifloat8)
    sync()
    t0 = time.perf_counter()
    for _ in range(5):
        xmh = torch_npu.npu_dtype_cast(xm, torch_npu.hifloat8)
        _ = torch_npu.npu_grouped_matmul([xmh], [wm.transpose(1, 2)], bias=None, scale=[sc_e], per_token_scale=[pt_m],
                                         group_list=gl, split_item=3, group_type=0, group_list_type=1,
                                         output_dtype=torch.bfloat16, x_dtype=torch_npu.hifloat8, weight_dtype=torch_npu.hifloat8)
    sync()
    dt_g = (time.perf_counter() - t0) * 200.0
    print(f"  [MoE GMM HiF8 B=96 67584x2048x1024] cast+gmm={dt_g:.3f} ms ({2*Me*Ke*Ne/dt_g/1e9:.1f} TFLOPS)", flush=True)

    # 5. Native npu_chunk_gated_delta_rule at B=64, 96, 128!
    for B_c in [64, 96, 128]:
        T = 88
        qb = F.normalize(torch.randn(B_c*T, 16, 128, dtype=torch.float32, device=dev), dim=-1).to(torch.bfloat16).contiguous()
        kb = F.normalize(torch.randn(B_c*T, 16, 128, dtype=torch.float32, device=dev), dim=-1).to(torch.bfloat16).contiguous()
        vb = torch.randn(B_c*T, 32, 128, dtype=torch.bfloat16, device=dev).contiguous()
        gb = -torch.rand(B_c*T, 32, dtype=torch.float32, device=dev).contiguous()
        bb = torch.sigmoid(torch.randn(B_c*T, 32, dtype=torch.bfloat16, device=dev)).contiguous()
        sb = torch.zeros((B_c, 32, 128, 128), dtype=torch.bfloat16, device=dev)
        aslb = torch.full((B_c,), T, dtype=torch.int32, device=dev)
        for _ in range(2):
            _ = torch_npu.npu_chunk_gated_delta_rule(qb, kb, vb, beta=bb, initial_state=sb, actual_seq_lengths=aslb, scale=128**-0.5, g=gb)
        sync()
        t0 = time.perf_counter()
        for _ in range(5):
            _ = torch_npu.npu_chunk_gated_delta_rule(qb, kb, vb, beta=bb, initial_state=sb, actual_seq_lengths=aslb, scale=128**-0.5, g=gb)
        sync()
        dt_c = (time.perf_counter() - t0) * 200.0
        print(f"  [CGDR B={B_c:3d} T=88] 1L={dt_c:.3f} ms -> 30L={dt_c*30:5.1f} ms", flush=True)

    # 6. Check UB P2P bandwidth between NPU0 & NPU1!
    x0 = torch.randn(128 * 1024 * 1024, dtype=torch.float32, device="npu:0") # 512 MB
    x1 = torch.empty_like(x0, device="npu:1")
    for _ in range(2): x1.copy_(x0)
    torch.npu.synchronize("npu:0"); torch.npu.synchronize("npu:1")
    t0 = time.perf_counter()
    for _ in range(10): x1.copy_(x0)
    torch.npu.synchronize("npu:0"); torch.npu.synchronize("npu:1")
    dt_p2p = (time.perf_counter() - t0) / 10.0
    print(f"  [UB P2P NPU0->NPU1] 512MB = {dt_p2p*1000:.3f} ms -> {0.53687 / dt_p2p:.1f} GB/s unidirectional", flush=True)
