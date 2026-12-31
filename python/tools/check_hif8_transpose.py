import time, torch, torch_npu
import torch.nn.functional as F
torch_npu.npu.set_compile_mode(jit_compile=False)
torch.npu.config.allow_internal_format = False
dev = torch.device("npu:0")

with torch.inference_mode():
    # 1. Dense HiF8 zero-copy transpose test
    M, K, N = 64 * 88, 2048, 12352
    a = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5
    w_nk = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02
    ref = F.linear(a, w_nk)
    a_h = torch_npu.npu_dtype_cast(a, torch_npu.hifloat8)
    w_nk_h = torch_npu.npu_dtype_cast(w_nk, torch_npu.hifloat8) # [N, K] row-major (OMOK layout!)
    sc1 = torch.ones(1, dtype=torch.float32, device=dev)
    try:
        out = torch_npu.npu_quant_matmul(a_h, w_nk_h.transpose(0, 1), scale=sc1, output_dtype=torch.bfloat16,
                                         x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
        torch.npu.synchronize()
        cos = F.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0).item()
        for _ in range(2): _ = torch_npu.npu_quant_matmul(a_h, w_nk_h.transpose(0, 1), scale=sc1, output_dtype=torch.bfloat16, x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(5): _ = torch_npu.npu_quant_matmul(a_h, w_nk_h.transpose(0, 1), scale=sc1, output_dtype=torch.bfloat16, x1_dtype=torch_npu.hifloat8, x2_dtype=torch_npu.hifloat8)
        torch.npu.synchronize()
        dt = (time.perf_counter()-t0)*200
        print(f"  Dense HiF8 ZERO-COPY transpose(0,1) [5632x2048x12352]: OK! {dt:.3f} ms ({2*M*K*N/dt/1e9:.1f} TFLOPS), cos={cos:.6f}", flush=True)
    except Exception as e:
        print(f"  Dense HiF8 ZERO-COPY transpose(0,1): FAILED: {str(e)[:200]}", flush=True)

    # 2. MoE GMM HiF8 zero-copy transpose(1,2) test!
    E, Ke, Ne, Me = 256, 2048, 1024, 64 * 88 * 8
    xm = torch.randn(Me, Ke, dtype=torch.bfloat16, device=dev) * 0.5
    wm_enk = torch.randn(E, Ne, Ke, dtype=torch.bfloat16, device=dev) * 0.02 # [E, N, K] OMOK layout!
    gl = torch.full((E,), Me // E, dtype=torch.int64, device=dev)
    ref_g = torch_npu.npu_grouped_matmul([xm], [wm_enk.transpose(1, 2)], bias=None, group_list=gl, split_item=3, group_type=0, group_list_type=1)[0]
    xm_h = torch_npu.npu_dtype_cast(xm, torch_npu.hifloat8)
    wm_h = torch_npu.npu_dtype_cast(wm_enk, torch_npu.hifloat8)
    sc_e = torch.ones(E, Ne, dtype=torch.float32, device=dev)
    pt_m = torch.ones(Me, dtype=torch.float32, device=dev)
    try:
        og = torch_npu.npu_grouped_matmul([xm_h], [wm_h.transpose(1, 2)], bias=None, scale=[sc_e], per_token_scale=[pt_m],
                                          group_list=gl, split_item=3, group_type=0, group_list_type=1,
                                          output_dtype=torch.bfloat16, x_dtype=torch_npu.hifloat8, weight_dtype=torch_npu.hifloat8)[0]
        torch.npu.synchronize()
        cos_g = F.cosine_similarity(ref_g.float().flatten(), og.float().flatten(), dim=0).item()
        for _ in range(2):
            xh = torch_npu.npu_dtype_cast(xm, torch_npu.hifloat8)
            _ = torch_npu.npu_grouped_matmul([xh], [wm_h.transpose(1, 2)], bias=None, scale=[sc_e], per_token_scale=[pt_m],
                                             group_list=gl, split_item=3, group_type=0, group_list_type=1,
                                             output_dtype=torch.bfloat16, x_dtype=torch_npu.hifloat8, weight_dtype=torch_npu.hifloat8)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            xh = torch_npu.npu_dtype_cast(xm, torch_npu.hifloat8)
            _ = torch_npu.npu_grouped_matmul([xh], [wm_h.transpose(1, 2)], bias=None, scale=[sc_e], per_token_scale=[pt_m],
                                             group_list=gl, split_item=3, group_type=0, group_list_type=1,
                                             output_dtype=torch.bfloat16, x_dtype=torch_npu.hifloat8, weight_dtype=torch_npu.hifloat8)
        torch.npu.synchronize()
        dt_g = (time.perf_counter()-t0)*200
        print(f"  MoE GMM HiF8 ZERO-COPY transpose(1,2) [45056x2048x1024]: OK! {dt_g:.3f} ms ({2*Me*Ke*Ne/dt_g/1e9:.1f} TFLOPS), cos={cos_g:.6f}", flush=True)
    except Exception as e:
        print(f"  MoE GMM HiF8 ZERO-COPY transpose(1,2): FAILED: {str(e)[:200]}", flush=True)
