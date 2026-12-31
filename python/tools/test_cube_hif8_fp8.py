import ctypes, time, torch, torch_npu
import torch.nn.functional as F
torch_npu.npu.set_compile_mode(jit_compile=False)
torch.npu.config.allow_internal_format = False
dev = torch.device("npu:0")

lib = ctypes.CDLL("/workspace/work/minicpmo55_opt/cce/libtest_cube_hif8_fp8.so")
lib.launch_test_cube_8bit.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int32]*4 + [ctypes.c_void_p]
lib.launch_test_cube_8bit.restype = ctypes.c_int

M, K, N = 32, 2048, 1024
torch.manual_seed(42)
A_bf16 = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5
W_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.05
C_ref  = F.linear(A_bf16.float(), W_bf16.float())

# Prepare HiF8 & FP8 E4M3 weights/activations
A_hif8 = torch_npu.npu_dtype_cast(A_bf16, torch_npu.hifloat8).contiguous()
W_hif8 = torch_npu.npu_dtype_cast(W_bf16, torch_npu.hifloat8).contiguous()

A_e4m3 = A_bf16.to(torch.float8_e4m3fn).contiguous()
W_e4m3 = W_bf16.to(torch.float8_e4m3fn).contiguous()

C_out = torch.zeros(M, N, dtype=torch.float32, device=dev)
v_in  = A_bf16[0].float().contiguous()
v_out = torch.zeros(2048, dtype=torch.uint8, device=dev)
stream = torch.npu.current_stream().npu_stream

for mode, name, A_t, W_t, v_ref in [
    (0, "HiF8 x HiF8", A_hif8, W_hif8, A_hif8[0]),
    (1, "FP8_E4M3 x FP8_E4M3", A_e4m3, W_e4m3, A_e4m3[0].view(torch.uint8)),
]:
    C_out.zero_(); v_out.zero_()
    lib.launch_test_cube_8bit(A_t.data_ptr(), W_t.data_ptr(), C_out.data_ptr(), v_in.data_ptr(), v_out.data_ptr(), M, K, N, mode, stream)
    torch.npu.synchronize()
    cos = F.cosine_similarity(C_ref.flatten(), C_out.flatten(), dim=0).item()
    rel = (C_ref - C_out).abs().max().item() / C_ref.abs().max().item()
    v_match = (v_out == v_ref).float().mean().item() * 100.0
    print(f"  Mode {mode} [{name:20s}]: GEMM cos={cos:.6f}, max_rel_err={rel:.5f} | AIV vcvt exact_byte_match={v_match:.1f}%", flush=True)
