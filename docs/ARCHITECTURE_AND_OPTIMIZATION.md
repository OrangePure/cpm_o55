# MiniCPM-o 5.5 昇腾 950PR / 950DT 深度架构设计与极致优化手册

本文档系统总结了在 **Ascend 950PR (`Ascend950PR_9579`)** 与 **Ascend 950DT (`Ascend950DT_9582`)** 上将 **MiniCPM-o 5.5** 全双工流式推理推向硬件理论极限的全部关键技术、底层 CCE 编程范式、跨平台 Roofline 决策以及踩坑实录。

---

## 1. 平台微架构差异与 Roofline 拐点迁移（950PR vs 950DT）

虽然 950PR 与 950DT 同属 **DaVinci v5 (`dav-3510`)** 架构、共享相同的片上 SRAM 层次（L1 `512 KB` 分双 256 KB Bank、L0A `64 KB`、L0B `64 KB`、L0C `256 KB`、UB `248 KB`/AIV、全局 L2 `128 MB` 128B Sector-Cache），但两者在**核数与 HBM 子系统**上存在决定性的 Roofline 差异：

| 维度 | Ascend 950PR (`9579`) | Ascend 950DT (`9582`) | 架构优化启示 |
|---|---:|---:|---|
| **AI Core 规模** | `28 AIC + 56 AIV` @ 1650 MHz | **`32 AIC + 64 AIV`** @ 1650 MHz | 950DT 上 32 核天然整除 `W_out (32 tiles)`、GDN `32` 头、FA `16` 头、MoE `256` 专家，**彻底消除尾部波次量化** |
| **Cube 峰值 (BF16 / HiF8)** | `378.5T` / `757.0T` | **`432.5T` / `865.0T`** | 950DT 算力 +14.3% |
| **HBM 规格与理论带宽** | `128 GB` HiBL 1.0 (`1,432 GB/s`) | **`96 GB` HiZQ 2.0 (`4,224 GB/s`)** | 950DT 理论带宽 `2.95×`（实测 `3,245.7 vs 1,450 GB/s = 2.24×`） |
| **BF16 / HiF8 Roofline 拐点** | **`264` / `529 FLOPs/B`** | **`102` / `205 FLOPs/B`** | **核心洞察**：950DT 拐点降低 `2.58×`，使得在 950PR 上访存受限的 **VPM** 在 950DT 上转为**计算受限**，开启 **Cube HiF8 VPM** 反超 BF16 `-12.6 ~ -15.7 ms`！ |
| **实测零拷贝 HiF8 Dense GEMM** | `700.7 TFLOPS` (92.6% 峰) | **`789.1 TFLOPS` (91.2% 峰)** | 950DT 上 HiF8 cast 仅需 `8 µs`，`cast+mm` 比 BF16 快 **`1.86×`** |
| **实测零拷贝 HiF8 MoE GMM** | `261.2 TFLOPS` (`B=64`) | **`342.5 TFLOPS` (`B=96`)** | 零拷贝共享 OMOK 权重，无需重排 |

---

## 2. `dav-3510` 原生 Cube HiFloat8 / FP8_E4M3 硬件原语指南

在 Round 1 的 W8A16 OMOK 中，受限于 AIV 软件反量化与 L2 staging ring 拷贝，Cube 仅运行在 BF16（`378.5T`）且需要额外存储 scale 与双份重排权重。在 Round 2 中，我们通过底层实测打通了 Ascend 950 原生 **`16×32×16` 对称 8-bit Cube HiF8 / FP8_E4M3** 数据通路（验证代码见 [`kernels/common/test_cube_hif8_fp8.cce`](../kernels/common/test_cube_hif8_fp8.cce)）：

### 2.1 硬件限制与精准指令配方
1. **对称 8-bit Cube 约束**：`dav-3510` 的 `mad()` 不支持 `bf16 × fp8/hif8` 混合输入（编译报错 `does not support the given target feature`），必须采用对称 `hifloat8_t × hifloat8_t` 或 `float8_e4m3_t × float8_e4m3_t`，因此将激活量化**直接融合在 AIV 向量算子（RMSNorm / GDN / FA / SwiGLU）尾部**，零额外 HBM 访存。
2. **8-bit GM → L1 ND2NZ（含 L2 Hint 控制）**：
   ```cpp
   set_mte2_nz_para((static_cast<uint64_t>(dst_rows) << 32) | (uint64_t{1} << 16) | 1);
   copy_gm_to_cbuf_multi_nd2nz(
       (__cbuf__ uint8_t*)dst, (__gm__ uint8_t*)src,
       0, src_cols, l2_ctl, rows, cols, 0, false);
   ```
   > 注意：A5 (`dav-3510`) 使用 9 参数泛型重载 `copy_gm_to_cbuf_multi_nd2nz((__cbuf__ uint8_t*)...)`，而非 A2/A3 的 11 参数 `_b8` 接口。
3. **8-bit L1 → L0A/L0B 分形加载（`16×32` = 512 B/fractal，K 维度按 `BK / 32` 计数！）**：
   ```cpp
   load_cbuf_to_ca(l0a, l1_a, 0, 0, mp / 16, BK / 32, mp / 16, mp / 16, 0);
   load_cbuf_to_cb(l0b, l1_b, 0, 0, BN / 16, BK / 32, BN / 16, BN / 16, false);
   mad(l0c, (__ca__ hifloat8_t*)l0a, (__cb__ hifloat8_t*)l0b, mp, BK, BN, 0, false, false, init_c);
   ```
   `mad` 对 `hifloat8_t*` 指针类型自动切换硬件 CTRL bit 45 进入 HiF8 模式，单周期 `16×32×16 = 16,384 FLOPs/AIC`（BF16 的 **2×**）。
4. **AIV SIMD `FP32 → HiF8 / FP8_E4M3` 100.0% 逐字节精确转换**：
   ```cpp
   // HiF8 (ROUND_A + PK4_B32 四合一 B32->B8 紧缩写回 UB)
   vcvt(vh, vx, m, __cce_simd::ROUND_A, __cce_simd::RS_DISABLE, __cce_simd::PART_P0);
   vector_u8 hu = *reinterpret_cast<vector_u8*>(&vh);
   vsts(hu, (__ubuf__ uint8_t*)(dst + j), 0, __cce_simd::PK4_B32, m);

   // FP8 E4M3 (ROUND_R + PK4_B32)
   vcvt(ve, vx, m, __cce_simd::ROUND_R, __cce_simd::RS_DISABLE, __cce_simd::PART_P0);
   vsts(ve, dst + j, 0, __cce_simd::PK4_B32, m);
   ```
   > **关键避坑**：`PK_B32` 是 2:1 打包到 B16（会导致仅 2.2% 字节匹配），8-bit 输出必须使用 **`__cce_simd::PK4_B32`**；`vector_hif8` 需通过 `reinterpret_cast<vector_u8*>` 调用 `vsts`。实测与 `torch_npu.npu_dtype_cast(..., torch_npu.hifloat8)` **100.00% 逐字节一致**。

### 2.2 为什么 Thinker 选择原生无 Scale HiFloat8？
HiFloat8 采用锥形精度编码（Tapered Precision），拥有 **38 个动态阶码 `[-22, 15]`**（接近 FP16 的 40 个，远超 FP8 E4M3 的 18 个）。实测在 MiniCPM-o 5.5 40L 35B-A3B Thinker 上，**无需任何 per-token / per-channel scale 张量**，直接全权重（Dense + 40×256 MoE）无 scale 转 HiF8：
- 权重转换耗时仅 **`0.18–0.23 s`**，Thinker HBM 占用从 `64.56 GB → 33.53 GB`；
- 40 层真权重端到端 Decode 248K 词表 `min_logit_cosine = 0.996674`（950PR）/ `0.994237`（950DT），**Top-1 4/4 (100% 精确一致)**！

---

## 3. OMOK 持久巨型核深度优化（Thinker 40L & Talker 20L）

### 3.1 消除 Launch 开销与核间零气泡流水
- **单次 Launch 跑完 40 层 Thinker / 20 层×25 步 Talker**：使用 `__global__ [aicore] __mix__(1, 2)` 持久化核函数，借助硬件 `ffts_cross_core_sync` + `set_intra_block` / `wait_intra_block` 实现 AIC（Cube）与 2×AIV（Vector）的高速乒乓握手，彻底消除 PyTorch 逐层数千次 kernel 下发，并**100% 免疫主机 CPU CFS / NUMA 抖动**。
- **3 级软件流水线（`MTE2(seg+1) || MTE1/MAD(seg) || FixPipe(prev)`）**：
  - 双缓冲 L1 Bank 1 (`l1_b[0/1]`)、双缓冲 L0A/L0B (`l0a[0/1]`, `l0b[0/1]`) 与双缓冲 L0C (`l0c[0/1]`)；
  - `K_SEG = 1024, BK = 512`，对于 MoE Down (`K = 512`) 与 Shared Down (`K = 512`)，每个 N-tile 仅需 **1 次 `mad(..., 512, 64)`** 即完成全部 K 维累加！

### 3.2 950DT (`32 AIC / 64 AIV`) 专属三大进阶升级
对比 950PR 版本（[`omok_thinker_40l_hif8.cce`](../kernels/ascend950pr/omok_thinker_40l_hif8.cce)），950DT 专属版（[`omok_thinker_40l_hif8_950dt.cce`](../kernels/ascend950dt/omok_thinker_40l_hif8_950dt.cce)）做了三项微架构定制：
1. **32 AIC / 64 AIV 满核零尾波调度**：所有 Dense/MoE tile 分配与 AIV 并行循环改为 `/ 32` 与 `+= 64`，`W_out (2048/64=32)`、`W_sh_down (32)`、`W_exp_dn (32)` 实现 **1.00 满波次**（950PR 28 核上需 2 波次 = 57% 利用率）。
2. **`BM = 64` Dense GEMM 外层分块（高并发权重访存减半）**：利用 HiF8 1 B/elem 体积优势，将 `cube_gemm_dense_hif8` 外层 M 分块从 `32 → 64`：
   - `l1_a`: `64 × 4096 × 1B = 256 KB`（精确占满 L1 Bank 0）；
   - `l1_b[2]`: `2 × 64 × 1024 × 1B = 128 KB`（稳驻 L1 Bank 1）；
   - `l0a[2]`: `2 × 64 × 512 × 1B = 64 KB`（精确占满 L0A）；
   - `l0b[2]`: `2 × 64 × 512 × 1B = 64 KB`（精确占满 L0B）；
   - `l0c[2]`: `2 × 64 × 64 × 4B = 32 KB`（稳驻 L0C 256 KB）。
   在 `B = 64..144` 高并发下，`W_in` 与 `W_out` 权重读取次数直接减半！
3. **AIV 0 虚拟专家自动切片（`>64 tok/expert` 100% 精确无截断）**：扩展 UB 前缀和槽位至 2,048 slots（支持 `B ≤ 256`），若任意热点专家接收 token 数 `c > 64`，在路由压缩阶段自动拆分为多个 `≤64` 虚拟专家块写入 `ws_active_eids/counts/offsets`，Cube 流水线零分支开销且 100% 无损。

### 3.3 Talker 20L 精度权衡（为何生产采用无损 BF16 OMOK）
- 我们同时实现了 950PR HiF8 版 Talker（[`omok_talker_20l_hif8.cce`](../kernels/ascend950pr/omok_talker_20l_hif8.cce)，`B=1` 25步低至 `9.82 ms`）与无损 BF16 版 Talker（950PR `28 AIC` / 950DT `32 AIC` 且 `W_o` 改为 `BN=16` 打满 32 核）。
- 实测发现 Talker 声学头（含 `weight_norm`）对无 scale HiF8 较为敏感（`min_logit_cos = 0.579`），而无损 BF16 OMOK Talker 25步自回归达到 **`100/100` 逐 token 精确一致**，且耗时仅占 1000 ms 全双工预算的 ~4–6%（950DT `B=64` 仅 `39.9 ms`），因此生产全链路固定采用 **无损 BF16 OMOK Talker** 确保 100% 零音质损失。

---

## 4. Thinker 40L Prefill：单份零拷贝 HiF8 + 原生 CANN 9.2 CGDR

1. **单份权重零拷贝复用**：通过 [`check_hif8_transpose.py`](../python/tools/check_hif8_transpose.py) 验证 `torch_npu.npu_quant_matmul(..., x1_dtype=hifloat8, x2_dtype=hifloat8)` 与 `torch_npu.npu_grouped_matmul(..., x_dtype=hifloat8, weight_dtype=hifloat8)` 均原生支持对 OMOK `[N, K]` / `[E, N, K]` 行主序权重执行 **`.transpose()` 零拷贝视图**（无额外 HBM 拷贝，实测 `789.1 TFLOPS` Dense / `342.5 TFLOPS` MoE GMM），使 Prefill 与 OMOK Decode 100% 共享同一份 `33.5 GB` HiF8 权重。
2. **原生硬件 `npu_chunk_gated_delta_rule` 替换 Python Chunk 循环**：
   - 在未接入 CGDR 前，30 层 Python Chunk GDN 在 `B=64` 耗时高达 `287.1 ms`（占整个 Prefill 的 68.6%！）；
   - 切换 CANN 9.2 原生 `torch_npu.npu_chunk_gated_delta_rule` + `torch_npu.npu_rms_norm` 后，30L CGDR 骤降至 `95.5 ms`（950PR）/ `69.5 ms`（950DT），`B=64` 40L Prefill 总耗时从 `449.7 ms → 269.2 ms`（950PR）/ **`188.2 ms`（950DT）**！
   - **关键细节**：`npu_chunk_gated_delta_rule` 输出状态张量排布为 `[B, Nv, Dv, Dk]`（与 Qwen3.5/MiniCPM-o 5.5 线性注意力递归状态 `[B, Nv, Dk, Dv]` 转置），写入 OMOK `rec_states` 时必须执行 `.transpose(-1, -2)`（验证 `L0_rec_state_cos = 0.999532`）；同时预分配 `bfloat16` 复用水池 `cgdr_s_buf` + `zero_()`，消除每层 `134 MB × 30 = 4.02 GB` 的临时克隆分配。

---

## 5. 复用 0-Day Omni（`sglang-omni` / `vllm-omni` / `llama.cpp-omni`）核心特性

1. **Token2Wav 流式 Prompt Cache (`setup_cache` + `inference_chunks`) + 16× DiT `enable_fused_qkv()`**：
   - 传统 `flow.inference()` 每 1 秒轮都重复拼接并编码 `25+3` prompt token（`50` 帧）+ 新 chunk（`56` 帧）= `106` 帧；
   - 复用 `sglang-omni` 的 `setup_cache()`（会话初始化缓存一次 prompt KV/状态）+ `inference_chunks()`（稳态每轮仅解码 50 帧新 mel），叠加遍历 DiT 16 个 Attention 子模块开启 `enable_fused_qkv()`，在 **`cos = 1.00000` 零精度损失**下，`B=48` Token2Wav 节省 **`-54.5 ms`**，`B=64` 节省 **`-63.6 ms`**。
   - **L2 友好微批策略（950DT 专属发现）**：实测 950DT 上 `Flow Chunk` 在 `B ≤ 112` 稳驻 128 MB L2 Cache，而在 `B = 128` 触发 L2 溢出导致 2.5× 跳变（`194 ms → 480.5 ms`）；加入 `B > 112` 自动对半微批切分后，耗时回落至 `276.3 ms`（立省 `204 ms`）。
2. **Perception（VPM + APM）Batched SDPA + 平台自适应精度**：
   - 将 VPM 27 层及 `vit_merger` 的逐图变长循环改写为单次 Batched 4D SDPA（`cos = 0.999996`），较原始串行提速 `18.8×`；
   - 按平台 Roofline 自适应选择线性层精度：950PR 保留无损 BF16，950DT 启用 `CubeHiF8Linear`（`cos = 0.999863`，`B=96/128` 再省 `-12.6 / -15.7 ms`）。

---

## 6. 系统级调优与双卡 `2× 950DT` 扩展策略

1. **384 核 Kunpeng 950 NUMA 线程抢占根治**：
   - 默认状态下 PyTorch/OpenMP 启动 `384` 线程跨 4 个 NUMA 节点自旋等待，导致所有 Python 多算子阶段（VPM/Prefill/Flow/HiFT）下发变慢 **3.7×–4.3×**（`B=1` 从 `163 ms` 恶化至 `667.7 ms`）；
   - 必须设置：`TASK_QUEUE_ENABLE=2 CPU_AFFINITY_CONF=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4` 并按 `npu-smi info -t topo` 亲和性将进程绑至 NPU 所在 NUMA 本地核（本机为 `288-335` 与 `336-383`）。
2. **2× 950DT 架构选型（DP=2 vs Disaggregated 1:1）**：
   - 由于单份 HiF8 全模型 + `B_MAX=144` 全 Cache 仅占 **`48.4 GB / 96 GB`**，单卡即可完整常驻；
   - 若采用 1:1 阶段分离（卡0 Perception+Thinker 占 ~72% 算时，卡1 Talker+T2W 占 ~28% 算时），卡1 将长期空转 >60%；
   - 采用 **DP=2 双进程独立引擎**（NPU0 绑 `288-335`，NPU1 绑 `336-383`），**零跨卡通信开销**，实测全双工并发扩展率达 **99.8%**（`92 → 184 路` `n=10`、`100 → 200 路` `n=5`），非投机解码吞吐扩展率 **99.4%**（`4,745 → 9,433 tok/s`）。

---

## 7. 关键踩坑记录速查

| 现象 / 报错 | 根因 | 修复方案 |
|---|---|---|
| `torch_npu.npu_dtype_cast(param, hifloat8)` 报 `Autograd not support dtype: Byte` | `nn.Parameter` 携带 autograd 元信息 | 调用前加 `.detach().contiguous()` |
| `npu_quant_matmul` HiF8 报 `161002`；`npu_grouped_matmul` 参数报错 | 两个算子 dtype 关键字名不一致 | `npu_quant_matmul` 用 `x1_dtype`/`x2_dtype`；`npu_grouped_matmul` 用 `x_dtype`/`weight_dtype` |
| `vsts(..., PK_B32)` 输出 HiF8/FP8 仅 2.2% 字节匹配 | `PK_B32` 为 2:1 (B32→B16) 压缩 | 必须使用 `__cce_simd::PK4_B32` (4:1 B32→B8) |
| `bisheng --cce-aicore-arch=dav-3510` 报错不支持 | CANN 9.2.2 选项名为 `--npu-arch` | 改用 `bisheng --npu-arch=dav-3510 -x cce ...` |
| `flow.decoder.estimator.enable_fused_qkv()` 报 `AttributeError` | 该方法挂在各子 Attention 模块上 | 遍历 `estimator.modules()` 调用 `m.enable_fused_qkv()`（激活 16 块） |
| 950PR 连续高压测突发 3× 掉速 | 实验室机箱风道散热极限 >105°C 触发降频 | 压测点之间加 `thermal_guard(max_temp=92)` 确保满频 `1650 MHz` |
