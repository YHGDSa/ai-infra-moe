<p align="right"><a href="README.md">English</a> · <b>简体中文</b></p>

<div align="center">

# ai-infra-moe

**稀疏混合专家（MoE）推理算子、CUDA Graph 解码引擎与只读证据工具包**

[![Release](https://img.shields.io/badge/release-v0.2.0-blue.svg)](https://github.com/YHGDSa/ai-infra-moe/releases/tag/v0.2.0)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![CI](https://github.com/YHGDSa/ai-infra-moe/actions/workflows/ci.yml/badge.svg)](https://github.com/YHGDSa/ai-infra-moe/actions/workflows/ci.yml)

*从 PyTorch CPU 参考与 Triton Grouped GEMM，演进到消费级 RTX 4060 8GB 上的 `T=1` Fused Grouped GEMV、`StaticCache` CUDA Graph 与无损 `W_bf16 / A_fp32` 混合存储。*

</div>

---

> [!IMPORTANT]
> **v0.2.0 核心实测亮点（RTX 4060 8GB · Windows WDDM · Granite-3.1-1B-A400M-Instruct 24 层整模型）**
> - **Decode 延迟**：从 `11.01–11.18 ms/token`（v0.1.0 纯 FP32）进一步降至 **`8.21–8.23 ms/token`（约 121.7 tok/s）**（纯设备 replay **`7.85–7.89 ms`**），开启参数：`--expert-weight-dtype bf16 --decode-kernel t1_gemv --use-cuda-graph`。
> - **显存余量**：加载峰值从 `5091.20 MiB` 降至 **`2787.20 MiB`**（**净省 2.25 GiB**）；运行峰值仅 **`2979.19 MiB`（约 2.91 GiB）**，计时采样最低 `CUDA free` 由 `639 MiB` 跃升至 **`4052 MiB`**。
> - **严格 FP32 数值保真**：24 层专家权重以原生 BF16 驻留显存，在 Triton 寄存器内无损升至 FP32 参与运算（`A_fp32`）。中英文 64-token 贪婪输出与纯 FP32 100% 一致；Grouped 路径 logits/KV 逐位一致（`0.0`），GEMV Graph 最大绝对误差仅 `2.53e-5`（logits）/ `4.58e-5`（KV）。
> - **零强依赖标准包**：干净 `src/` 布局、零 `sys.path` 侵入、按 `[torch]` / `[cuda]` / `[hf]` 分层可选依赖，三层测试共 **162 项全通过**（stdlib 77+2、Torch CPU 69、CUDA 16）。

---

## 架构概览

`ai-infra-moe` 将 Prefill（`T > 1`）与单 Token Decode（`T = 1`）清晰解耦，同时保留默认 PyTorch / FP32 契约不变，所有优化均以显式 opt-in 开关启用：

```mermaid
flowchart LR
    X["隐藏状态 [B, S, H] (FP32)"] --> R["Router Top-K + 选中 Softmax (FP32)"]
    R -->|"Prefill (T > 1)"| P["Counts/Offsets + Sort/Permute<br/>Triton Grouped GEMM (IEEE FP32)"]
    R -->|"Decode (T = 1, opt-in)"| G["两核 Fused Grouped GEMV<br/>按 Top-K IDs 直接索引（零 Sort/Permute/Merge）"]
    W["24 层专家权重<br/>FP32 (4.50 GiB) 或原生 BF16 (2.25 GiB)"] -->|"寄存器无损升 FP32"| P
    W -->|"寄存器无损升 FP32"| G
    P --> SC["StaticCache + 显式 4D Causal Mask"]
    G --> CG["CUDA Graph 捕获与 Replay（零 D2H 同步）"]
    CG --> SC
    SC --> OUT["FP32 Logits + 自然 EOS 停止"]
```

### 为什么采用 `W_bf16(experts) + A_fp32`？
Granite 官方检查点权重原生即为 BF16。由于 BF16 升 FP32 只是在尾数后补 16 个零位、数学上完全无损，将占整模型 **90.5%** 参数量的 48 个专家投影张量保留为原生 BF16 驻留显存，仅在 Triton 寄存器内转为 FP32 计算，即可同时**腰斩专家显存与 `T=1` GEMV 权重带宽**，既彻底摆脱 8GB WDDM 的 FP32 显存红线，又完全避开纯 BF16 激活的跨层舍入漂移。

---

## RTX 4060 8GB 实测基准（Windows WDDM）

### 1. v0.2.0 专家存储配对对比（`FP32` vs. `BF16` 专家存储）

在同一张 RTX 4060 上开启确定性算法（关闭 TF32 与低精度归约、`fill-off`），使用固定英文（74 token）与中文（73 token）提示生成 64 token，按平衡顺序在独立进程中配对实测：

| 指标 | FP32 专家存储 (v0.1.0) | BF16 专家存储 (v0.2.0) | 变化 |
| --- | ---: | ---: | ---: |
| **GEMV Graph runner TPOT** (ms/token) | `11.009 – 11.176` | **`8.211 – 8.225`** | **-25.3% ~ -26.5%** |
| **GEMV Graph 纯 replay** (ms) | `10.574 – 10.632` | **`7.851 – 7.892`** | **-25.8%** |
| **加载峰值 allocated / reserved** (MiB) | `5091.20 / 5106.00` | **`2787.20 / 2802.00`** | **-2304 MiB (-45.2%)** |
| **运行峰值 allocated / reserved** (MiB) | `5283.19 / 5308.00` | **`2979.19 / 3004.00`** | **-2304 MiB (-43.6%)** |
| **计时采样点最低 CUDA free** (MiB) | `639.33` | **`4052.00`** | **+3412.67 MiB** |
| **中英 64-token 贪婪序列** | 100% 一致 | **100% 一致** | `logits max_abs = 2.53e-5` |
| **24 层流式 Grouped 扫过** (CUDA event ms) | `18.634` | `24.062` | *算力受限，未提速* |
| **24 层流式 GEMV 扫过** (CUDA event ms) | `5.514` | `5.730` | *存在进程间 WDDM 波动* |

> [!NOTE]
> **诚实边界说明**：
> - `Grouped Graph` 的 TPOT 在 BF16 存储下略升（`20.153–20.330` → `20.701–21.093 ms/token`），且 24 层独立流式微基准出现进程间波动（`4.956` vs `8.488 ms`），印证了**只有访存带宽受限的 `T=1` GEMV Graph** 才能稳定将权重读取减半转化为端到端延迟收益。
> - **纯 BF16 激活路径（`A_bf16`）仍未推广**：原 Stage 4/5 失败事实及 BP3 `dual_track_bf16_v2` FAIL（算术/中文提示存在临界词元分叉）均原样保留，不追溯放行。

### 2. 历史演进参照（RTX 4060）

| 里程碑 | 口径范围 | 实测结果 |
| --- | --- | --- |
| **Stage 8 · FP32 `fill-off` 消融** | 3 独立进程 × 2 提示（6 组配对） | 预热整段生成墙钟降低 **8.9%–22.2%** |
| **BP2 · FP32 `StaticCache` + CUDA Graph** | 单卡单进程、6 排列、fill-on/off | Graph runner TPOT **`21.315–22.278 ms/token`**（logits/KV 误差 `0`） |
| **BP1 · FP32 `T=1` Fused GEMV 四格对照** | 单卡单进程、fill-off、4 种 Williams 排列 | 旧 Graph `20.297–21.240` → 融合 Graph **`11.073–11.520 ms/token`** |

*（各阶段计时口径独立，不将跨阶段加速比机械相乘。早期 Stage 2 单层消融与 Qwen1.5-MoE-A2.7B 验证归档见 [`YHGDSa/MoE-Grouped-GEMM-Demo`](https://github.com/YHGDSa/MoE-Grouped-GEMM-Demo)。）*

---

## 能力与实现状态矩阵

全包 30 个模块均可在无 PyTorch / Triton / Transformers 环境下安全导入（运行 `ai-infra-moe doctor` 可实时输出状态矩阵）。严格区分“新包当前实现状态”与“原项目历史验证状态”：

| 模块 / 方向 | `implementation_status`（包内现状） | `historical_validation_status`（历史/实验记录） |
| --- | --- | --- |
| **CPU 参考核心**（`routing`、`permute`、`grouped`、`reference`、`loadgen`） | 已在 PyTorch CPU 实现并验证（支持 autograd） | Stage 2 参考核心交付 |
| **配置、元数据分派与适配器契约** | 元数据与 Granite FP32 适配器已实现；Qwen1.5/Qwen3 标为 `not_migrated` | Stage 3 Qwen3 单层与 Stage 4/8 Granite FP32 |
| **证据与归档工具**（`verify-evidence`、`trace-archives`） | 纯 stdlib 实现 | Stage 14 归档引用阻塞；Stage 15 有界扫描 0 命中 |
| **BP2 · `StaticCache` + CUDA Graph** | 已为 Granite FP32 实现 | Round 2-A PASS（双提示 64 token，fill-on/off） |
| **BP1 · `T=1` Fused Grouped GEMV** | 已实现 Granite FP32 两核 decode opt-in | Round 2-C PASS（四格对照，`11.07–11.52 ms/tok`） |
| **v0.2.0 · `W_bf16` 专家存储** | 已实现显式 opt-in（`--expert-weight-dtype bf16`，FP32 激活 + Triton） | Round 4-A PASS（`8.21–8.23 ms/tok`，`2.91 GiB` 峰值） |
| **完整模型纯 BF16（`A_bf16`）** | `verify-trajectory` 标为 `not_migrated`（退出码 4） | Stage 4/5 FAIL；Stage 13 单提示混合基线；BP3 v2 FAIL（止损） |

---

## 安装与快速开始

基础包零第三方运行依赖（仅需 **Python ≥ 3.10**），按需安装可选 extras：

```bash
git clone https://github.com/YHGDSa/ai-infra-moe.git
cd ai-infra-moe
pip install .                  # 纯 stdlib 基础包
pip install ".[torch,dev]"     # + PyTorch CPU 参考与测试
pip install ".[cuda,hf]"       # + Granite FP32 / W_bf16 CUDA 生成
```

### 1. 纯 CPU CLI 工具

```bash
ai-infra-moe doctor
ai-infra-moe trace-archives --root . --sha256 <digest>
ai-infra-moe verify-evidence --root . --spec <manifest.json>
```

### 2. PyTorch CPU 参考（支持反向传播）

```python
import torch
from ai_infra_moe import MoEConfig
from ai_infra_moe.core.reference import MoELayer

config = MoEConfig(num_experts=4, hidden_size=8, intermediate_size=16, top_k=2)
layer = MoELayer(config, dispatch="permute")
layer(torch.randn(5, 8, device="cpu")).sum().backward()
```

### 3. Granite FP32 与 v0.2.0 `W_bf16 / A_fp32` 离线 CUDA 生成

需本地已校验的 `ibm-granite/granite-3.1-1b-a400m-instruct`（revision `0da7a48b0276d500ce5922fd2b33944091fc6c09` 及 `verified_manifest.json`）：

```bash
# 保守默认（FP32 权重、fill-on、分组 Triton Eager）
ai-infra-moe generate-optin --model-dir "$MODEL_DIR" \
  --prompt "Reply with exactly one word: Yes." --max-new-tokens 16

# v0.2.0 最快低显存路径（原生 BF16 专家权重 + FP32 激活 + T=1 Fused GEMV + CUDA Graph）
ai-infra-moe generate-optin --model-dir "$MODEL_DIR" \
  --expert-weight-dtype bf16 --empty-fill off --decode-kernel t1_gemv --use-cuda-graph
```

---

## 分层测试

```bash
# 第 1 层：纯 stdlib（无需 PyTorch）
python -B -m pytest --ignore=tests/cpu --ignore=tests/gpu -m "not torch and not cuda" -q -p no:cacheprovider

# 第 2 层：PyTorch CPU 参考与梯度
python -B -m pytest tests/cpu -m torch -q -p no:cacheprovider

# 第 3 层：CUDA / Triton 内核（真实模型用例通过环境变量指定本地夹具，未设置时自动 skip）
python -B -m pytest tests/gpu -m cuda -q -p no:cacheprovider
```

变更历史见 [CHANGELOG.md](CHANGELOG.md)，开源协议见 [LICENSE](LICENSE)（Apache-2.0）。
