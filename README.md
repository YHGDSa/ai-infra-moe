<p align="right"><b>English</b> · <a href="README.zh-CN.md">简体中文</a></p>

<div align="center">

# ai-infra-moe

**Sparse Mixture-of-Experts (MoE) Inference Kernels, CUDA Graph Decode Runner & Evidence Tools**

[![Release](https://img.shields.io/badge/release-v0.2.0-blue.svg)](https://github.com/YHGDSa/ai-infra-moe/releases/tag/v0.2.0)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![CI](https://github.com/YHGDSa/ai-infra-moe/actions/workflows/ci.yml/badge.svg)](https://github.com/YHGDSa/ai-infra-moe/actions/workflows/ci.yml)

*From PyTorch CPU reference & Triton Grouped GEMM to `T=1` Fused Grouped GEMV, `StaticCache` CUDA Graph, and lossless `W_bf16 / A_fp32` mixed storage on a consumer RTX 4060 8GB.*

</div>

---

> [!IMPORTANT]
> **v0.2.0 Highlights (RTX 4060 8GB · Windows WDDM · Granite-3.1-1B-A400M-Instruct 24-Layer Full Model)**
> - **Decode latency**: `11.01–11.18 ms/token` (v0.1.0 FP32) → **`8.21–8.23 ms/token` (~121.7 tok/s)** with `--expert-weight-dtype bf16 --decode-kernel t1_gemv --use-cuda-graph` (pure device replay **`7.85–7.89 ms`**).
> - **VRAM headroom**: Load peak drops from `5091.20 MiB` → **`2787.20 MiB`** (**-2.25 GiB**); runtime peak **`2979.19 MiB` (~2.91 GiB)**, raising lowest sampled free VRAM from `639 MiB` to **`4052 MiB`**.
> - **Strict FP32 numerical fidelity**: Native BF16 expert weights are lossless-promoted to FP32 in Triton registers (`A_fp32`). All 64-token English/Chinese greedy outputs match pure FP32 100%; Grouped logits/KV are bitwise equal (`0.0`), and GEMV Graph max abs diff is `2.53e-5` (logits) / `4.58e-5` (KV).
> - **Zero-dependency base package**: Clean `src/` layout, zero `sys.path` hacks, layered `[torch]` / `[cuda]` / `[hf]` extras, and **162 passing tests** (77 stdlib + 2 subtests, 69 Torch CPU, 16 CUDA).

---

## Architecture Overview

`ai-infra-moe` separates prefill (`T > 1`) and single-token decode (`T = 1`) paths while keeping the default PyTorch / FP32 contracts intact and making every optimization explicitly opt-in:

```mermaid
flowchart LR
    X["Hidden States [B, S, H] (FP32)"] --> R["Router Top-K + Selected Softmax (FP32)"]
    R -->|"Prefill (T > 1)"| P["Counts/Offsets + Sort/Permute<br/>Triton Grouped GEMM (IEEE FP32)"]
    R -->|"Decode (T = 1, opt-in)"| G["2-Kernel Fused Grouped GEMV<br/>Direct Top-K Indexing (Zero Sort/Permute/Merge)"]
    W["24-Layer Expert Weights<br/>FP32 (4.50 GiB) or Native BF16 (2.25 GiB)"] -->|"Register lossless cast → FP32"| P
    W -->|"Register lossless cast → FP32"| G
    P --> SC["StaticCache + Explicit 4D Causal Mask"]
    G --> CG["CUDA Graph Capture & Replay (Zero D2H Sync)"]
    CG --> SC
    SC --> OUT["FP32 Logits + Natural EOS"]
```

### Why `W_bf16(experts) + A_fp32`?
Granite's official checkpoint stores weights natively in BF16. Because BF16 → FP32 promotion simply appends 16 zero mantissa bits, loading the 48 expert projection tensors (`90.5%` of model parameters) directly in native BF16 and casting in registers inside Triton preserves FP32 arithmetic while cutting expert VRAM and `T=1` GEMV weight bandwidth in half — avoiding both the 8GB WDDM FP32 VRAM cliff and pure-BF16 cross-layer rounding drift.

---

## Verified Benchmarks (RTX 4060 8GB, Windows WDDM)

### 1. v0.2.0 Paired Storage Comparison (`FP32` vs. `BF16` Expert Storage)

Measured on one RTX 4060 under deterministic algorithms (`allow_tf32=False`, reduced-precision reduction disabled, `fill-off`), fixed English (74-tok) and Chinese (73-tok) 64-token greedy prompts across balanced independent processes:

| Metric | FP32 Expert Storage (v0.1.0) | BF16 Expert Storage (v0.2.0) | Delta |
| --- | ---: | ---: | ---: |
| **GEMV Graph runner TPOT** (ms/token) | `11.009 – 11.176` | **`8.211 – 8.225`** | **-25.3% to -26.5%** |
| **GEMV Graph pure replay** (ms) | `10.574 – 10.632` | **`7.851 – 7.892`** | **-25.8%** |
| **Load peak allocated / reserved** (MiB) | `5091.20 / 5106.00` | **`2787.20 / 2802.00`** | **-2304 MiB (-45.2%)** |
| **Run peak allocated / reserved** (MiB) | `5283.19 / 5308.00` | **`2979.19 / 3004.00`** | **-2304 MiB (-43.6%)** |
| **Lowest sampled CUDA free** (MiB) | `639.33` | **`4052.00`** | **+3412.67 MiB** |
| **64-token IDs (EN & ZH)** | 100% match | **100% match** | `logits max_abs = 2.53e-5` |
| **24-layer Grouped sweep** (CUDA event ms) | `18.634` | `24.062` | *No gain (compute-bound)* |
| **24-layer GEMV sweep** (CUDA event ms) | `5.514` | `5.730` | *Inter-process WDDM variance* |

> [!NOTE]
> **Honest Boundaries**:
> - `Grouped Graph` TPOT slightly increased (`20.153–20.330` → `20.701–21.093 ms/token`) under BF16 storage, and the 24-layer standalone sweep showed inter-process WDDM variance (`4.956` vs `8.488 ms`) — confirming that **only bandwidth-bound `T=1` GEMV Graph** converts halved weight reads into consistent end-to-end latency gains.
> - **Pure BF16 activation (`A_bf16`) remains unpromoted** (frozen Stage 4/5 failure + BP3 `dual_track_bf16_v2` FAIL due to critical-token divergence on arithmetic/Chinese prompts).

### 2. Historical Progression on RTX 4060

| Milestone | Scope | Measured Result |
| --- | --- | --- |
| **Stage 8 · FP32 `fill-off` ablation** | 6 matched windows across 3 processes | Whole-generation wall time reduced **8.9%–22.2%** |
| **BP2 · FP32 `StaticCache` + CUDA Graph** | Single GPU/process, 6 permutations, fill-on/off | Graph runner TPOT **`21.315–22.278 ms/token`** (logits/KV diff `0`) |
| **BP1 · FP32 `T=1` Fused GEMV four-cell control** | Single GPU/process, fill-off, 4 Williams permutations | Old Graph `20.297–21.240` → Fused Graph **`11.073–11.520 ms/token`** |

*(Each stage uses its own timing boundary; do not multiply cross-stage speedups together. Earlier single-layer Stage 2 / Qwen1.5-MoE-A2.7B research artifacts live in [`YHGDSa/MoE-Grouped-GEMM-Demo`](https://github.com/YHGDSa/MoE-Grouped-GEMM-Demo).)*

---

## Capability & Implementation Matrix

Every module imports cleanly without PyTorch, Triton, or Transformers (`ai-infra-moe doctor` prints this matrix at runtime). `implementation_status` (what lives in this package) is strictly separated from `historical_validation_status`:

| Area | `implementation_status` | `historical_validation_status` |
| --- | --- | --- |
| **CPU Reference Core** (`routing`, `permute`, `grouped`, `reference`, `loadgen`) | Implemented & verified on PyTorch CPU (with autograd) | Stage 2 reference core delivery |
| **Config, Candidate Dispatch & Contracts** | Metadata + Granite FP32 adapter implemented; Qwen1.5/Qwen3 are `not_migrated` | Stage 3 Qwen3 single-layer & Stage 4/8 Granite FP32 |
| **Evidence & Archive Tools** (`verify-evidence`, `trace-archives`) | Implemented in pure stdlib | Stage 14 blocked archive refs; Stage 15 bounded 0 hits |
| **BP2 · `StaticCache` + CUDA Graph** | Implemented for Granite FP32 | Round 2-A PASS (dual-prompt 64-tok, fill-on/off) |
| **BP1 · `T=1` Fused Grouped GEMV** | Two-kernel FP32 decode opt-in implemented | Round 2-C PASS (four-cell control, `11.07–11.52 ms/tok`) |
| **v0.2.0 · `W_bf16` Expert Storage** | Implemented opt-in (`--expert-weight-dtype bf16`, Triton + FP32 activations) | Round 4-A PASS (`8.21–8.23 ms/tok`, `2.91 GiB` peak) |
| **Full-Model Pure BF16 (`A_bf16`)** | `verify-trajectory` is `not_migrated` (exit 4) | Stage 4/5 FAIL; Stage 13 single-prompt mixed baseline; BP3 v2 FAIL (paused) |

---

## Installation & Quick Start

Base installation requires only **Python ≥ 3.10** (zero runtime dependencies). Optional extras:

| Extra | Packages | Use Case |
| --- | --- | --- |
| *(base)* | *(none)* | `doctor`, `verify-evidence`, `trace-archives`, metadata dispatch |
| `[torch]` | `torch>=2.4` | PyTorch CPU `MoELayer` reference & autograd tests |
| `[cuda]` | `torch>=2.4`, `triton>=3.0` / `triton-windows>=3.0` | Triton Grouped GEMM & `T=1` Fused GEMV kernels |
| `[hf]` | `torch>=2.4`, `transformers==4.51.3`, `safetensors` | Offline Granite checkpoint loader & generation CLI |
| `[dev]` | `pytest>=8.0` | Test suite |

```bash
git clone https://github.com/YHGDSa/ai-infra-moe.git
cd ai-infra-moe
pip install .                  # Base stdlib-only package
pip install ".[torch,dev]"     # + PyTorch CPU reference & tests
pip install ".[cuda,hf]"       # + Granite FP32 / W_bf16 CUDA generation
```

> **Validated Windows Environment**: Python `3.11.2` / pytest `9.2.0` (stdlib & build); Python `3.10.20` / PyTorch `2.11.0+cu130` / Triton `3.6.0` / Transformers `4.51.3` on RTX 4060 8GB (CPU & CUDA).

### 1. CLI Tools (Zero GPU Required)

```bash
ai-infra-moe doctor
ai-infra-moe trace-archives --root . --sha256 <digest>
ai-infra-moe verify-evidence --root . --spec <manifest.json>
```

Exit codes: `trace-archives` returns `0` (completed bounded scan), `1` (source/I/O error), or `3` (budget-truncated incomplete scan); `generate-optin` returns `2` (missing optional deps) or `1` (validation/runtime error); `verify-trajectory` returns `4` (`not_migrated`).

### 2. PyTorch CPU Reference (Autograd)

```python
import torch
from ai_infra_moe import MoEConfig
from ai_infra_moe.core.reference import MoELayer

config = MoEConfig(num_experts=4, hidden_size=8, intermediate_size=16, top_k=2)
layer = MoELayer(config, dispatch="permute")
layer(torch.randn(5, 8, device="cpu")).sum().backward()
```

### 3. Offline Granite FP32 & v0.2.0 `W_bf16 / A_fp32` CUDA Generation

Requires a local verified `ibm-granite/granite-3.1-1b-a400m-instruct` directory (revision `0da7a48b0276d500ce5922fd2b33944091fc6c09` with `verified_manifest.json`). Defaults stay conservative (`fill-on`, `fp32` weights, grouped Triton, StaticCache Eager):

```bash
# Conservative default (FP32 weights, fill-on, grouped Triton Eager)
ai-infra-moe generate-optin --model-dir "$MODEL_DIR" \
  --prompt "Reply with exactly one word: Yes." --max-new-tokens 16

# v0.1.0 fast path (FP32 weights + T=1 Fused GEMV + StaticCache CUDA Graph)
ai-infra-moe generate-optin --model-dir "$MODEL_DIR" \
  --empty-fill off --decode-kernel t1_gemv --use-cuda-graph

# v0.2.0 fastest & low-VRAM path (Native BF16 experts + FP32 activations + GEMV + CUDA Graph)
ai-infra-moe generate-optin --model-dir "$MODEL_DIR" \
  --expert-weight-dtype bf16 --empty-fill off --decode-kernel t1_gemv --use-cuda-graph
```

Library users can also configure Triton paths and deterministic flags explicitly via `configure_triton_env()` and `configure_deterministic_runtime()` (importing `ai_infra_moe` never initializes CUDA).

---

## Project Layout & Testing

```text
src/ai_infra_moe/
├── core/        # MoEConfig, contracts, CPU reference, Triton Grouped GEMM, T=1 Fused GEMV
├── adapters/    # Adapter contracts + GraniteAdapter (FP32 & W_bf16/A_fp32 opt-in)
├── runners/     # Granite StaticCache + CUDA Graph FP32 decode runner
├── evidence/    # Read-only SHA-256 ledger verifier & bounded archive scanner
├── cli/         # `ai-infra-moe` CLI (`doctor`, `generate-optin`, `verify-evidence`, `trace-archives`)
└── runtime.py   # Explicit Triton env & deterministic runtime setup
```

Run the layered test suite from the repository root:

```bash
# Layer 1: stdlib-only (no PyTorch required)
python -B -m pytest --ignore=tests/cpu --ignore=tests/gpu -m "not torch and not cuda" -q -p no:cacheprovider

# Layer 2: PyTorch CPU reference & autograd
python -B -m pytest tests/cpu -m torch -q -p no:cacheprovider

# Layer 3: CUDA / Triton kernels (optional real-model fixtures via env vars)
python -B -m pytest tests/gpu -m cuda -q -p no:cacheprovider
```

Real-layer and full-model CUDA tests read `AI_INFRA_MOE_FIXTURE_PATH`, `AI_INFRA_MOE_WORKLOAD_PATH`, `AI_INFRA_MOE_FIXTURE_MANIFEST`, `AI_INFRA_MOE_MODEL_DIR`, and `AI_INFRA_MOE_INPUT_IDS_PATH` (trusted local JSON fixtures) and cleanly `pytest.skip` when unset.

See [CHANGELOG.md](CHANGELOG.md) for release history and [LICENSE](LICENSE) (Apache-2.0).
