# ai-infra-moe

Python package for MoE CPU references, offline Granite FP32 CUDA generation and read-only evidence tools.

| Area | implementation_status | historical_validation_status |
| --- | --- | --- |
| Routing, permutation, grouped linear/FFN, reference MoE and load generation | Implemented and verified on PyTorch CPU | Stage 2 reference core delivery |
| Config, candidate dispatch and adapter contracts | Metadata implemented. Granite FP32 adapter implemented. Qwen1.5 and Qwen3 execution are `not_migrated` | Stage 3 Qwen3 single-layer work and Stage 4/8 scoped Granite FP32 validation |
| Archive and evidence tools | Implemented in stdlib | Stage 14 blocked on archive references; Stage 15 bounded zero hits |
| Full-model BF16 | `verify-trajectory` is `not_migrated` | Frozen Stage 4/5 failure, scoped Stages 9–12 research and Stage 13 common EOS on one fixed prompt (54 tokens, 53 decode steps) |
| BP2 StaticCache + CUDA Graph | Implemented for Granite FP32 | Round 2-A PASS, FP32 dual-prompt 64-token, fill-on/off |
| BP3 dual_track_bf16_v2 | Pending | Round 2-B FAIL, oracle 3/3, track 2 1/6. Evidence accepted and work paused |
| BP1 fused GEMV | Two-kernel FP32 Granite decode opt-in implemented | Round 2-C PASS, FP32 four cells, fill-off, fixed dual prompts. New Graph TPOT 11.073–11.520 ms/token |

`ai-infra-moe doctor` prints the expanded capability matrix and adapter status. Optional dependency flags indicate discovery. Every module imports without PyTorch, Triton or Transformers. Accessing a PyTorch execution API requires the `torch` extra. `LogitTolerance` represents the Stage 4 logits criterion. KV has its own checks.

## Dependency ranges and Windows validation

The base package has zero runtime requirements beyond Python ≥3.10. Extras are `torch` (PyTorch ≥2.4), `cuda` (PyTorch plus Triton ≥3.0 on Linux or triton-windows ≥3.0 on Windows), `hf` (PyTorch, Transformers 4.51.3, safetensors) and `dev` (pytest ≥8). Granite generation uses `[cuda,hf]`.

Windows validation used Python 3.11.2, pytest 9.2.0 and setuptools 80.9.0 for stdlib and build. CPU tensor tests used Python 3.10.20, PyTorch 2.11.0+cu130 and pytest 9.0.2. CUDA verification additionally used RTX 4060, Triton 3.6.0 and Transformers 4.51.3. See [the release changelog](CHANGELOG.md) for package changes.

## CLI and CPU reference

```powershell
ai-infra-moe doctor
ai-infra-moe trace-archives --root . --sha256 <digest>
ai-infra-moe verify-evidence --root . --spec <manifest.json>
```

The archive command returns 0 for a completed bounded scan (including no matches), 1 for source or I/O errors, and 3 for an incomplete scan. Use `--max-bytes` to reduce the default content budget. Generation returns 2 for missing dependencies and 1 for validation or execution failure. `verify-trajectory` returns 4 with `not_migrated`.

```python
from ai_infra_moe import MoEConfig
from ai_infra_moe.core.reference import MoELayer
import torch

config = MoEConfig(num_experts=4, hidden_size=8, intermediate_size=16, top_k=2)
layer = MoELayer(config, dispatch="permute")
layer(torch.randn(5, 8, device="cpu")).sum().backward()
```

## Granite FP32

Use a local verified `granite-3.1-1b-a400m-instruct` directory at revision `0da7a48b0276d500ce5922fd2b33944091fc6c09` with its `verified_manifest.json`. The loader verifies checkpoint files and CUDA headroom before loading.

```powershell
ai-infra-moe generate-optin --model-dir $modelDir --prompt "Reply with exactly one word: Yes." --max-new-tokens 16
ai-infra-moe generate-optin --model-dir $modelDir --empty-fill off --decode-kernel t1_gemv --use-cuda-graph
```

Defaults are fill-on, grouped Triton and StaticCache Eager. Graph uses FP32 batch-one greedy decode with natural EOS and a fixed 256-position cache. T=1 GEMV applies only during decode. `TRITON_CACHE_DIR` or the CLI cache option selects the cache directory; `configure_triton_env()` and `configure_deterministic_runtime()` also support explicit library setup.

### v0.2.0 · BF16 expert storage

`--expert-weight-dtype bf16` keeps the 24 layers' expert projections in native BF16. Triton converts weights to FP32 in registers. Activations, routing, attention and KV remain FP32. FP32 expert storage and fill-on remain the defaults. Pure BF16 activation remains unvalidated.

```powershell
ai-infra-moe generate-optin --model-dir $modelDir --expert-weight-dtype bf16 --decode-kernel t1_gemv --use-cuda-graph
```

The paired comparison used the v0.1.0-style FP32 storage baseline and the new v0.2.0 opt-in on one RTX 4060, with fill-off, fixed English and Chinese 64-token prompts and balanced independent processes.

| Measurement | FP32 expert storage | BF16 expert storage |
| --- | ---: | ---: |
| GEMV Graph runner TPOT, ms/token | 11.009–11.176 | 8.211–8.225 |
| GEMV Graph pure replay, ms | 10.574–10.632 | 7.851–7.892 |
| Load peak allocated / reserved, MiB | 5091.20 / 5106.00 | 2787.20 / 2802.00 |
| Run peak allocated / reserved, MiB | 5283.19 / 5308.00 | 2979.19 / 3004.00 |
| 24-layer Grouped sweep, CUDA event ms | 18.634 | 24.062 |
| 24-layer GEMV sweep, CUDA event ms | 5.514 | 5.730 |

The 24-layer microbenchmarks varied between processes, and Grouped Graph TPOT rose from 20.153–20.330 to 20.701–21.093 ms/token. All paired token sequences matched. Grouped logits and sampled KV were bitwise equal. GEMV Graph maximum absolute differences were 2.527e-5 for logits and 4.578e-5 for KV. The values above come from the paired validation of the storage option.

### Historical performance on RTX 4060

| Evidence | Measured comparison |
| --- | --- |
| Stage 8, FP32 fill ablation | Whole-generation wall time fell 8.9–22.2% across six matched windows |
| BP2 Round 2-A, FP32 StaticCache | Graph runner TPOT 21.315–22.278 ms/token across fill and prompts |
| BP1 Round 2-C, FP32 fill-off four-cell control | Old Graph 20.297–21.240 and fused Graph 11.073–11.520 ms/token |

Each BP2/BP1 comparison covers one GPU and one process. Stage 8 used multiple processes on the same GPU and reported a separate end-to-end metric. The observations have separate timing boundaries.

## Tests

Run the stdlib and Torch CPU layers from the repository root. The Torch CPU layer requires the `torch` extra.

```sh
python -B -m pytest --ignore=tests/cpu --ignore=tests/gpu -m "not torch and not cuda" -q -p no:cacheprovider
python -B -m pytest tests/cpu -m torch -q -p no:cacheprovider
```

On a provisioned CUDA host, run `python -B -m pytest tests/gpu -m cuda -q -p no:cacheprovider`. Synthetic CUDA tests require no external fixtures. Real-layer tests use `AI_INFRA_MOE_FIXTURE_PATH`, `AI_INFRA_MOE_WORKLOAD_PATH`, and `AI_INFRA_MOE_FIXTURE_MANIFEST`. Full-model tests use `AI_INFRA_MOE_MODEL_DIR` and `AI_INFRA_MOE_INPUT_IDS_PATH` (a JSON fixture with `input_ids.en` and `input_ids.eos`). These cases skip when the required external inputs are unset. Use only trusted fixture files.
