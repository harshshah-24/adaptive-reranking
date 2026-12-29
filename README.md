# Adaptive reranking for product search

Can a search engine decide how many products to rerank before it runs the expensive scorer?

For each query, the planned router chooses a depth of 0, 3, 5, 10, 15, 20 or 40. It uses the original retrieval scores and query and product features. The cross-encoder scores only that prefix.

## Evidence so far

Phase 0 closed on 29 December 2026. Both Colab runs passed all 15 fixture tests, including a CUDA computation on the GPU run. See the [verification summary](status_update.md#current-state). The next step is the full data audit.

The [pilot](pilot/supplied_summary.json) checked 1,000 Amazon ESCI training lists. All had complete human judgments and 743 contained exactly 16 products. The next experiment will measure how often reranking improves or hurts the top ten. Training and latency measurements are pending.

## How to follow the project

- [Current progress](status_update.md)
- [V1 implementation plan](implementation_plan_v1.md)
- [Product requirements](PRD.md)
- [Design decisions](decision_log.md)

The pilot scripts expect private local inputs. Source data is available from [Amazon ESCI](https://github.com/amazon-science/esci-data). Keep datasets, weights and checkpoints outside Git.

## Phase 0 on Google Colab

[Open the Phase 0 notebook in Colab](https://colab.research.google.com/github/harshshah-24/adaptive-reranking/blob/main/notebooks/v1_colab.ipynb)

1. Select a free CPU runtime. Run the setup, Drive mount and synthetic checks above **Optional private preflight**. Look for 11 verified IDs and a successful resume. The notebook clones the source and uses a separate Python 3.12.10 environment through uv 0.8.22.
2. For GPU validation use a fresh free GPU runtime. Repeat setup and checks. The CUDA profile requires a compatible NVIDIA driver. A missing GPU stops GPU-only work.
3. For private verification, place the original US ESCI source files named `examples.parquet` and `products.parquet` under `MyDrive/adap rerank/private/inputs/`. Enable run_private and run the private preflight cell. The full model cache cell is optional for synthetic testing. Keep Drive private.
4. To recover after disconnection, use a clean checkout of the same revision and matching runtime. Run the same cells with the same ID. The preflight checks artifact digests before restoring verified units. Use a new ID if inputs change.

Each run writes `checks/P0.json`. The checked-in copy is an earlier local fixture. Colab saves separate reports privately in Drive. The GPU-loss test uses simulated pressure and the storage test uses temporary folders. The notebook produces a new record for its own runtime. Never commit private manifests or notebook outputs.

### Linux CPU verification

With uv 0.8.22 in the project directory, run these commands in order.

```sh
uv sync --frozen --extra cpu
.venv/bin/python -m rerank.checks
.venv/bin/rerank preflight --profile fixture --run smoke
.venv/bin/rerank preflight --profile fixture --run smoke --resume
```

Keep raw data in the ignored `pilot/local/` directory or point `RERANK_INPUT` at its private location. The synthetic profile is self-contained. Use `RERANK_HOME` for local working files and `RERANK_BACKUP` for the private checkpoint root. The full Mac native environment is blocked by SciPy 1.15.3 and conflicting OpenMP libraries. The browser dependency review is pending.

## Colab storage

Use **My Drive/adap rerank** for all project notebooks, source archives and check results. Mount the account containing the existing folder. The notebook preserves edited copies and saves new GitHub versions under notebooks/revisions. Open the saved Drive copy for interactive edits. Private inputs, checkpoints and model files live under private/inputs, private/runs and private/sources.
