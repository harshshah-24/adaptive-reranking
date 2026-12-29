# Project status

**29 December 2026 · PRD v1.18 · 6/6 product decisions confirmed** · [V1 implementation plan](implementation_plan_v1.md) · [PRD](PRD.md) · [Decision log](decision_log.md) · [Handoff](context_handoff.md)

## Completed

- Recorded all six decisions, including hybrid delivery, in [section 15.2](PRD.md#152-confirmed-decisions).
- Reviewed the data, ranking, API, UI, deployment and evaluation requirements. The PRD defines six product goals, six benchmark gates and 31 acceptance tests.
- Added recorded demo behavior, static asset contracts, failure recovery and safeguards against confusing recorded performance with live inference.
- Confirmed T1, Option C. Keep oversized lists, cap reranking at 40 and use all original judgments for ideal DCG@10. Report overflow separately.
- [Pilot audit](pilot/supplied_summary.json) verified 1,000 supplied training lists. The full-catalog pilot stopped during indexing. No full-catalog coverage result exists.
- Confirmed T2, Option B. Exact, Substitute, Complement and Irrelevant have grades 3, 2, 1 and 0. Apply `2^grade − 1` once to obtain gains of 7, 3, 1 and 0.
- Confirmed T3. Split the remaining official training query groups 75/25 for training and validation. Keep the official test set separate.
- Confirmed T4, Option C. Require at least 95% eligible query groups in each split and at least 5,000 eligible training groups, 1,000 validation groups and 1,000 test groups. Full-split counts remain unverified.
- Confirmed T5, Option B. Budget 30 Optuna trials per router (90 total) across LightGBM, the custom MLP and the attention router. No tuning runs have started.
- Confirmed T6. V1 (Option B) keeps seven actions. If the absolute gap in mean validation NDCG@10 is at most 0.005, choose the faster cross-encoder. Otherwise choose the higher-quality one. V2 (Option C) lets the router choose among 13 actions per query. Skip once or use either BGE or MiniLM at depth 3, 5, 10, 15, 20 or 40. No scorer has been benchmarked or selected.
- Confirmed T7, Option A. In Balanced mode, select the eligible router with the highest unrounded mean validation NDCG@10. No router has been selected.
- Confirmed T8, Option B. When the validation NDCG@10 gap is at most 0.005, choose the cross-encoder with lower P95 full-reranking latency per query. Report mean, P50, P95 and P99.
- Confirmed T9. Compare unrounded values. Within the 0.005 tolerance, prefer lower cross-encoder P95, then higher NDCG@10, lower peak GPU memory and smaller model size. For eligible Balanced routers, prefer higher NDCG@10, then lower end-to-end P95, fewer pairs per query on average, lower peak memory and smaller model size. Break any remaining tie alphabetically by model name.
- T10 · Option B confirmed. Cap E5 queries at 64 tokens, E5 products at 192 tokens and each cross-encoder query–product pair at 256 tokens, including applicable prefixes and special tokens.
- T11 · Option C confirmed. Use PyTorch AMP (FP16/FP32) for E5 and cross-encoder inference and for MLP and attention router training. Fall back automatically to FP32 when GPU AMP is unavailable. Keep embedding normalization and FAISS in FP32, LightGBM at native precision and evaluation metrics in FP64. The FP32 comparison is pending.
- T12 · Option C confirmed. Automatically calibrate batch sizes separately for E5 embedding, offline scoring, live reranking, MLP training and attention training. Save the chosen settings and freeze them for comparable runs. Calibration has not run yet.
- T13 · Option B confirmed. Limit usage to 85% of assigned GPU memory and 80% of assigned system RAM. Monitoring and recovery remain untested.
- T14 · V1 focuses on reranking. Compare retrieval alone, adaptive reranking and full reranking on the same queries. Report NDCG@10, pairs scored and single-client latency. Load testing is optional for V2.
- T15–T19 · Deferred by the user until after V1 experiments. Revisit the hosting provider, hosted catalog size, publishable assets and permissions, public quotas, and recovery ownership before publication.
- Confirmed the PRD defaults for planning, including seed 42, SQLite, 16 router features and the preset grid. On matched development queries allow at most 0.001 mean NDCG@10 loss relative to FP32. If mixed precision exceeds this limit, fall back to FP32 for the affected path and repeat the comparison.
- Prepared the V1 plan with steps P0–P9, a file map, experiment and API contracts, recovery behavior, and evidence for all 31 acceptance tests and six benchmark gates.

## Public GitHub workflow

The user approved [harshshah-24/adaptive-reranking](https://github.com/harshshah-24/adaptive-reranking) for public source, documentation and reviewed aggregate pilot results. This supersedes the earlier GitHub publication restriction for these files. Use the dedicated project repository. Review staged files and run applicable checks before committing and pushing each completed change. Tag verified phases P0–P9 at completion. Check GitHub Actions after each push and review Dependabot updates weekly during development. Keep raw data, weights, credentials, checkpoints, individual examples and unreviewed exports private. The five hosting and asset decisions stay deferred.

## Phase 0 runtime revision

Use free Google Colab for the entire runtime. Use GitHub for reviewed code and Linux CPU checks. Open the [Colab notebook](notebooks/v1_colab.ipynb) for an isolated Python 3.12.10 environment. Verify future FastAPI and browser paths inside the runtime over loopback. Keep external hosting deferred. The original SciPy 1.15.3 pin stays frozen. Native macOS is blocked by a PROPACK import error and PyTorch/FAISS OpenMP conflicts. The browser lock is deferred for user review following a critical Vite 7.1.3 and high Playwright 1.55.0 audit finding. Keep the approved pins recorded and exclude browser installation until review.

## Current state

**Phase 0 closed on 29 December 2026 with user approval.** Both private Colab reports used Linux, Python 3.12.10 and the same SHA-256 digest as the committed uv.lock. Each verified 11 fixture IDs.

| UTC run | Runtime | Passed |
|---|---|---|
| 2026-12-29 07:37:42 | CPU | 15/15 |
| 2026-12-29 07:44:50 | CUDA required | 15/15 |

The CUDA run verified a tensor operation on the GPU. Recovery and hash checks used fixtures. GPU loss was simulated and restore used temporary folders. Drive persisted both reports. The [local fixture](checks/P0.json) is separate. No model quality, throughput or full dataset coverage was measured.

## Remaining work

P1 awaits explicit implementation approval. Stage the two verified private Parquet inputs in Drive, verify their digests in Colab, then audit and freeze the splits. Browser installation remains deferred pending dependency review. The five hosting decisions remain deferred.

## Colab storage

Use **My Drive/adap rerank** for all project notebooks, source archives and check results. Mount the account containing the existing folder. The notebook preserves edited copies and saves new GitHub versions under notebooks/revisions. Open the saved Drive copy for interactive edits. Private inputs, checkpoints and model files live under private/inputs, private/runs and private/sources.
