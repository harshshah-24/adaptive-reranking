# Context handoff

**29 December 2026 · PRD v1.18 · Six decisions confirmed** · [V1 implementation plan](implementation_plan_v1.md) · [Requirements](PRD.md) · [Decisions](decision_log.md) · [Status](status_update.md)

## Purpose and scope

This independent engineering project will test whether a learned router can preserve search relevance while reducing cross-encoder work and response time. Work in this directory only. Parent workspace records describe other projects. The user approved the V1 plan and requested Phase 0 in Colab. Use the Phase 0 notebook and keep inputs private.

## Confirmed direction

1. **Data.** Use English Amazon ESCI for v1. Keep supplemental AI-generated judgments separate for v2. The approved depths are 0, 3, 5, 10, 15, 20 and 40.
2. **Evaluation.** Measure NDCG@10 on supplied human-rated lists with grades hidden during ranking. Measure live retrieval costs separately. Never infer full-catalog quality from supplied lists.
3. **Models.** Rebuild vectors with frozen E5-base-v2 and FAISS. Compare frozen BGE-reranker-base and MiniLM-L6. Freeze the chosen scorer before training LightGBM, custom MLP and custom attention routers. Select one live router using validation. See [section 7](PRD.md#7-routing-policy).
4. **Presets.** Quality, Balanced (default) and Performance target mean losses of at most 0.005, 0.010 and 0.030. Balanced targets at least 25% fewer pairs and 20% lower P95. These are goals. No performance outcome has been measured.
5. **Resources.** Use free Colab first, validated Drive checkpoints and Colab app checks. No paid compute without explicit approval.
6. **Delivery.** The recorded website supports three routers × three presets and benchmark reports without the live service. Arbitrary queries use live inference when available. Keep labels explicit, preserve input on failure and offer a manual switch. Retain a runnable pipeline and GitHub source. Prioritize free hosting. No publication yet.

## Evidence and next steps

The [pilot audit](pilot/supplied_summary.json) covers 1,000 US training lists, 19,827 pairs, 743 lists of length 16 and 16 lists longer than 40. Local indexing stopped under memory pressure. No full-catalog coverage estimate exists. Keep pilot caches private and never reuse E5-small vectors as E5-base embeddings.

Read [the technical review register](PRD.md#154-remaining-specifications) before planning. T1 (Option C) is confirmed. For oversized lists rank all items without grades, rerank at most the first 40, compute IDCG@10 from all original judgments and report overflow separately. T2 (Option B) is confirmed. Exact, Substitute, Complement and Irrelevant have grades 3, 2, 1 and 0. Apply `2^grade − 1` once to obtain gains of 7, 3, 1 and 0. T3 is confirmed. Split the remaining official training query groups 75/25 for training and validation. Keep the official test set separate. Remove test overlaps before splitting. T4, Option C is confirmed. Require at least 95% eligible query groups in each split and at least 5,000 eligible training groups, 1,000 validation groups and 1,000 test groups. Report groups with more than 20 candidates separately. A failed threshold limits results to diagnostics. T5, Option B is confirmed. Budget 30 Optuna trials per router (90 total) across LightGBM, the custom MLP and the attention router. Use common validation queries, early stopping, MLflow tracking and resumable Colab checkpoints.

T6 confirmed. V1 (Option B) keeps seven actions. If the absolute gap in mean validation NDCG@10 is at most 0.005, choose the faster cross-encoder. Otherwise choose the higher-quality one. V2 (Option C) lets the router choose among 13 actions per query. Skip once or use either BGE or MiniLM at depth 3, 5, 10, 15, 20 or 40. T7 (Option A) confirmed. In Balanced mode, select the eligible router with the highest unrounded mean validation NDCG@10. If none qualifies, report diagnostics only. T8 (Option B) confirmed. When the validation NDCG@10 gap is at most 0.005, choose the cross-encoder with lower P95 full-reranking latency per query. Track mean, P50, P95 and P99.

T9 confirmed. Compare unrounded values. Within the 0.005 tolerance, prefer lower cross-encoder P95, then higher NDCG@10, lower peak GPU memory and smaller model size. For eligible Balanced routers, prefer higher NDCG@10, then lower end-to-end P95, fewer pairs per query on average, lower peak memory and smaller model size. Break any remaining tie alphabetically by model name.

T10 · Option B confirmed. Cap E5 queries at 64 tokens, E5 products at 192 tokens and each cross-encoder query–product pair at 256 tokens, including applicable prefixes and special tokens. Preserve accepted queries and report product truncation rates.

T11 · Option C confirmed. Use PyTorch AMP (FP16/FP32) for E5 and cross-encoder inference and for MLP and attention router training. Fall back automatically to FP32 when GPU AMP is unavailable. Keep embedding normalization and FAISS in FP32, LightGBM at native precision and evaluation metrics in FP64. Compare against an FP32 reference on development data.

T12 · Option C confirmed. Automatically calibrate batch sizes separately for E5 embedding, offline scoring, live reranking, MLP training and attention training. Save the chosen settings and freeze them for comparable runs.

T13 · Option B confirmed. Limit usage to 85% of assigned GPU memory and 80% of assigned system RAM. Pause, checkpoint, release unused memory and resume only verified work within budget. Restart affected timing comparisons after profile changes.

T14 · V1 focuses on reranking. Compare retrieval alone, adaptive reranking and full reranking on the same queries. Report NDCG@10, pairs scored and single-client latency. Load testing is optional for V2. Show where products moved and why the grades reward or penalize those changes. T15–T19 · Deferred by the user until after V1 experiments. Revisit the hosting provider, hosted catalog size, publishable assets and permissions, public quotas, and recovery ownership before publication. Preserve local recorded and live paths. No public release is in scope.

## Public GitHub workflow

The user approved [harshshah-24/adaptive-reranking](https://github.com/harshshah-24/adaptive-reranking) for public source, documentation and reviewed aggregate pilot results. This supersedes the earlier GitHub publication restriction for these files. Use the dedicated project repository. Review staged files and run applicable checks before committing and pushing each completed change. Tag verified phases P0–P9 at completion. Check GitHub Actions after each push and review Dependabot updates weekly during development. Keep raw data, weights, credentials, checkpoints, individual examples and unreviewed exports private. The five hosting and asset decisions stay deferred.

## Phase 0 runtime revision

Use free Google Colab for the entire runtime. Use GitHub for reviewed code and Linux CPU checks. Open the [Colab notebook](notebooks/v1_colab.ipynb) for an isolated Python 3.12.10 environment. Verify future FastAPI and browser paths inside the runtime over loopback. Keep external hosting deferred. The original SciPy 1.15.3 pin stays frozen. Native macOS is blocked by a PROPACK import error and PyTorch/FAISS OpenMP conflicts. The browser lock is deferred for user review following a critical Vite 7.1.3 and high Playwright 1.55.0 audit finding. Keep the approved pins recorded and exclude browser installation until review.

## Current handoff

The user approved the planning defaults of seed 42, read-only SQLite, the 16 feature inputs and preset tuning grid. On matched development queries allow at most 0.001 mean NDCG@10 loss relative to FP32. If mixed precision exceeds this limit, fall back to FP32 for the affected path and repeat the comparison.

Read the [V1 implementation plan](implementation_plan_v1.md) before any implementation. P0 closed on 29 December 2026 after both Colab profiles passed 15/15 fixture tests. See the [verification summary](status_update.md#current-state). P1 is under discussion only. Wait for implementation approval before staging private inputs or starting the audit. Stop on new decisions and deviations. Follow the approved plan in order. Use only the verified Parquet inputs from the private pilot folder. Start with the small judged study before any full-catalog job. Do not reuse pilot vectors, expose the test grades in development, or conflate supplied-list relevance with full-catalog speed. Do not change files outside this project.

## Colab storage

Use **My Drive/adap rerank** for all project notebooks, source archives and check results. Mount the account containing the existing folder. The notebook preserves edited copies and saves new GitHub versions under notebooks/revisions. Open the saved Drive copy for interactive edits. Private inputs, checkpoints and model files live under private/inputs, private/runs and private/sources.
