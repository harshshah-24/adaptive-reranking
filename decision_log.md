# Decision log

**29 December 2026 · PRD v1.18** · [V1 implementation plan](implementation_plan_v1.md) · [Requirements](PRD.md) · [Handoff](context_handoff.md) · [Status](status_update.md)

## Confirmed direction

| ID | Decision | Rationale and alternatives |
|---|---|---|
| C1 | Build an engineering-focused product search pipeline as the project objective. | The user selected adaptive reranking and prioritized the working pipeline. Research novelty and publication are outside the success criteria. |
| C2 | Start with a pretrained bi-encoder, a vector index and a pretrained cross-encoder. Train a lightweight router. | This makes routing, data preparation, serving and evaluation the engineering contribution. Training both encoders from scratch is unnecessary for v1. |
| C3 · Superseded by D1 | The original design retrieved up to 500 and allowed depths 0, 10, 50, 100 and 500. | The user chose a smaller grid for more independent training queries. Preserve a top-ten response, retrieval-only and full baselines. |
| C4 | Determine the adaptive depth before any cross-encoder evaluations. | Running the full model before deciding would spend the computation being saved. Only offline work can use relevance judgments as supervision. |
| C5 · Historical, superseded for planning | Original authorization covered the PRD and project records. The separately approved pilot is complete for Option A. | The initial task covered requirements. The later V1 planning authorization is recorded below. |
| D1 · v1 confirmed 29 Dec 2026 | Option B. Use [Amazon ESCI](https://github.com/amazon-science/esci-data) and the seven depths confirmed below. | Supersedes C3 and the earlier WANDS proposal. More independent queries matter more for v1 than the old maximum depth. The pilot found 16 lists above the documented limit. |
| D1 · v2 direction | The user deferred Option C to v2. Explore ESCI plus supplemental AI-generated labels. | Keep generated grades separate from human evaluation. No v2 provider, budget, depth or implementation is approved. |

## D2 · 29 December 2026 · Option A

The user authorized a switch if local memory usage was excessive. Full-catalog indexing stopped after about 1% with high system swap. Use Amazon-supplied human-rated lists for quality. Keep live retrieval timing separate. No Option B coverage estimate exists. Review the 40-item cap for unexpectedly long lists. No new implementation authority beyond the pilot.

## Depth revision · 29 December 2026 · Approved

Use 0, 3, 5, 10, 15, 20 and 40 for v1. This supersedes the five depths in D1. In the pilot, 743 of 1,000 supplied lists had 16 items. Depths 3 and 15 add distinct choices on those lists. The extra choices have yet to be benchmarked. D3 was subsequently approved.

## D3 · 29 December 2026 · Approved

Use Google Colab and Drive checkpoints. E5-base-v2 (768 dimensions) replaces E5-small-v2, invalidating pilot vectors. Compare frozen BGE-reranker-base and MiniLM-L6 on the same ESCI lists. Train LightGBM, custom PyTorch MLP and custom attention routers against gains from the selected scorer. Compare all three on validation including overhead. Serve one winner. The complete stack is in PRD section 15.2. No training or paid capacity authorized by this decision.

## D4 · 29 December 2026 · Approved

Offer Quality, Balanced (default) and Performance for the adaptive strategy. Target maximum mean NDCG@10 losses against full of 0.005, 0.010 and 0.030 respectively. Balanced is the primary benchmark with targets of 25% fewer pairs and 20% lower P95 latency. This supersedes the single-penalty design. Select penalties on validation and keep estimates separate from measured results. The three routers are alternative models, independent of the three presets.

## D5 · 29 December 2026 · Option B approved

Use free Colab first, with bounded batches, Drive checkpoints and resumable jobs. The later Colab decision supersedes the Mac runtime. Paid capacity requires a separate decision with an estimate and explicit approval. This keeps costs under user control while allowing a future upgrade if the workload requires one. D6 records the hosting decision.

## D6 · 29 December 2026 · Option C approved

Provide an interactive recorded demo, benchmark dashboard and router comparisons independently of the live API. Offer arbitrary search when the deployed inference service is available. Keep the full pipeline locally runnable and deployable, with GitHub source and free hosting prioritized.

A static-only demo would exclude new queries. A live-only demo would lose its core experience during service outages. In the hybrid design visitors can always distinguish saved results from live work. A live failure must never silently become a replay. Static availability still depends on the site host.

## Final review · PRD v1.0

All six decisions are confirmed in [section 15.2](PRD.md#152-confirmed-decisions). The local-only proposal is superseded. Validation, test and public demo outputs remain separate. The rule subsequently confirmed under T1 for lists exceeding 40 ranks all items without grades, scores only the first 40 and retains the original judged denominator. [Section 15.4](PRD.md#154-remaining-specifications) identifies settings that still require resolution. No service provider, paid compute, public release or implementation plan was approved.

## T1 · Oversized lists · Option C confirmed 29 December 2026

Keep eligible lists longer than 40. Rank all items with grades hidden, allow reranking only within the first 40 and compute ideal DCG@10 from all original judgments. Report overflow separately. This keeps difficult queries and counts missed matches without increasing the reranking budget. Dropping these queries loses evidence. Ignoring judgments beyond 40 can inflate quality. This resolves the v1.0 proposal and leaves D2 unchanged. See [section 6.1](PRD.md#61-what-must-be-judged--d2-option-a) and A31.

## T2 · Relevance weights · Option B confirmed 29 December 2026

Exact, Substitute, Complement and Irrelevant have grades 3, 2, 1 and 0. Apply `2^grade − 1` once to obtain gains of 7, 3, 1 and 0. Compared with linear weights, this gives exact matches greater priority while retaining more relative credit for substitutes than the strict option. Use [section 6.2](PRD.md#62-quality-definition) for router targets and evaluation.

## T3 · Development split · Confirmed 29 December 2026

Split the remaining official training query groups 75/25 for training and validation. Keep the official test set separate. The user selected 75/25 over the proposed 80/20, reserving more queries for model comparison. Follow [section 4.3](PRD.md#43-split-and-leakage-controls) to prevent overlap. Seed 42 was later accepted in the planning defaults.

## T4 · Minimum evidence · Option C confirmed 29 December 2026

Require at least 95% eligible query groups in each split and at least 5,000 eligible training groups, 1,000 validation groups and 1,000 test groups. The stricter thresholds reduce the risk of drawing conclusions from a small subset. The 1,000-list training pilot cannot establish full-split eligibility. Report groups with more than 20 candidates separately. If any threshold fails, restrict results to diagnostics. See [section 6.1](PRD.md#61-what-must-be-judged--d2-option-a).

## T5 · Router tuning budget · Option B confirmed 29 December 2026

Budget 30 Optuna trials per router (90 total) across LightGBM, the custom MLP and the attention router. This allows more exploration than 10 per router while limiting free Colab usage compared with 100. Use the same validation queries, stop unpromising runs early, track work in MLflow and resume verified checkpoints. The two frozen cross-encoders are compared separately before tuning.

## T6 · Cross-encoder selection · Confirmed 29 December 2026

V1 (Option B) keeps seven actions. If the absolute gap in mean validation NDCG@10 is at most 0.005, choose the faster cross-encoder. Otherwise choose the higher-quality one. This supersedes the quality-first proposal so small quality gains need not incur a large delay. Freeze the winner before training v1 routers. V2 (Option C) lets the router choose among 13 actions per query. Skip once or use either BGE or MiniLM at depth 3, 5, 10, 15, 20 or 40. Deferring joint routing limits v1 training and serving complexity.

## T7 · Live router selection · Option A confirmed 29 December 2026

In Balanced mode, select the eligible router with the highest unrounded mean validation NDCG@10. This replaces the latency-first proposal and prioritizes relevance over pair savings. The cross-encoder rule, default preset and release targets remain unchanged. If none qualifies, report diagnostics only.

## T8 · Cross-encoder latency · Option B confirmed 29 December 2026

When the validation NDCG@10 gap is at most 0.005, choose the cross-encoder with lower P95 full-reranking latency per query. P95 captures slow requests that the mean can hide and is less sensitive than P99 to rare delays. Report mean, P50, P95 and P99. T7 still ranks routers by quality.

## T9 · Model tie-breaks confirmed 29 December 2026

Compare unrounded values. Within the 0.005 tolerance, prefer lower cross-encoder P95, then higher NDCG@10, lower peak GPU memory and smaller model size. For eligible Balanced routers, prefer higher NDCG@10, then lower end-to-end P95, fewer pairs per query on average, lower peak memory and smaller model size. Break any remaining tie alphabetically by model name. This preserves T6–T8 and ensures reproducible decisions even when all measurements tie.

## T10 · Token limits · Confirmed 29 December 2026

T10 · Option B confirmed. Cap E5 queries at 64 tokens, E5 products at 192 tokens and each cross-encoder query–product pair at 256 tokens, including applicable prefixes and special tokens. This balances product detail against Colab memory and runtime. Preserve accepted queries, prioritize titles and specifications over descriptions, and measure truncation for each model. The impact on ranking is unmeasured.

## T11 · Numerical precision · Confirmed 29 December 2026

T11 · Option C confirmed. Use PyTorch AMP (FP16/FP32) for E5 and cross-encoder inference and for MLP and attention router training. Fall back automatically to FP32 when GPU AMP is unavailable. Keep embedding normalization and FAISS in FP32, LightGBM at native precision and evaluation metrics in FP64. This aims to reduce GPU memory and runtime while preserving stability. Validate ranking quality against FP32 on development data. No speedup or quality parity has been measured.

## T12 · Batch calibration · Confirmed 29 December 2026

T12 · Option C confirmed. Automatically calibrate batch sizes separately for E5 embedding, offline scoring, live reranking, MLP training and attention training. Save the chosen settings and freeze them for comparable runs. Colab hardware varies, so this supersedes the proposed fixed batch of eight pairs. Check memory, offline throughput, live latency and training behavior before freezing the profile.

## T13 · Resource limits · Confirmed 29 December 2026

T13 · Option B confirmed. Limit usage to 85% of assigned GPU memory and 80% of assigned system RAM. Reserve headroom for temporary allocations. These operating limits cannot guarantee recovery from abrupt runtime termination. Process data in chunks, pause new batches under pressure, checkpoint to Drive, release unused memory and resume verified work when safe. Restart affected timing comparisons if batch settings change. Paid compute still requires explicit approval.

## T14 · Scope confirmed 29 December 2026

T14 · V1 focuses on reranking. Compare retrieval alone, adaptive reranking and full reranking on the same queries. Report NDCG@10, pairs scored and single-client latency. Load testing is optional for V2. Prioritize ranking improvements and failures on judged examples. No multi-client, saturation, spike or recovery benchmark is required. Keep isolated fault tests.

## Publication scope · 29 December 2026

T15–T19 · Deferred by the user until after V1 experiments. Revisit the hosting provider, hosted catalog size, publishable assets and permissions, public quotas, and recovery ownership before publication. Benchmark evidence and measured resource use will inform these decisions. D6 remains the intended hybrid experience. V1 can verify both paths privately.

## V1 planning and numerical tolerance · 29 December 2026

The user authorized a Markdown implementation plan and the PRD defaults for planning, including seed 42, SQLite, the 16 numeric features and the preset penalty grid. On matched development queries allow at most 0.001 mean NDCG@10 loss relative to FP32. If mixed precision exceeds this limit, fall back to FP32 for the affected path and repeat the comparison. This is a separate precision check from the scorer selection tolerance of 0.005 and the Balanced target of 0.010.

The [V1 implementation plan](implementation_plan_v1.md) specifies remaining engineering details for review. Version pins, study settings, the training feasibility check and operational procedures in the draft are planning choices. Plan execution, paid capacity and publication have not been authorized.

## Public GitHub workflow

The user approved [harshshah-24/adaptive-reranking](https://github.com/harshshah-24/adaptive-reranking) for public source, documentation and reviewed aggregate pilot results. This supersedes the earlier GitHub publication restriction for these files. Use the dedicated project repository. Review staged files and run applicable checks before committing and pushing each completed change. Tag verified phases P0–P9 at completion. Check GitHub Actions after each push and review Dependabot updates weekly during development. Keep raw data, weights, credentials, checkpoints, individual examples and unreviewed exports private. The five hosting and asset decisions stay deferred.

## Phase 0 runtime revision

Use free Google Colab for the entire runtime. Use GitHub for reviewed code and Linux CPU checks. Open the [Colab notebook](notebooks/v1_colab.ipynb) for an isolated Python 3.12.10 environment. Verify future FastAPI and browser paths inside the runtime over loopback. Keep external hosting deferred. The original SciPy 1.15.3 pin stays frozen. Native macOS is blocked by a PROPACK import error and PyTorch/FAISS OpenMP conflicts. The browser lock is deferred for user review following a critical Vite 7.1.3 and high Playwright 1.55.0 audit finding. Keep the approved pins recorded and exclude browser installation until review.

## Recording future changes

Keep prior decisions visible. Record the date, decision ID, accepted alternative, reason, affected requirements and any superseded version. Synchronize the PRD, handoff and status when a decision changes. Once approved, the V1 implementation plan will govern implementation.

## Colab storage

Use **My Drive/adap rerank** for all project notebooks, source archives and check results. Mount the account containing the existing folder. The notebook preserves edited copies and saves new GitHub versions under notebooks/revisions. Open the saved Drive copy for interactive edits. Private inputs, checkpoints and model files live under private/inputs, private/runs and private/sources.

## 29 December 2026 — Phase 0 accepted

The user approved closure after the [CPU and CUDA checks](status_update.md#current-state) passed with the pinned environment. Retain Colab as the runtime and keep the raw reports private. The fixture checks cover environment setup and recovery. Real data eligibility, model performance and browser installation remain separate work. Review P1 with the user before implementation.
