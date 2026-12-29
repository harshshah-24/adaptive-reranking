# V1 implementation plan · Adaptive reranking for product search

**Revision 1.2 · Approved for P0 · Colab runtime**

[PRD v1.18](PRD.md) · [Decisions](decision_log.md) · [Handoff](context_handoff.md) · [Status](status_update.md)

**First deliverable to inspect.** A table for a real, human-judged US shopping query showing the original ranking, which products each depth can move, and how NDCG@10 changed. Include a case where reranking hurt if one exists. Build this before indexing the entire catalog or tuning routers. A working cross-encoder and an effective adaptive policy are two separate findings.

**Authority.** The user approved this plan and authorized P0. The PRD defines product behavior. Follow the latest approved plan, keep work inside `adaptive-reranking/`, and stop for user direction on conflicts, deviations or new decisions. Update this file and the three project records after any approved change. All future files below are relative to that directory. Do not change parent records, initialize another repository, publish private artifacts, expose an endpoint outside loopback, or use paid resources.

**Finish line.** Reproducible offline study, a single-client local API, a private static demo that works with the API off, and an honest comparison of retrieval, full and adaptive reranking. A negative research result is acceptable. Report software correctness, evidence sufficiency and performance separately. No traffic simulation or multi-user testing. Hosting, public index size, distribution rights, quotas and recovery ownership remain deferred. V2 options for generated judgments and routing between scorers are excluded.

## 1. Execution map

Follow P0–P9 in order. Each step has a stop condition. Record the exit evidence and next action in `status_update.md` and restore instructions in `context_handoff.md`. Log decision changes in `decision_log.md`. Do not advance a failed check by changing the cohort, threshold, hardware or dataset silently.

| Step | Build and verify | Required output before advancing |
|---|---|---|
| [P0](#p0-environment-and-contracts) | Reproducible environment and private runs | Locks, verified input manifest, offline fixture test and cold resume |
| [P1](#p1-audit-and-split) | Catalog, distinct query groups, eligibility | Audit, split digests, sealed test boundary, coverage verdict |
| [P2](#p2-prove-prefix-reranking-first) | Actual ordering, scoring, metrics and first 1,000 training groups | Per-depth report, parity results, positive and negative examples, cost estimate |
| [P3](#p3-select-a-scorer-and-produce-targets) | Choose one cross-encoder and prepare supervision | Frozen scorer, full development targets, masking and learnability evidence |
| [P4](#p4-train-the-three-routers) | Train LightGBM, MLP and attention. Select presets and comparators | Three studies, saved models, validation table and finalist set |
| [P5](#p5-index-and-release-bundles) | Stream the full US catalog and assemble private runtime bundles | Verified exact index, fixture parity, rollback and readiness |
| [P6](#p6-live-api-and-selection) | Same backend for local search and timing. Complete router selection | One validation winner or diagnostic verdict, failure tests, frozen runtime |
| [P7](#p7-recorded-and-live-interface) | Private React app with validation examples | Offline and live paths verified before test exposure |
| [P8](#p8-frozen-evaluation) | Once-only final evaluation with resumable timing | Immutable raw evidence, independent report and verdict for each gate |
| [P9](#p9-acceptance-and-handoff) | Reproduce and package | Acceptance matrix, instructions, local demo and explicit limitations |

### Review points

The user approved data and model choices D1–D6, T1–T14, the PRD defaults and the 0.001 precision limit. Exact dependency pins, calibration grids, the 1% training diagnostic trigger, trial search spaces and replay schedule are engineering choices submitted for review here. The trigger pauses expensive work for inspection. It is separate from the six performance gates. No result is assumed.

### Execution boundaries

- **Development** uses fixtures, training and validation only. The first evidence comes from the supplied lists. They need vectors for their member products only. Reuse these later only when the encoding fingerprint matches.
- **Final quality** uses the official US Task 1 held-out lists. Rank candidates with grades hidden. Measure relevance only after ordering. These lists do not measure end-to-end retrieval quality.
- **Final timing** uses the same held-out query population before quality exclusions, independently retrieving from the entire valid US catalog, including unjudged items. No grade lookup during service. A reduced fixture index is for integration checks only.
- **Recorded display** can share scores offline. **Live adaptive search** must commit to its depth before scoring. **Live comparison** deliberately shares work and never supplies independent latency evidence.

## Phase 0 runtime revision

Use free Google Colab for the entire runtime. Use GitHub for reviewed code and Linux CPU checks. Open the [Colab notebook](notebooks/v1_colab.ipynb) for an isolated Python 3.12.10 environment. Verify future FastAPI and browser paths inside the runtime over loopback. Keep external hosting deferred. The original SciPy 1.15.3 pin stays frozen. Native macOS is blocked by a PROPACK import error and PyTorch/FAISS OpenMP conflicts. The browser lock is deferred for user review following a critical Vite 7.1.3 and high Playwright 1.55.0 audit finding. Keep the approved pins recorded and exclude browser installation until review.

## P0. Environment and contracts

## Public GitHub workflow

The user approved [harshshah-24/adaptive-reranking](https://github.com/harshshah-24/adaptive-reranking) for public source, documentation and reviewed aggregate pilot results. This supersedes the earlier GitHub publication restriction for these files. Use the dedicated project repository. Review staged files and run applicable checks before committing and pushing each completed change. Tag verified phases P0–P9 at completion. Check GitHub Actions after each push and review Dependabot updates weekly during development. Keep raw data, weights, credentials, checkpoints, individual examples and unreviewed exports private. The five hosting and asset decisions stay deferred.

### Files to preserve and create

Preserve `pilot/coverage.py`, `pilot/supplied.py`, `pilot/supplied_summary.json`, `pilot/.gitignore` and all private `pilot/local/` content unchanged. The partial E5-small index is incompatible. Never promote the pilot virtual environment, cached model folders, vector shards or sampled CSV to a release. No existing application files or databases need migration, deletion or renaming.

Create the following during implementation. Subsequent sections enumerate the domain modules, test files and generated outputs. Include empty `__init__.py` in each Python package. Use the `src/` layout with import root `rerank`.

| Files | Contract |
|---|---|
| `pyproject.toml`, `.python-version`, `uv.lock`, `.gitignore` | Python package, console entry point `rerank`, interpreter and frozen dependencies. Ignore `.env*`, local environments, caches, datasets, exports, checkpoints, tracking DBs, weights, generated reports, logs, `web/node_modules/`, `web/dist/` and browser artifacts. |
| `config/v1.toml`, `config/sources.toml`, `config/fixture.toml` | Committed policy constants and relative paths, verified sources and hashes, isolated synthetic profile. No secrets, private paths or deployment settings. |
| `src/rerank/{cli,config,contracts,artifacts,resources}.py` | `main` dispatch, immutable `RunConfig`, strict Pydantic records, `write_shard`, `verify_manifest`, `resume_stage`, `sample_memory` and `calibrate`. Unknown config keys fail. Select data by manifest, never by newest file. |
| `notebooks/v1_colab.ipynb`, `README.md` | Thin launch notebook and local instructions. No business logic, saved outputs or credentials in notebook. |
| `tests/conftest.py`, `tests/fixtures/{catalog,judgments,scores,policies}.json`, `tests/test_artifacts.py`, `tests/test_resources.py` | Seed 42, synthetic products, negative gains, controlled scores and clock. Test partially written shards, hash drift, memory pressure and interrupted epochs. Fixtures never enter an experimental report. |

### Reproducible installs

These are plan pins. Validate resolution and imports during P0 before downloading weights. Use Python 3.12.10 in an isolated uv environment, `uv 0.8.22` and a Python >=3.12,<3.13 project constraint. Generate one universal `uv.lock` for Linux x86_64 and macOS arm64. Use explicit PyTorch CUDA 12.6 wheels on Linux GPU, CPU wheels on Linux CPU, default PyPI wheels on macOS, with mutually exclusive `cuda` and `cpu` extras. See the [PyTorch 2.8 builds](https://pytorch.org/get-started/previous-versions/), [FAISS wheels](https://pypi.org/project/faiss-cpu/1.11.0/) and [Transformers release](https://pypi.org/project/transformers/4.57.6/). On macOS supply OpenMP for LightGBM, record the library version.

| Layer | Exact direct pins |
|---|---|
| Numeric and model | torch 2.8.0, transformers 4.57.6, tokenizers 0.22.2, huggingface-hub 0.36.2, safetensors 0.6.2, sentencepiece 0.2.1, numpy 1.26.4, scipy 1.15.3, faiss-cpu 1.11.0 |
| Tables and training | polars 1.32.3, pyarrow 20.0.0, lightgbm 4.6.0, scikit-learn 1.7.1, optuna 4.5.0, mlflow-skinny 3.3.2, psutil 7.0.0 |
| API and tests | fastapi 0.116.1, uvicorn 0.35.0, pydantic 2.11.7, httpx 0.28.1, pytest 8.4.1, ruff 0.12.9 |
| Browser | Node 22.18.0, npm 10.9.3, react and react-dom 19.1.1, @types/react 19.1.10, @types/react-dom 19.1.9, typescript 5.9.2, vite 7.1.3, @vitejs/plugin-react 5.0.2, @playwright/test 1.55.0, openapi-typescript 7.9.1 |

Defer web/package-lock.json under the Phase 0 runtime revision. After review, use exact versions. Review security and compatibility results at lock time. Smoke-import native libraries together on each reference machine. Stop on unresolvable pins, incompatible CUDA driver or a blocking dependency finding. Report the failing pin and proposed revision before changing it. No upgrades inside a run.

Use only the following frozen snapshots. Pin tokenizer and config to the same revision, select `model.safetensors`, disable remote code, fetch once with an allowlist of config, weights, tokenizer files and licenses, then verify SHA-256 and use local-only loading. Keep the resolved file digests in `sources.lock.json` and verify on every restore. A missing or mismatched input stops the dependent stage. Verify required files against their pinned repository revision and upstream content digests, retaining the initial lock in the trusted private checkpoint root.

| Purpose | Source and revision |
|---|---|
| Bi-encoder | [intfloat/e5-base-v2](https://huggingface.co/intfloat/e5-base-v2/commit/f52bf8ec8c7124536f0efb74aca902b2995e5bcd) · `f52bf8ec8c7124536f0efb74aca902b2995e5bcd` |
| Scorer `bge` | [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base/commit/2cfc18c9415c912f9d8155881c133215df768a70) · `2cfc18c9415c912f9d8155881c133215df768a70` |
| Scorer `minilm` | [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/commit/233902d25c440f23af6f7d6e94d2946bac0bee0a) · `233902d25c440f23af6f7d6e94d2946bac0bee0a` |
| [ESCI](https://github.com/amazon-science/esci-data) examples | `pilot/local/examples.parquet` · `4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a` |
| ESCI products | `pilot/local/products.parquet` · `25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265` |

### Run interface and persistence

All commands here describe future interfaces. From the project directory run `uv lock` once, then `uv sync --frozen --extra cpu` locally or `uv sync --frozen --extra cuda` on GPU. Run `uv run --frozen --no-sync pytest -q` and `uv run --frozen --no-sync ruff check src tests`. For each stage invoke `.venv/bin/rerank <stage> --profile v1 --run <id>`. Fix the first development ID to `v1-001`. Accept only lowercase letters, digits and hyphens, 1–48 characters. A changed immutable input requires a new run ID. `--profile fixture` uses deterministic fakes only, never the test set. `--resume` verifies completed units and continues at the first incomplete unit. Exit 0 for completion, 2 for validation/config failure, 3 for missing or corrupt prerequisites, 4 for interrupted/resource-limited work and 5 for a scientific gate that permits diagnostics only. Persist reason and evidence before exit.

| Stage arguments in execution order | Inputs and outputs |
|---|---|
| `preflight`, `audit` | Source files and config → `env.json`, `sources.lock.json`, `data/` and `audit.json` |
| `pilot`, `select-scorer`, `targets` | Training sample, validation comparisons and training lists → `pilot/`, `scorer.json`, `supervision/` |
| `train --router lightgbm`, then `mlp`, then `attention`, `validate` | Development tables → `studies/`, `routers/` and `selection.pending.json` |
| `index`, `bundle`, `serve`, `select-router` | All valid US products and validation finalists → `catalog/`, `bundles/`, loopback API, `selection.json` |
| `export --split validation`, `freeze` | Validation results and approved configuration → `static/validation/`, `freeze.json` |
| `evaluate --split test`, `benchmark --split test`, `report`, `export --split test` | Sealed inputs and frozen bundle → `evaluation/`, `timing/`, `reports/`, `static/test/` |
| `verify`, `activate --release <id>`, `rollback` | Verified private bundle and manifest → acceptance records, active and previous pointers. No remote changes. |

- Use `RERANK_HOME` for the private working root (default `.local/`). `RERANK_INPUT` points to the two verified files, default `pilot/local/`. Run paths above live in `$RERANK_HOME/runs/<id>/`. Store shared verified snapshots in `$RERANK_HOME/sources/`. Never put the raw files in `web/public`.
- Colab cells in order: mount the user's private Drive, copy a reviewed project archive and lockfiles into `/content/adaptive-reranking`, restore inputs locally, select the GPU or CPU profile, verify files and resources, then invoke the same stages. Use `/content/rerank-work` as working root and `MyDrive/adap rerank/private/runs/<id>/` for checkpoints. Write locally, mirror to Drive after verification. Keep live databases on local disk. No notebook tunnels or hosted links. Release the accelerator between unrelated stages.
- Each stage writes `<stage>/manifest.json` with schema integer 1, run, stage, split, code tree digest, source revision if available, config and lock hashes, seed, input manifests, hardware/software fingerprint, counts, UTC times, status, and relative file paths with byte counts and SHA-256. Use sorted UTF-8 JSON, no NaN. Hash length-delimited fields for compound IDs. State sequence is pending → running → verified or interrupted/failed. Write temporary files, verify, rename on the same filesystem and commit manifest last. Verify remote copies independently, never assume a Drive rename is atomic. Ignore incomplete shards on restore.
- Save checkpoints every 1,024 products, 128 complete query lists, training epoch, completed trial and timing block. A final partial unit is valid only with its declared count. Resume by stable input IDs with no duplicates. Snapshot local databases only after flushing and closing writers. Save optimizer, scheduler if used, gradient scaler, epoch, sampler and random states. Use safe tensor files and JSON primitives for neural artifacts. Never load unknown serialized objects.
- Seed Python, NumPy, torch and Optuna with 42. Use deterministic torch operations, disable TF32 and cuDNN benchmarking, fix CPU compute threads to two, FAISS threads to two and training workers to zero. Log driver, OS, GPU, CUDA, RAM, CPU, threads and lock digests. Change of hardware or batch profile requires repeating parity and all affected timing comparisons.


### Resource controller

`preflight` runs before every compute stage. Measure runtime and cgroup limits, using the smaller available allocation. Sample process tree RSS, system usage, GPU free/total and peak reserved bytes at batch boundaries and once per second. Log maximums. Enforce 80% host RAM and 85% assigned GPU usage inclusive of existing allocations. Estimate next batch from the largest observed incremental peak with 10% headroom. Do not start it if projected use crosses either threshold. A monitored limit cannot guarantee survival of sudden runtime termination.

| Work | Candidate microbatch sizes, ascending | Calibration objective |
|---|---|---|
| E5 products and offline queries, separately | 1, 4, 8, 16, 32, 64, 128, 256 | Highest items/s within both budgets |
| Offline scorer, separately per model | 1, 4, 8, 16, 32, 64, 128 | Highest pairs/s subject to prefix parity |
| Live scorer | 1, 2, 4, 8, 16, 20, 40 | Lowest warm per-query P95 across matched development lists. No cross-query batching |
| MLP and attention training, separately | Powers of two through 256 for MLP and 64 for attention | Highest examples/s with finite loss, gradients and valid masks. Preserve effective batches of 256 and 64 via gradient accumulation |

Use first 128 training groups in split order and a maximum-length fixture. Warm each size twice, then measure three passes with device synchronization. Fix sequence length padding independently of batch composition. Stop growing at first capacity failure. Break measurement ties toward smaller batch. For training check the largest architecture and verify one development epoch before trials. For a final incomplete effective batch divide by actual summed weights. Save all attempts in `calibration.json` keyed by stage, hardware, model, precision and max length. Calibrate before each stage with fresh model state and reset RNG before measured work.

Under pressure, stop scheduling, checkpoint completed work, free unused memory, then retry unfinished offline units at the next smaller size. If size one fails, save evidence and stop. No paid fallback. Never silently change the timed configuration. If free GPU time expires restore the last verified unit in another compatible session. Missing or incompatible outputs are regenerated under a new fingerprint. Capacity failure does not permit reducing the benchmark catalog or test set.

**P0 exit.** Recreate a clean fixture run, interrupt a shard and training epoch, resume to the same IDs, reject an altered hash, simulate GPU loss and verify no billing action. Save results in `checks/P0.json`.

## P1. Audit and split

Create `src/rerank/data/{source,normalize,split,audit,catalog}.py` with `inspect_sources`, `normalize_text`, `assign_groups`, `audit_coverage` and `build_catalog` respectively. `tests/test_data.py` exercises these contracts. Only the ingest and evaluation boundary can read the raw examples file. Everything downstream consumes separated outputs.

The planning check read the two local Parquet schemas, hashes and aggregate counts. US small-version examples contain 419,653 training rows with 20,888 distinct query IDs and 181,701 test rows with 8,956 IDs. The US products table has 1,215,854 rows. These are input checks, before grouping or eligibility. The [earlier pilot](pilot/supplied_summary.json) reported 19,827 pairs in 1,000 training lists. It cannot certify this audit or model performance.

1. Scan with Polars lazy Parquet projections, 1,024-product streaming output chunks, strict UTF-8. Filter examples by `product_locale = us` and `small_version = 1`. Retain `example_id`, `query_id` (int64), `query`, `product_id`, `split`, `esci_label`. Use all US products for the catalog. Map `product_title`, `product_brand`, `product_color`, `product_bullet_point` and `product_description` in that order. Ignore the source dataframe index. Log excluded rows by reason. Mismatched source checksums or unexpected subset counts halt for review.
2. Preserve product IDs as strings. Use NFKC, Unicode whitespace collapse to a single space and trim for text. Preserve display case, digits, units and negations. Missing optional fields become null. A missing ID, unusable title, unknown label, empty normalized query or inconsistent query text is quarantined. Collapse exact duplicates with counts. Quarantine conflicting duplicate keys or missing joins. Block promotion if any evaluated list, required join or indexed product is unresolved. Never silently remove an item to complete a list.
3. Group by locale and case-folded normalized query. Set `group_id` to SHA-256 of the canonical JSON array of these two strings. Preserve each original query ID as its own list. Reserve official test groups first. Remove matching groups from development and record counts. Sort remaining groups by SHA-256 of UTF-8 `42:` followed by case-folded text, then group ID. Assign the first floor(0.75 × group count) to train, the rest to validation. Freeze before fitting. Audit near-duplicates via identical alphanumeric term sets across splits. Report counts without exposing test text. Do not adjust assignments after seeing results.
4. Write product IDs and query text separately from grades. Map E/S/C/I to 3/2/1/0. For each list check uniqueness, valid joins, complete grades and a positive ideal score. A group qualifies when all its lists qualify. Keep all lists for the audit. Aggregate list values within group, then average groups equally. The test auditor exposes totals only. Protect the sealed test directory with operator-only access and reject test reads in development entry points. Test text and IDs needed for grouping stay inside the split job until the final frozen run.
5. Per split require eligible groups / assigned groups ≥ 0.95 before rounding and at least 5,000 / 1,000 / 1,000 eligible groups for train / validation / test. Empty denominators fail. Count list lengths, digit presence, word counts, unknown/missing grades, zero ideal, conflicts, overlap removals, overflow and groups supporting a depth beyond 20. A failed threshold allows diagnostics only. No resplitting for a better result. For a blind test split, release the aggregate pass flag and counts to the operator, never the excluded examples.

### Private storage contracts

Use immutable directories keyed by run and input digest. All tables below are Parquet unless specified. IDs and digests are UTF-8 strings unless noted, ranks and depths int32, counts int64, flags Boolean, scores float32, evaluation math float64. Required fields are non-null unless a missing value is explicitly described. Check keys and foreign keys before committing each manifest.

| Artifact and key | Content |
|---|---|
| `data/products.parquet` and `catalog/catalog.sqlite`, (locale, product_id) | Normalized display columns, passage digest, inclusion flag, unique integer ordinal in ascending UTF-8 product ID order. SQLite table `products` has the same primary key, unique ordinal index, user_version 1. Build in transactions, integrity-check, close, reopen immutable read-only. |
| `data/<split>/lists.parquet`, list_id | List ID = digest of snapshot, locale, split, query ID and source. Group ID, original query ID, normalized text, candidate source, original count, duplicate-group weight. Test files reside under `sealed/test/` instead. |
| `members.parquet`, (list_id, product_id) and separate `grades.parquet`, same key | Candidate membership, source example ID and locale. Grades table stores original label, grade, provenance and validity. No grades in model input files. |
| `data/groups.parquet`, group_id and `data/quarantine.parquet`, source row | Development assignments, member IDs, grouping revision. Sealed equivalent for test. Rejections carry source digest and reason. `audit.json` holds aggregate counts only. |
| `vectors/<revision>/`, product ordinal or list_id | Sharded FP32 matrices of width 768 with row maps, digest of text, encoder and tokenizer. No object arrays. |
| `candidates.parquet`, (retrieval revision, list_id, original_rank) | Unique product ID within list, similarity, original and effective list counts, candidate digest. Preserve original members separately. |
| `scores.parquet`, (scorer revision, group_id, product_id, input digest) | Raw finite logit, list reference through input mapping, precision profile and run. Offline only. |
| `features.parquet`, (list_id, retrieval revision, feature revision) | Ordered 16-vector, query vector reference, product ordinals, input digest, N. No labels or scorer outputs. |
| `outcomes.parquet`, (evaluation revision, list_id, requested depth) | Effective depth, canonical action, alias flag, top-ten IDs, eligibility, nullable DCG, IDCG, NDCG, gain and exclusion reason. Store supervision separately from features. |

**P1 exit.** Save counts, split hashes, provenance, T4 checks and a loader test proving that candidate membership can be opened without grade files. Complete serving and feature isolation checks in P3 and P6. Check A01, A02 and the offline part of A09. Complete its live check in P6. Hard-fail leakage.

## P2. Prove prefix reranking first

Create `src/rerank/ranking/{encode,retrieve,scorer,prefix}.py`, `src/rerank/eval/{metrics,pilot}.py` and `tests/{test_ranking,test_metrics,test_precision}.py`. Stage `pilot` uses the first 1,000 eligible training groups in frozen order, including all lists in each group. Select this sample afresh. Never assume it equals the historical pilot. Use only distinct member products and keep a separate synthetic overflow fixture.

### Ranking functions

| Interface | Required behavior |
|---|---|
| `encode_queries(texts)`, `encode_products(rows)` → float32 matrix | Use frozen E5 in eval/inference mode. Prefix `query: ` and `passage: ` respectively. Join nonempty title, brand, color, bullets, description with LF. Cap complete encodings at 64 and 192 tokens including special tokens. Reject long queries. Truncate product tails only. Compute attention-mask mean pooling and L2 normalization in FP32, require 768 finite coordinates, nonzero norm and normalized norm within 0.0001. |
| `rank_supplied(query_vector, member_vectors)` → `CandidateList` | Rank every supplied member by FP32 inner product with grades hidden. Descending score, then ascending UTF-8 product ID. Preserve original size M, pass N = min(40,M) to the policy. Keep all M for ideal relevance. Never fill a short list. |
| `score_prefix(query, candidates, k, ledger)` → raw logits | Use frozen AutoModelForSequenceClassification, eval and inference mode. Tokenize original normalized query and original passage without E5 prefixes. Limit pair to 256 tokens with pair delimiters and truncate only the product. Never feed E5-truncated text to a scorer. Record per-model truncation counts and reject a query that cannot fit. One finite raw scalar per pair. |
| `actions(n)` → ordered mappings | Requested 0, 3, 5, 10, 15, 20, 40. Effective depth is min(requested,N). Smallest request representing a distinct effective prefix is canonical. Full mode records request 40 regardless of N when nonempty. |
| `apply_prefix(candidates, logits, k)` → ordered rows | Sort only original positions 1 through effective K by descending logit, stable by original rank. Append untouched suffix. Never mix score scales. Return first min(10,N) for display, retain complete order for tests. Original minus final rank is positive for upward movement. |
| `evaluate_order(ids, grades, original_members)` → metrics | Join grades after ranking. Gain per item = 2^grade − 1. Sum gain / log2(rank + 1) through rank ten. Ideal DCG sorts the full original judged list by grade, including positions beyond 40. Divide only when all judgments are present and ideal DCG is positive. Retain signed change from retrieval and smallest best oracle depth. |

Count dispatch immediately before each actual model forward and count completed pairs only after a valid batch. Never call the pair tokenizer for depth zero. Return empty on N=0 without a router call. Empty catalog fails startup. In offline supervision only, score all N once, slice logits in **original** order and reconstruct every prefix. Prove identical top-ten IDs against separate prefix calls on all synthetic cases and first 64 training groups for both scorers, including ties, lengths around batch boundaries and harmful outcomes. If batch shape alters ordering, recalibrate with a single common pair batch size of one for parity, regenerate affected scores and record the changed profile. If still inconsistent, halt. Never pad with extra real or fake scored pairs.

### Precision and first evidence

- Use FP16/FP32 autocast on supported CUDA, native LightGBM, FP32 normalization, embeddings and FAISS, FP64 metrics. FP32 automatically on unsupported devices. For neural training use gradient scaling, unscale before clipping and store scaler state. Run reference with autocast and TF32 off.
- Use the same pilot queries, grades, cap and candidate membership. Compare retrieval against FP32 retrieval, then the complete pipeline for each scorer against its FP32 counterpart at every distinct requested policy depth. Compare unrounded group mean NDCG@10. **Loss = FP32 mean minus mixed mean. Pass at ≤ 0.001 inclusive.** Report absolute deltas, order disagreement, nonfinite counts and per-depth losses. Any nonfinite output, missing matched result or larger loss invalidates AMP for that path. Rebuild the failing stage in FP32 and repeat all affected comparisons. If E5 fails, regenerate both scorers' inputs. If one scorer requires FP32, benchmark both in FP32 for fair selection. A broken FP32 reference stops promotion.
- `pilot/summary.json` and `pilot/examples.html` show M, N, ranks, product names, grades, scores, depth, dispatched work versus reconstructed work, measured NDCG, deltas and oracle for each scorer. Include the largest positive and negative changes and a zero change when present. Show an absent category explicitly. Escape source text. Keep the report private.
- Estimate catalog encoding time, full training pair volume, measured peak RAM/VRAM, seconds per list and disk/Drive requirements from actual sample rates. Log an estimate separately from measured results. Run before full catalog or tuning. A failed experiment never produces a simulated success.

**P2 exit.** Pass the supplied-list portions of A04–A10 and A31 on fixtures. Complete exact index and startup cases in P5 and A11 in P4/P6. Save `pilot/parity.json` and `pilot/precision.json`. If neither scorer ever improves a judged training list or neither has positive mean oracle improvement over retrieval, stop for review before costly work. Show both models' harm rates even when the mean improves.


## P3. Select a scorer and produce targets

Create `src/rerank/training/{select_scorer,targets}.py`, `src/rerank/ranking/features.py`, `tests/test_scorer_selection.py` and `tests/test_features.py`.

1. `compare_scorers` runs both models on the same frozen eligible validation lists in retrieval order. Compare average full NDCG@10. Measure standalone full-reranking stage time, including tokenization, transfer, synchronized forward passes and stable sorting. Exclude retrieval and loading. Warm each model on ten disjoint training queries. Use identical hardware, common feasible live batch size and precision. Select the common calibrated size minimizing the larger of the two scorer P95 values on training, then smaller size. Use a fresh pass per scorer on each validation list, alternating scorer order by list where both fit. Otherwise run models sequentially in separate processes on the same ordered sequence, logging that schedule. Record mean, nearest-rank P50/P95/P99, peak device usage, serialized weight bytes and harm rate.
2. `choose_scorer` uses raw FP64 means. Gap > 0.005 selects higher quality. Otherwise order by lower per-query P95, higher quality, lower peak GPU bytes, smaller weights, then ascending canonical model ID. On CPU record GPU usage as unavailable for both and skip that tied criterion. Use the same arithmetic for the 0.005 boundary fixture with decimal score inputs. Record scores, actual gap, selection criterion and revision in `scorer.json`. Do not transfer one scorer's targets to another.
3. `make_targets` reconstructs every requested action for all development lists of the frozen winner. Store superseded pilot runs separately. Set gain at 0 to zero. Each distinct positive depth gets signed NDCG@10 minus retrieval NDCG@10. For N=18 the mask over 3,5,10,15,20,40 is 1,1,1,1,1,0. Do not manufacture a seventh regression target. Create `supervision/{train,validation}/` with features, masks, ordered IDs, score references and outcomes. Assert complete training support per head. No test artifacts.
4. `diagnose_targets` reports improvement, zero and harm counts versus retrieval, best-depth histogram, oracle minus every fixed policy, distributions by N and numbers of eligible groups supporting each action. If the oracle never beats the best constant depth in aggregate or fewer than 1% of training groups have any improving prefix, return a diagnostic finding and ask before the tuning run. This feasibility screen is an engineering checkpoint, not a benchmark claim.

### Exact feature vector

`extract_v1(query, original_candidates)` is a single shared function. No grade, ID, source split, scorer output, downstream feature or timing input. Fail closed on nonfinite values. Use one-based positions below.

| Positions | Values in order |
|---|---|
| 1–4 | Normalized Unicode code points, whitespace-separated word count, fraction of words with at least one Unicode decimal digit, 0/1 presence of no/not/without/except after case folding and stripping punctuation at word edges. |
| 5–8 | N, top similarity, arithmetic mean and population standard deviation across N. |
| 9–13 | First similarity minus that at ranks 2, 5, 10, 20, 40 respectively. Use rank N if shorter. |
| 14–15 | Distinct query term coverage in first title and mean coverage across first min(10,N) titles. Terms are maximal case-folded Unicode letter/digit runs. Empty denominator gives zero. |
| 16 | Most frequent nonempty normalized case-folded brand count divided by min(10,N). Missing brands count only toward denominator. |

Accumulate in FP64, store the unrounded model inputs as FP32. No feature row at N=0. Save feature names, order and transformation version. Train-only standardization for MLP numeric inputs uses population mean and standard deviation with zero standard deviation replaced by one. Keep normalized embedding coordinates unchanged. Save feature parity snapshots for 64 training groups and synthetic lists with missing fields.

**P3 exit.** Recreate the same features after removing the grades and scorer dependencies. Verify threshold equality and both sides of 0.005, tied latencies, alias masking and negative targets. Do not begin tuning on a failed T4 or readiness check.

## P4. Train the three routers

Create `src/rerank/training/{dataset,trees,mlp,attention,study,select}.py`, `src/rerank/ranking/{policy,baselines}.py` and `tests/{test_models,test_policy,test_selection}.py`. `GainDataset` joins by list ID and checks ordered candidate digests. `predict_gains` returns six signed floats in depth order. Model artifacts include predictor, preprocessing, feature revision, mask contract and training fingerprints.

### Models and search spaces

Use independent Optuna studies named by run and canonical router ID. Use seeded TPESampler, 8 initial random trials, one worker, 30 trial slots each, 90 total. Disable untracked automatic experiment logging. Trial 0 is the stated baseline and counts toward 30. Discrete lists are categorical unless marked log-uniform. Save the sampler's per-trial seed as 42 + trial number, recreate the sampler for each ask from the completed history and persisted trial number, and retain the same parameters on resume. Count pruned trials. Interrupted work resumes its slot. A failed configuration consumes its slot and records why. If all fail, halt. Local Optuna SQLite plus local MLflow file tracking, with one parent per router and one child per slot. Persist the study, objective, per-epoch metrics, timing, memory, parameters, artifact hashes, selected checkpoint and environment. No remote tracking server.

| Model and file | Architecture and optimization | Trial domains and first trial |
|---|---|---|
| `trees.py` · `TreeRouter` | Six LightGBM L2 regressors on the 16 raw features. Exclude alias examples for each head. Deterministic CPU, force column-wise, 2 threads, at most 500 rounds, patience 30 on weighted validation L2. One trial covers all six heads. Save six native text models. | leaves 7/15/31/63, minimum leaf rows 10/25/50/100, learning rate log 0.01–0.15, feature fraction 0.75/1, L2 0/0.1/1/10. First 31,25,0.05,1,1. |
| `mlp.py` · `MLPRouter` | Concatenate query vector and standardized features to width 784. Dense → LayerNorm → GELU → dropout for each hidden layer, then linear six-output head. | Widths (256,128,64), (128,64), (512,256,128). Start with (256,128,64). Shared neural settings below. |
| `attention.py` · `AttentionRouter` | Independent 768→d projections for query and products. Prepend query at position 0, add learned rank embeddings 0–40. Pre-norm transformer encoder blocks with batch-first multi-head self-attention, GELU feed-forward width 4d and residuals. Mask padded keys in every layer. Concatenate query output and masked product mean → linear d → GELU → dropout → six outputs. Never include padding in pooling. | d 64/128, heads 2/4, layers 1/2. First 64,4,1. Same neural settings below. |

- Neural trials use AdamW, learning rate log-uniform 0.0001–0.003, weight decay 0/0.0001/0.001/0.01 and dropout 0/0.1/0.2/0.3. First 0.001, 0.0001, 0.1. Shuffle training only, maximum 30 epochs, global gradient norm cap 1. Stop after four epochs with no lower validation loss. Keep earliest minimum. Store model weights as safetensors with JSON architecture.
- `masked_mse` averages squared error across each row's distinct positive heads, averages lists within group, then groups. Weight each row by inverse group multiplicity and inverse active head count for each applicable LightGBM regression. Ignore invalid heads even if their predictions change. Validate attention padding invariance and absence of cross-query mixing.
- Minimize validation group-mean masked MSE to choose the trial **within** each family. Prefer lower trial number on equality. For neural trials use Optuna MedianPruner on validation loss after five completed trials and five epochs. Trees use their per-head early stop. Retain loss curves per depth. Report MAE separately. Never choose between families on MSE.
- For the best neural configuration in each family repeat training with FP32 on the same seed, data order, epoch cap and early stopping. This is a precision check outside the search budget. Compare tuned validation NDCG for each preset against the corresponding FP32 model, holding penalties fixed. If loss exceeds 0.001 or AMP is nonfinite, retain the healthy FP32 checkpoint, retune its penalties and record the switch. Apply the same 0.001 rule to AMP inference against FP32 with frozen weights. Serving uses FP32 router inference. A broken reference stops that family. When the training runtime lacks AMP, train in FP32 and record the comparison as inapplicable.

### Decision logic and calibration

`choose_depth(predictions,n,lambda)` validates finite outputs, clips valid predictions to [−1,1], uses only canonical prefixes and sets zero gain at skip. For each valid action calculate penalty = λ × effective K / 40 and utility = predicted gain − penalty. Take the shallowest action within 0.000001 of maximum utility. Return requested, effective and a trace of canonical actions, predictions, penalties and utilities. Never look at actual gains at inference. A constant policy is a reportable outcome.

`tune_presets` tries λ = 0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20 per family. Mean validation loss against full must be ≤ 0.005 for Quality, 0.010 for Balanced, 0.030 for Performance. Among valid settings minimize mean pair count, then maximize NDCG, then choose smaller λ. If none qualifies, mark that preset experimental and retain highest relevance, then fewest pairs, then smallest λ for diagnostics only. Repeated depths or identical preset settings are legitimate.

`fit_baselines` evaluates all seven constants and a heuristic that skips when the first-to-tenth gap is ≥ threshold, otherwise reranks fully. Use the training gap's 10th, 25th, 50th, 75th and 90th percentiles with linear interpolation plus always and never skip. Select fixed depth and heuristic separately per preset with the same validation tolerance, then fewest pairs, higher quality, then shallower behavior (smaller K or lower threshold). Never select on the test sweep. The oracle is an offline upper bound only.

`validate` saves `selection.pending.json` with all nine mappings and validation metrics, simple comparator choices, mask support and the set of Balanced-eligible routers. Primary selection across families compares unrounded Balanced NDCG, highest first. Complete the end-to-end timing tie-break in P6. If no family qualifies, save diagnostics, flag no winner and block normal promotion. Preserve validation records even when another family wins.

**P4 exit.** Reopen all three studies with 30 slots each. Validate every selected checkpoint on held-out validation inputs. Test N=1,16,18,40, utility ties, all-negative gains, missing head, zero variance, padding and preset failure. No further tuning after validation selection.

## P5. Index and release bundles

Create `src/rerank/{index,release}.py`, `tests/{test_index,test_release}.py`. Implement `build_exact_index`, `top_candidates`, `assemble_bundle`, `check_bundle`, `activate` and `rollback`.

1. Stream valid US products in ordinal order, encoding missing shards only. Verify cached vectors against product text, ordinal, E5 and tokenizer digests, precision and token limits. Rebuild on mismatch. Memory-map FP32 shards. At 1,215,854 × 768 × 4 bytes the vector payload alone is about 3.48 GiB. Avoid a second full in-memory copy.
2. Build CPU FAISS IndexFlatIP files of at most 65,536 consecutive rows. Add from contiguous buffers, persist each index plus ordinal offset and map digest. Load each once if all fit the T13 budget, otherwise use a single-shard resident window in ascending order. Freeze and report the chosen residency policy. For attention retrieve selected product vectors by ordinal. Preserve the same work in live and validation paths.
3. Query each shard for min(41, shard size), merge by descending inner product and ascending product ID. When local positions 40 and 41 tie, expand that shard's search geometrically until strictly past the boundary or exhausted. Keep local top 40, then merge globally and keep 40. Exact ties use the stored UTF-8 ordering. Compare against brute-force vectors on small fixtures, including ties across shards. Reject missing or duplicate mappings, NaN, invalid dimensions or an empty catalog. A missing product is an integrity failure.
4. Assemble `bundles/<release_id>/` with `manifest.json`, `catalog.sqlite`, shard files, ordinal map, E5, scorer, selected router, preprocessing, presets, compatible revisions and license records. Use verified read-only references under the release root to avoid duplicate catalog copies. For evaluation generate separate manifests per router referencing identical immutable base artifacts. No grades, labels, training matrices, offline logits, benchmark-only switches or credentials in a live bundle.
5. Content ID is the first 24 hexadecimal characters of SHA-256 of the canonical dependency manifest excluding timestamps, paths outside the release, and the ID itself. Validate full digest, schema, required files, dimensions, unique IDs, tokenizer and mapping compatibility, seeds and frozen sample orders. Verify a known query before activation. Write `active.json` by same-volume atomic replacement, saving `previous.json` first. Pin the existing handle until each in-flight request drains. Failed validation leaves the prior bundle intact. Rollback verifies the prior bundle before switching. No admin HTTP endpoints.
6. Invalidate downstream artifacts by digest. Product content, text rules or E5 changes invalidate affected vectors and all dependent index, candidate, feature, outcome, model and report revisions. Scorer changes invalidate scores onward. Label or split changes invalidate eligibility, targets, fits and reports. Feature changes invalidate feature rows onward. Hardware, runtime and batch changes invalidate timing and require parity replay. If outputs drift, rebuild their dependents. Keep historical runs immutable. Unknown schemas require a clean build, never an in-place upgrade.

**P5 exit.** Confirm exact ranking on fixtures, real catalog count reconciliation and a fresh load without the training directory. Exercise bad hash, denied path, incompatible tokenizer, incomplete promotion and rollback. If capacity blocks the full index, preserve the judged study and clearly mark full-catalog evidence unavailable.


## P6. Live API and selection

Create `src/rerank/service/{app,schemas,engine,queue,trace,errors,reports}.py`, `src/rerank/eval/select_router.py`, `tests/{test_api,test_recovery,test_comparison,test_privacy}.py`. FastAPI runs as one Uvicorn process bound to `127.0.0.1:8000`. Use one model worker off the event loop and an asynchronous FIFO queue for four waiting jobs. Allow one comparison at a time. Disable request body/access logging, interactive docs, external analytics and remote model loading. Generate `contracts/openapi.json` locally from the app schema for TypeScript generation. No separate user accounts or writes.

### Transport

| Method and path | Input | Response |
|---|---|---|
| POST `/api/v1/search` | JSON query string field, optional `mode` = retrieval/full/adaptive and optional adaptive-only `preset` = quality/balanced/performance | `SearchResponse`, defaults adaptive and balanced |
| POST `/api/v1/compare` | JSON query string field and optional preset | `CompareResponse`, default balanced |
| GET `/api/v1/benchmarks` | No arguments | `{runs: RunSummary[]}` newest first by UTC, then ID. Empty list valid. |
| GET `/api/v1/benchmarks/{run_id}` | Exact ID on local reviewed report allowlist | Immutable `RunReport` or 404 |
| GET `/health/live` | None | 200 with `alive=true` when event loop works. No inference. |
| GET `/health/ready` | None | 200 if retrieval is ready, otherwise 503. Return `release_id, retrieval, adaptive, full, compare, catalog_scope`. Disable unavailable capabilities. |

Enforce 4,096-byte request limit before parsing, including streamed bodies. Require JSON UTF-8, reject duplicate keys, nonstandard numeric constants, invalid Unicode and extra fields. Only strings, no explicit null or coercion. Reject control characters before normalization, blank queries, no Unicode letter or digit, >256 normalized code points or >64 E5 tokens including prefix and special tokens. Never truncate a query. Check tokenizer compatibility during bundle tests with boundary strings. At runtime check the pair limit only when scoring. A valid skip must not invoke the scorer tokenizer. Return a field-level 422 if a query cannot fit its pair delimiters. The search and comparison bodies accept no raw weights, penalties, IDs, depth overrides or paths.

### Response types

Use strict schema version 1. Keys below are mandatory. A question mark denotes a nullable value, not an omitted key. Strings for IDs and enums, integers for counts, finite numbers for scores and times. Clamp tiny negative timing residuals to zero. Product fields render as plain text.

| Type | Fields |
|---|---|
| `Result` | `product_id, name, brand?, color?, description?, bullet_points?, original_rank, final_rank, similarity, reranker_logit?`. Logit null if unscored or discarded. |
| `Action` and `Decision` | Action = `requested_depth, effective_depth, predicted_gain, penalty, utility`. Decision = `source, requested_depth?, effective_depth?, applied_depth, lambda?, actions[]`. Source adaptive/fixed/fallback/empty. No predictions means empty array. |
| `Work` and `Timing` | `pairs_dispatched, pairs_scored, batch_count, pairs_avoided?`. Timing in ms = `queue, encode, retrieve, features, route, rerank, assemble, total`. Skipped stages zero. |
| `SearchResponse` | `source=live, request_id, release_id, mode, preset?, preset_state?, status, reason?, candidate_count, returned_count, results[], decision, work, timing_ms, versions`. Status ok/empty/degraded. Preset state validated/experimental, null on fixed modes. Versions contains `features, ranking, encoder, scorer, router` public revision IDs. |
| `CompareResponse` | `source=live, request_id, release_id, candidate_count, status, shared_work=true, pairs_dispatched, pairs_scored, wall_ms, columns[]`. Status ok/empty/partial. Columns in retrieval, adaptive, full order carry `mode, state, reason?, preset?, preset_state?, decision, results[], independent_pairs?`. State ok/empty/unavailable. No per-column timing. |
| `Error` | `request_id, code, message, retryable, field?, retry_after_ms?`. Safe text only. 429 also includes Retry-After seconds. Never echo inputs, stack traces or local paths. |

### Request processing and fault handling

1. `create_app` loads validated bundle and reviewed report manifest. `handle_search` starts a monotonic timer at ingress, assigns random UUID, pins bundle, validates and enqueues. Reject disallowed origins. Use the Vite same-origin proxy during development. Test the built app on loopback with the static-only server for recorded mode and FastAPI static mounting for live mode. Reject external hosts and writes. Parameterize SQLite lookups, allowlist report IDs, disallow path traversal and symlink escapes. Do not log raw live text, user IDs, embeddings, headers or request bodies.
2. `retrieve_once` encodes once, finds ordered candidates and resolves catalog rows. No filtering on low similarity. Preserve one immutable snapshot. At N=0 return 200 empty with null requested/effective depths, zero applied and counts, empty arrays and null avoided.
3. `run_policy` forces requested 0 for retrieval and 40 for full. Both bypass router features. For adaptive compute features exactly once, gather vectors only if needed, predict and record the chosen action before tokenizing any pair. `WorkLedger` counts real calls, including failed batches. On success applied = effective even if unchanged, avoided = N − dispatched. Return up to ten distinct rows. Sync GPU at timing boundaries. Total includes queue, validation and assembly. Measure serialized client wall time separately.
4. `compare` starts a fresh request, retrieves once, decides adaptive first, scores N in original order once and slices the completed prefix for adaptive. Actual pairs counted once. Independent pair figures are hypothetical 0, effective depth and N. A 20-of-40 comparison spends 40 pairs. If scoring fails, keep retrieval. Keep adaptive only for skip or a fully completed selected prefix. If routing fails, full may still succeed. Mark unavailable columns with no rows, null independent count and explicit reason. Never show three fallback copies.
5. `emit_trace` retains only ephemeral operational counts by mode, preset, decision, work, stage, failure, queue, timeout and memory. An internal offline benchmark hook captures candidate digest and ledger keyed by request ID, unavailable on public endpoints. Persist only approved offline traces by workload ID. Do not include human labels, NDCG or accuracy in live responses.

| Failure | Exact result |
|---|---|
| Invalid transport or field | 400 malformed JSON, 413 too large, 415 media type, 422 field violation e.g. `query_too_long`. Other codes are `invalid_json`, `body_too_large`, `unsupported_media` and `invalid_field`. |
| Access, lookup, method, queue | 403 `forbidden`, 404 `not_found`, 405 `method_not_allowed`, 429 `busy` with 1 s retry delay. No automatic retry. |
| Retrieval unavailable, corrupt mapping, invalid vector | 503 `retrieval_unavailable`, no rows. Mark unhealthy until a verified bundle is available. |
| Invalid adaptive prediction or feature | 200 degraded `router_unavailable`. Preserve adaptive mode and preset, return original order with null requested/effective depths, no actions, applied zero. |
| Scorer unavailable, invalid batch or soft rerank deadline | 200 degraded `reranker_unavailable`, `rerank_failed` or `rerank_timeout`. Preserve chosen depths if available, discard partial order, clear logits, applied zero. Preserve dispatched/completed counts. Avoided is null for all failures. |
| Deadline or cancellation | Search soft cutoff 12 s from ingress, total 15 s. Compare total 30 s with no further scheduling at deadline. Return 504 `deadline_exceeded` on total expiry. Cancel queued work and stop new batches after disconnect. Never replace a timed-out response later. |
| Other failure | 500 `internal_error` with request ID. Mark 429/503/504 retryable. Never expose exception details. |

### Finalize the validation winner

`select-router` runs private evaluation instances with one router per request and validation queries only. Measure the three Balanced configurations on identical hardware, full-catalog candidate snapshots and the single-client protocol in P8 using validation instead of test. Create the generic scheduler in `src/rerank/eval/replay.py` here and extend it to the frozen test workload in P8. Start each isolated candidate from the same base with explicit model identity. Use unrounded Balanced validation quality on judged lists first. Exact ties use lower end-to-end P95, then lower mean dispatched pairs, lower peak memory (GPU bytes on GPU, process RSS on CPU), smaller router artifact bytes, then alphabetical canonical router ID. No user-facing switch. If nothing passes, return a diagnostic verdict and do not promote a winner. The selected model serves all presets. Store evidence and immutable bundle reference in `selection.json`. `serve` with no approved winner exposes readiness and retrieval only outside isolated development tests.

**P6 exit.** Verify contract snapshots, degraded states, ledger reconciliation, queue and timeout injection, no grade dependency and local rollback. Keep the active local development bundle separate from final evaluation.

## P7. Recorded and live interface

Create `src/rerank/export.py`, `contracts/{recorded,report}.schema.json`, `tests/test_export.py`, `web/{package.json,tsconfig.json,vite.config.ts,index.html,playwright.config.ts}`. Use Vite, React, TypeScript strict mode, native fetch and CSS. No external fonts, analytics, CDN calls or hosted dependencies. Generate `web/src/api.generated.ts` from the committed OpenAPI schema and fail drift on rebuild. Generate static JSON schemas from Pydantic. Use a local Vite development proxy for `/api` and `/health` only. Production-style private testing mounts built files under the same loopback origin.

| `web/src/` files | Implementation |
|---|---|
| `main.tsx`, `App.tsx`, `state.ts`, `styles.css` | Hash navigation `#/recorded` default, `#/live`, `#/compare` and `#/benchmarks/<id>`. Keep query, pending request token, last successful snapshot, expanded product and pending/committed presets in tab memory only. |
| `client.ts`, `assets.ts`, `types.ts` | AbortController, monotonically increasing submission ID, stale response guard, readiness timeout 3 s, client timeouts 17 s search and 32 s compare. Validate release IDs, required fields and SHA-256 with Web Crypto before rendering static JSON. |
| `Recorded.tsx`, `Rankings.tsx`, `Product.tsx` | Persistent Recorded badge, example selector, date, judged source, M and N, router and preset selectors. Compare by ID with text rank movement. Expand source fields without resubmitting. Give distinct labels for outside top ten, missing and unavailable. |
| `Live.tsx`, `Decision.tsx`, `Compare.tsx` | Show Live badge and scope, readiness states, explicit search/compare, keyboard controls, measured work, source, stage timings, predicted gains, penalties and chosen utility. Label shared work. Never infer actual relevance. |
| `Benchmarks.tsx`, `MetricTable.tsx` | Run selector, candidate source, coverage, hardware, sample sizes, policy table, quality/work plot with accessible table, latency distributions, confidence intervals, gates and judged wins/losses. Explain normalized ranking quality in plain text. |
| `web/tests/{recorded,live,benchmarks,accessibility}.spec.ts` | Playwright Chromium at 360×800 and 1440×900. Exercise real loopback, isolated fixtures, blocked inference endpoints, keyboard-only operation and delayed or corrupt responses. |

`export_static` builds `static/<split>/<release_id>/manifest.json`, `examples/<id>.json`, `reports/<run_id>.json` and `reports/index.json`. Manifest includes schema, release, UTC, dataset, split, model IDs, catalog scope, default router, IDs, safe relative paths and digests. Only export a local reviewed allowlist. For private review select up to five largest Balanced wins and five largest losses versus retrieval, one skip and one representative of each observed depth, deduplicate by list ID and break ties by ID. Exclude items without a complete nine-way replay. If none qualifies, show an empty state and block recorded acceptance. Keep anonymized fixture data explicitly marked as fixtures. Never package weights, raw grade tables, secrets, Drive paths or arbitrary live queries.

Each example contains approved query text, source run, split, timestamp, member digest, original and effective counts, retrieval/full arrays and exactly nine adaptive entries keyed by router and preset. Store result rows, ranks, measured quality on judged lists, predicted action table, selected depth, independent pair counts, validation status, actual shared execution work, timing provenance and nullable measurements. Use offline replay, preserve unavailable values as null with reason. Do not attach full-catalog latency to a judged example. The UI fetches the manifest at /recorded/manifest.json. Mount the verified split-specific export at /recorded/ for local tests, using validation until the final export. Keep a prior verified release for rollback. A mismatched manifest blocks the release. A corrupt example disables only that example.

- On fresh load recorded assets and reports work without the API. Check readiness only on entering Live and manual retry. Show checking, ready, limited or unavailable. Offer retrieval explicitly if available alone. Never fall back silently to saved examples. A reconnect alone issues no query. A fresh matching live query always executes. No unapproved GitHub URL.
- Default Balanced, carry into Compare. Changes apply on the next explicit submission. Retain labels of existing results. Cancel superseded searches, keep input on failure, focus invalid fields and separate deliberate skip from fallback. Mark an experimental preset visibly. Warn if comparison used a newer release. Show timeouts, manual retry, partial and empty states. Preserve query across navigation without history parameters or disk storage.
- Highlight matching IDs on hover, focus and tap. On narrow screens use one column at a time with persistent summary. Use focus indicators, named controls, live status announcements and non-color movement cues. No invented commerce fields. Report failures remain visible while search works. Render strings as text. No raw HTML injection.

**P7 exit.** Test `npm ci`, `npm run typecheck`, `npm run build` and `npm run test:e2e` under `web/`. Define those scripts as TypeScript no-emit checking, Vite build and Playwright test. Verify that assets still work in a fresh browser with inference blocked, all nine selectors work and recorded browsing does not call the scorer.


## P8. Frozen evaluation

Extend `src/rerank/eval/replay.py` from P6. Create `src/rerank/eval/{freeze,quality,statistics,gates,report}.py`, `tests/{test_freeze,test_benchmark,test_statistics,test_report}.py`. Separate `evaluate`, `benchmark` and `report` commands so test judgments never enter the timing service. A private evaluation process can use benchmark-only forced actions through injected policy objects. The HTTP payload must never accept these overrides. Pin each instance to a single policy at dispatch. Use the same validation, serialization, feature, ledger and execution path for every policy.

### Freeze and budget check

`freeze_run` verifies G1–G6 readiness on development evidence, T4 counts, all model fingerprints, source and split hashes, preset mappings, timing device, two CPU threads, software, manifest checks, RNG state, report methods and exact comparator definitions. Store immutable `freeze.json` before opening test data. Block final execution without matching digests and a selected router. Derive test workload from sealed query IDs only after freezing. An already exposed test set cannot select another winner. A changed model after exposure requires an exploratory label. Rebuilding identical artifacts may replay the frozen protocol, never retune it.

The final timing schedule contains seven constants including retrieval and full, three preset-specific heuristic entries and nine router/preset entries. Evaluate each independently even if settings coincide. The oracle gets no timing entry. At 8,956 original test query IDs, 19 policies × 5 repeats × 8,956 gives **850,820** timed requests before warm-ups, subject to verified workload membership. This is a cost estimate, not a measured result. Use grouped aggregation below. The repeated calls run sequentially.

Use the first 64 eligible training groups for a timing rehearsal with real catalog, separate from final requests. Measure mean wall time per configuration. Project time as the sum of per-policy means × request count per policy plus warm-ups, checkpoint time and measured reload time. Save capacity and time estimates before starting validation timing or test replay. Rehearse the three Balanced configurations before P6 validation timing and the full 19 before the P8 timing run. If full evidence cannot be completed on free hardware, keep the judged results, mark missing claims unavailable and report the exact remaining blocks. Do not silently sample fewer test queries, purchase more compute or describe rehearsal data as final evidence.

### Quality, work and speed

1. `evaluate_quality` runs predictions without access to test grades, freezes outputs, then joins grades in the evaluator. Reconstruct all prefix outcomes for each eligible supplied list once, evaluate all policies plus oracle, preserve signs and alias masks. Group equally. Save `evaluation/{orders,outcomes,policies,slices}.parquet`. For each policy include mean NDCG@10, paired differences against retrieval and full, rates improved, unchanged, worsened and losing >0.05 against full, oracle gap and head-wise MAE on valid heads.
2. `make_schedule` includes all held-out query IDs with valid text, including those ineligible for quality. A malformed held-out query remains a recorded failure. Keep the same profile, query order and original candidates within each workload. For live queries compute candidate digests over unrounded ordered (ID, similarity) records through a private trace hook. Hash mismatch invalidates the comparison. Keep retrieval candidates in a private audit file to calculate recall of **known** Exact items at 40 only for full-catalog searches with at least one judged Exact. Report judged fraction, counts and limits. Never use missing judgments as negatives.
3. `time_requests` uses one same-host client, one frozen device, production-shaped API calls, loaded models and warmed index. Disable query, query-embedding, result and logit caches. Retain the offline product index. Measure cold startup separately. Warm each configuration with ten distinct development queries excluded from test. Shuffle groups once per repetition with seed 42 + repetition (0–4), preserve within-group list ID order, and divide into 128-list blocks. Rotate the 19-policy order by block plus repetition, reversing on odd blocks. Keep a single isolated model profile active at a time and warm after reload. Keep the shared read-only base catalog resident when swapping policy objects. Benchmark one policy per call, never use `compare`. Record client monotonic nanoseconds from dispatch through receipt of final response byte and synchronized stage durations. Include full overhead of feature extraction and vector gathering.
4. Save `timing/schedule.parquet`, `timing/blocks/<rep>-<block>-<policy>.parquet` and `timing/failures.parquet`. Key = run, policy, preset, list, repeat. Persist snapshot digest, device, cold/warm tag, work, batch count, prediction, depth, ledger, request status, fallback and client/stage times. Retry only incomplete infrastructure blocks after checking fingerprints. Retain every failed request. A timeout cannot be erased by retry. Never pool timings across hardware, precision, residency or batch profiles. When a block is interrupted retain attempt evidence and replay the full matched block for all policies under one verified profile.
5. Report actual dispatched and completed pairs, skip rate, mean and median effective depth, depth histogram, per-stage cost, peak memory, failed attempts and degraded responses. On matched successful calls, pair reduction = 1 − total adaptive dispatched / total comparator dispatched. Latency reduction = 1 − adaptive P95 / comparator P95. Zero denominator means relative reduction unavailable. Report absolute deltas too. Use nearest-rank percentiles at sorted index ceil(p × n), one-based, for P50, P95 and P99 plus arithmetic mean. Flag P99 descriptive below 1,000 observations. Report failures separately and invalidate a clean timing claim on degradation.
6. `paired_bootstrap` uses 2,000 seeded NumPy PCG64 draws with replacement over unique group IDs in sorted order within each cohort. Resample the same groups for matched policies. Preserve all member lists and repetitions in each sampled group. Count each group once for quality by its list mean. For work and time preserve measured request totals and distributions, repeating all observations according to group multiplicity. Recompute each statistic including P95 for each draw. Use linear 2.5th and 97.5th percentiles for 95% intervals. Compute one policy comparison at a time with bounded memory. Do not treat repeated timings as independent labels.
7. `make_slices` reports N ≤10, 11–20, 21–39 and 40 plus original M>40, digit presence, query word counts 1/2–3/4–6/7+, gap quartiles from training and applied depths. Mark <10 groups descriptive. Show five largest wins and losses versus full and versus retrieval when available, with retrieval features, actual grade order, selected action, movement and alternate order. If no examples exist, show the empty category. No selective reporting.

### Verdicts and exported evidence

`grade_gates` emits for each metric the comparison population, numerator, denominator, estimate, target, interval, verdict and reasons. Use `unavailable` for invalid or absent evidence, `missed` for a valid point estimate outside the target, `inconclusive` for a qualifying estimate without required interval support, `passed` when all conditions hold. For deterministic checks report pass/fail with the failed test IDs. Preserve the designated Balanced policy even if another preset wins.

| Gate | Claim and exact check |
|---|---|
| B1 | All T4 thresholds pass, no overlap, incomplete included grades or policy-specific exclusions. Otherwise withhold the primary quality claim. |
| B2 | On judged lists the lower 95% bound for adaptive minus full mean NDCG@10 is ≥ −0.010 for Balanced. Also report Quality ≥ −0.005 and Performance ≥ −0.030. |
| B3 | On matched independent catalog requests Balanced dispatches ≥25% fewer pairs than full and the lower savings bound is strictly positive. |
| B4 | Balanced single-client P95 drops ≥20% against full and the lower reduction bound is strictly positive. |
| B5 | All primary requests follow the intended policy with reconciled traces. Fail for any degraded, timed-out, missing or invalid primary observation. Keep deliberate fault injection separate. |
| B6 | For each validation-selected fixed and heuristic comparator, use absolute pairs saved (comparator minus adaptive) and Δquality (adaptive minus comparator). Pass if B2's applicable quality margin holds against that comparator and the lower bound for pairs saved is >0, or the lower bound for Δquality is >0 and mean pairs saved ≥0. Both comparators must pass. Use actual dispatched pairs in the matched timing workload for the cost comparison. Use the judged cohort for the quality condition. Report both populations separately. Also show reconstructed pair requirements on the judged cohort, clearly labeled. Do not infer measured runtime savings from replayed prefixes. |

`report` writes `reports/index.json` with `run_id, release_id, created_utc, split, designation, scope, hardware, counts, verdicts` for each complete run. `reports/<run_id>.json` adds configuration, model revisions, source digests, coverage, policy results, intervals, deployment status, slices, approved example IDs, failures, hypotheses and limitations. Add `reports/<run_id>.md` for a human-readable report. Keep raw tables private. Ensure scripted report regeneration from saved evidence requires no model calls. Mark descriptive outcomes as such. A simpler baseline that performs as well or better must be recommended over a learned router absent B6 evidence. B1–B5 cannot establish a joint full-catalog quality/speed claim. State what improved, what worsened and what remains unknown.

**P8 exit.** Immutable run with complete evidence or an explicit diagnostic-only state. Report stage failures even if unfavorable. No final success badge without appropriate gates.

## P9. Acceptance and handoff

### Test ownership

Run `.venv/bin/python -m pytest -q` from project root and `npm run test:e2e` from `web/`. `verify` consumes JUnit and Playwright JSON plus saved run evidence. Emit `checks/acceptance.json` keyed by IDs below, with fixture/run, source revision, command, timestamp, status, observed values, expected values and relative evidence files. Missing, skipped or wrong-profile evidence is never a pass. Synthetic checks verify behavior only. Real performance claims require P8.

| ID | Owning test and required assertion |
|---|---|
| A01 | `test_data.py` · duplicate, missing join, malformed query and conflicting grade produce deterministic counts and blocked promotion. |
| A02 | `test_data.py` · normalized variants stay in one group, one split, one metric weight. |
| A03 | `test_features.py` and `test_api.py` · remove labels and logits, verify byte-equivalent FP32 inputs and identical choices. |
| A04 | `test_index.py` · brute-force order, equal cutoff across shard boundaries and distinct same-name products. |
| A05 | `test_ranking.py` · spy on pair tokenizer and forward batches. Verify exact dispatch 0/3/5/10/15/20/40 and ten unique results. |
| A06 | `test_ranking.py` · at K=20 product 16 may enter, product 21 and the suffix cannot move. |
| A07 | `test_ranking.py` and `test_api.py` · N=0,1,3,5,7,10,15,16,18,37,40. Verify aliases, short results and empty-catalog readiness. |
| A08 | `test_metrics.py` · grades [1,2,0] yield 0.7967 ±0.0001, full improvement +0.2033. All-zero ideal is undefined. |
| A09 | `test_data.py` · missing grade excludes consistently. An unjudged live candidate remains valid. |
| A10 | `test_ranking.py` · reconstructed prefixes equal independent ordering, including ties and negative gains. Include P2 real-model evidence. |
| A11 | `test_policy.py` · PRD worked values at λ=0.04 select 20. Zero tie selects 0. Nonfinite output triggers fallback. |
| A12 | `test_release.py` · incompatible scorer or tokenizer cannot activate. Old requests and rollback still work. |
| A13 | `test_recovery.py` · fail after one batch or exceed deadline. Preserve counters, discard partial reorder or return 504. |
| A14 | `test_api.py` · wrong media, malformed/oversized/duplicate/empty/Unicode/punctuation and token boundaries. No inference for rejected input. |
| A15 | `test_recovery.py` · inject queue full, router failure and encoder failure. Verify 429, degraded and 503. No load test. |
| A16 | `test_comparison.py` · same IDs and orders. At 20 of 40, shared dispatch 40, independent requirements 0/20/40. No shared timing in benchmark. |
| A17 | `live.spec.ts` · abort stale results, navigate to absent and broken reports, preserve retry and query. |
| A18 | `test_privacy.py` and `live.spec.ts` · validate escaping, allowlists, browser storage, outbound calls, logs and safe errors. |
| A19 | `accessibility.spec.ts` · both viewports, keyboard navigation, details, focus, linked ranks and announced errors. |
| A20 | `test_report.py` · insufficient labels, failed full scoring and a better fixed policy change verdicts and recommendation. |
| A21 | `test_freeze.py` plus clean rebuild · matching IDs, actions and fixture rankings, drift report and new timing evidence. |
| A22 | `test_models.py` · padded values ignored, aliases once, same targets for all, separate model timing records. |
| A23 | `test_artifacts.py` · interrupt, restore, reject swapped encoder and scorer, repeat only incomplete or invalid units. |
| A24 | `test_api.py` and `live.spec.ts` · Balanced default, explicit presets carried to Compare, null/fixed misuse 422. |
| A25 | `test_selection.py` · identical presets allowed, losing setting experimental, no test-time winner swap. |
| A26 | `test_resources.py` · simulate exhausted free GPU and interrupted shard. Verify checkpoint integrity and no paid action. |
| A27 | `recorded.spec.ts` · clean browser, all inference blocked, recorded comparisons and reports still operate. |
| A28 | `recorded.spec.ts` · all nine combinations, persistent source and historical context, no inference fetch. |
| A29 | `live.spec.ts` · disconnect and reconnect preserve input. Only manual retry executes. |
| A30 | `test_export.py` and `benchmarks.spec.ts` · mismatched release rejected, missing value null and corrupt example isolated. |
| A31 | `test_metrics.py` · order all 48, cap scoring at 40, leave highest grade at 41 in ideal denominator, report M=48. |

Additional tests in `test_precision.py` cover 0.001 exactly, 0.0011 loss, improvement, nonfinite values and CPU fallback. `test_scorer_selection.py` covers T6/T8/T9 ordering. `test_selection.py` covers T7 ties. `test_statistics.py` covers duplicate groups, zero denominator, tied ranks and confidence boundaries. `test_benchmark.py` rejects shared work, mismatched candidates, contaminated timing and partial runs. Resource tests include thresholds just below and above both caps. Verify absence of test data in studies and rejected test access before freeze.

### Required evidence for completion

| Goal | Link from final private run manifest |
|---|---|
| G1 | Verified source and catalog, index map, readiness, real ordered results and A04 |
| G2 | Input parity, learned gain table, pre-score decision trace and A03/A11 |
| G3 | Independent dispatch ledger, actual zero-work skip, per-depth reconciliation and A05/A16 |
| G4 | Same-query rank movements, loss examples, separate timings, failure notices and A13/A20 |
| G5 | Locks, split and model digests, paired intervals, all six verdicts, clean rebuild and A21 |
| G6 | Verified static manifest, offline browser trace, nine comparisons and A27–A30 |

Package `README.md` with exact environment, input preparation, training, local serve, verification, report reproduction, limitations and recovery instructions. Add `docs/{data_card,model_card,runbook}.md`, `contracts/` and a sanitized example manifest containing no unapproved product data. Leave private run files, locks containing local credentials, model weights, generated sites and raw logs outside shared source. Keep ordinary dependency lockfiles in source. Tag no public release and create no remote repository.

The handoff must state separately which code paths pass, whether the experiment supports the learned policy, whether full evidence exists, and what is still deferred. Require every G evidence link, all 31 acceptance results, six recorded gate outcomes, all three strategies and presets, and both private delivery paths. P0 is in progress. This plan does not approve execution.


## Colab storage

Use **My Drive/adap rerank** for all project notebooks, source archives and check results. Mount the account containing the existing folder. The notebook preserves edited copies and saves new GitHub versions under notebooks/revisions. Open the saved Drive copy for interactive edits. Private inputs, checkpoints and model files live under private/inputs, private/runs and private/sources.
