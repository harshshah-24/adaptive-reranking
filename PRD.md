# Adaptive reranking for product search

**Product requirements document · v1.18 · 29 December 2026 · Six product decisions confirmed**

| Item | Definition |
|---|---|
| Product | An English product search website, a search API, a trained routing model and a reproducible comparison of ranking policies |
| Core question | Can we preserve the quality of reranking all available candidates (up to 40) while evaluating fewer pairs and returning results sooner? |
| Intended builder | One ML engineer working part time |
| Authorized scope | Requirements, implementation planning and supporting project records. Public GitHub source and project records are authorized. Phase 0 is authorized. Spending and demo hosting require separate approval. |
| Related records | [V1 implementation plan](implementation_plan_v1.md) · [Decision log](decision_log.md) · [Context handoff](context_handoff.md) · [Status](status_update.md) |

A shopper searches for **“round oak dining table for four”**. The engine finds up to 40 products using vector similarity. Before evaluating any product with the more expensive model, it estimates how much each reranking depth might improve the first ten results. It picks one depth, reorders just that prefix and returns the first ten products. A visitor can inspect the decision and compare the results against both fixed baselines.

**Ground truth is available only in the offline evaluation workflow.** A live request has a prediction of the potential improvement. Its actual search quality is unknown. The interface must make that distinction visible.

**Start here.** See the [six confirmed decisions](#152-confirmed-decisions), [worked example](#22-what-a-correct-decision-looks-like), [success criteria](#133-release-targets) and [remaining specifications](#154-remaining-specifications). The pilot verified label availability. Training, performance measurements and deployment are still ahead.

## Contents

1. [Scope and success](#1-scope-and-success)
2. [Users and journeys](#2-users-and-journeys)
3. [System boundaries](#3-system-boundaries)
4. [Catalog and judgments](#4-catalog-and-judgments)
5. [Retrieval and prefix reranking](#5-retrieval-and-prefix-reranking)
6. [Training targets and evaluation labels](#6-training-targets-and-evaluation-labels)
7. [Routing policy](#7-routing-policy)
8. [Serving and recovery](#8-serving-and-recovery)
9. [API contracts](#9-api-contracts)
10. [Website](#10-website)
11. [Storage and release contracts](#11-storage-and-release-contracts)
12. [Operating constraints](#12-operating-constraints)
13. [Benchmark and decision rules](#13-benchmark-and-decision-rules)
14. [Acceptance tests](#14-acceptance-tests)
15. [Delivery stages and decisions](#15-delivery-stages-and-decisions)
16. [Evidence and references](#16-evidence-and-references)

## 1. Scope and success

### 1.1 How to use this document

This document defines the approved product direction. D1–D6 are confirmed. Recommendations and unresolved technical settings are distinguished below. Implementation, external publication and spending are separate steps.

| Label | How to interpret it |
|---|---|
| **Required** | A contract the finished product must satisfy. Requirements throughout this document use “must” or direct instructions. |
| **Recommended** | A concrete engineering choice with a reason. Equivalent choices must preserve the contract. |
| **Assumption** | A planning estimate to check against the actual machine, dataset or workload. |
| **Pending settings** | A decision that could change scope, costs, data, evaluation or deployment. Section 15 records the proposal and its consequences. Details that depend on one of these choices describe the proposed configuration. |

The agreed core is a bi-encoder, a vector index, a lightweight trained router, a cross-encoder, a top-ten response, an API, an interactive site and a benchmark. The evaluation must include retrieval alone, always rerank up to 40 and adaptive reranking. Engineering quality, reproducibility and honest measurement take priority over algorithmic novelty.

### 1.2 Problem and goals

A fixed reranking budget spends the same effort on a very specific product lookup and an ambiguous request. More work can improve results, leave them unchanged or move the best item down. A router adds its own cost and can make the wrong decision. An engineer needs to see whether the combined system is worthwhile.

| ID | Required outcome | Evidence |
|---|---|---|
| G1 | Search a real, versioned product catalog and show useful product details. | Returned IDs resolve to the catalog and the first page has at most ten distinct results. |
| G2 | Predict whether to rerank and how far using information available at request time. | A trace records the chosen action before the first cross-encoder call. |
| G3 | Save real work whenever a smaller depth is selected. | The number of scored query–product pairs agrees with independent model-call instrumentation. |
| G4 | Show the effect on ranking, time and failures. | A comparison uses the same retrieved candidates. A separate benchmark measures independent requests. |
| G5 | Make any performance claim reproducible and falsifiable. | A frozen release, held-out report, raw per-query metrics, uncertainty intervals and documented limitations are available. |
| G6 | Keep the portfolio usable without inference. | A fresh browser with API access blocked loads saved searches, router comparisons and reports. |

**Completion and performance are separate verdicts.** A fully working system can show that a fixed policy wins. In that case, the report must recommend the simpler policy for that workload. Do not tune on the final test or hide the outcome.

### 1.3 Scope limits

**Included in v1** — a versioned English catalog, recorded interactive examples, optional live connectivity, offline indexing, pretrained encoders, router training, evaluation, read-only serving, inspection, comparison and reports. A file-backed vector index satisfies the vector database requirement. Only the router needs supervised training.

T14 · V1 focuses on reranking. Compare retrieval alone, adaptive reranking and full reranking on the same queries. Report NDCG@10, pairs scored and single-client latency. Load testing is optional for V2.

**Excluded from v1** — checkout, accounts, personalization, live inventory, scraping, price or delivery guarantees, sponsored results, image search, generative answers, continuous retraining, feedback collection, load-dependent routing and a distributed cluster. Product attributes in prose are relevance signals. A query such as “under $100” cannot enforce a price filter without verified structured prices. The site must disclose this limitation.

**Out of scope for claims** — production traffic, business uplift, Flipkart data or internal systems, customer satisfaction and large-catalog scale. No private employer information is required. The project is an independent engineering demonstration.

## 2. Users and journeys

| User | Need | Successful journey |
|---|---|---|
| Visitor | Find products without understanding ML. | Enter a query, scan ranked names and attributes, inspect a product and return to the same results. |
| Technical reviewer | Understand exactly what work was avoided and where ranking changes. | Open the decision panel, compare the three rankings and follow one product across them. |
| ML engineer | Decide if training the router was worthwhile. | Open a benchmark release, verify scope and baselines, inspect wins and regressions and reproduce the report. |
| Local operator | Replace the catalog or model safely. | Build and validate a compatible release offline, activate it, check readiness and return to the prior release if needed. |

### 2.1 Live search flow

1. Open the search page. Show the catalog domain, example queries drawn from the active catalog and a short description of adaptive mode.
2. Enter a query in Live search. Explicit submission starts one adaptive search. Do not run inference for every keystroke.
3. Validate the input, retrieve once, calculate features, choose the depth and execute the selected prefix.
4. Show the first ten results, actual scored pair count and elapsed server time. Disclose any fallback beside the results.
5. Expand a product to inspect its source fields and original position. Return without rerunning search.
6. Open the decision panel for predicted gains and actual work. Comparison is a separate, deliberate action because it incurs additional computation.

### 2.2 What a correct decision looks like

Illustration for 40 candidates and λ = 0.04. The predictions are absolute changes in NDCG@10. The worked penalty is an example, independent of the final validation choice.

| Requested depth | Predicted gain over retrieval | Penalty | Predicted utility |
|---:|---:|---:|---:|
| 0 | 0.000 | 0.000 | 0.000 |
| 3 | 0.007 | 0.003 | 0.004 |
| 5 | 0.012 | 0.005 | 0.007 |
| 10 | 0.028 | 0.010 | 0.018 |
| 15 | 0.037 | 0.015 | 0.022 |
| 20 | 0.044 | 0.020 | **0.024** |
| 40 | 0.048 | 0.040 | 0.008 |

Depth 20 wins. The item at position 16 can move into the first ten. Position 21 stays put. The system avoids 20 of 40 pair evaluations. Actual latency savings and live relevance remain unknown. Depths 3, 5 and 10 can improve NDCG@10 by changing the order even when the same ten products stay on screen.

### 2.3 Comparison and reporting flows

- **Compare this query.** Start a fresh, internally consistent comparison. Show retrieval, adaptive and full results side by side. Align products by ID, report rank movement and identify the selected depth. Allow another search without losing the entered text. If the release changed, explain that the comparison uses a newer release.
- **Inspect a benchmark.** Open the latest complete report or a specific immutable run. Show dataset, split, sample counts, hardware, versions, metrics, confidence intervals and failure cases before any claim of success. Allow drill-down into approved, judged examples.
- **Recover.** If reranking is unavailable, provide the original ranking with a clear warning. If retrieval itself fails, display an error and preserve the query. Never present a stale list under a new query heading.

### 2.4 Recorded demo and live handoff

1. Offer **Recorded demo**, **Live search**, **Benchmarks** and a link to the approved GitHub source. Recorded examples and reports load directly from the website without waiting for the inference server.
2. Pick a curated query, router and preset. Default to the release-selected router and Balanced. Show retrieval, adaptive and full orders side by side. Support all nine router–preset combinations on the same candidate list without inference.
3. Show a persistent **Recorded** badge, run date, candidate source and size. Distinguish historical model timings from page load time. Display measured relevance only on judged examples. Label shared work and leave unavailable metrics blank with an explanation.
4. Live search accepts arbitrary valid queries when available. Use the deployed router only. Even when text matches a saved example, run inference. Label results **Live** and show degradation warnings when relevant.
5. If live search fails, keep the input in tab memory and offer Retry or Browse recorded examples. Never substitute a recorded ranking silently. Reconnection must not resubmit a query or replace the current view.

## 3. System boundaries

### 3.1 Architecture

The two workflows share a versioned ranking contract. Only the offline evaluator receives human judgments.

```text
OFFLINE
Catalog snapshot ──► validated products ──► product encoder ──► vector index
Training queries ──► query encoder ──► retrieval ──► candidate features
                                        │
                                        └──► score frozen pairs once
                                                │
Judgments ───────────────────────────────► evaluate each ordered prefix
                                                │
Features + training gains ──► fit router ──► validation ──► frozen release
Held-out queries + judgments ────────────────────────────► final report

RECORDED
Completed runs ──► sanitized release files ──► static demo and reports

LIVE
Website ──► Search API ──► validate ──► encode ──► retrieve up to 40
                                                        │
                           measure ordered scores ◄─────┘
                                      │
                       router or fixed baseline
                           │                │
                        skip           score prefix
                           │                │
                           └──────► combine ranking ──► top ten + trace
```

### 3.2 Responsibilities and contracts

| Component | Consumes | Produces and owns |
|---|---|---|
| Data preparation | Pinned catalog, queries and relevance files | Canonical records, split assignments, audit counts, checksums and quarantine reasons |
| Model and index builder | Product text, embedding specification | Normalized product vectors, ID mapping, index and search metadata |
| Retrieval engine | Validated query and pinned bundle | Ordered candidate IDs, finite similarities and original ranks |
| Reranker | One query and the selected product prefix | One finite relevance score per selected product, or an explicit failure |
| Feature extractor | Query text and original candidate information | A fixed-order numeric vector, identical offline and online |
| Offline evaluator | Per-depth rankings and judgments | Label coverage, metric values, gain targets, exclusions and comparisons |
| Trainer and selector | Training examples, validation data and policy settings | Fitted router, preset penalties, baseline choices and training record |
| Serving process | Compatible release and request | Policy choice, executed ranking, timing, counters and response |
| Website | Search, comparison and report responses | Visitor-facing results, explanation, comparisons and error states |
| Benchmark runner | Frozen release, held-out requests and hardware profile | Independent measurements, paired statistics and a versioned verdict |

**Hybrid deployment.** The frontend and reviewed data files form a self-contained release. FastAPI serves live requests separately. Start with a single inference process and a read-only model and index bundle. Live inference must work without judgments. Static browsing must work without FastAPI, Colab, Drive or model weights. The full pipeline must remain runnable locally on compatible hardware and deployable independently of the website.

## 4. Catalog and judgments

### 4.1 Dataset decision — D1 confirmed

**Product v1 · Option B.** Use [Amazon ESCI](https://github.com/amazon-science/esci-data) across shopping categories. Choose among depths 0, 3, 5, 10, 15, 20 and 40. Return at most ten products. The user prioritized having more independent queries for training over preserving the original depth of 500. Wayfair WANDS is no longer the proposed catalog.

**English ranking profile under D2.** Start with English US Task 1 (query–product ranking, `small_version = 1`). Amazon reports 29,844 distinct queries and 601,354 judgments here, averaging 20.15 items per query. The larger multilingual dataset counts cited in early discussions do not describe this subset. Verify actual lengths, labels and split overlap before training.

**V2 direction · Option C.** Keep ESCI and explore supplemental AI-generated judgments for larger retrieved lists. This is a future extension only. Keep generated labels separate from human grades, record model and prompt versions, validate agreement on human-rated examples and reserve independent human labels for the final quality claim. The label provider, cost and review criteria remain undecided. Section 7.2 defines the v2 routing depths. No label generation is part of v1.

**Invariant across policies.** Within a benchmark all methods start with exactly the same candidates in the same vector order. Section 6.1 distinguishes ranking supplied lists from searching a complete catalog. Never let the live router consult the labeled lists or grades.

### 4.2 Source and normalization contract

For ESCI, record file revisions, checksums, license notice, input counts, parser version and chosen subset. Verify the product join on product ID and locale. Investigate any discrepancies before publishing a new snapshot.

| Source | Canonical fields | Rules |
|---|---|---|
| Product file | Locale, product ID, title, brand, color, bullet points, description | Treat (locale, product ID) as the catalog key. Title is the display name. Other descriptive fields may be null. |
| Example file | Example ID, query ID, query text, locale, product ID, split, subset flags | Separate the supplied candidate IDs from grades. Keep source split information out of live features. |
| Judgment from example file | Query ID, locale, product ID, ESCI label, provenance | Exact, Substitute, Complement or Irrelevant. An absent row is unknown. Reject unknown label codes. |
| Optional sources | Query ID, source | Use for offline analysis only. No live dependency. |

- Decode with the pinned source format. Validate quoted delimiters and embedded line breaks. Normalize Unicode to NFKC, trim ends and collapse whitespace. Case-fold only for duplicate grouping and lexical features. Preserve digits, negation, units and model identifiers.
- Reject missing IDs and unusable names or queries. Collapse byte-equivalent duplicates with counts. Quarantine conflicting values for the same key and unresolved foreign keys. A release fails if rejected records affect an evaluated query, ranked item or required join. Resolve or explicitly revise the data profile and record exclusions.
- Keep products with different IDs distinct, even if their names match. Do not invent missing prices, stock, images, brands or ratings. Serve product fields as sanitized plain text.
- Verify rights and attribution for the exact snapshot, model weights and displayed fields before any public release. External product URLs, images and reviews are unnecessary.

### 4.3 Split and leakage controls

**T3 · 75/25 development split confirmed.** Retain the official test split for final evaluation. Group by locale and normalized, case-folded query. Keep test groups out of training and validation, removing matching development groups and recording counts. Assign 75% of the remaining official training groups to training, rounding down, and the rest to validation. Use stable seeded digest order with seed 42. Freeze assignments before tuning. Audit near-duplicates and conflicting labels. Keep supplied lists separate for different query IDs, average within a duplicate group and assign equal total weight to each group.

Each unique query group contributes once to aggregate metrics. The catalog is shared across splits, as it would be at deployment. The primary question concerns new queries against known products. A claim about unseen products needs another experiment.

- Fit model parameters and feature transformations on training only. Use validation to select preset penalties, the comparator configurations and any operating threshold. Freeze them before test.
- Hold test grades, quality results and examples outside development. A separate final evaluation step may read them. A coverage-only check may return counts to the operator without revealing test grades or per-query outcomes. Test-only failures become findings for this release. A subsequent revision evaluated on the same exposed set must be labelled exploratory.
- Disallow query IDs, split indicators, human judgments, grade-derived catalog statistics, downstream model outputs and post-ranking features from the live feature schema. A test must verify feature parity with the labels and cross-encoder disconnected.
- Record counts before and after grouping, coverage checks and exclusions for every split. Include the share of queries containing digits and the distribution of query lengths to expose obvious split imbalance.

## 5. Retrieval and prefix reranking

### 5.1 Confirmed model profile — D3

| Stage | Proposed choice | Contract and reason |
|---|---|---|
| Bi-encoder | [intfloat/e5-base-v2](https://huggingface.co/intfloat/e5-base-v2) | English, 768 dimensions, attention-mask mean pooling, L2 normalization. Use the documented query and passage prefixes. Keep weights frozen throughout v1. |
| Vector index | [FAISS IndexFlatIP](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) | Exact inner product on normalized vectors gives cosine ranking. This avoids approximate search errors in the first benchmark. |
| Primary cross-encoder candidate | [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base) | Use frozen pair scores in descending order. Validate on ESCI before choosing the deployed scorer. |
| Lightweight cross-encoder | [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | Frozen comparison on identical ordered lists. Track raw logits separately for each scorer. |
| Routing candidates | LightGBM, custom MLP and custom attention router | Train all three independently. Release one selected router. See section 7. |

T11 · Option C confirmed. Use PyTorch AMP (FP16/FP32) for E5 and cross-encoder inference and for MLP and attention router training. Fall back automatically to FP32 when GPU AMP is unavailable. Keep embedding normalization and FAISS in FP32, LightGBM at native precision and evaluation metrics in FP64.

Compare against an FP32 reference on matched development queries before benchmarking. Record NDCG@10 changes, ranking differences and nonfinite outputs. On matched development queries allow at most 0.001 mean NDCG@10 loss relative to FP32. If mixed precision exceeds this limit, fall back to FP32 for the affected path and repeat the comparison. Log the effective precision and any fallback. Treat a precision change as a new profile and revalidate dependent artifacts before reuse.

Pin immutable model and tokenizer revisions, runtime versions, precision, pooling, device, token caps, formatting rules and numerical tolerance. Changing a representation invalidates all dependent artifacts in section 11. Neither a cosine similarity nor a cross-encoder logit is a probability of relevance.

### 5.2 Input and index invariants

1. Construct the product passage in the order title, brand, color, bullet points and description. Omit empty fields. Join with a single newline. Keep the full original display fields separately.
2. T10 · Option B confirmed. Cap E5 queries at 64 tokens, E5 products at 192 tokens and each cross-encoder query–product pair at 256 tokens, including applicable prefixes and special tokens. For E5, prepend `passage: ` to each product and `query: ` to the normalized search string. Truncate only the product tail. Reject overlong queries. Record product truncation rates separately for E5 and each cross-encoder.
3. The cross-encoder receives the unprefixed normalized query and unprefixed passage as a text pair. Apply the 256-token limit using the scorer’s own tokenizer on the original fields. Truncate only the product tail. Reject a query that cannot fit with pair delimiters. Record product truncation rates.
4. Encode products offline in evaluation mode. Verify a finite, nonzero vector of the declared dimension for every index row. Normalize vectors, check norms within 0.0001 of one and require a one-to-one mapping between row and catalog ID. Reject missing vectors, duplicate IDs, nonfinite scores and mismatched revisions.
5. Use the active query encoder and index to obtain the highest scoring distinct products. For live retrieval, **N** is the smaller of 40 and the number of available catalog products. For supplied lists, sort by the same vector score with grades hidden. Under the approved overflow rule in section 6.1, N is the smaller of 40 and the original length. Preserve the original length for reporting. Break equal scores by ascending product ID in UTF-8 byte order, including ties at the cutoff. Exact retrieval must resolve boundary ties consistently. A supplied list shorter than 40 is valid. Never fill it with other products.
6. Preserve the original ordered list, scores and one-based ranks through the request. A missing catalog row is an integrity error. Low absolute similarity alone does not justify declaring that there are no results.

### 5.3 Exact meaning of a depth

**Required action set** — 0, 3, 5, 10, 15, 20 and 40. A fixed action of 40 means all retrieved candidates. Given a requested action K, its effective depth is the smaller of K and N.

| Case | Required result |
|---|---|
| K = 0 | Return the original order. No cross-encoder tokenization, batching or inference. |
| K > 0 | Score exactly the effective prefix in batches. Sort this prefix by decreasing cross-encoder score. For equal logits, preserve original retrieval order. |
| Remaining candidates | Append the untouched suffix in its original order. Never compare a raw logit with a vector similarity. Never insert a new product. |
| Several actions reduce to the same effective depth | The adaptive policy considers the smallest requested action for each distinct effective prefix. The explicit full baseline still records requested 40. |
| N between 1 and 9 | Return all N products. Apply the same rules and report the effective depth. |
| Empty catalog | Fail readiness. A valid retrieval response with no eligible items returns an empty result and skips routing and reranking. |
| Invalid or partial score batch | Discard the entire attempted rerank, follow the failure contract and retain actual work counters. |

Return the first min(10, N) products of the final order. Record each returned product's original rank and its final rank. A positive original rank minus final rank indicates a move up. An item outside the original first ten may move into view.

**Training optimization.** With a frozen, independently scored pair model, score all N candidates once per offline query and reuse those pair scores to reconstruct each prefix. First slice the original retrieval list, then sort that prefix. Taking the top K of the fully reranked list would leak information that was unavailable at depth K. Prove equivalence against separate prefix runs, including tie handling. This reuse is forbidden for independent timing measurements and live adaptive requests.

## 6. Training targets and evaluation labels

### 6.1 What must be judged — D2 Option A

**Option A selected.** Amazon supplies ratings for a short list per query. A live vector search can find different products with no human rating for that query. Keep these two uses separate.

1. **Required primary quality benchmark.** Take a supplied English Task 1 candidate list. Hide the grades, rank those items by bi-encoder similarity, reconstruct the seven requested prefixes and then reveal the grades to the evaluator. Accept only lists with valid product joins, complete human grades and positive IDCG. Label the result “ESCI supplied-list NDCG@10”. This tests ranking given candidates. It cannot establish the quality of full-catalog retrieval.
2. **Live search and speed benchmark.** Retrieve up to 40 items from the full active English catalog for each query. Measure independent request latency, work and failures. Never restrict retrieval to items known to have grades. Record candidate counts and similarity distributions in both workflows to expose differences in router inputs.
3. **Pilot evidence, 29 Dec 2026.** [1,000 sampled US training lists](pilot/supplied_summary.json) had complete human labels and positive IDCG. 743 had exactly 16 products. Only 177 had more than 20. Contrary to the advertised 40-product limit, 16 sampled query IDs had 41–98 distinct products. **T1 · Option C confirmed.** Keep every eligible oversized list. Rank all products by bi-encoder similarity without grades. Only the first 40 are eligible for reranking. Compute IDCG@10 from the entire original judged list for every policy. Report these lists separately. The full-catalog coverage pilot stopped during indexing, so no end-to-end quality estimate exists.
4. **Short lists.** Retain all valid lengths. For N = 18 the actions become 0, 3, 5, 10, 15, 18 and 18. Evaluate the shared prefix once, count the query once per policy and report how often each depth was actually distinct. Report N ≤ 10, 11–20, 21–39 and 40 separately. A 40-only subset can diagnose performance at full depth but cannot stand in for shorter lists.
5. **Deferred alternative.** If the priority is a full-catalog claim, first verify human labels for every product displayed across all seven full-catalog rankings and require a common positive IDCG. Report coverage separately. This can discard many queries and bias the sample. Adding AI labels belongs to v2.

**T4 · Option C confirmed.** Require at least 95% eligible query groups in each split and at least 5,000 eligible training groups, 1,000 validation groups and 1,000 test groups. Divide the eligible group count by the group count assigned to that split before eligibility exclusions. Check the unrounded fraction. Report valid, missing and zero-IDCG counts by split. Report the number of groups with N > 20 separately to establish support for the deepest action. A failed gate limits the report to diagnostics. Never change the inclusion rule after inspecting test outcomes.

### 6.2 Quality definition

**T2 · Option B confirmed.** Exact, Substitute, Complement and Irrelevant have grades 3, 2, 1 and 0. Apply `2^grade − 1` once to obtain gains of 7, 3, 1 and 0. Use this project metric for router targets and all NDCG@10 comparisons. It is distinct from the official Amazon leaderboard metric.

Use the first ten positions, or all available positions when there are fewer than ten.

- **DCG@10** is the sum of `(2^grade − 1) / log2(position + 1)` over displayed products.
- **IDCG@10** is the same sum after sorting all known judged products in the evaluation pool for that query by decreasing grade and taking the first ten.
- **NDCG@10** is DCG divided by IDCG. With zero IDCG, record an undefined metric and the exclusion reason. Do not replace undefined quality with zero or one.
- **Gain at K** is NDCG@10 at K minus NDCG@10 at zero. Keep negative gains. A change from 0.75 to 0.80 is +0.05, or five percentage points.
- **Pair savings** for a successful single request are N minus the number of pairs scored, relative to full reranking. Latency has a separate measurement.

**Worked test fixture.** Suppose the only three known items have grades Complement, Substitute and Irrelevant in retrieval order. DCG is 1 + 3 / log2(3), about 2.8928. Ideal DCG is 3 + 1 / log2(3), about 3.6309. Retrieval scores about 0.7967. If a full rerank puts Substitute first, Complement second and Irrelevant last, its NDCG is 1 and the training gain is about +0.2033. These numbers illustrate the metric and are not experimental results.

### 6.3 Training records and viability checks

- Store one feature row per query list and one target per distinct effective prefix. Retain a mapping from all seven requested actions to the corresponding outcomes. Mark repeated prefixes as aliases. Supervise each output only where it represents a distinct action. For N = 18 use the depth-20 output for the 18-item prefix and omit the depth-40 duplicate. Require training support for each deployed action or report a model-readiness failure.
- For diagnosis, record the smallest depth achieving the best measured NDCG for that query. It is an oracle that has seen labels. It is never a live input or a deployable baseline.
- Before committing to a long training run, inspect the training split's gain distribution, fraction harmed by full reranking, distribution of best depths, missing-label burden and the best possible improvement over each fixed depth. If reranking rarely helps, report that finding and revisit the model or domain with approval.
- Keep negative examples where the cross-encoder makes a ranking worse. Relevance labels describe products. Gain labels describe the value of running a specific model on a specific retrieved list. Changing either model can change the targets.

## 7. Routing policy

### 7.1 Live feature contract

**Required behavior.** All inputs exist after retrieval and before any cross-encoder work. Offline and online paths must use the same transformations and field order. Every feature is finite. Use the following 16 features for ESCI under D3.

| Family | Features | Exact behavior |
|---|---|---|
| Query form | Character count, word count, fraction of words containing a digit, negation flag | Count normalized Unicode code points. Split case-folded text on whitespace. For the flag, strip edge punctuation and match whole words “no”, “not”, “without” or “except”. Use zero for empty fractions. |
| Retrieved similarities | N, first score, mean, population standard deviation, highest minus scores at positions 2, 5, 10, 20 and 40 | If a rank exceeds N use the last available score. Use the unrounded similarity values. A singleton has zero dispersion and gaps. |
| Lexical match | Fraction of query terms present in the first title and mean fraction across the first ten titles | Use sets of distinct case-folded letter-or-digit runs. Divide intersection size by query set size. A missing set gives zero. |
| Product concentration | Share of the first ten items in the most frequent brand | Divide the largest nonempty brand count by the number inspected. Missing brands count only in the denominator. |

This gives 16 numeric inputs for LightGBM. The MLP also receives the 768-dimensional query embedding. The attention model uses the query and retrieved product vectors in original rank order. All vectors must come from the same frozen E5-base-v2 revision. A large score gap alone cannot prove correctness.

### 7.2 Gain model and choice rule

**Confirmed D3.** Compare both frozen scorers on identical development lists. Measure relevance, pair latency, memory and how often full scoring hurts. Freeze one scorer before training the three v1 routers. Keep signed gains, pair scores and checkpoints keyed by scorer revision. Changing scorers requires recomputing targets and retraining the routers.

**T6 · Cross-encoder selection confirmed.** V1 (Option B) keeps seven actions. If the absolute gap in mean validation NDCG@10 is at most 0.005, choose the faster cross-encoder. Otherwise choose the higher-quality one. Compare full reranking on identical eligible validation lists using unrounded scores and matched timing conditions on the same hardware. Record both scores, the gap, timing evidence and the decision. A gap of 0.005 uses speed, while 0.0051 uses quality.

**T8 · Option B confirmed.** When the validation NDCG@10 gap is at most 0.005, choose the cross-encoder with lower P95 full-reranking latency per query. Compare unrounded nearest-rank P95 values on the same validation lists and hardware. Report mean, P50, P95 and P99 in the benchmark and dashboard. Measure this stage separately from end-to-end latency.

**T9 · Tie-break order confirmed.** Compare unrounded values. Within the 0.005 tolerance, prefer lower cross-encoder P95, then higher NDCG@10, lower peak GPU memory and smaller model size. For eligible Balanced routers, prefer higher NDCG@10, then lower end-to-end P95, fewer pairs per query on average, lower peak memory and smaller model size. Break any remaining tie alphabetically by model name. Use identical validation queries and hardware. Record the first criterion that separates the candidates. Above the 0.005 gap, higher cross-encoder quality wins directly.

**Future scope.** V2 (Option C) lets the router choose among 13 actions per query. Skip once or use either BGE or MiniLM at depth 3, 5, 10, 15, 20 or 40. Keep targets separate for each scorer and depth. All other routing, API and acceptance requirements here apply to v1.

| Router | Inputs and training | Output |
|---|---|---|
| LightGBM | Fit six small boosted regressors on the 16 numeric features. | One signed gain per positive depth. |
| Custom PyTorch MLP | Concatenate the 768 query coordinates with 16 features. Train from scratch. Initial hidden widths are 256, 128 and 64. | Six signed gains from one forward pass. |
| Custom PyTorch attention router | Project the query and ordered product embeddings to a smaller width, include rank information, apply multi-head attention, pool the valid representations and pass through a feed-forward head. Mask padding in attention and pooling. | Six signed gains from one forward pass. Include vector gathering in the timing. |

Use depth order 3, 5, 10, 15, 20, 40. Zero has a constant gain of zero. Train only on distinct prefixes per query, omitting aliases from tree training and masking them in neural losses and selection. Normalize neural loss over valid depths per example and weight query groups equally. Save preprocessing, seeds and revision identifiers.

**T5 · Option B confirmed.** Budget 30 Optuna trials per router (90 total) across LightGBM, the custom MLP and the attention router. Each trial tests one router configuration. Use the same validation queries across routers and stop unpromising runs early. Reuse compatible cached features, embeddings and targets for the frozen scorer. Track settings, progress, metrics and artifacts in MLflow. Resume verified checkpoints across Colab sessions as described in section 12. Never choose a winner using the test set. Apply section 7.2 to each candidate independently. Only the selected router runs on a live request.

1. Compute features once. Predict the gain over retrieval for each distinct positive prefix using the smallest corresponding requested action. Set predicted gain at zero to exactly zero. Clip finite predictions to the mathematically possible range [−1, 1]. Flag invalid or missing predictions as routing failure.
2. For each distinct action, calculate **utility = predicted gain − λ × effective depth / 40**. The penalty λ is the quality cost the policy assigns to 40 pair evaluations. Pair count approximates work and does not measure milliseconds.
3. Choose the highest utility. Treat utilities within 0.000001 of the maximum as tied and choose the shallower action. This also handles all-negative gains. Make one routing decision per request.
4. Store the selected depth and estimated gains and penalties in the trace. Only the selected prefix can enter the live cross-encoder. The visitor may see the predicted trade-off, never an asserted live NDCG.
5. Log the actual pairs evaluated, including work discarded during failures. A router that always chooses a single depth is a valid observed outcome. It provides no evidence of an adaptive benefit.

### 7.3 Operating modes — D4 confirmed

All three user-facing modes are presets of the adaptive strategy. Balanced is the default for a new session and the primary benchmark. They share the same seven allowed depths and selected router. A preset changes the penalty applied to work. It never forces a particular depth.

| Preset | API value | Maximum target loss in mean NDCG@10 relative to full |
|---|---|---:|
| Quality | `quality` | 0.005 (0.5 percentage points) |
| Balanced | `balanced` | 0.010 (1 percentage point) |
| Performance | `performance` | 0.030 (3 percentage points) |

These are absolute differences in averages on the judged cohort. Individual queries may lose more. Presets may legitimately choose the same depth or penalty.

**Preset tuning within each router.** For each router evaluate λ values 0, 0.005, 0.01, 0.02, 0.05, 0.10 and 0.20 on validation. For each preset retain settings that meet its mean quality tolerance. Minimize mean dispatched pairs, then prefer higher mean quality and smaller λ. Freeze each mapping and evidence before final testing. Measure actual latency separately.

**T7 · Option A confirmed.** In Balanced mode, select the eligible router with the highest unrounded mean validation NDCG@10. Compare the three tuned routers on identical validation groups. Eligibility requires mean loss against full reranking of at most 0.010. If none qualify, report diagnostic results only. Freeze the winner before final testing. Report latency and pair savings against the unchanged release targets. A faster router cannot displace a higher-quality eligible router. Apply T9 to exact ties.

If no setting qualifies for a preset, mark it experimental. For diagnostics select the setting with the highest validation quality, then fewest pairs and smallest λ. Show the failed gate for that preset in the API, website and report. Never substitute a different preset silently. Live visitors can select a preset only. Recorded router selection reads saved outputs and cannot change the deployed model.

## 8. Serving and recovery

### 8.1 Request lifecycle

Each accepted request pins one release until completion. Record a request ID and a monotonic start time, validate, enter a bounded queue, encode, retrieve, select the policy, optionally rerank, assemble results and finish. Count queue time in server latency. Synchronize accelerator work at measurement boundaries. Separate client network time from server processing.

| Requested mode | Decision | Work |
|---|---|---|
| `retrieval` | Force depth 0 | Encode and retrieve. Skip feature extraction, router and reranker. |
| `full` | Force depth 40 | Encode, retrieve and score all N pairs. Skip the router. |
| `adaptive` | Use the released model and selected preset penalty | Encode, retrieve, compute features, predict gains and score exactly the selected prefix. |

**Distinct depth fields** — `requested_depth` holds the policy action, `effective_depth` holds the clamped intended count, `applied_depth` holds the number of products actually reordered by a successful prefix operation and `pairs_scored` counts completed pair scores. A successful operation counts as applied even if the sorted order happens to stay the same. If routing cannot run, the first two fields are null. If reranking fails, applied depth is zero even when completed batches consumed work. Track dispatched pairs separately so a failed batch stays visible.

### 8.2 Failure policy

| Condition | Required behavior |
|---|---|
| No ready index, failed encoder, inconsistent catalog mapping or corrupt similarities | Return 503 with no results. Mark the incompatible bundle unavailable. Never mix product rows and vectors from different releases. |
| Router unavailable, invalid feature vector or prediction failure | For adaptive mode only, return retrieval results with `degraded` and reason `router_unavailable`. Preserve the requested mode and omit predictions. |
| Reranker unavailable or fails on a positive depth | Return original retrieval order as degraded, with `reranker_unavailable` or `rerank_failed`. Do not merge partial scores. Full-mode results must explicitly state that full ranking failed. |
| Soft rerank deadline reached | Stop scheduling new batches, discard incomplete ranking and fall back to retrieval if time remains. Use `rerank_timeout`. Count all dispatched work. |
| Total deadline reached before response | Return 504. Cancel outstanding work where possible. No automatic retry or delayed replacement of the displayed list. |
| Queue full or rate limit exceeded | Return 429 with a retry delay. Never silently downgrade depth to handle queue pressure. |
| Client cancels or replaces a search | Suppress stale results in the browser, cancel queued work and stop scheduling additional batches. |
| No valid report | Search remains usable. The report page shows an empty state, or a failed-load message with retry for a transport error. |

A requested adaptive skip is a successful decision. A fallback to retrieval is a degraded request. Counters and UI badges must distinguish them.

### 8.3 Comparison semantics

The comparison endpoint retrieves once and evaluates the router before any pair scoring. It may score all N pairs once and reuse them to reconstruct the full and adaptive lists. A full-depth prefix and the corresponding independently executed prefix must agree under the frozen scoring profile. The comparison counts actual work once and labels per-policy counts as hypothetical independent work. No comparison may appear as an adaptive latency sample.

If the full pass fails, preserve the retrieval column. Show a valid adaptive column only if depth zero was chosen or the complete selected prefix was already successfully scored. Otherwise mark it unavailable. If the router fails, retrieval and full may still be compared. Use a distinct partial-comparison status. Do not display duplicated fallback lists as independent successes.

## 9. API contracts

**Required behavior.** Versioned HTTP JSON, UTF-8, stable field names, explicit nullability and machine-readable errors. The recommended transport uses same-origin HTTPS when hosted and loopback HTTP for local operation. The following contracts define the public interface.

### 9.1 Endpoints

| Method and path | Input | Success |
|---|---|---|
| POST `/api/v1/search` | Required `query` string and optional `mode` from section 8, default adaptive, plus optional `preset` | 200 with one search result and execution trace, including a degraded or empty response when applicable |
| POST `/api/v1/compare` | Required `query` and optional `preset` | 200 with a shared snapshot, three ranking columns and comparison work counters. Explicitly mark unavailable columns. |
| GET `/api/v1/benchmarks` | None | 200 with a list of published completed run summaries, newest first. An empty list is valid. |
| GET `/api/v1/benchmarks/{run_id}` | A published, allowlisted run ID | 200 with the frozen report described in section 13. Unknown or unpublished ID returns 404. |
| GET `/health/live` | None | 200 when process event handling is alive. No model inference. |
| GET `/health/ready` | None | 200 when retrieval is ready, with capability flags for adaptive and full. Return 503 when retrieval cannot serve. |

No write, training, upload, local-path lookup or model-switching endpoint is exposed. Selecting a baseline is allowed for the local benchmark. Resource-limited public deployments may restrict full or comparison requests while preserving the complete recorded comparison. Advertise disabled capabilities before a user requests them.

### 9.2 Input validation

Keep `mode` for the search strategy (retrieval, full or adaptive). For adaptive search and the adaptive comparison column, accept `preset` from section 7.3. Omission means `balanced`. Reject unknown values, explicit null, raw penalties and presets on fixed search modes with 422. Echo the resolved preset and its validation state in adaptive responses, including fallbacks. Use null for fixed modes.

Accept an object with only the declared fields. Reject duplicate fields, non-string queries, nulls, unsupported modes, empty normalized input, control characters and text without any Unicode letter or digit. Keep ordinary punctuation, numbers and non-ASCII letters. The English profile is best effort on other languages. No silent translation or rewriting. Maximums are 4 KiB per request, 256 normalized code points and the query encoder limit in section 5. The bundle must reserve enough pair capacity for any accepted query. Enforce the pair limit during scoring so a skip never invokes the second tokenizer. Return the violated limit to the client. Never accept free-form options that bypass the ranking policy.

### 9.3 Search response

| Field group | Required content |
|---|---|
| Envelope | Source (live), `request_id`, `release_id`, `mode`, `status` (ok, empty or degraded), nullable `reason`, `candidate_count` and `returned_count` |
| Results | Ordered list of product ID, name, nullable brand, color, description and bullet points, original rank, final rank, similarity and nullable reranker logit. IDs are strings and ranks start at one. Logit is null for unscored or discarded results. |
| Decision | Source (adaptive, fixed, fallback or empty), requested, effective and applied depth, nullable λ and a list of depth, gain estimate, penalty and utility. Use an empty list when no valid prediction exists. |
| Work | `pairs_dispatched`, `pairs_scored`, `batch_count` and `pairs_avoided`. The last is N minus dispatched pairs for successful rankings, null for failures and empty results. |
| Timing | Nonnegative milliseconds for queue, query encoding, retrieval, feature extraction, routing, reranking, result assembly and total measured server time. Use zero for a skipped stage. Total includes validation and overhead. |
| Version | Feature schema, ranking profile and public model revision identifiers. Include a release state of experimental or validated, referring only to the validation gate of the resolved preset in section 7.3. Omit hostnames, secrets and filesystem locations. |

An empty result has zero candidates, no result rows, null requested and effective depths, zero applied depth and no predictions. Live results never include a measured relevance grade, accuracy percentage or NDCG. If an example also exists in a report, link to the exact benchmark run separately.

**Comparison response.** Identify the source as live. Include request and release identifiers, the shared candidate count, status (ok, empty or partial), one column per mode, actual total dispatched and scored pairs, wall time and a `shared_work` indicator. Each column has its mode, state, reason, depths, result list and the pair count a successful independent request would require. Only the adaptive column includes predictions. Unavailable columns have no rows and a null independent count. Omit individual mode timings.

**Error response.** Include request ID, stable error code, short safe message, retryable flag, optional field and optional retry delay. Malformed JSON returns 400, oversized body 413, wrong content type 415 and invalid fields 422. Unsupported methods return 405. Access restrictions return 403. Operational errors use section 8. Unexpected faults return 500 with a request ID and a generic message. Never send stack traces or echo raw queries in errors.

### 9.4 Example acceptance scenario

For 40 candidates and a successful depth-20 decision, the response has ten results, requested/effective/applied depths of 20, exactly 20 dispatched and scored pairs and 20 avoided. Comparison can use 40 shared pairs. The three independent counts are 0, 20 and 40. The comparison itself does not save 20 pair evaluations.

### 9.5 Static release contract

- Ship a versioned manifest with schema revision, release ID, creation time, catalog scope, approved example IDs, report IDs, selected models, relative asset paths and checksums. Benchmark API endpoints may mirror the published reports. Static browsing must never require those endpoints.
- Each example references a source run, approved display text, original and effective counts, retrieval and full lists, and adaptive outputs keyed by router and preset. Include product IDs, original and final ranks, requested and effective depth, predicted gains, validation status, work counts and timing provenance. A missing measurement is null.
- Export only reviewed display fields and metrics. Exclude private queries, raw label files, secrets, checkpoints, local paths and Drive links. Resolve only known IDs within the same release. Reject mixed model, catalog and report revisions.
- Verify all assets before activation. If one example fails to load, show its unavailable state and keep navigation to other examples. Retain the last verified static release for rollback. Availability here means independence from the inference service, subject to the static host being reachable.

## 10. Website

### 10.1 Live search page

- Keep a labelled input, Search button and links to Compare and Benchmarks visible. Use domain-appropriate examples such as “wireless headphones” and “round oak dining table”. Only ship examples checked against the chosen catalog.
- Initial state explains the catalog scope and what reranking does in one sentence. Hide placeholder metrics. During submission preserve the text, allow cancellation and show a loading indicator. Do not invent progress percentages.
- On success show a compact summary such as “Retrieved 40 · Reranked 20 · Showing 10”. Include measured server time. Display product names, ranks and useful attributes. Expand details in place. No dummy pricing, ratings or purchase buttons.
- Offer Quality, Balanced and Performance in a keyboard-accessible selector. Start on Balanced and retain the selection during the tab session. Carry it into Compare. Changing the selector applies on the next submission. Keep existing results labelled with the preset that produced them. Explain that each target is an average and flag experimental settings.
- The decision panel shows the action table from section 7, selected depth, predicted gain, cost penalty, pairs avoided and stage timings. Explain the winning utility in plain language. Never imply that an individual feature caused the decision without a valid explanation method.
- In a deliberate skip, explain that the model expected little benefit. During degradation, show the reason and actual work. When empty, suggest a broader query. For invalid input, focus the field and provide a correction. For transport failure or timeout, keep the query and provide a manual retry.

### 10.2 Live comparison page

Navigate from a completed search or enter a fresh query. Explain that comparing runs the full scorer. Show retrieval, adaptive and full columns in that order, with the same query and release. Color and text arrows indicate changes from retrieval. Distinguish “outside top ten” from missing and failed data. Hover, keyboard focus or tap on a product highlights matching IDs. On mobile use a mode switch with a persistent comparison summary. Show a clear shared-work notice and a link to independent benchmarks.

### 10.3 Benchmarks page

Show the run selector, coverage and eligibility counts, hardware, policy table, quality versus work chart, latency distributions and gate results. A user can inspect a judged example, its ordered grades and its metric calculation when display rights permit. Show losses alongside wins. Explain why NDCG of 0.98 differs from 98% relevant products. Label validation, final test and exploratory runs distinctly. A failed gate must remain visible.

**Availability and recovery.** Check readiness asynchronously on entering Live search and on manual retry. Show checking, ready, limited and unavailable states. Bound the check by a configurable timeout. If retrieval is unavailable, disable live submission. If only retrieval works, offer it explicitly. During execution follow section 8. Keep recorded features accessible throughout. Show the active catalog scope. A reduced demo index cannot inherit full-catalog latency claims.

### 10.4 Interaction standards

Pages must work at a 360-pixel viewport and at desktop width. All controls need accessible names and keyboard operation, visible focus, non-color status cues and readable tables or equivalent text. Announce completion and errors to assistive technology. Retain selection when switching comparison columns. Keep raw queries in tab memory only. Navigation may use run IDs but must not put live query text in URLs, analytics or persistent browser storage.

## 11. Storage and release contracts

**V1 storage.** Use immutable versioned training artifacts with Drive checkpoints and runtime-local copies, a read-only SQLite catalog for lookups, Parquet for offline tables, a FAISS index for vectors and validated manifests for releases and reports. No transactional user database or separate vector service is required. Equivalent storage must satisfy these logical constraints.

| Record | Unique key | Required payload and invariants |
|---|---|---|
| Product | snapshot + locale + product ID | Source fields, normalized passage digest, inclusion state, nonempty display name |
| Query group | snapshot + group ID | Source query IDs, normalized text, split, grouping revision. One split only. |
| Judgment | judgment revision + locale + query ID + product ID | Valid grade, source, provenance, resolved status. Foreign keys must exist. |
| Index row | index revision + vector ordinal | Exactly one product ID, one normalized vector. Unique product within index. |
| Candidate list | list ID | Snapshot, locale, query ID, group ID, source (supplied or full catalog), retrieval revision and item count. Separate the two sources even for identical query text. |
| Candidate | retrieval revision + list ID + rank | Product ID, full precision similarity and original rank. Unique product per list. |
| Pair score | scorer revision + group ID + product ID + input digest | Finite raw score, scoring precision and run ID. Offline reuse only. |
| Feature row | retrieval revision + list ID + schema revision | Ordered values, input digest, extractor revision. Never pack judgments into this row. |
| Depth outcome | evaluation revision + list ID + action | Effective K, ordered top-ten IDs, coverage, nullable DCG, IDCG, NDCG and gain, exclusion reason |
| Router release | router ID | Model references, feature schema, training and validation manifests, per-preset λ, tolerance and validation state, action list and selection evidence |
| Recorded release | static release ID + example ID + router + preset | Manifest revision, source run, catalog scope, approved results, timing provenance and checksums per section 9.5 |
| Serving bundle | release ID | Catalog, model, tokenizer, formatting, index, mapping, router, scoring profile, compatibility versions, licenses and checksums |
| Benchmark | run ID + policy + preset + list ID + repetition | Release, workload, mode, depth, work, stage times, status, fallback and quality link. Summary and acceptance verdict reference this run. |

### 11.1 Refresh and recovery

Build each new version away from the active bundle. Record input hashes, random seeds, dependencies, source revision and row counts. Validate checksums and perform a known-query smoke test before activation. Change the active version atomically, retain the last known good bundle and allow in-flight requests to finish against their pinned release. A failed activation leaves the prior release available. Reject unknown schema versions. Offline tasks may resume only from matching, complete checkpoints.

| Change | Minimum invalidation |
|---|---|
| Product text, catalog membership, bi-encoder or normalization | Recheck all embeddings and index mappings, rebuild retrieval snapshots, features, affected pair scores, outcomes, router and reports. |
| Cross-encoder, pair formatting or precision | Rescore affected pairs, reconstruct rankings, recheck judgment coverage, refit the router and rerun benchmarks. |
| Grade or split revision | Recompute affected eligibility and outcomes, refit and repeat evaluation under a new experiment ID. |
| Feature schema or model settings | Regenerate affected feature rows, fit again, select a policy and issue a new compatible bundle. |
| Hardware, serving runtime or batch settings | Repeat parity checks and timing. If rankings change, follow the corresponding model invalidation rule. |

Published reports are immutable. Mark a superseded report with the release it measured. Store the deployment subset separately from raw judgments, training tables and private logs. Retain the previous bundle until rollback is verified.

## 12. Operating constraints

### 12.1 Capacity and configuration — D5 confirmed

**Capacity estimate.** For the pilot catalog of 1,215,854 US products, the raw 768-dimensional float32 matrix alone is about 3.48 GiB. Allow additional space for FAISS, weights, transient copies and batches. The earlier partial E5-small index cannot be reused. Rebuild with the approved encoder. Supplied-list quality work can proceed without a full live index.

**D5 · Free first.** Use free Google Colab capacity by default. Target a T4-class GPU when available. Log actual hardware, runtime RAM, software, batch size and peak memory. Use Colab CPU for preprocessing and LightGBM, GPU for encoding, scoring and neural training, and Colab for indexing, tuning and benchmarks. Use Colab for the entire runtime, including later private API and interface verification on loopback. Use loopback to verify D6 privately. Public serving remains deferred.

- T12 · Option C confirmed. Automatically calibrate batch sizes separately for E5 embedding, offline scoring, live reranking, MLP training and attention training. Save the chosen settings and freeze them for comparable runs.
- Detect available host and GPU memory. Test candidate sizes on representative development samples, including long inputs. Log throughput, latency and peak memory for each size. Favor throughput for offline inference and low P95 latency for live reranking within a single request. For training, check validation behavior and keep the effective training batch consistent when resuming.
- T13 · Option B confirmed. Limit usage to 85% of assigned GPU memory and 80% of assigned system RAM. Monitor both separately during calibration and execution, including existing allocations. Process large datasets in chunks. When either limit is approached, pause new batches, checkpoint completed offline work to Drive, free unused tensors and caches, and reduce batch size where appropriate. Resume offline work from the last verified checkpoint only when it fits. If the smallest batch cannot fit, stop and report the bottleneck. Never switch to paid capacity automatically.
- During calibration, retry smaller batches on memory pressure. If hardware changes, recalibrate. If a frozen timing profile changes, restart affected comparisons. Never combine measurements from different profiles.
- Save completed embedding and pair-score shards, neural training state after each epoch, Optuna trial progress, MLflow exports and evaluation results to Google Drive. Check hashes and revision compatibility before marking checkpoints complete. Resume only verified outputs.
- When free GPU time runs out, save progress where possible and resume later. Before considering paid capacity, document the bottleneck, remaining work, free alternatives, estimated cost and proposed spending cap. Require explicit user approval before spending. Never automatically switch to billing.

| Configuration | Proposed starting value | Operational rule |
|---|---|---|
| Retrieval and return limits | 40 and 10 | Bundle-bound. Changing either requires reevaluating targets. |
| Pair batch size and concurrency | T12 calibrated pair count, one active inference request | Score only the requested prefix, including a smaller final batch when needed. Record any change as a new performance profile. |
| Queue and deadlines | 4 waiting jobs, 12 s soft rerank cutoff and 15 s total request deadline | Include time spent waiting. Enforce the total deadline independently of batch completion. Recalibrate before freezing the workload. |
| Comparison | One active comparison, 30 s total deadline | A separate user action with a bounded queue and no automatic retry. |
| Memory budget (T13 confirmed) | 85% GPU memory and 80% system RAM | Measure peak host RAM and accelerator allocations separately. Confirm capacity in each Colab runtime. |
| Artifact location and device | Google Drive checkpoints and runtime-local working copies | Verify hashes after transfer. The serving bundle is read-only. |

Record limits in the manifest. Reject any user-controlled override. The reference deployment scales by batching within a request. Additional replicas require separate memory and concurrency benchmarks. A future approximate index must be evaluated against exact retrieval for missed candidates before replacing the reference.

### 12.2 Security and privacy

- Use loopback during development. The hybrid portfolio surface is read-only for visitors. Training, release promotion and rollback require a trusted local operator with filesystem permissions. No remote administrative surface.
- Use only approved, pinned model and dataset sources. Verify hashes from a trusted manifest. Do not load uploaded models, execute model-provided remote code or deserialize untrusted executable artifacts. Keep keys, data caches and weights out of source control.
- Treat product fields and queries as untrusted plain text. Escape rendered content, use parameterized catalog lookups, validate IDs against known records and prevent arbitrary path access. Disable third-party query forwarding.
- No raw live query, embedding, personal identifier or request body in application logs, access logs or telemetry. Do not collect clicks. Use random request IDs. Keep operational traces ephemeral locally by default. Approved public benchmark queries may appear only in the separate offline report.
- Before hosting, document HTTPS termination, allowed origins, request and resource quotas, per-client rate limits, report redaction, artifact rights and a cost ceiling. Prioritize free hosting. Obtain authorization before publishing source or artifacts, provisioning a paid resource or exposing live endpoints. The training notebook is separate from public inference.

### 12.3 Observability

Exclude recorded browsing from inference metrics. Track live requests by mode, preset and status, distribution of requested and applied depths, dispatch and completion counts, queue delays, timeouts, fallbacks, P50/P95/P99 latency, memory and active release. Use a monotonic clock and reconcile batch counters with traces. Surface readiness failures separately from model quality. A healthy endpoint or a low latency alone cannot establish relevance on live traffic.

## 13. Benchmark and decision rules

### 13.1 Comparators

All methods share the same model revisions, index, ordered candidates, device profile, token caps and output size. The fixed methods bypass the router. Live comparison mode is a user interface convenience, not the benchmark runner.

| Policy | Definition | Question answered |
|---|---|---|
| Retrieval only | K = 0 for every query | Is reranking helpful at all? |
| Full | K = 40 for every query | What quality and cost do we get by always using the full budget? |
| Fixed depth sweep | K = 3, 5, 10, 15 and 20, each evaluated separately | Could a single smaller budget achieve the same outcome? |
| Simple heuristic | If the top-one minus top-ten gap meets or exceeds a threshold, skip. Otherwise use full depth. | Is a learned controller worth its complexity? |
| Three routers × three presets | LightGBM, MLP and attention each evaluated at Quality, Balanced and Performance | Which router saves work after including routing overhead? |
| Oracle, offline only | Use known judgments to pick the best quality per query, breaking ties toward less work. | How much room for improvement exists within these seven actions? |

For each preset, select the fixed comparator from all seven constant depths on validation using that preset’s quality tolerance against full and the lowest pair count. A constant mean-gain prediction reduces to a fixed action and is covered by this sweep. For the heuristic, candidate thresholds are the training gaps at the 10th, 25th, 50th, 75th and 90th percentiles plus always and never skip. Select on validation using the same tolerance and pair rule, then quality and shallower behavior. Keep the chosen thresholds and all comparisons frozen before test. Fixed-depth sweeps and the heuristic use internal benchmark controls only. They must use the same serving path as the public modes, including the heuristic’s own feature costs. The test sweep is descriptive. Report every router separately, including inference overhead, peak memory, quality, latency, pair savings and gain prediction errors. Identify the validation-selected router before test. Do not run all three in a single timed request.

### 13.2 Measurement protocol

1. **Freeze.** Capture catalog and split digests, eligible query protocol, models, index, router, candidate policy, metric definitions, limits, software, hardware, thread counts and random seeds. Store an ordered digest of original candidates for each query to verify equality across modes within each workload. Report quality on the D2 cohort and live timing on the full-catalog workload separately. Never imply a joint quality and speed improvement on the same lists without matched measurements.
2. **Measure quality.** Evaluate each complete ranked list once on the same eligible held-out groups. Report mean NDCG@10, paired differences, fraction improving and worsening, share losing more than 0.05 versus full, gain prediction mean absolute error per action and average gap to the offline oracle. Only for full-catalog retrieval, report the share of known Exact products retrieved at 40 on queries with at least one known Exact. The supplied lists cannot measure retrieval recall. Report that denominator and judgment coverage separately.
3. **Measure work.** Count actual dispatched and completed pairs per request, batches, mean and median depth, depth histogram, skip rate and router overhead. Pair savings equal one minus total adaptive dispatched pairs divided by total full dispatched pairs on matched successful work. Also show attempted work and failures for the full set. A failed request cannot earn a saving.
4. **Measure latency independently.** Use the API on one frozen device. Exclude model loading from warm timings and report cold startup separately. Disable query, embedding, result and score caches. Use a warmed catalog, loaded weights and one client for the primary run. Warm each policy with ten disjoint development requests. Shuffle held-out query order using a recorded seed. Interleave policies with balanced order. Repeat each query at least five times per policy. Measure from client dispatch to receipt of the full response on the same host. Include queueing, all executed stages and response serialization. Every policy uses the same sequence of test groups, including queries ineligible for quality measurement.
5. **Report distributions.** Show mean latency and nearest-rank P50, P95 and P99 in milliseconds, with sample count. Flag P99 as descriptive when fewer than 1,000 requests are timed. Show cold and warm results separately. Include failed-request durations in a separate table and invalidate any clean speed claim if the primary run degrades.
6. **Quantify uncertainty.** Use 2,000 paired bootstrap resamples of unique query groups with a frozen seed. Retain all paired policy measurements and repetitions for a sampled group. Report percentile 95% intervals for mean quality difference, pair savings and P95 change. Repeated timings for a query do not create new independent relevance labels.
7. **Inspect failure cases.** Show at least the five largest losses and five largest wins when available, including features, action, observed grades, changes in rank and what the complete scorer would have done. If fewer exist, show the actual count. Report breakdowns by query length, presence of digits, similarity gap and selected depth. Mark slices with fewer than ten groups as descriptive only.

### 13.3 Release targets

**D4 confirmed.** Balanced is the primary test with B2–B4 targets below. Report Quality and Performance separately using their own B2 margins and report their observed work and latency. Do not substitute a better-performing preset for Balanced after testing. No values have been measured. Compare on the complete, eligible quality cohort and the separate matched timing workload. Report the sizes of both. For reductions, calculate one minus the ratio of the adaptive value to the comparator value. If the comparator is zero, show an absolute difference and mark relative reduction undefined. For B6 compare absolute pairs and quality differences so a zero-cost baseline remains valid.

| Gate | Evidence required for the stated claim |
|---|---|
| B1 · Data validity | Section 6 coverage gates pass. No cross-split query groups, missing grades in included lists, or policy-dependent quality exclusions. |
| B2 · Comparable relevance | Lower bound of the paired 95% interval for mean adaptive NDCG@10 minus full NDCG@10 is at least −0.010 for Balanced, −0.005 for Quality and −0.030 for Performance. Show absolute units. |
| B3 · Less scorer work | At least 25% fewer dispatched pairs than full in the primary workload, with a positive lower confidence bound for savings. |
| B4 · Faster response | Adaptive P95 client-observed latency is at least 20% lower than full at concurrency one. The lower confidence bound for the relative reduction must exceed zero. |
| B5 · Reliability | Every primary request completes with its intended policy and valid trace. Report failures, retries and degraded responses separately. Exercise error handling with controlled faults. |
| B6 · Added value of learning | Against both validation-selected simple comparators, preserve relevance within the B2 tolerance while using fewer pairs, or achieve higher quality with no more pairs. Require a positive lower confidence bound for the improving metric. Report latency alongside this comparison. |

**Verdict rules.** B1–B5 support separate claims of comparable relevance on the declared judged cohort and reduced work and latency on the stated runtime workload. A joint end-to-end claim requires matched full-catalog evidence. Only B6 additionally supports preferring the learned policy over the simpler alternatives. If the confidence interval crosses a decision boundary, mark the claim inconclusive. If the observed result misses the target, mark it missed. If evidence is invalid, mark it unavailable. A full-depth result can be worse than retrieval. Always show the retrieval baseline.

**Report contract.** A run summary includes ID, release, date, dataset, split, final or exploratory designation, device, cohort counts and verdicts. The detail adds configuration, coverage table, all policies, metrics with units, interval bounds, sample sizes, raw-count denominators, workload descriptions, failures, per-slice results, approved examples and limitations. Store full offline traces with the experiment. Only publish a sanitized report. Do not publish an improvement claim from simulated numbers, cherry-picked queries, the oracle or a different device.

## 14. Acceptance tests

Each test requires a saved result and fixture or run identifier during implementation. The following are specifications. No tests of a running product have been performed.

| ID | Scenario | Expected result |
|---|---|---|
| A01 | Import duplicate products, missing joins, conflicting labels and a malformed query. | Deterministic deduplication, quarantine reasons and counts are available. Required unresolved records block release. |
| A02 | Place differently cased or whitespace-varied copies of a query into the source. | One normalized group, one split and one weight in summary metrics. |
| A03 | Remove all judgment and offline score files from a serving bundle. | Search and routing still work. Feature values and decisions match offline replay for the same query and ordered candidates. |
| A04 | Search a small fixture with known vectors, equal scores at a cutoff and distinct IDs with identical names. | Exact top candidates match a brute-force reference including deterministic ties. No duplicate IDs. |
| A05 | Force each supported policy depth on a 40-item fixture using an instrumented scorer. | Dispatch exactly 0, 3, 5, 10, 15, 20 or 40 pairs. At zero, no scorer preparation or call occurs. Return ten unique products. |
| A06 | Give items 16 and 21 excellent scorer logits and rerank 20. | Item 16 can reach rank one. Item 21 remains at rank 21. Every suffix item is unchanged. |
| A07 | Use 0, 1, 3, 5, 7, 10, 15, 16, 18, 37 and 40 retrieved candidates. | At N = 16, expect 0, 3, 5, 10, 15, 16 and 16 with the last two sharing one prefix. Empty, short-list, clamping and equivalent-depth behavior follow section 5. Empty startup catalog fails readiness. |
| A08 | Replay the worked fixture in section 6 and a query with no positive grades. | First metric matches 0.7967 within 0.0001. The second is undefined and excluded with a reason. |
| A09 | Omit a human grade on a supplied list and retrieve an unjudged item in a live search. | Flag the incomplete list for every policy. Keep the live item eligible for display. Never invent a grade or mix benchmark cohorts. |
| A10 | Compare offline stored logits against independent prefix scoring, including ties and a harmful full rerank. | Same top-ten IDs and ordering under the frozen profile. Negative gain survives target generation. |
| A11 | Use section 2.2 predictions, utilities tied at zero and a nonfinite router output. | Select 20, select zero and return flagged retrieval fallback respectively. |
| A12 | Replace the scorer or tokenizer while keeping an old router or index manifest. | Activation rejects incompatible dependencies. Existing requests and rollback stay consistent. |
| A13 | Inject a deadline breach or failure after one successful pair batch. | No partial reorder. Original order or a 504 is returned. Dispatched and completed counts survive. |
| A14 | Submit malformed, oversized, blank, Unicode, punctuation-only and over-token-limit queries. | Valid Unicode input survives. Other cases receive the defined validation outcomes without inference. |
| A15 | Simulate a full queue, loss of router and loss of encoder in isolated tests. | 429, explicit degraded retrieval and 503 respectively. No degraded request is counted as an intentional skip. |
| A16 | Compare the three modes for a single query and then benchmark them. | Shared-work comparison and independent timings are labelled correctly. Candidate digests and result IDs agree. |
| A17 | Submit a second query while the first is pending, then navigate to an unavailable report. | Stale response cannot replace current results. Report failure has a retry or empty state and search remains usable. |
| A18 | Load source fields containing markup and inspect API errors, logs, network requests and browser history. | Text is escaped. No unexpected external calls, raw query storage, secret exposure or filesystem path access. |
| A19 | Walk through search, details, comparison and reports on mobile and by keyboard. | Actions are reachable, focus remains clear, rank changes are legible and failure states are announced. |
| A20 | Repeat the benchmark with fewer labels, a failed full run or a better simple policy. | Report respectively withholds quality, invalidates the speed claim or declines to recommend the learned policy. |
| A21 | Rebuild the bundle from the same declared inputs on a clean reference environment. | Candidate IDs, split IDs, actions and ranking fixtures agree. Record any numerical variation and independently remeasure timing. |
| A22 | Train all three candidates on the same scorer targets. Change padded vectors and vary list lengths. | Valid attention outputs are invariant to masked values. Duplicate depths contribute once. All three obey the same action contract and each is timed separately. |
| A23 | Interrupt a Colab run and resume from Drive. Swap encoder or scorer revisions. | Verified matching shards resume without duplication. Incompatible artifacts are rejected and regenerated. |
| A24 | Omit the preset, select each preset and open Compare, then submit an invalid preset. | Balanced is the default. The adaptive column carries the selection, fixed baselines remain unchanged and invalid requests return 422. |
| A25 | Replay identical predictions under all three penalties and simulate a failed validation gate. | Each preset uses its frozen penalty and may share a depth with another. The failing preset is marked experimental. Balanced remains the primary report. |
| A26 | Simulate free GPU exhaustion during an interrupted shard. | Preserve verified progress, repeat incomplete work on resume and never start paid resources automatically. |
| A27 | Start a fresh browser with all inference endpoints blocked. | Recorded examples, router comparisons and reports render from static assets. Live search reports unavailability. |
| A28 | Switch through three routers and three presets on one recorded query. | Nine configurations share one candidate list. No inference call occurs. Source, run and timing context remain visible. |
| A29 | Lose connectivity during live search and recover. | No substitution or automatic resubmission. Preserve the query. Only explicit retry produces new live results. |
| A30 | Supply a mismatched release, corrupt example or missing metric. | Reject mismatched assets, retain unaffected navigation and mark unavailable values. No invented ranking or timing. |
| A31 | Evaluate a valid 48-item list under the approved overflow rule. | All 48 are ordered without grades, only 40 can be reranked, all 48 inform ideal DCG and original length is visible. |

**Definition of done.** G1–G6 have traceable artifacts, A01–A31 pass on the approved profile, all three ranking strategies, three presets and both delivery paths operate, and the report states the outcome of every B gate. The repository includes reproducible preparation, training, serving and evaluation instructions, dependency pins, a release manifest, benchmark evidence and a limitations section. No secrets, private data or unapproved model distribution. A negative experiment is acceptable. A broken pipeline, evaluation leakage or insufficient evidence presented as a success is not.

## 15. Delivery stages and decisions

### 15.1 Recommended order and exit criteria

These stages describe dependencies and product milestones. See the [V1 implementation plan](implementation_plan_v1.md) for file-level work, commands, interfaces and acceptance evidence. The user approved the plan and authorized P0.

| Stage | Depends on | Exit criterion |
|---|---|---|
| 1. Approve scope and pilot feasibility | D1–D6 confirmed and relevant section 15.4 details resolved | Snapshot audit, resource estimate and a training-only sample of baseline rankings to estimate label coverage and potential benefit. Resolve shortfalls before committing to a full experiment. |
| 2. Establish two baselines | Valid catalog, approved model profile | Retrieval and full scoring work independently, ranking fixtures agree and actual pair costs are measured. |
| 3. Prepare supervision | Stable baseline revisions | All prefix rankings reproduced from original-order scores, coverage report reviewed and eligible training targets frozen. |
| 4. Train and validate routing | Feature parity and adequate coverage | All three routers compared, one router and simple comparators selected on development data. Freeze the operating point or record a failed validation gate. |
| 5. Integrate API and website | Compatible bundle with the selected policy | Search, inspection, comparison, failure recovery and an empty report state work. Verify against development queries. |
| 6. Evaluate and package | Frozen system, checked test protocol and locked evaluation configuration | One held-out report, single-client timings and failure case analysis, documented limits and a reproducible local demo, verified static assets and a deployable live service. Publication is separate. |

### 15.2 Confirmed decisions

| ID | Current direction | Alternative and consequence |
|---|---|---|
| D1 · Confirmed 29 Dec 2026 | Amazon ESCI, Option B for v1. Depths 0, 3, 5, 10, 15, 20 and 40. | Option C, supplemental AI labels, is deferred to v2. No generated judgments in v1. |
| D2 · Option A confirmed | English Task 1 supplied lists for quality, all valid lengths with capped depths, full-catalog search for timing. See section 4.3 for the confirmed split and section 6.1 for confirmed coverage gates. | A second full-catalog quality check needs sufficient human grades for every displayed item. Keep the two reports separate. |
| D3 · Confirmed 29 Dec 2026 | Colab, E5-base-v2, FAISS, BGE-reranker-base and MiniLM-L6, LightGBM, custom MLP and custom attention. | Train all three routers. Select one scorer and one router on validation evidence. |
| D4 · Confirmed 29 Dec 2026 | Quality, Balanced (default) and Performance. Average NDCG loss targets 0.005, 0.010 and 0.030. Balanced targets 25% fewer pairs and 20% lower P95. | A latency-priced objective needs measured hardware-specific cost estimates. Changing thresholds changes what counts as success. |
| D5 · Confirmed 29 Dec 2026 | Option B. Free Colab first with resumable Drive checkpoints and Colab app checks. | Paid compute requires separate explicit approval. D6 specifies hybrid delivery. |
| D6 · Confirmed 29 Dec 2026 | Option C. Independently available recorded demo, benchmarks and three-router comparison, plus live arbitrary search when inference is available. | Prioritize free hosting. Preserve a locally runnable, deployable pipeline and GitHub source. Publish only after review and authorization. |

**Approved stack.** Google Colab, PyTorch, Transformers, FAISS, LightGBM, Optuna, MLflow, Polars, Parquet, Google Drive, FastAPI and React with TypeScript. Use read-only SQLite for local catalog lookup. Verify the plan’s dependency pins in the initial environment check.

### 15.3 Primary risks

| Risk | Earliest warning | Response |
|---|---|---|
| Short lists or selection bias | Coverage drops below section 6 or eligible queries differ sharply from exclusions. | Report counts, restrict claims and review D2. Additional product pairs cannot substitute for more independent queries. |
| Domain mismatch | Full reranking loses to retrieval or the best possible depth barely varies. | Inspect training failures, include the simpler baseline and revisit D3 before changing the scorer. |
| Pair savings fail to reduce latency | Tokenization, queueing or router overhead dominates. | Profile actual stages, retain end-to-end measurements and report B3 and B4 independently. |
| Hardware instability | Repeated swap, batch failures or many timeouts. | Reduce batches during the pilot, pin a new profile and rerun parity before measuring. |
| Stale artifacts or accidental leakage | Candidate digests differ, feature parity fails or label files are needed during serving. | Reject release, rebuild dependencies and repeat validation with a clean split. |
| Visually persuasive but misleading demo | Comparison time is advertised as normal latency or estimated quality looks measured. | Enforce response separation, persistent labels and A16–A20 before presentation. |

### 15.4 Remaining specifications

T15–T19 · Deferred by the user until after V1 experiments. Revisit the hosting provider, hosted catalog size, publishable assets and permissions, public quotas, and recovery ownership before publication. These decisions do not block local implementation, Colab experiments, a private recorded demo or testing the live API on loopback. No hosting, public data distribution, paid capacity or publication is authorized.

The six product choices and T1–T14 are settled. Section 12 records automatic batch calibration and memory limits. Section 5 records the token limits and precision policy. Section 7 records the router tuning budget and both model selection rules. Sections 4.3, 6.1 and 6.2 record the data decisions. The benchmark tolerance is confirmed. Record measured settings at runtime. Publication choices remain deferred.

| When | Detail to settle | Recommendation or constraint |
|---|---|---|
| Before timed runs | Benchmark setup | Apply the approved 0.001 mean loss limit from section 5.1. Calibrate on development requests. Declare the measurement device before single-client replay. Exclude shared-work comparisons from speed claims. |
| Deferred until publication review | Provider, live index size, allowed assets, quotas and recovery ownership | Verify permissions, public examples and repository visibility. Document readiness timeout, allowed origins, rate limits and rollback. No provider, publishing or spending authorization is implied. |

## Public GitHub workflow

The user approved [harshshah-24/adaptive-reranking](https://github.com/harshshah-24/adaptive-reranking) for public source, documentation and reviewed aggregate pilot results. This supersedes the earlier GitHub publication restriction for these files. Use the dedicated project repository. Review staged files and run applicable checks before committing and pushing each completed change. Tag verified phases P0–P9 at completion. Check GitHub Actions after each push and review Dependabot updates weekly during development. Keep raw data, weights, credentials, checkpoints, individual examples and unreviewed exports private. The five hosting and asset decisions stay deferred.

## 16. Evidence and references

D4 targets are agreed objectives. Worked examples illustrate behavior. The pilot counts in section 6 are observed data. The following sources establish feasibility and prior art. No reproduction or novelty claim is made.

- [Wayfair WANDS](https://github.com/wayfair/WANDS) was considered for its label depth. Its smaller query set was the main trade-off in D1.
- [Amazon Shopping Queries Dataset](https://github.com/amazon-science/esci-data) documents the candidate depth limit, grades, locales and available fields.
- [E5-base-v2 model card](https://huggingface.co/intfloat/e5-base-v2), [MiniLM cross-encoder model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) and [FAISS index guide](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) describe the proposed model inputs, scores and exact index.
- [Adaptive Re-Ranking, 2026](https://arxiv.org/abs/2606.25249) studies routing between different ranking strategies. This project holds the scorer fixed and varies the prefix.
- [DCAF, 2020](https://arxiv.org/abs/2006.09684) describes per-request computation allocation in advertising. Its reported improvements do not predict this project's outcome.
