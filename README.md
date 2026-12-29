# Adaptive reranking for product search

Can a search engine decide how many products to rerank before it runs the expensive scorer?

For each query, the planned router chooses a depth of 0, 3, 5, 10, 15, 20 or 40. It uses the original retrieval scores and query and product features. The cross-encoder scores only that prefix.

## Evidence so far

The [pilot](pilot/supplied_summary.json) checked 1,000 Amazon ESCI training lists. All had complete human judgments and 743 contained exactly 16 products. The next experiment will measure how often reranking improves or hurts the top ten. Training and latency measurements are pending.

## How to follow the project

- [Current progress](status_update.md)
- [V1 implementation plan](implementation_plan_v1.md)
- [Product requirements](PRD.md)
- [Design decisions](decision_log.md)

The pilot scripts expect private local inputs. Source data is available from [Amazon ESCI](https://github.com/amazon-science/esci-data). Keep datasets, weights and checkpoints outside Git.
