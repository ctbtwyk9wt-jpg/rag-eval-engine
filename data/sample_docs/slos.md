# Service level objectives

The Helios query API targets 99.9 percent monthly availability. The latency SLO is 400 milliseconds P95 for non-streaming `/api/query` requests on the memory backend and 700 milliseconds P95 when PostgreSQL and pgvector are enabled.

## Error budget

A 99.9 percent availability SLO yields an error budget of 43.2 minutes per 30-day month. If more than 50 percent of the monthly error budget is consumed in 7 days, non-critical deploys freeze until the budget recovers.

## Evaluation quality gates

The automated evaluation harness gates releases on Recall@K, MRR, NDCG@K, and groundedness. A release candidate fails CI when Recall@K drops below 0.75, MRR drops below 0.60, or groundedness drops below 0.70 on the golden dataset.

## Measurement

Availability is measured from synthetic probes against `/health` and `/ready` every 30 seconds from three regions. Latency SLOs exclude client-side network time and streaming token delays.
