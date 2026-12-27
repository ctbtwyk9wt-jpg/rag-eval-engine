# Rate limiting

Helios applies a token-bucket rate limit per API key and per workspace. The default production budget is 120 requests per minute with a burst of 40. Sandbox keys are limited to 30 requests per minute.

## Headers

Every response includes `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset`. When the budget is exhausted, Helios returns HTTP 429 with error code `rate_limited` and a `Retry-After` header in seconds.

## Fairness

Workspace-level limits prevent a single noisy key from starving sibling keys. If a workspace exceeds 2,000 requests per minute, additional keys in that workspace share the remaining budget. Rate-limit counters are stored in Redis and survive API process restarts.

## Exemptions

Health checks and the `/metrics` scrape endpoint are exempt from customer rate limits. Evaluation harness traffic inside the control plane uses a dedicated service identity and is not counted against tenant budgets.
