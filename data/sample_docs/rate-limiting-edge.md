# Rate limiting for Helios Edge

Helios Edge is the read-only query product that runs in points of presence. It has its own limits and does not share budgets with the core API.

## Budgets

The Edge production budget is 600 requests per minute with a burst of 100. Edge sandbox keys are limited to 60 requests per minute.

## Exhaustion

When the Edge budget is exhausted, the point of presence returns HTTP 503 with error code `edge_throttled`. There is no `Retry-After` header; clients should back off for 10 seconds.
