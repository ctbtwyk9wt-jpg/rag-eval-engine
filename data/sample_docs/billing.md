# Billing and quotas

Helios bills workspaces on ingested tokens, stored chunks, and query volume. The starter plan includes 2 million query tokens per month and 50,000 stored chunks. Overage is billed at $0.40 per additional million query tokens.

## Quotas

When a workspace exhausts its monthly query-token quota, new `/api/query` requests return HTTP 402 with error code `quota_exhausted`. Ingestion remains available so customers can still delete documents and export data. Quota counters reset at 00:00 UTC on the first day of each month.

## Invoices

Invoices are issued on the second business day of the month. Failed payments enter a 7-day grace period before query traffic is paused. Evaluation harness runs executed by Helios operators are not billed to tenant quotas.

## Cost controls

Workspace admins can set a hard monthly spend cap. When the cap is reached, Helios pauses billable query traffic and notifies the billing contact.
