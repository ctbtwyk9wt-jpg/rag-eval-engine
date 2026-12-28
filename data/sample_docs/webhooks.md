# Webhooks

Helios sends webhooks for finished ingestion jobs, plan limit warnings, and closed incidents.

## Delivery

The receiver must answer with a 2xx status within 10 seconds. Failed deliveries are retried 8 times over 24 hours with exponential backoff. After that the event is dropped and the endpoint is marked unhealthy.

## Verification

Each delivery carries a `Helios-Signature` header. The signing secret can be rolled without downtime because two secrets are valid at once.

## Ordering

Events can arrive out of order and more than once. Use the event ID to discard duplicates.
