# Authentication and API keys

Helios authenticates every public API request with a bearer API key. Production keys use the prefix `hl_live_` and sandbox keys use `hl_test_`. Keys are scoped to a single workspace and cannot be reused across environments.

## Rotation

API keys must be rotated every 90 days. Helios sends a rotation reminder 14 days before expiry. After expiry, requests fail with HTTP 401 and the error code `key_expired`. Overlapping rotation is supported: a workspace may keep the previous key active for 24 hours after a successor key is issued.

## Request signing

High-risk mutation endpoints also require an HMAC-SHA256 request signature. The signature covers the HTTP method, path, timestamp, and raw body. Timestamps older than 5 minutes are rejected to prevent replay.

## Failure modes

Missing credentials return HTTP 401. A valid key without the required scope returns HTTP 403. Helios never echoes the raw key in logs; only the last four characters are retained for audit.
