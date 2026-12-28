# Authentication and API keys (2024 policy)

Status: superseded on 1 March 2026 by the current authentication policy. Kept for audits of older workspaces.

Production keys used the prefix `hlx_` and sandbox keys used `hlx_sbx_`. A key could be shared between two workspaces of the same owner.

## Rotation

API keys had to be rotated every 180 days. Helios sent a rotation reminder 30 days before expiry. A workspace could keep the previous key active for 72 hours after a successor key was issued.

## Request signing

Mutation endpoints accepted an HMAC-SHA1 request signature. Timestamps older than 15 minutes were rejected.
