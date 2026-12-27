# Data retention and deletion

Helios retains customer query logs for 30 days by default. Workspace admins may shorten retention to 7 days or extend it to 90 days. Raw prompts are encrypted at rest with AES-256-GCM and are never used to train shared models.

## Deletion

A document delete request removes the source record, all chunks, and dense embeddings within 15 minutes. Tombstones remain in the audit log for 365 days and contain only document IDs and timestamps. Backup snapshots expire after 35 days, which is the maximum residual retention window.

## Export

Workspace owners can export documents and evaluation reports as JSON. Export jobs larger than 2 GB are delivered through a signed URL that expires after 1 hour.

## Legal hold

When a legal hold is active, automated deletion is paused for the named workspace. Holds can only be placed by the compliance role and are reviewed every 30 days.
