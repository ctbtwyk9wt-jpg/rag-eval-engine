# Data retention: EU residency addendum

This addendum applies only to workspaces pinned to the Frankfurt region. Where it differs from the general retention policy, the addendum wins.

## Query logs

Customer query logs are kept for 14 days in Frankfurt workspaces. The window cannot be extended, even by a workspace admin.

## Deletion

A document delete request removes the source record, chunks, and embeddings within 5 minutes. Backup snapshots expire after 21 days.

## Transfers

Embeddings are computed inside the region. Support engineers outside the region see metadata only, never document text.
