# Backup and disaster recovery

Snapshots of the document store are taken every 6 hours and copied to a second region. Write-ahead logs are shipped continuously.

## Objectives

After losing a region, at most 15 minutes of writes may be lost. Service must be restored within 4 hours.

## Drills

A full restore is rehearsed every quarter. The last drill took 2 hours and 50 minutes.

## Limits

Snapshots protect against losing the platform, not against customer mistakes. Helios does not restore a single deleted document from a snapshot.
