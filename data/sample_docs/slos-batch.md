# Service level objectives for the batch API

The batch API accepts offline jobs of up to 100,000 queries. It targets 99.5 percent monthly availability.

## Completion time

Ninety-five percent of batch jobs finish within 6 hours. Jobs that run longer than 24 hours are cancelled and are not billed.

## Error budget

A 99.5 percent objective yields an error budget of 216 minutes per 30-day month. Burn on the batch budget never freezes deploys.
