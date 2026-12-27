# Incident severity and response

Helios classifies incidents into four severities. SEV-1 means a complete production outage or confirmed data loss. SEV-2 means a major feature is unavailable for more than 15 minutes. SEV-3 is a degraded but usable service. SEV-4 is a minor defect with a workaround.

## Response targets

SEV-1 pages the primary on-call immediately and requires an incident commander within 5 minutes. Customer status updates for SEV-1 are published every 30 minutes. SEV-2 requires acknowledgement within 15 minutes. Post-incident reviews are mandatory for SEV-1 and SEV-2 and must be filed within 3 business days.

## Communications

The status page is the source of truth during an incident. Engineers must not share unverified root-cause claims in customer channels. Security incidents follow the same severity ladder and also notify the security on-call.

## Rollback

If a deploy is the suspected cause, the incident commander may authorize an immediate rollback without waiting for a full root-cause analysis.
