# Access control and RBAC

Helios workspaces use four roles: viewer, editor, admin, and compliance. Viewers can query the knowledge base and read evaluation reports. Editors can ingest and delete documents. Admins manage API keys, retention, and billing caps. Compliance can place legal holds and export audit logs.

## Least privilege

API keys inherit the role of the principal that created them. A viewer key cannot call document mutation endpoints. Role changes take effect within 60 seconds and invalidate cached authorization decisions.

## Audit

Authorization failures are written to the audit log with actor, action, resource, and request ID. Audit logs are retained for 365 days and are immutable to workspace admins.

## Break-glass

Break-glass admin access requires two compliance approvers and expires after 4 hours. Break-glass sessions are highlighted in the audit log and reviewed within 1 business day.
