# Deployments and rollback

Helios services ship as immutable containers. Production deploys use a canary that receives 10 percent of traffic for 15 minutes before promotion. The canary is aborted automatically if the HTTP 5xx rate exceeds 1 percent or P95 latency exceeds the SLO.

## Rollback

Rollback restores the previous container digest and database migration down-step when the migration is marked reversible. Irreversible migrations require a forward fix. The median rollback time target is 4 minutes.

## Configuration

Runtime configuration is injected through environment variables. Secrets are never baked into images. The FastAPI process runs as a non-root user and exposes `/health` for container health checks.

## Change windows

Standard production deploys are allowed Monday through Thursday, 15:00 to 21:00 UTC. Emergency fixes may ship outside the window with incident commander approval.
