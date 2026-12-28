# Client libraries

Official clients exist for Python and TypeScript. Other languages use the HTTP API directly.

## Defaults

The client gives up on a call after 30 seconds. It retries twice on connection errors and on HTTP 429, and it honours `Retry-After`. It never retries a mutation unless an idempotency key is set.

## Versions

A major version is supported for 18 months after its successor ships. Python 3.9 is no longer supported.
