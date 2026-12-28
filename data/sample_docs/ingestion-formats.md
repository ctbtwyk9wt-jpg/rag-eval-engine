# Supported files and ingestion limits

Helios reads Markdown, plain text, and JSON. PDF and Word files must be converted first.

## Size

A single file may be at most 25 MB. A single request may carry up to 100 files.

## Encoding

Files must be UTF-8. Anything else is rejected with error code `bad_encoding`.

## Duplicates

A file with an unchanged content hash is skipped and does not count against the plan. Uploading a changed file under the same name replaces the earlier version.
