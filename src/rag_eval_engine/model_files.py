"""Download model files once and refuse any that are not the expected ones."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path


def fetch(url: str, sha256: str, cache_dir: Path) -> Path:
    target = cache_dir / f"{sha256[:16]}-{url.rsplit('/', 1)[-1]}"
    if target.exists():
        return target
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir) as scratch:
        part = Path(scratch) / "part"
        urllib.request.urlretrieve(url, part)
        with part.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != sha256:
            raise RuntimeError(f"Unexpected checksum for {url}: {digest}")
        os.replace(part, target)
    return target


def import_runtime():  # type: ignore[no-untyped-def]
    try:
        import onnxruntime
        import tokenizers
    except ImportError as exc:
        raise RuntimeError(
            'EMBEDDING_PROVIDER=local needs extra packages: pip install -e ".[local]"'
        ) from exc
    return onnxruntime, tokenizers
