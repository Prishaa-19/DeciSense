"""Object storage abstraction.

Callers use opaque keys such as `datasets/ds_ab12/table.parquet`. Only this
module knows that the MVP keeps them on the local filesystem; an S3, Azure Blob
or GCS implementation needs to satisfy the same protocol and nothing else changes.
"""

from __future__ import annotations

import shutil
from pathlib import Path, PurePosixPath
from typing import Protocol


class ObjectStore(Protocol):
    def put(self, key: str, data: bytes) -> None: ...

    def get(self, key: str) -> bytes: ...

    def exists(self, key: str) -> bool: ...

    def delete_prefix(self, prefix: str) -> None: ...

    def local_path(self, key: str) -> Path:
        """Return a filesystem path for engines that read files directly (DuckDB, pandas).

        A remote implementation would download to a cache directory and return that path.
        """
        ...


class InvalidObjectKeyError(ValueError):
    pass


class LocalObjectStore:
    def __init__(self, root: Path) -> None:
        self._root = root.resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        posix = PurePosixPath(key)
        if posix.is_absolute() or ".." in posix.parts or "\\" in key or ":" in key or not key:
            raise InvalidObjectKeyError(f"Invalid object key: {key!r}")
        path = (self._root / Path(*posix.parts)).resolve()
        if not path.is_relative_to(self._root):
            raise InvalidObjectKeyError(f"Invalid object key: {key!r}")
        return path

    def put(self, key: str, data: bytes) -> None:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)

    def get(self, key: str) -> bytes:
        return self._resolve(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._resolve(key).is_file()

    def delete_prefix(self, prefix: str) -> None:
        path = self._resolve(prefix.rstrip("/"))
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.is_file():
            path.unlink()

    def local_path(self, key: str) -> Path:
        return self._resolve(key)
