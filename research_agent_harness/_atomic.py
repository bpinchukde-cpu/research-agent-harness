"""Write JSON so that a reader sees either the old file or the new one."""
import json
import os
from pathlib import Path
import tempfile


def write_json_atomic(path, payload, *, indent=1):
    """Encode first, then write a sibling temporary file, fsync it and rename it over ``path``.

    A payload that fails to encode leaves the previous file untouched. On POSIX the
    directory is fsynced too, so the rename reaches storage. A failed write leaves
    no temporary file behind.
    """
    path = Path(path)
    blob = json.dumps(payload, indent=indent)
    descriptor, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name != "nt":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


__all__ = [
    "write_json_atomic",
]
