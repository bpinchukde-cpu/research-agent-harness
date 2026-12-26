"""Write JSON so that a reader sees either the old file or the new one."""
import json
import os
from pathlib import Path
import tempfile
import time

#: Seconds to retry an access Windows refuses because another process has the file for a
#: moment: it does not open a file that is being renamed over, nor rename over a file that
#: is open. POSIX allows both, so a refusal there is final.
_SHARING_DEADLINE = 5.0 if os.name == "nt" else 0.0


def _retry_refused(access):
    deadline = time.monotonic() + _SHARING_DEADLINE
    while True:
        try:
            return access()
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(.01)


def read_json(path):
    """Read a record that another process may be replacing with ``write_json_atomic``."""
    return json.loads(_retry_refused(lambda: Path(path).read_text(encoding="utf-8")))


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
        _retry_refused(lambda: os.replace(temporary, path))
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
    "read_json",
    "write_json_atomic",
]
