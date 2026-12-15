"""What a run was made from: its sources, its interpreter and its native binaries.

Standard library only: the run's worker imports this module inside the fence.
"""
import hashlib
import json
import os
from pathlib import Path
import sys

#: Directories never hashed as experiment sources, besides every dot directory.
EXCLUDED_DIRECTORIES = frozenset({"tests", "output", "__pycache__", "target", "node_modules"})
#: Dependency manifests hashed beside the sources.
MANIFESTS = frozenset({"Cargo.lock", "Cargo.toml", "pyproject.toml", "uv.lock", "poetry.lock", "Pipfile.lock"})


def full_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_tree_fingerprint(root):
    """Every Python, Rust and SQL source and dependency manifest under ``root``, dirty files included."""
    root = Path(root).resolve()
    files = {}
    for directory, dirs, names in os.walk(root):
        dirs[:] = [name for name in dirs if not name.startswith(".") and name not in EXCLUDED_DIRECTORIES]
        for name in names:
            path = Path(directory) / name
            if (path.suffix in {".py", ".rs", ".sql"} or name in MANIFESTS
                    or name.startswith("requirements") and name.endswith(".txt")):
                if path.is_symlink():
                    raise ValueError("experiment source symlinks require an explicit snapshot")
                files[path.relative_to(root).as_posix()] = full_sha256(path)
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"source_sha256": hashlib.sha256(encoded).hexdigest(), "source_files": len(files)}


def experiment_fingerprint(root):
    """Sources plus installed versions, numerical settings and loaded native binaries.

    No environment dump, credential values, host name or package installation URLs.
    This is a reproducibility record; it does not build an environment image.
    """
    import platform
    import subprocess
    from importlib.metadata import distributions

    root = Path(root).resolve()
    result = source_tree_fingerprint(root)
    dependencies = {d.metadata["Name"].lower().replace("_", "-"): d.version
                    for d in distributions() if d.metadata.get("Name")}
    native = {}
    for name, module in sorted(list(sys.modules.items())):
        filename = getattr(module, "__file__", None)
        if filename and Path(filename).suffix in {".so", ".pyd", ".dylib"}:
            native[name] = full_sha256(filename)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
    return dict(result, schema_version=2, git_commit=commit.stdout.strip() if commit.returncode == 0 else None,
                python=sys.version, platform=platform.system(), architecture=platform.machine(),
                dependencies=dict(sorted(dependencies.items())), native_extensions=native,
                numerical_environment={key: os.environ.get(key) for key in (
                    "PYTHONHASHSEED", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMBA_NUM_THREADS", "MKL_CBWR", "CUDA_VISIBLE_DEVICES")})


__all__ = [
    "EXCLUDED_DIRECTORIES",
    "experiment_fingerprint",
    "full_sha256",
    "source_tree_fingerprint",
]
