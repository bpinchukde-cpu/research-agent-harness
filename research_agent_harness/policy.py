"""The research repository's rules: what a task freezes and what a run refuses.

A policy is named by an import reference, ``"package.module:ATTRIBUTE"``. The
operator chooses it (``--policy`` of the CLI and the MCP server); a task spec
cannot name one. A task records the reference it was created under, and every
run of that task loads that policy again, in whichever process runs it: a task
never runs under rules it was not created under.

Hooks raise ``ValueError`` to refuse. Each one is called before anything is
written: a refused task leaves no task directory, a refused run no run directory.
"""
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import re


def requested_files(requested, tracked, read):
    """Freeze exactly the files the task names."""
    return set(requested)


def read_everything(requested, frozen):
    """Send the agent to every frozen file."""
    return sorted(frozen)


def accept(*_):
    """Refuse nothing."""


def whole_commit(archive, entrypoint, files):
    """Check out every file of the commit."""
    return None


@dataclass(frozen=True)
class Policy:
    """Hooks and names that adapt the harness to one research repository.

    ``context(requested, tracked, read)`` returns every committed path the task
    freezes as context. ``requested`` holds the task's own ``context_files``,
    ``tracked`` every path in the commit, and ``read(path)`` returns a tracked
    file's text at the commit. A returned path the commit lacks refuses the task;
    so does an empty result.

    ``reading(requested, frozen)`` returns, in order, the frozen paths an agent reads
    before it works on the task. ``frozen`` is what ``context`` returned. The rest
    stays in the task: for the audit, and for the agent when a file it reads sends it
    there. The answer must hold every frozen path the task names itself, at least one
    path, and only frozen ones. The task records it as ``reading``.

    ``check_entrypoint(archive, entrypoint)`` sees the commit's ``git archive``
    tar bytes and the run's entry point, a relative POSIX path.

    ``check_inputs(inputs)`` sees each declared input as ``{"source": absolute
    path, "target": relative path, "files": {relative path: sha256}}``; a file
    input lists one file, ``"."``.

    ``checkout(archive, entrypoint, files)`` returns the committed paths the run's
    checkout holds, or ``None`` for the whole commit. ``files`` is a tuple of the
    committed paths the run spec names. A script cannot read a committed file its
    checkout lacks, so a narrow checkout keeps data in the repository from
    passing ``check_inputs`` by. The answer must hold the entry point and every
    path in ``files``, and only paths the commit has. A task that names ``files``
    asks this hook at its creation too; every run asks it.

    ``env_prefix`` names the two variables a run sees: ``<prefix>_RUN_ID`` and
    ``<prefix>_RUN_DIR``. ``sources`` are files whose bytes an attempt receipt
    binds beside the harness's own. ``description`` tells an agent, in a
    sentence or two, what this policy refuses.
    """

    name: str
    context: object = requested_files
    reading: object = read_everything
    check_entrypoint: object = accept
    check_inputs: object = accept
    checkout: object = whole_commit
    env_prefix: str = "RESEARCH_AGENT"
    sources: tuple = ()
    description: str = ""

    def __post_init__(self):
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", self.env_prefix):
            raise ValueError("env_prefix must be an upper-case environment variable name")
        if any(not isinstance(path, (str, Path)) for path in self.sources):
            raise ValueError("policy sources are file paths")


#: Freezes only the named files and refuses nothing.
DEFAULT = Policy(name="default")
DEFAULT_REFERENCE = "research_agent_harness.policy:DEFAULT"


def load_policy(reference):
    """The ``Policy`` that ``"package.module:ATTRIBUTE"`` names."""
    if not isinstance(reference, str) or not re.fullmatch(r"[A-Za-z_][\w.]*:[A-Za-z_]\w*", reference):
        raise ValueError("a policy is named as package.module:ATTRIBUTE")
    module, _, attribute = reference.partition(":")
    try:
        policy = getattr(import_module(module), attribute)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"cannot load policy {reference}: {exc}") from exc
    if not isinstance(policy, Policy):
        raise ValueError(f"{reference} is not a research_agent_harness Policy")
    return policy


__all__ = [
    "DEFAULT",
    "DEFAULT_REFERENCE",
    "Policy",
    "accept",
    "load_policy",
    "read_everything",
    "requested_files",
    "whole_commit",
]
