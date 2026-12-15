"""What the tests share: where the package lives, for tests that start it in a subprocess."""
import os
from pathlib import Path

import research_agent_harness

#: The directory that holds the package; a subprocess imports the package from here.
PACKAGE_ROOT = Path(research_agent_harness.__file__).resolve().parents[1]


def subprocess_env(base=None):
    """``base`` (default: this process's environment) with the package importable."""
    env = dict(os.environ if base is None else base)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PACKAGE_ROOT), env.get("PYTHONPATH")]))
    return env
