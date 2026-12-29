"""Linux runner. Only the candidate, runtime libraries and JSON inputs enter the sandbox."""

import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

PYTHON = "/usr/bin/python3"
OUTPUT_LIMIT = 1_048_576
WORKER = """
import json, resource, sys
resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
source, inputs = json.load(sys.stdin)
scope = {"__name__": "solver"}
exec(compile(source, "solver.py", "exec"), scope)
solve = scope["solve"]
json.dump([solve(x) for x in inputs], sys.stdout, allow_nan=False)
"""


class RunError(Exception):
    """A failed trial that should consume a slot and be recorded."""


def environment():
    for tool in ("bwrap", "prlimit", PYTHON):
        if not shutil.which(tool):
            raise ValueError(f"Required sandbox dependency missing: {tool}")
    return {
        "system": platform.platform(),
        "host_python": platform.python_version(),
        "worker": subprocess.check_output([PYTHON, "-IS", "-V"], text=True).strip(),
        "bubblewrap": subprocess.check_output(["bwrap", "--version"], text=True).strip(),
    }


def run(source, inputs, timeout, memory_mb):
    args = [
        "prlimit", f"--as={memory_mb * 1024**2}", f"--cpu={timeout}",
        f"--fsize={OUTPUT_LIMIT}", "--core=0", "--nofile=64", "--",
        "bwrap", "--unshare-all", "--unshare-user", "--disable-userns",
        "--die-with-parent", "--new-session", "--clearenv", "--cap-drop", "ALL",
        "--ro-bind", PYTHON, PYTHON,
    ]
    for name in ("lib", "lib64"):
        if Path("/usr", name).exists():
            args.extend(["--ro-bind", f"/usr/{name}", f"/usr/{name}"])
            args.extend(["--symlink", f"usr/{name}", f"/{name}"])
    args.extend(["--remount-ro", "/", PYTHON, "-ISB", "-c", WORKER])
    data = json.dumps([source, inputs], allow_nan=False).encode()
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        start = time.perf_counter()
        try:
            result = subprocess.run(args, input=data, stdout=out, stderr=err,
                                    timeout=timeout, env={"PATH": os.defpath})
        except subprocess.TimeoutExpired as exc:
            raise RunError("wall timeout") from exc
        elapsed = (time.perf_counter() - start) * 1000
        if out.tell() >= OUTPUT_LIMIT:
            raise RunError("output limit exceeded")
        if result.returncode:
            err.seek(0)
            raise RunError(f"exit {result.returncode}: {err.read(1000).decode(errors='replace')}")
        out.seek(0)
        try:
            predictions = json.loads(out.read(), parse_constant=reject_constant, parse_float=finite)
        except (ValueError, RecursionError) as exc:
            raise RunError("invalid JSON output") from exc
    if not isinstance(predictions, list) or len(predictions) != len(inputs):
        raise RunError("expected one prediction per input")
    return predictions, round(elapsed, 3)


def finite(token):
    import math
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite float")
    return value


def reject_constant(token):
    raise ValueError(f"invalid JSON constant: {token}")
