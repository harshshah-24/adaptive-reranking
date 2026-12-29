"""Capture synthetic P0 evidence separately from ranking metrics."""

import json
import sys
import platform
import subprocess
from pathlib import Path
from xml.etree import ElementTree
from .artifacts import atomic, encode, sha


def check():
    if len(sys.argv) != 1:
        raise SystemExit("Use python -m rerank.checks from the project root")
    import tempfile
    import os

    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "tests.xml"
        env = {**os.environ, "RERANK_HOME": tmp}
        env.pop("RERANK_BACKUP", None)
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", f"--junitxml={report}"],
            env=env,
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "ruff", "check", "src", "tests"], check=True
        )
        cmd = [
            sys.executable,
            "-m",
            "rerank.cli",
            "preflight",
            "--profile",
            "fixture",
            "--run",
            "p0-clean",
        ]
        for extra in [[], ["--resume"]]:
            subprocess.run(cmd + extra, env=env, check=True)
        m = json.loads(
            (Path(tmp) / "runs/p0-clean/preflight/manifest.json").read_text()
        )
        results = {}
        for t in ElementTree.parse(report).iter("testcase"):
            results[t.attrib["name"]] = (
                "skipped" if t.find("skipped") is not None else "passed"
            )
        assert m["count"] == 11 and m["status"] == "verified"
        atomic(
            Path("checks/P0.json"),
            encode(
                dict(
                    profile="fixture",
                    environment=platform.system(),
                    python=platform.python_version(),
                    lock=sha(Path("uv.lock")),
                    verified_ids=m["count"],
                    tests=results,
                    hardware_loss="simulated",
                    drive_restore="simulated using temporary directories",
                    gpu_required=os.getenv("RERANK_REQUIRE_GPU") == "1",
                )
            ),
        )


if __name__ == "__main__":
    check()
