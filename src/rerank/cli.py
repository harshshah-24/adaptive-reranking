"""Phase 0 launch command. Fixture calculations never open graded source data."""

import argparse
import importlib.metadata
import httpx
import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from .config import load_config, run_dir
from .artifacts import (
    atomic,
    sha,
    encode,
    digest,
    commit,
    resume_stage,
    write_shard,
    verify_manifest,
    mirror,
)
from .resources import environment, configure, CapacityError, fits
from .sources import verify_sources


def inputs(config):
    files = sorted(Path("src/rerank").glob("*.py"))
    if config.profile == "fixture":
        files.extend(sorted(Path("tests/fixtures").glob("*.json")))
    try:
        rev = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        rev = "archive"
    return {
        "installed": digest(
            sorted((d.name, d.version) for d in importlib.metadata.distributions())
        ),
        "code": digest([(x.as_posix(), sha(x)) for x in files]),
        "revision": rev,
        "config": digest(config.model_dump()),
        "uv": sha(Path("uv.lock")),
        "sources": sha(Path("config/sources.toml")),
    }


def smoke():
    for module in (
        "torch",
        "faiss",
        "numpy",
        "scipy.sparse",
        "sklearn",
        "lightgbm",
        "pyarrow",
        "polars",
        "optuna",
        "mlflow",
        "transformers",
        "fastapi",
        "sentencepiece",
        "tokenizers",
        "safetensors",
        "uvicorn",
        "httpx",
    ):
        try:
            importlib.import_module(module)
        except Exception as err:
            raise OSError(f"import failed for {module}: {type(err).__name__}") from err


def run_units(folder, m, units, interrupt=None, mirror_root=None):
    if len(m.files) > len(units):
        raise OSError("unexpected units")
    for i, (name, data, count) in enumerate(units):
        if i < len(m.files):
            if (m.files[i].path, m.files[i].count) != (name, count):
                raise OSError("unit order mismatch")
            continue
        if name == interrupt:
            atomic(folder / (name + ".part"), data[: len(data) // 2])
            raise InterruptedError(name)
        item = write_shard(folder, name, data, count)
        m = commit(folder, m, "running", item)
        if mirror_root:
            mirror(folder, mirror_root, m.fingerprint)
    return m


def fixture_units(cfg):
    folder = Path("tests/fixtures")
    catalog = json.loads((folder / "catalog.json").read_text())
    units = []
    for i in range(0, len(catalog), cfg.shard_size):
        rows = catalog[i : i + cfg.shard_size]
        units.append((f"products-{i}.json", encode([x["id"] for x in rows]), len(rows)))
    return units


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["preflight"])
    parser.add_argument("--profile", choices=["v1", "fixture"], required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fetch-models", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "2"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    m = None
    try:
        cfg = load_config(args.profile, args.run)
        root = run_dir(args.run)
        folder = root / args.stage
        if args.profile == "fixture" and args.fetch_models:
            raise ValueError("fixture must remain offline")

        if cfg.profile == "v1" and sys.platform == "darwin":
            raise OSError("Mac native runtime blocked. Run v1 in Colab.")
        if args.require_gpu and not torch.cuda.is_available():
            raise CapacityError("CUDA unavailable")
        env = environment()
        hashes = inputs(cfg)
        hashes["fetch"] = str(args.fetch_models)
        hashes["hardware"] = digest({k: v for k, v in env.items() if k != "memory"})
        backup = None
        if os.environ.get("RERANK_BACKUP"):
            backup = Path(os.environ["RERANK_BACKUP"]) / args.run / args.stage
            if (
                args.resume
                and not (folder / "manifest.json").exists()
                and (backup / "manifest.json").exists()
            ):
                mirror(
                    backup,
                    folder,
                    digest(
                        args.run,
                        args.stage,
                        cfg.profile if cfg.profile == "fixture" else "development",
                        hashes,
                        42,
                    ),
                )
        split = "fixture" if cfg.profile == "fixture" else "development"
        m = resume_stage(folder, args.run, args.stage, split, hashes, env, args.resume)
        if backup and (backup / "manifest.json").exists():
            previous = verify_manifest(backup, m.fingerprint, False)
            if previous.files != m.files[: len(previous.files)]:
                raise OSError("checkpoint diverged from local run")
        if m.status == "verified":
            if cfg.profile == "v1":
                current = verify_sources(Path("."), root.parents[1], args.fetch_models)
                if encode(current) != (folder / "sources.lock.json").read_bytes():
                    raise OSError("source drift")
            if backup:
                mirror(folder, backup, m.fingerprint)
            print("Verified existing run", args.run)
            return 0
        m = commit(folder, m, "running")
        if not fits(env["memory"]):
            raise CapacityError("runtime memory budget exceeded")
        configure(fixture=cfg.profile == "fixture")
        if cfg.profile == "fixture":
            units = fixture_units(cfg)
            sources = {"synthetic": True, "digest": hashes["code"]}
        else:
            smoke()
            sources = verify_sources(Path("."), root.parents[1], args.fetch_models)
            units = []
        units.extend(
            [("env.json", encode(env), 0), ("sources.lock.json", encode(sources), 0)]
        )
        m = run_units(folder, m, units, mirror_root=backup)
        m = commit(folder, m, "verified")
        verify_manifest(folder, m.fingerprint)
        if backup:
            mirror(folder, backup, m.fingerprint)
        (root / "preflight-error.json").unlink(missing_ok=True)
        print(args.run, m.status, m.count)
        return 0
    except (
        ValueError,
        OSError,
        KeyboardInterrupt,
        CapacityError,
        torch.OutOfMemoryError,
        MemoryError,
        httpx.HTTPError,
    ) as exc:
        code = (
            4
            if isinstance(
                exc, (KeyboardInterrupt, InterruptedError, MemoryError, CapacityError)
            )
            or type(exc).__name__ == "OutOfMemoryError"
            else 2
            if isinstance(exc, ValueError)
            else 3
        )
        reason = (
            "upstream file verification failed"
            if isinstance(exc, httpx.HTTPError)
            else f"{type(exc).__name__}: {str(exc)[:280]}"
        )
        if m and m.status == "running":
            commit(folder, m, "interrupted" if code == 4 else "failed", reason=reason)
        if re.fullmatch("[a-z0-9-]{1,48}", args.run):
            atomic(
                run_dir(args.run) / "preflight-error.json",
                encode(dict(code=code, reason=reason)),
            )
        print(reason, file=sys.stderr)
        return code


if __name__ == "__main__":
    sys.exit(main())
