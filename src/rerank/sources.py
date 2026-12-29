"""Verify immutable local data and upstream model artifacts without executing weights."""

import hashlib
import os
import tomllib
import json
from pathlib import Path
import httpx
from .artifacts import atomic, encode, sha

ALLOWED = {
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "sentencepiece.bpe.model",
    "LICENSE",
    "LICENSE.md",
    "README.md",
    "model.safetensors",
}


def snapshot(model, root, fetch=False):
    repo, rev = model["repo"], model["revision"]
    out = root / repo / rev
    url = f"https://huggingface.co/{repo}"
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        res = client.get(
            f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
        )
        res.raise_for_status()
        meta = res.json()
        if meta["sha"] != rev or meta["id"] != repo:
            raise OSError("wrong model revision")
        files = {
            x["rfilename"]: x for x in meta["siblings"] if x["rfilename"] in ALLOWED
        }
        if (
            not {
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors",
            }
            <= files.keys()
        ):
            raise OSError("missing snapshot files")
        records = {}
        for name, item in sorted(files.items()):
            lfs = item.get("lfs") or {}
            target = out / name
            expected = lfs.get("sha256") or item["blobId"]
            record = {"upstream": expected, "size": item["size"]}
            if fetch or target.exists():
                out.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(target.suffix + ".part")
                if not target.exists():
                    with (
                        client.stream("GET", f"{url}/resolve/{rev}/{name}") as response,
                        tmp.open("wb") as dst,
                    ):
                        response.raise_for_status()
                        for block in response.iter_bytes(1024 * 1024):
                            dst.write(block)
                path = target if target.exists() else tmp
                value = sha(path)
                actual = (
                    value
                    if lfs
                    else hashlib.sha1(
                        f"blob {item['size']}\0".encode() + path.read_bytes()
                    ).hexdigest()
                )
                if path.stat().st_size != item["size"] or actual != expected:
                    raise OSError(f"bad snapshot file {name}")
                if path == tmp:
                    tmp.replace(target)
                record["sha256"] = value
            records[name] = record
        return {**model, "files": records}


def verify_sources(root, home, fetch=False):
    spec = tomllib.loads((root / "config/sources.toml").read_text())
    folder = Path(os.environ.get("RERANK_INPUT", "pilot/local"))
    for name, item in spec["files"].items():
        if sha(folder / name) != item["sha256"]:
            raise OSError(f"source mismatch {name}")
    lock = home / "sources" / "sources.lock.json"
    if fetch and lock.exists():
        old = json.loads(lock.read_bytes())
        for name, model in spec["models"].items():
            record = old["models"][name]
            if (
                record["revision"] != model["revision"]
                or record["repo"] != model["repo"]
            ):
                raise OSError("source history changed")
            for file, attrs in record["files"].items():
                if (
                    file not in ALLOWED
                    or sha(home / "sources" / model["repo"] / model["revision"] / file)
                    != attrs["sha256"]
                ):
                    raise OSError("damaged model cache")
        if old["files"] != spec["files"] or not old["weights_ready"]:
            raise OSError("incompatible data or weights")
        return old
    for key, model in spec["models"].items():
        spec["models"][key] = snapshot(model, home / "sources", fetch)
    spec["weights_ready"] = all(
        "sha256" in v for m in spec["models"].values() for v in m["files"].values()
    )
    if fetch:
        lock = home / "sources" / "sources.lock.json"
        if lock.exists() and lock.read_bytes() != encode(spec):
            raise OSError("trusted source lock mismatch")
        atomic(lock, encode(spec))
    return spec
