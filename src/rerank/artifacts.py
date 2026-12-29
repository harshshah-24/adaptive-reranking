"""Only committed, verified units may be restored."""

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from .contracts import Manifest, Artifact


def now():
    return datetime.now(timezone.utc)


def encode(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


def digest(*parts):
    h = hashlib.sha256()
    for part in parts:
        data = encode(part)
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic(path: Path, content: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
            if sha(tmp) != hashlib.sha256(content).hexdigest():
                raise OSError("incomplete write")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def write_shard(folder, name, data, count):
    item = Artifact(
        path=name, size=len(data), sha256=hashlib.sha256(data).hexdigest(), count=count
    )
    atomic(folder / name, data)
    return item


def verify_file(folder, item):
    p = folder / item.path
    if (
        p.is_symlink()
        or not p.is_file()
        or p.stat().st_size != item.size
        or sha(p) != item.sha256
    ):
        raise OSError(f"invalid artifact {item.path}")


def verify_manifest(folder, fingerprint, complete=True):
    m = Manifest.model_validate_json((folder / "manifest.json").read_bytes())
    if m.fingerprint != digest(m.run, m.stage, m.split, m.inputs, m.seed):
        raise OSError("manifest metadata changed")
    if m.fingerprint != fingerprint or (complete and m.status != "verified"):
        raise OSError("incompatible or incomplete checkpoint")
    if (
        len({f.path for f in m.files}) != len(m.files)
        or sum(f.count for f in m.files) != m.count
    ):
        raise OSError("invalid counts or duplicate units")
    for f in m.files:
        verify_file(folder, f)
    return m


def resume_stage(folder, run, stage, split, inputs, env, resume):
    fp = digest(run, stage, split, inputs, 42)
    if (folder / "manifest.json").exists():
        if not resume:
            raise ValueError("run exists, use --resume")
        old = verify_manifest(folder, fp, False)
        if (old.run, old.stage, old.split, old.inputs) != (run, stage, split, inputs):
            raise OSError("checkpoint identity mismatch")
        return old
    m = Manifest(
        run=run,
        stage=stage,
        split=split,
        fingerprint=fp,
        inputs=inputs,
        environment=env,
        seed=42,
        started=now(),
        updated=now(),
        files=[],
        count=0,
        status="pending",
    )
    return commit(folder, m, "pending")


def commit(folder, m, status, item=None, reason=None):
    files = [*m.files]
    if item:
        if any(f.path == item.path for f in files):
            raise ValueError("duplicate unit")
        verify_file(folder, item)
        files.append(item)
    updated = m.model_copy(
        update=dict(
            status=status,
            updated=now(),
            files=files,
            count=sum(f.count for f in files),
            reason=reason,
        )
    )
    raw = encode(updated.model_dump(mode="json", by_alias=True))
    Manifest.model_validate_json(raw)
    atomic(folder / "manifest.json", raw)
    return updated


def mirror(source, dest, fingerprint):
    import shutil

    m = verify_manifest(source, fingerprint, False)
    dest.mkdir(parents=True, exist_ok=True)
    for item in m.files:
        try:
            verify_file(dest, item)
        except OSError:
            path = dest / item.path
            if path.is_symlink():
                raise OSError("invalid checkpoint path")
            shutil.copyfile(source / item.path, path)
            verify_file(dest, item)
    raw = (source / "manifest.json").read_bytes()
    atomic(dest / "manifest.json", raw)
    if (dest / "manifest.json").read_bytes() != raw:
        raise OSError("checkpoint transfer failed")
    return verify_manifest(dest, fingerprint, False)
