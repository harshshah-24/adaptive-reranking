import json
import sys
import pytest
from rerank.artifacts import resume_stage, verify_manifest, commit, mirror, write_shard
from rerank.cli import fixture_units, run_units, main
from rerank.config import load_config


def start(folder, resume=False, version="e5"):
    return resume_stage(
        folder, "demo", "pilot", "fixture", {"encoder": version}, {}, resume
    )


def test_clean_and_drive_restore(tmp_path, fixtures):
    folder = tmp_path / "local"
    drive = tmp_path / "drive"
    restored = tmp_path / "restored"
    units = fixture_units(load_config("fixture", "demo"))
    m = commit(folder, start(folder), "running")
    with pytest.raises(InterruptedError):
        run_units(folder, m, units, "products-4.json", drive)
    assert (folder / "products-4.json.part").exists()
    old = start(drive, True)
    assert old.count == 4
    mirror(drive, restored, old.fingerprint)
    final = commit(
        restored, run_units(restored, start(restored, True), units), "verified"
    )
    ids = [
        i
        for f in verify_manifest(restored, final.fingerprint).files
        for i in json.loads((restored / f.path).read_bytes())
    ]
    assert ids == [p["id"] for p in fixtures["catalog"]]
    assert len(ids) == len(set(ids))
    assert fixtures["policies"]["harm"] < 0
    assert len(fixtures["judgments"]) == len(fixtures["scores"])


def test_drift_and_partial(tmp_path):
    m = start(tmp_path)
    commit(tmp_path, m, "running", write_shard(tmp_path, "unit", b"xx", 2))
    with pytest.raises(OSError):
        start(tmp_path, True, "new")
    (tmp_path / "unit").write_bytes(b"xy")
    with pytest.raises(OSError):
        start(tmp_path, True)


def test_epoch(tmp_path):
    import random

    rng = random.Random(42)
    order = list(range(13))
    expected = []

    def epoch():
        ids = order.copy()
        rng.shuffle(ids)
        return ids

    expected.append(epoch())
    saved = rng.getstate()
    expected.append(epoch())
    m = start(tmp_path)
    record = json.dumps(
        {
            "epoch": 1,
            "ids": expected[0],
            "random": saved,
            "optimizer": {"step": 1},
            "sampler": order,
            "scaler": 1,
        }
    ).encode()
    commit(tmp_path, m, "running", write_shard(tmp_path, "epoch-1.json", record, 1))
    with pytest.raises(InterruptedError):
        run_units(
            tmp_path,
            start(tmp_path, True),
            [("epoch-1.json", record, 1), ("epoch-2.json", b"unfinished", 1)],
            "epoch-2.json",
        )
    state = json.loads((tmp_path / start(tmp_path, True).files[0].path).read_bytes())
    version, keys, gauss = state["random"]
    rng.setstate((version, tuple(keys), gauss))
    assert [state["ids"], epoch()] == expected


@pytest.mark.parametrize("run", ["../escape", "x" * 49, "A", "demo_123", ""])
def test_id(run):
    with pytest.raises(ValueError):
        load_config("fixture", run)


def test_cli(monkeypatch, tmp_path):
    args = ["rerank", "preflight", "--profile", "fixture", "--run", "demo"]
    monkeypatch.setattr(sys, "argv", args)
    assert main() == 0
    assert main() == 2
    monkeypatch.setattr(sys, "argv", args + ["--resume"])
    assert main() == 0
    (tmp_path / "runs/demo/preflight/products-0.json").write_bytes(b"bad")
    assert main() == 3


def test_extra(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/fixture.toml").write_text(
        open("config/fixture.toml").read() + "typo = 1\n"
    )
    with pytest.raises(ValueError):
        load_config("fixture", "good", tmp_path)
