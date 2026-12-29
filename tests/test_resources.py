import json
import pytest
from rerank import resources as r


def sample():
    return dict(ram=1000, used=500, occupied=300, gpu=1000, peak=300)


def test_calibration(tmp_path, clock):
    attempts = []

    def measure(n):
        attempts.append(n)
        if n > 4:
            raise MemoryError
        return [1 / n] * 128

    out = tmp_path / "calibration.json"
    assert r.calibrate("live", {"model": "fake"}, measure, out, sample, clock) == 4
    assert attempts == [1] * 5 + [2] * 5 + [4] * 5 + [8]
    assert json.loads(out.read_text())["attempts"][-1]["status"] == "capacity"


def test_memory():
    assert r.fits(dict(sample(), occupied=850, used=800))
    assert not r.fits(dict(sample(), occupied=851))
    assert not r.fits(dict(sample(), used=801))
    assert not r.fits(sample(), 280, 0)


def test_gpu_loss(monkeypatch, tmp_path):
    from rerank.artifacts import commit, resume_stage, verify_manifest, write_shard

    monkeypatch.setattr(r, "sample_memory", sample)
    m = resume_stage(tmp_path, "demo", "pilot", "fixture", {}, {}, False)
    m = commit(tmp_path, m, "running", write_shard(tmp_path, "completed", b"ok", 2))
    calls = []

    def work(n):
        calls.append(n)
        (tmp_path / "next.part").write_bytes(b"incomplete")
        raise r.CapacityError("free GPU gone")

    def save():
        commit(tmp_path, m, "interrupted", reason="capacity")

    import socket

    monkeypatch.setattr(
        socket.socket, "connect", lambda *a: pytest.fail("unexpected network")
    )
    with pytest.raises(r.CapacityError):
        r.retry_offline("offline", 4, work, save)
    assert calls == [4, 1]
    assert verify_manifest(tmp_path, m.fingerprint, False).count == 2
    calls.clear()
    with pytest.raises(r.CapacityError):
        r.retry_offline("offline", 4, work, save, timed=True)
    assert calls == [4]
