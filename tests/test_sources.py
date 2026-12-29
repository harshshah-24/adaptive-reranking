import hashlib
import httpx
import pytest
from rerank import sources


def test_snapshot(tmp_path, monkeypatch):
    files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
        "pytorch_model.bin",
    ]
    seen = []

    def fetch(req):
        if req.url.path.startswith("/api/"):
            return httpx.Response(
                200,
                json={
                    "sha": "abc",
                    "id": "test/demo",
                    "siblings": [
                        {
                            "rfilename": f,
                            "size": 1,
                            "blobId": hashlib.sha1(b"blob 1\0x").hexdigest(),
                            "lfs": {"sha256": hashlib.sha256(b"x").hexdigest()}
                            if f.endswith("safetensors")
                            else None,
                        }
                        for f in files
                    ],
                },
            )
        seen.append(req.url.path)
        return httpx.Response(200, content=b"x")

    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(fetch))
    )
    model = dict(repo="test/demo", revision="abc")
    sources.snapshot(model, tmp_path, True)
    sources.snapshot(model, tmp_path, True)
    assert len(seen) == 4
    (tmp_path / "test/demo/abc/model.safetensors").write_bytes(b"y")
    with pytest.raises(OSError):
        sources.snapshot(model, tmp_path, True)
