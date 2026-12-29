import pytest
import random
import json
from pathlib import Path


@pytest.fixture
def fixtures():
    return {
        p.stem: json.loads(p.read_text()) for p in Path("tests/fixtures").glob("*.json")
    }


@pytest.fixture
def clock():
    import itertools

    return itertools.count().__next__


@pytest.fixture(autouse=True)
def fixed(monkeypatch, tmp_path):
    random.seed(42)
    monkeypatch.setenv("RERANK_HOME", str(tmp_path))
    monkeypatch.delenv("RERANK_BACKUP", raising=False)
