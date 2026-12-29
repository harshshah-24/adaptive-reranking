from datetime import datetime
from typing import Literal
from pydantic import Field
from .config import RunId, Strict


class Artifact(Strict):
    path: str = Field(pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$")
    size: int = Field(ge=0)
    sha256: str = Field(pattern="^[a-f0-9]{64}$")
    count: int = Field(ge=0)


class Manifest(Strict):
    schema_version: Literal[1] = Field(default=1, alias="schema")
    run: RunId
    stage: RunId
    split: Literal["fixture", "development", "train", "validation", "test"]
    fingerprint: str
    inputs: dict[str, str]
    seed: int
    environment: dict
    started: datetime
    updated: datetime
    status: Literal["pending", "running", "verified", "interrupted", "failed"]
    files: list[Artifact]
    count: int
    reason: str | None = None
