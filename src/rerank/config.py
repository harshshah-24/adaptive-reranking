"""Run settings shared by local and notebook launchers."""

import os
import tomllib
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from typing import Annotated

RunId = Annotated[str, Field(pattern=r"^[a-z0-9-]{1,48}$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class RunConfig(Strict):
    profile: Literal["fixture", "v1"]
    seed: Literal[42]
    depths: tuple[int, ...]
    query_tokens: Literal[64]
    product_tokens: Literal[192]
    pair_tokens: Literal[256]
    gpu_limit: Literal[0.85]
    ram_limit: Literal[0.8]
    shard_size: int = Field(gt=0)
    query_block: int = Field(gt=0)
    precision_tolerance: Literal[0.001]


def load_config(profile: str, run: str, root: Path = Path(".")):
    TypeAdapter(RunId).validate_python(run)
    if profile not in ("v1", "fixture"):
        raise ValueError("invalid profile")
    raw = tomllib.loads((root / "config" / f"{profile}.toml").read_text())
    raw["depths"] = tuple(raw["depths"])
    cfg = RunConfig(**raw)
    if cfg.profile != profile or cfg.depths != (0, 3, 5, 10, 15, 20, 40):
        raise ValueError("profile mismatch")
    return cfg


def run_dir(run: str):
    TypeAdapter(RunId).validate_python(run)
    return Path(os.environ.get("RERANK_HOME", ".local")) / "runs" / run
