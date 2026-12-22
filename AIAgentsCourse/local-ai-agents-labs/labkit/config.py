"""Central configuration for the labs: URLs, model profile, participant identity."""
from __future__ import annotations

import getpass
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("LAB_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data" / "generated"
RUNTIME = ROOT / "data" / "runtime"
RESULTS = ROOT / "results"
MODELS_DIR = ROOT / "models"


def gpu_memory_gb() -> float | None:
    """Total memory of the first NVIDIA GPU in GB, or None if there is no nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        return float(out[0]) / 1024 if out else None
    except Exception:
        return None


def pick_profile() -> str:
    env = os.environ.get("LAB_PROFILE")
    if env:
        return env
    mem = gpu_memory_gb()
    if mem is None:
        return "cpu"
    return "gpu12" if mem >= 11 else "gpu8" if mem >= 7 else "cpu"


@dataclass
class Config:
    profile: str
    models: dict
    defaults: dict
    hf_models: dict
    licenses: dict
    gateway_url: str = os.environ.get("GATEWAY_URL", "http://localhost:4000")
    ollama_url: str = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    es_url: str = os.environ.get("ES_URL", "http://localhost:9200")
    bank_url: str = os.environ.get("BANK_URL", "http://localhost:8100")
    user: str = field(default_factory=lambda: os.environ.get("LAB_USER") or getpass.getuser())

    def model(self, role: str) -> str:
        """Model name for a role (main, small, judge, teacher, embed, guard, moe)."""
        override = os.environ.get(f"LAB_MODEL_{role.upper()}")
        return override or self.models[role]

    def __repr__(self):
        roles = {k: v for k, v in self.models.items() if k != "compare"}
        return (f"Config(profile={self.profile!r}, user={self.user!r}\n  gateway={self.gateway_url} ollama={self.ollama_url}\n"
                f"  es={self.es_url} bank_apis={self.bank_url}\n  models={roles})")


def load_config() -> Config:
    raw = yaml.safe_load((ROOT / "config" / "models.yaml").read_text())
    prof = pick_profile()
    if prof not in raw["profiles"]:
        raise ValueError(f"unknown LAB_PROFILE {prof!r}; choose one of {list(raw['profiles'])}")
    return Config(profile=prof, models=raw["profiles"][prof], defaults=raw["defaults"], hf_models=raw["hf_models"],
                  licenses=raw.get("licenses", {}))


CFG = load_config()


def hf_path(role: str) -> str:
    """Local folder of a Hugging Face model (from scripts/download_models.py) or the hub id as fallback."""
    repo = CFG.hf_models[role]
    local = MODELS_DIR / "hf" / repo.replace("/", "__")
    return str(local) if local.exists() else repo
