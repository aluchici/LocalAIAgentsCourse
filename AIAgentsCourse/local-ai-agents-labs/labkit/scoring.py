"""Scorecards: save results of each lab so later labs (and the final demo) can compare them."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from .config import RESULTS, CFG


def _plain(v):
    if hasattr(v, "item"):          # numpy scalar -> python
        return v.item()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def save(name: str, card: dict, details: pd.DataFrame | None = None, notes: str = "") -> None:
    """Save a scorecard to results/<name>.json (and details to results/<name>.csv)."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    card = _plain(card)
    rec = {"name": name, "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "profile": CFG.profile,
           "user": CFG.user, "models": {k: v for k, v in CFG.models.items() if k != "compare"}, "metrics": card, "notes": notes}
    (RESULTS / f"{name}.json").write_text(json.dumps(rec, indent=2, default=str))
    if details is not None:
        details.to_csv(RESULTS / f"{name}.csv", index=False)
    print(f"saved scorecard -> results/{name}.json")


def load(name: str) -> dict | None:
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_all(prefix: str = "") -> pd.DataFrame:
    rows = []
    for p in sorted(RESULTS.glob(f"{prefix}*.json")):
        r = json.loads(p.read_text())
        rows.append({"scorecard": r["name"], "saved_at": r["saved_at"], **r["metrics"]})
    return pd.DataFrame(rows)


def compare(names: list[str], metrics: list[str] | None = None) -> pd.DataFrame:
    recs = [load(n) for n in names]
    df = pd.DataFrame([{"scorecard": r["name"], **r["metrics"]} for r in recs if r]).set_index("scorecard")
    return df[metrics] if metrics else df
