"""Turn raw logs, metrics and tickets into one feature row per host (module 2.1).

The columns match data/ml/host_weeks.csv (minus the label), so a model trained on
the 26-week history can score the most recent week computed from raw files.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from .parsers import audit_config_dir, parse_auth_log, parse_firewall_log

try:
    from labkit import DATA_DIR
except ImportError:
    from pathlib import Path

    DATA_DIR = Path("data")

LAB_NOW = datetime(2026, 10, 19, tzinfo=timezone.utc)
CRIT_NUM = {"low": 1, "medium": 2, "high": 3, "critical": 4}
NUMERIC_FEATURES = ["failed_logins", "distinct_failed_src", "offhours_logins", "fw_denies", "if_error_rate",
                    "max_util_pct", "cpu_p95", "days_since_patch", "tickets_prev_4w", "config_findings",
                    "criticality_num", "pci_scope"]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Columns every model in the course expects."""
    df = df.copy()
    df["criticality_num"] = df["criticality"].map(CRIT_NUM).fillna(2).astype(int)
    df["pci_scope"] = df["pci_scope"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
    return df


def build_host_features(as_of: datetime = LAB_NOW, days: int = 7) -> pd.DataFrame:
    start = as_of - timedelta(days=days)
    inv = pd.read_csv(DATA_DIR / "inventory" / "inventory.csv")

    auth = pd.DataFrame(parse_auth_log()[0])
    auth = auth[(auth["timestamp"] >= start) & (auth["timestamp"] < as_of)]
    failed = auth[auth["outcome"] != "accepted"]
    acc = auth[auth["outcome"] == "accepted"]
    off = acc[(acc["timestamp"].dt.hour < 7) | (acc["timestamp"].dt.hour >= 19) | (acc["timestamp"].dt.dayofweek >= 5)]

    fw = pd.DataFrame(parse_firewall_log()[0])
    fw = fw[(fw["timestamp"] >= start) & (fw["timestamp"] < as_of) & (fw["action"] == "deny")]
    ip2host = dict(zip(inv["mgmt_ip"], inv["hostname"]))
    denies = fw["dst"].map(ip2host).value_counts()

    m = pd.read_csv(DATA_DIR / "metrics" / "interface_metrics.csv", parse_dates=["timestamp"])
    m = m[(m["timestamp"] >= start) & (m["timestamp"] < as_of)]
    if_stats = m.groupby("hostname").agg(if_error_rate=("in_errors", lambda s: s.mean() * 12),
                                         max_util_pct=("in_util_pct", lambda s: s.quantile(0.95)))
    dm = pd.read_csv(DATA_DIR / "metrics" / "device_metrics.csv", parse_dates=["timestamp"])
    dm = dm[(dm["timestamp"] >= start) & (dm["timestamp"] < as_of)]
    cpu = dm.groupby("hostname")["cpu_pct"].quantile(0.95).rename("cpu_p95")

    t = pd.read_csv(DATA_DIR / "tickets" / "incidents.csv", parse_dates=["opened_at"])
    t = t[(t["opened_at"] >= as_of - timedelta(days=28)) & (t["opened_at"] < as_of)]
    tix = t["hostname"].value_counts()

    cfg = pd.Series([f.hostname for f in audit_config_dir()]).value_counts()

    f = inv[["hostname", "role", "site", "criticality", "pci_scope", "last_patched"]].copy()
    f["failed_logins"] = f["hostname"].map(failed["hostname"].value_counts()).fillna(0).astype(int)
    f["distinct_failed_src"] = f["hostname"].map(failed.groupby("hostname")["src_ip"].nunique()).fillna(0).astype(int)
    f["offhours_logins"] = f["hostname"].map(off["hostname"].value_counts()).fillna(0).astype(int)
    f["fw_denies"] = f["hostname"].map(denies).fillna(0).astype(int)
    f = f.join(if_stats, on="hostname").join(cpu, on="hostname")
    f["if_error_rate"] = f["if_error_rate"].fillna(0).round(2)
    f["max_util_pct"] = f["max_util_pct"].fillna(f["max_util_pct"].median()).round(1)
    f["cpu_p95"] = f["cpu_p95"].fillna(f["cpu_p95"].median()).round(1)
    f["days_since_patch"] = (pd.Timestamp(as_of.date()) - pd.to_datetime(f["last_patched"])).dt.days
    f["tickets_prev_4w"] = f["hostname"].map(tix).fillna(0).astype(int)
    f["config_findings"] = f["hostname"].map(cfg).fillna(0).astype(int)
    f["week_start"] = start.date().isoformat()
    return f.drop(columns=["last_patched"])
