"""Tests for the reference Ops Toolkit. Run: pytest -q"""
import pytest

from ops_toolkit import (Device, audit_config, ip_in_subnet, is_valid_ip, load_inventory,
                         load_inventory_report, load_policy, normalize_hostname, parse_hostname, subnet_info)
from ops_toolkit.parsers import parse_auth_line, parse_firewall_line


@pytest.mark.parametrize("ip,ok", [("10.10.0.1", True), ("10.10.0.300", False), ("n/a", False), (" 10.1.1.1 ", True)])
def test_is_valid_ip(ip, ok):
    assert is_valid_ip(ip) is ok


def test_subnet_helpers():
    assert ip_in_subnet("10.10.3.254", "10.10.0.0/22")
    assert not ip_in_subnet("10.10.4.1", "10.10.0.0/22")
    assert subnet_info("10.101.0.0/24")["usable_hosts"] == 254


def test_hostnames():
    assert normalize_hostname("  DC1-CORE-01 ") == "dc1-core-01"
    assert parse_hostname("dc1-srv-db-03")["app"] == "db"
    assert parse_hostname("not a host") is None


def test_inventory_loads_all_formats():
    n = len(load_inventory())
    assert n == 240
    from labkit import DATA_DIR
    assert len(load_inventory(DATA_DIR / "inventory" / "inventory.json")) == n
    assert len(load_inventory(DATA_DIR / "inventory" / "inventory.yaml")) == n


def test_messy_inventory_is_cleaned():
    from labkit import DATA_DIR
    devs, rejected = load_inventory_report(DATA_DIR / "inventory" / "inventory_messy.csv")
    assert len(devs) == 58  # 62 rows - 2 duplicates - 2 invalid IPs (a trailing space is fixable)
    assert all(d.hostname == d.hostname.strip().lower() for d in devs)
    assert {r["row"] for r in rejected}


def test_device_validation():
    with pytest.raises(Exception):
        Device(hostname="x", mgmt_ip="300.1.1.1", site="dc1", role="core")
    d = Device(hostname=" DC1-X-01", mgmt_ip="10.1.1.1", site="dc1", role="core", pci_scope="yes",
               last_patched="01/07/2026", criticality="High")
    assert d.hostname == "dc1-x-01" and d.pci_scope and d.criticality == "high"


def test_auth_line():
    ev = parse_auth_line("Oct  5 10:00:01 dc1-srv-app-01 sshd[1]: Failed password for invalid user admin "
                         "from 203.0.113.9 port 50000 ssh2")
    assert ev["outcome"] == "failed" and ev["invalid_user"] and ev["src_ip"] == "203.0.113.9"
    assert parse_auth_line("garbage") is None


def test_firewall_line():
    ok = parse_firewall_line("2026-10-01T00:00:00Z dc1-fw-01 action=deny src=192.0.2.1 dst=10.10.0.5 "
                             "proto=tcp dport=22 rule=default-deny bytes=0")
    assert ok["dport"] == 22
    assert parse_firewall_line("2026-10-01T00:00:00Z dc1-fw-01 action=deny src=1.1.1.1 dport=?22") is None


def test_audit_config():
    policy = load_policy()
    bad = "hostname r1\nline vty 0 4\n transport input telnet ssh\nsnmp-server community public RO\n"
    ids = {f.rule_id for f in audit_config(bad, policy)}
    assert {"TELNET", "SNMP-PUBLIC", "NTP", "SYSLOG"} <= ids
