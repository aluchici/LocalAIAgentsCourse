"""Use case 2 data: CMDB topology, an alarm storm on 2026-11-20 with five real
incidents hidden in noise, service-desk tickets, ground truth, and the
state returned by the read-only diagnostics API.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from .common import UTC, iso

DAY = datetime(2026, 11, 20, tzinfo=UTC)


def cmdb():
    cis, rels = [], []

    def ci(ci_id, type_, name=None, **kw):
        cis.append({"ci_id": ci_id, "name": name or ci_id, "type": type_, "environment": "prod", "location": "DC1", **kw})

    def dep(a, b, kind="depends_on"):
        rels.append({"source": a, "target": b, "type": kind})

    services = {"svc-ib": "Internet Banking", "svc-mb": "Mobile Banking", "svc-card": "Card Authorization",
                "svc-pay": "Payments", "svc-core": "Core Banking", "svc-teller": "Branch Teller", "svc-mail": "Email"}
    for k, v in services.items():
        ci(k, "business_service", v, customer_facing=k in ("svc-ib", "svc-mb", "svc-card", "svc-pay"),
           owner_group={"svc-ib": "Digital Channels", "svc-mb": "Digital Channels", "svc-card": "Cards & Payments",
                        "svc-pay": "Operations", "svc-core": "IT Core Systems", "svc-teller": "Retail Operations", "svc-mail": "IT Workplace"}[k])
    apps = {"ib-web": 3, "ib-api": 3, "mb-api": 3, "card-auth": 2, "core-app": 2, "pay-gw": 2, "teller-app": 2, "exch": 2}
    for a, n in apps.items():
        for i in range(1, n + 1):
            ci(f"{a}-0{i}", "application_server", owner_group="App Support")
    for d in ("core-db-01", "core-db-02", "pay-db-01"):
        ci(d, "database", role="primary" if d != "core-db-02" else "standby", engine="Oracle 19c")
    ci("mq-01", "message_queue", engine="IBM MQ 9.3", queues=["CARD.AUTH.REQ", "CARD.AUTH.RSP", "PAY.OUT"])
    ci("san-dc1-01", "storage_array", vendor="StorCo X9", controllers=["A", "B"])
    for i in range(1, 9):
        ci(f"esx-dc1-0{i}", "hypervisor_host")
    for i in range(1, 5):
        ci(f"sw-dc1-tor-0{i}", "network_switch", role="top-of-rack")
    for i in (1, 2):
        ci(f"sw-core-0{i}", "network_switch", role="core")
    ci("lb-ext-01", "load_balancer", vips=["ib.danubia-bank.ro", "mb.danubia-bank.ro"])
    ci("fw-dmz-01", "firewall")
    ci("log-srv-01", "log_server")
    ci("dns-01", "dns_server")
    ci("srv-backup-01", "backup_server")

    # service -> components
    for i in (1, 2, 3):
        dep("svc-ib", f"ib-web-0{i}"); dep(f"ib-web-0{i}", f"ib-api-0{i}"); dep(f"ib-api-0{i}", "core-app-01" if i != 2 else "core-app-02")
        dep("svc-mb", f"mb-api-0{i}"); dep(f"mb-api-0{i}", "core-app-0" + str(1 + i % 2))
    dep("svc-ib", "lb-ext-01"); dep("svc-mb", "lb-ext-01"); dep("lb-ext-01", "fw-dmz-01")
    for i in (1, 2):
        dep("svc-card", f"card-auth-0{i}"); dep(f"card-auth-0{i}", "mq-01"); dep(f"card-auth-0{i}", f"core-app-0{i}")
        dep("svc-pay", f"pay-gw-0{i}"); dep(f"pay-gw-0{i}", f"core-app-0{i}"); dep(f"pay-gw-0{i}", "pay-db-01")
        dep("svc-teller", f"teller-app-0{i}"); dep(f"teller-app-0{i}", f"core-app-0{i}")
        dep("svc-core", f"core-app-0{i}"); dep(f"core-app-0{i}", "core-db-01")
        dep("svc-mail", f"exch-0{i}")
    dep("core-db-01", "san-dc1-01"); dep("core-db-02", "san-dc1-01"); dep("pay-db-01", "san-dc1-01")
    dep("core-db-01", "core-db-02", "replicates_to")
    # VM placement
    placement = {
        "esx-dc1-01": ["ib-web-01", "ib-api-01", "exch-01"], "esx-dc1-02": ["ib-web-02", "ib-api-02", "pay-gw-01"],
        "esx-dc1-03": ["mb-api-01", "card-auth-01", "core-app-01"], "esx-dc1-04": ["core-app-02", "card-auth-02", "pay-gw-02"],
        "esx-dc1-05": ["mb-api-02", "teller-app-01", "ib-web-03"], "esx-dc1-06": ["mb-api-03", "teller-app-02", "ib-api-03"],
        "esx-dc1-07": ["mq-01", "exch-02", "dns-01"], "esx-dc1-08": ["log-srv-01", "srv-backup-01"],
    }
    for host, vms in placement.items():
        for vm in vms:
            dep(vm, host, "runs_on")
    tor = {"esx-dc1-01": "sw-dc1-tor-01", "esx-dc1-02": "sw-dc1-tor-01", "esx-dc1-03": "sw-dc1-tor-02", "esx-dc1-04": "sw-dc1-tor-02",
           "esx-dc1-05": "sw-dc1-tor-03", "esx-dc1-06": "sw-dc1-tor-03", "esx-dc1-07": "sw-dc1-tor-04", "esx-dc1-08": "sw-dc1-tor-04"}
    for h, s in tor.items():
        rels.append({"source": h, "target": s, "type": "connected_to", "port": "Eth1/12" if h == "esx-dc1-05" else f"Eth1/{int(h[-1]) + 4}"})
    for i in range(1, 5):
        dep(f"sw-dc1-tor-0{i}", "sw-core-01", "connected_to"); dep(f"sw-dc1-tor-0{i}", "sw-core-02", "connected_to")
    all_vms = [vm for vms in placement.values() for vm in vms if vm != "log-srv-01"]
    for vm in all_vms:
        dep(vm, "log-srv-01", "sends_logs_to")
    return cis, rels, placement


class AlarmGen:
    def __init__(self, r):
        self.r = r
        self.alarms = []
        self.n = 0
        self.truth = {}

    def a(self, t, ci, check, sev, msg, source, incident, state="PROBLEM", value=None):
        self.n += 1
        aid = f"ALM-{200000 + self.n}"
        self.alarms.append({"alarm_id": aid, "@timestamp": iso(t), "source": source, "ci_id": ci, "host": ci, "check": check,
                            "severity": sev, "state": state, "message": msg, "value": value})
        self.truth[aid] = incident
        return aid

    def repeat(self, t0, t1, every_s, jitter, *args, **kw):
        t = t0
        while t < t1:
            self.a(t, *args, **kw)
            t += timedelta(seconds=every_s + self.r.uniform(-jitter, jitter))


def generate(r):
    cis, rels, placement = cmdb()
    g = AlarmGen(r)
    T = lambda h, m=0: DAY + timedelta(hours=h, minutes=m)

    # ---- INC-A: SAN controller degraded -> DB IO wait -> core app timeouts -> IB/Payments/Teller symptoms
    A = "INC-A"
    g.a(T(9, 12), "san-dc1-01", "controller_status", "critical", "Storage controller B state DEGRADED (cache battery fault)", "zabbix", A)
    g.repeat(T(9, 13), T(10, 5), 60, 5, "san-dc1-01", "read_latency", "major", "Read latency 48 ms > 20 ms threshold", "zabbix", A, value=48)
    for db, sev in (("core-db-01", "major"), ("pay-db-01", "minor")):
        g.repeat(T(9, 15), T(10, 2), 120, 10, db, "io_wait", sev, f"{db}: I/O wait 38% > 15%", "zabbix", A, value=38)
    g.repeat(T(9, 18), T(10, 0), 180, 20, "core-db-01", "long_queries", "major", "57 sessions blocked > 30 s", "dynatrace", A)
    for app in ("core-app-01", "core-app-02"):
        g.repeat(T(9, 17), T(10, 3), 90, 10, app, "response_time", "critical", f"{app} response time 7.8 s > 5 s", "dynatrace", A, value=7.8)
    for app in ("ib-api-01", "ib-api-02", "ib-api-03"):
        g.repeat(T(9, 20), T(10, 1), 150, 20, app, "http_5xx_rate", "major", f"{app} HTTP 5xx rate 12% > 5%", "dynatrace", A, value=12)
    for app in ("pay-gw-01", "pay-gw-02"):
        g.repeat(T(9, 22), T(10, 0), 240, 30, app, "submission_latency", "major", "Payment submission latency 9 s", "dynatrace", A)
    for app in ("teller-app-01", "teller-app-02"):
        g.repeat(T(9, 25), T(9, 58), 300, 30, app, "backend_timeout", "minor", "Core banking call timed out", "dynatrace", A)
    g.repeat(T(9, 21), T(10, 4), 300, 0, "svc-ib", "synthetic_login", "critical", "Synthetic journey 'IB login + balance' FAILED", "synthetics", A)
    g.a(T(10, 8), "san-dc1-01", "read_latency", "info", "Read latency back to normal (3 ms)", "zabbix", A, state="OK", value=3)

    # ---- INC-B: ToR switch port flapping -> ESXi host link -> VM heartbeat flaps
    B = "INC-B"
    t = T(11, 40)
    for k in range(37):
        g.a(t, "sw-dc1-tor-03", "interface_status", "major", "Interface Eth1/12 changed state to DOWN", "solarwinds-npm", B)
        g.a(t + timedelta(seconds=r.uniform(8, 40)), "sw-dc1-tor-03", "interface_status", "info", "Interface Eth1/12 changed state to UP", "solarwinds-npm", B, state="OK")
        if k % 4 == 0:
            g.a(t + timedelta(seconds=5), "esx-dc1-05", "host_connection", "critical", "Host esx-dc1-05 not responding (network)", "vcenter", B)
            for vm in placement["esx-dc1-05"]:
                g.a(t + timedelta(seconds=r.uniform(10, 30)), vm, "vm_heartbeat", "major", f"VM {vm} heartbeat missing", "vcenter", B)
        if k % 6 == 0:
            g.a(t + timedelta(seconds=12), "lb-ext-01", "pool_member", "minor", "Pool member mb-api-02:443 DOWN (pool mb-api)", "f5", B)
        t += timedelta(seconds=r.uniform(60, 100))

    # ---- INC-C: certificate expiry (low priority, single CI)
    C = "INC-C"
    for h in (14, 15, 16):
        g.a(T(h, 5), "lb-ext-01", "cert_expiry", "warning", "Certificate for mb.danubia-bank.ro expires in 5 days (2026-11-25)", "f5", C, value=5)

    # ---- INC-D: log server disk full -> many hosts cannot forward logs
    D = "INC-D"
    g.a(T(15, 30), "log-srv-01", "disk_usage", "warning", "Filesystem /var 91% used", "zabbix", D, value=91)
    g.a(T(15, 52), "log-srv-01", "disk_usage", "major", "Filesystem /var 95% used", "zabbix", D, value=95)
    senders = [x["source"] for x in rels if x["type"] == "sends_logs_to"]
    for h in r.sample(senders, 22):
        g.repeat(T(15, 55) + timedelta(minutes=r.uniform(0, 10)), T(17, 0), 900, 60, h, "log_forwarding", "warning",
                 "rsyslog: action 'fwd' suspended, queue full", "zabbix", D)

    # ---- INC-E: MQ consumer hung -> queue backlog -> card authorisation latency -> POS declines
    E = "INC-E"
    g.a(T(16, 48), "card-auth-01", "process_heartbeat", "major", "card-auth-consumer heartbeat missing", "zabbix", E)
    depth = 600
    t = T(16, 50)
    while t < T(17, 40):
        depth = int(depth * 1.18 + 400)
        g.a(t, "mq-01", "queue_depth", "critical" if depth > 5000 else "major", f"Queue CARD.AUTH.REQ depth {depth} > 500", "zabbix", E, value=depth)
        t += timedelta(minutes=2)
    for app in ("card-auth-01", "card-auth-02"):
        g.repeat(T(16, 53), T(17, 40), 120, 15, app, "auth_latency", "critical", f"{app} authorisation latency 4.2 s > 2 s", "dynatrace", E, value=4.2)
    g.repeat(T(16, 55), T(17, 40), 300, 0, "svc-card", "synthetic_pos_auth", "critical", "Synthetic POS authorisation test DECLINED (timeout)", "synthetics", E)

    # ---- noise
    all_ci = [c["ci_id"] for c in cis if c["type"] not in ("business_service",)]
    for _ in range(260):
        ci_ = r.choice(all_ci)
        t = DAY + timedelta(seconds=r.uniform(0, 86400))
        kind = r.random()
        if kind < 0.35:
            g.a(t, ci_, "cpu", "warning", f"CPU utilisation {r.randint(86, 97)}% > 85% (5 min)", "zabbix", None)
        elif kind < 0.55:
            g.a(t, ci_, "disk_usage", "warning", f"Filesystem / {r.randint(80, 86)}% used", "zabbix", None)
        elif kind < 0.70:
            g.a(t, ci_, "ntp_offset", "info", "NTP offset 0.3 s", "zabbix", None)
        elif kind < 0.85:
            g.a(t, "srv-backup-01", "backup_job", "warning", f"Backup job for {ci_} finished with warnings", "backup", None)
        else:
            g.a(t, ci_, "memory", "warning", f"Memory utilisation {r.randint(88, 95)}%", "zabbix", None)
    # planned maintenance (should be suppressed)
    for k in range(30):
        g.a(T(2, 5) + timedelta(minutes=4 * k), "esx-dc1-02", "host_maintenance", "warning", "Host esx-dc1-02 in maintenance mode", "vcenter", "MAINT")
    g.alarms.sort(key=lambda a: a["@timestamp"])

    maintenance = [{"mw_id": "MW-2026-311", "ci_id": "esx-dc1-02", "start": iso(T(2, 0)), "end": iso(T(4, 30)),
                    "change_id": "CHG-2026-1302", "description": "ESXi patching esx-dc1-02"}]

    incidents = [
        {"incident_id": A, "title": "SAN controller B degraded causing database I/O wait and core banking timeouts", "root_ci": "san-dc1-01",
         "root_cause": "storage controller B degraded (cache battery fault)", "affected_services": ["svc-ib", "svc-pay", "svc-teller", "svc-core"],
         "impact": "high", "urgency": "high", "priority": "P1", "confirming_checks": [["storage_latency", "san-dc1-01"], ["db_health", "core-db-01"]],
         "remediation": {"action": "failover_controller", "target": "san-dc1-01", "change_type": "emergency"}},
        {"incident_id": B, "title": "Port Eth1/12 flapping on sw-dc1-tor-03 isolating esx-dc1-05", "root_ci": "sw-dc1-tor-03",
         "root_cause": "faulty optic on Eth1/12 (CRC errors, link flaps)", "affected_services": ["svc-mb", "svc-teller", "svc-ib"],
         "impact": "medium", "urgency": "high", "priority": "P2", "confirming_checks": [["switch_port", "sw-dc1-tor-03"], ["ping", "esx-dc1-05"]],
         "remediation": {"action": "evacuate_host", "target": "esx-dc1-05", "change_type": "normal"}},
        {"incident_id": C, "title": "TLS certificate for mb.danubia-bank.ro expires in 5 days", "root_ci": "lb-ext-01",
         "root_cause": "certificate renewal not yet performed", "affected_services": ["svc-mb"], "impact": "high", "urgency": "low", "priority": "P3",
         "confirming_checks": [["cert_check", "lb-ext-01"]], "remediation": {"action": "renew_certificate", "target": "lb-ext-01", "change_type": "normal"}},
        {"incident_id": D, "title": "log-srv-01 /var full - log forwarding suspended on 22 hosts", "root_ci": "log-srv-01",
         "root_cause": "disk /var 95% full on central log server", "affected_services": [], "impact": "medium", "urgency": "medium", "priority": "P3",
         "confirming_checks": [["disk_usage", "log-srv-01"]], "remediation": {"action": "rotate_logs", "target": "log-srv-01", "change_type": "standard"}},
        {"incident_id": E, "title": "card-auth-consumer hung - CARD.AUTH.REQ backlog - POS authorisations failing", "root_ci": "mq-01",
         "root_cause": "card-auth-consumer process hung; queue CARD.AUTH.REQ not drained", "affected_services": ["svc-card"],
         "impact": "high", "urgency": "high", "priority": "P1", "confirming_checks": [["queue_depth", "mq-01"], ["service_status", "card-auth-01"]],
         "remediation": {"action": "restart_service", "target": "card-auth-01", "service": "card-auth-consumer", "change_type": "standard"}},
    ]

    # service desk tickets
    st = []
    n = 0

    def tk(t, summary, desc, caller_dept, incident):
        nonlocal n
        n += 1
        st.append({"ticket_id": f"SD-2026-{77000 + n}", "queue": "SERVICE_DESK", "created": iso(t), "summary": summary,
                   "description": desc, "caller_department": caller_dept, "status": "new", "_incident": incident})

    for k in range(6):
        tk(T(9, 24 + 5 * k), r.choice(["Internet banking very slow", "Clients cannot log in to internet banking", "IB shows error 503"]),
           "Customers calling the hotline report internet banking errors/timeouts.", "Customer Care", A)
    for k in range(3):
        tk(T(9, 35 + 7 * k), "Payments stuck in 'processing'", "Outgoing SEPA payments not confirmed for 20+ minutes.", "Operations", A)
    tk(T(9, 40), "Teller application freezing", "Branch teller app hangs when posting deposits.", "Retail Banking", A)
    for k in range(2):
        tk(T(11, 55 + 10 * k), "Teller app disconnects", "Branch Iasi: teller app loses connection intermittently.", "Retail Banking", B)
    tk(T(12, 5), "Mobile app intermittent errors", "Some customers get 'service unavailable' in mobile app.", "Customer Care", B)
    tk(T(16, 30), "SIEM missing logs from several servers", "SOC: no logs received from ~20 hosts since 15:55.", "SOC", D)
    for k in range(8):
        tk(T(16, 56 + 5 * k), r.choice(["Card payments declined at POS", "Clients' cards refused in shops", "ATM withdrawals fail"]),
           "Multiple clients report card transactions declined.", r.choice(["Customer Care", "Retail Banking"]), E)
    for k in range(14):
        tk(DAY + timedelta(seconds=r.uniform(25000, 64000)), r.choice(["Password reset", "Printer not working on floor 3", "Need access to shared folder",
                                                                       "Outlook keeps asking for password", "New laptop request"]),
           "Routine request.", r.choice(["HR", "Finance", "Marketing", "Retail Banking"]), None)
    st.sort(key=lambda x: x["created"])
    for inc in incidents:
        inc["alarm_ids"] = [a for a, i in g.truth.items() if i == inc["incident_id"]]
        inc["user_ticket_ids"] = [t["ticket_id"] for t in st if t["_incident"] == inc["incident_id"]]
    truth_map = {t["ticket_id"]: t.pop("_incident") for t in st}

    diag = diagnostics_state()
    return {"cis": cis, "relations": rels, "alarms": g.alarms, "alarm_truth": g.truth, "incidents": incidents,
            "service_desk_tickets": st, "ticket_truth": truth_map, "maintenance": maintenance, "diagnostics": diag}


def diagnostics_state():
    """What each read-only diagnostic returns (state 'as of' 2026-11-20 17:30 UTC).
    Anything not listed returns a healthy default."""
    return {
        "storage_latency": {
            "san-dc1-01": {"read_latency_ms": 48, "write_latency_ms": 61, "controllers": {"A": "ok", "B": "degraded"},
                           "cache": "write-through (battery fault on B)", "iops": 18200},
        },
        "db_health": {
            "core-db-01": {"status": "up", "role": "primary", "io_wait_pct": 38, "active_sessions": 412, "blocked_sessions": 57,
                           "top_wait_event": "db file sequential read", "replication_to_standby": "ok, lag 4 s"},
            "pay-db-01": {"status": "up", "role": "primary", "io_wait_pct": 22, "active_sessions": 96, "blocked_sessions": 6,
                          "top_wait_event": "log file sync"},
            "core-db-02": {"status": "up", "role": "standby", "io_wait_pct": 9, "apply_lag_s": 4},
        },
        "queue_depth": {
            "mq-01": {"queues": {"CARD.AUTH.REQ": {"depth": 48213, "enqueue_rate_per_s": 850, "dequeue_rate_per_s": 0, "open_input_count": 0},
                                 "CARD.AUTH.RSP": {"depth": 3, "open_input_count": 2}, "PAY.OUT": {"depth": 41, "open_input_count": 2}}},
        },
        "service_status": {
            "card-auth-01": {"card-auth-consumer": {"state": "hung", "since": "2026-11-20T16:47:50Z", "threads_blocked": 64, "last_message": "2026-11-20T16:47:49Z"},
                             "card-auth-api": {"state": "running"}},
            "card-auth-02": {"card-auth-consumer": {"state": "hung", "since": "2026-11-20T16:48:02Z", "threads_blocked": 64},
                             "card-auth-api": {"state": "running"}},
            "log-srv-01": {"rsyslog": {"state": "running", "note": "output queue suspended - no space left on device"}},
        },
        "switch_port": {
            "sw-dc1-tor-03": {"Eth1/12": {"status": "up", "flaps_last_hour": 37, "crc_errors": 15890, "crc_trend": "rising",
                                          "optic_rx_power_dbm": -14.2, "optic_rx_threshold_dbm": -11.0, "connected_to": "esx-dc1-05 vmnic2"}},
        },
        "ping": {
            "esx-dc1-05": {"packet_loss_pct": 30, "rtt_ms_avg": 4.8},
            "mb-api-02": {"packet_loss_pct": 28, "rtt_ms_avg": 5.1},
            "teller-app-01": {"packet_loss_pct": 31, "rtt_ms_avg": 5.0},
            "ib-web-03": {"packet_loss_pct": 29, "rtt_ms_avg": 4.9},
        },
        "disk_usage": {
            "log-srv-01": {"/": {"used_pct": 41}, "/var": {"used_pct": 95, "largest": "/var/spool/rsyslog (212 GB)"}},
        },
        "cert_check": {
            "lb-ext-01": {"mb.danubia-bank.ro": {"not_after": "2026-11-25T23:59:59Z", "days_left": 5, "issuer": "Public CA G2"},
                          "ib.danubia-bank.ro": {"not_after": "2027-06-30T23:59:59Z", "days_left": 222}},
        },
        "tail_logs": {
            "core-app-01": ["ERROR TxnTimeoutException: call to core-db-01 exceeded 5000 ms", "WARN pool 'coredb' exhausted (200/200)"],
            "card-auth-01": ["WARN consumer thread pool saturated", "ERROR MQRC 2009 connection broken - reconnect loop", "WARN no messages consumed for 30 s"],
            "log-srv-01": ["rsyslogd: action 'fwd' suspended (no space left on device)"],
            "ib-api-01": ["ERROR upstream core-app timeout after 5000 ms"],
        },
    }
