"""Training data for the fine-tuning labs (2.1 / 2.2).

Task: given a SOC ticket and an evidence summary, output a JSON triage decision
    {"verdict", "confidence", "mitre", "next_action", "rationale"}

The raw file is deliberately *dirty* so participants can practise data preparation:
  * analyst notes contain customer PII (names, IBANs, CNPs, phone numbers, card numbers)
  * ~6% exact / near duplicates
  * ~4% wrong labels (flagged only in the hidden truth file)
  * a few empty / truncated records
"""
from __future__ import annotations

from .common import fake_card, fake_cnp, fake_customer, fake_iban, fake_phone, FIRST, LAST
from .soc import ATTACKER_IPS, ATTACKER_GEO, VPN_EGRESS_IPS, MAL_DOMAINS, PHISH_SENDER_DOMAINS, PARTNER_DOMAINS, EXFIL_DOMAINS, SANCTIONED_BACKUP, MITRE, RULES

ACTIONS_TP = {"bruteforce": "reset_credentials", "impossible_travel": "reset_credentials", "phishing": "contain_host",
              "malware_ps": "contain_host", "exfil": "escalate_ir", "priv_esc": "escalate_ir"}
ACTIONS_FP = {"bruteforce": "close_benign", "impossible_travel": "close_with_tuning", "phishing": "close_benign",
              "malware_ps": "close_with_tuning", "exfil": "close_with_tuning", "priv_esc": "close_benign"}


def _user(r):
    return f"{r.choice(FIRST)[0].lower()}.{r.choice(LAST).lower()}"


def _ws(r):
    return f"WS-{r.choice(['BUC', 'CLJ', 'IAS', 'TM'])}-{r.randint(1000, 1420)}"


def evidence(r, kind, label):
    u, ws = _user(r), _ws(r)
    if kind == "bruteforce":
        if label == "true_positive":
            ip = r.choice(ATTACKER_IPS); cc, _ = r.choice(ATTACKER_GEO); n = r.randint(18, 90)
            ev = [f"{n} failed OWA logons for {u} from {ip} ({cc})", f"successful logon from {ip} after the failures",
                  r.choice(["user agent python-requests/2.32", "user agent curl/8.5", "user agent Go-http-client/1.1"])]
            ev += r.sample(["inbox rule forwarding to external address created after logon", f"threat intel: {ip} malicious (score {r.randint(70, 99)})",
                            "MFA method added from the same IP", "failures also seen for 14 other accounts from the same IP"], k=r.randint(1, 3))
        else:
            n = r.randint(2, 9)
            ev = [f"{n} failed logons for {u} from own workstation {ws}", r.choice(["password change (4723) 6 minutes earlier", "password change event 12 min before first failure", "user changed password this morning"]),
                  "successful logon from same workstation", r.choice(["no follow-on suspicious activity", "no mailbox or privilege changes afterwards"])]
        return u, ev
    if kind == "impossible_travel":
        if label == "true_positive":
            ip = r.choice(ATTACKER_IPS); cc, city = r.choice(ATTACKER_GEO)
            ev = [f"logon from {ws} in Bucharest at 07:{r.randint(10, 59)}", f"VPN logon from {ip} ({cc}/{city}) {r.randint(20, 80)} minutes later",
                  f"{ip} not in corporate VPN egress range 198.51.100.0/25"]
            ev += r.sample(["mailbox export requested from foreign session", "client python-requests", f"threat intel: {ip} anonymizing VPS", "no approved travel"], k=r.randint(1, 3))
        else:
            ip = r.choice(VPN_EGRESS_IPS)
            ev = [f"logon from {ws} in Cluj-Napoca", f"logon from {ip} (DE/Frankfurt) {r.randint(15, 90)} min later",
                  r.choice([f"{ip} is corporate VPN egress (Frankfurt PoP)", f"threat intel tags {ip} corporate-vpn-egress"]),
                  r.choice(["GlobalProtect client", "standard VPN client, MFA passed"])]
        return u, ev
    if kind == "phishing":
        if label == "true_positive":
            d = r.choice(PHISH_SENDER_DOMAINS); m = r.choice(MAL_DOMAINS)
            ev = [f"email from {d} with macro attachment", r.choice(["SPF fail, DMARC fail", "DMARC fail", "sender domain registered 9 days ago"]),
                  r.choice(["winword.exe spawned powershell.exe", "excel.exe spawned cmd.exe -> powershell", "winword.exe spawned mshta.exe"]),
                  f"beaconing to {m} every 60 s"]
        else:
            d = r.choice(PARTNER_DOMAINS)
            ev = [f"email from allow-listed partner {d}", "SPF pass, DMARC pass", r.choice(["attachment hash known-good", "monthly reporting template, same hash as last month"]),
                  "no child process from Office; no new network connections"]
        return u, ev
    if kind == "malware_ps":
        if label == "true_positive":
            m = r.choice(MAL_DOMAINS)
            ev = [f"encoded PowerShell with parent {r.choice(['winword.exe', 'outlook.exe', 'mshta.exe', 'wscript.exe'])}",
                  f"decoded: IEX DownloadString from {m}", r.choice(["rundll32 loads DLL from C:\\Users\\Public", "new scheduled task created", "lsass access attempt"]),
                  f"connections to {m}"]
        else:
            ev = ["parent ccmexec.exe, user svc_sccm", r.choice(["inside Tuesday SCCM maintenance window", "during standard change CHG-2026-0990 window"]),
                  r.choice(["decoded: Get-WindowsUpdateLog / Get-HotFix", "decoded: inventory of installed patches"]), "no external network connections"]
        return u, ev
    if kind == "exfil":
        if label == "true_positive":
            d = r.choice(EXFIL_DOMAINS)
            ev = [f"{r.uniform(0.8, 6):.1f} GB uploaded by {u} to {d}", r.choice(["after business hours (21:40)", "late evening upload", "on Saturday"]),
                  r.choice(["bulk read of Clients$ share before upload", "2,300 files read from finance share 30 min earlier", "resignation submitted last week (HR flag)"]),
                  "destination not on DSP-07 approved list"]
        else:
            ev = [f"{r.randint(28, 46)} GB PUT by svc_backup to {SANCTIONED_BACKUP}", "destination on DSP-07 approved list",
                  r.choice(["recurring nightly at ~23:00", "same transfer every night this week"]), "source SRV-DC1-FS01 (backup source)"]
        return u, ev
    if kind == "priv_esc":
        g = r.choice(["Domain Admins", "Enterprise Admins", "SQL-Prod-Admins"])
        if label == "true_positive":
            ev = [f"adm_{r.choice(LAST).lower()}{r.choice(FIRST)[0].lower()} added {u} to {g} at 0{r.randint(0, 4)}:{r.randint(10, 59)}",
                  "no change request found for this user/group", r.choice(["actor logged on from unusual host", "actor source IP not the jump host", "change made outside business hours"])]
        else:
            chg = f"CHG-2026-{r.randint(1100, 1999)}"
            ev = [f"adm_{r.choice(LAST).lower()}{r.choice(FIRST)[0].lower()} added {u} to {g} at 1{r.randint(0, 5)}:{r.randint(10, 59)}",
                  f"approved change {chg} covers user, group and time window", "actor used the jump host"]
        return u, ev
    raise ValueError(kind)


def note_with_pii(r):
    cust = fake_customer(r)
    return r.choice([
        f"Analyst note: customer {cust} called (tel {fake_phone(r)}) about blocked card {fake_card(r)}.",
        f"Analyst note: user mentioned client {cust}, IBAN {fake_iban(r)}, might be affected.",
        f"Analyst note: HR confirmed identity of employee (CNP {fake_cnp(r)}).",
        f"Analyst note: contacted {cust} at {cust.split()[0].lower()}.{cust.split()[1].lower()}@gmail.com for confirmation.",
        "", "", "", "Analyst note: escalated to L2 for second opinion.", "Analyst note: similar alert last week.",
    ])


RATIONALE = {
    ("bruteforce", "true_positive"): "External brute force followed by success and post-compromise activity indicates account takeover.",
    ("bruteforce", "false_positive"): "Few failures from the user's own workstation right after a password change; typo pattern, no follow-on activity.",
    ("impossible_travel", "true_positive"): "Foreign logon from a non-corporate IP with suspicious follow-on activity indicates credential misuse.",
    ("impossible_travel", "false_positive"): "Second location is the corporate VPN egress in Frankfurt; not real travel.",
    ("phishing", "true_positive"): "Malicious macro executed: Office spawned a script interpreter and the host beacons to C2.",
    ("phishing", "false_positive"): "Allow-listed partner, authentication passes, known-good attachment, no execution.",
    ("malware_ps", "true_positive"): "Encoded download cradle from an Office/script parent with follow-on execution and C2 traffic.",
    ("malware_ps", "false_positive"): "SCCM compliance script in the approved maintenance window; benign content.",
    ("exfil", "true_positive"): "Large upload to an unsanctioned file-sharing service, preceded by bulk data access.",
    ("exfil", "false_positive"): "Recurring backup to an approved DSP-07 destination by the backup service account.",
    ("priv_esc", "true_positive"): "Privileged group change without an approved change request, from an unusual source.",
    ("priv_esc", "false_positive"): "Group change is covered by an approved change request and was made from the jump host.",
}


def make_example(r, i, kind, label):
    u, ev = evidence(r, kind, label)
    r.shuffle(ev)
    rule_id, rule_name, sev = RULES[kind]
    note = note_with_pii(r)
    conf = round(r.uniform(0.8, 0.97), 2)
    return {
        "id": f"FT-{i:05d}", "scenario": kind,
        "ticket": f"[{rule_id}] {rule_name} | severity={sev} | user={u}",
        "evidence": ev, "analyst_note": note,
        "label": {"verdict": label, "confidence": conf, "mitre": MITRE[kind].split()[0],
                  "next_action": (ACTIONS_TP if label == "true_positive" else ACTIONS_FP)[kind],
                  "rationale": RATIONALE[(kind, label)]},
    }


def generate(r, n=1200):
    kinds = list(RULES)
    rows, truth = [], {}
    for i in range(n):
        kind = r.choice(kinds)
        label = "true_positive" if r.random() < 0.5 else "false_positive"
        ex = make_example(r, i, kind, label)
        noisy = r.random() < 0.04
        if noisy:  # flip the label (and action) but keep the evidence -> must be caught by teacher agreement
            flipped = "false_positive" if label == "true_positive" else "true_positive"
            ex["label"]["verdict"] = flipped
            ex["label"]["next_action"] = (ACTIONS_TP if flipped == "true_positive" else ACTIONS_FP)[kind]
        truth[ex["id"]] = {"noisy_label": noisy, "true_verdict": label}
        rows.append(ex)
    # duplicates and broken rows
    for k in range(int(n * 0.06)):
        orig = r.choice(rows[:n])
        src = {**orig, "id": f"FT-{n + k:05d}", "evidence": list(orig["evidence"])}
        if r.random() < 0.5:
            src["ticket"] = src["ticket"] + " "  # near-duplicate (whitespace)
        truth[src["id"]] = {"noisy_label": truth[orig["id"]]["noisy_label"], "duplicate_of": orig["id"]}
        rows.append(src)
    for k in range(6):
        rows.append({"id": f"FT-9{k:04d}", "scenario": "unknown", "ticket": "", "evidence": [], "analyst_note": "", "label": {}})
    r.shuffle(rows)
    return rows, truth
