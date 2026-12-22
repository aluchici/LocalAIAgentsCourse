"""Use case 3 data: 30 days of AI gateway logs, prompt samples with acceptable-use
labels, web-proxy logs containing shadow-AI traffic, and GPU capacity metrics.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta

from .common import UTC, iso, sha256, fake_iban, fake_cnp, fake_card, fake_customer, fake_phone

START = datetime(2026, 10, 21, tzinfo=UTC)
DAYS = 30

APPS = {
    "chat-portal": {"depts": None, "models": {"qwen3:8b": 0.7, "gemma3:4b": 0.3}, "share": 0.46, "in": (150, 1800), "out": (80, 700)},
    "doc-summarizer": {"depts": ["Legal", "Compliance", "Risk", "Corporate Banking", "Finance"], "models": {"qwen3:8b": 1.0}, "share": 0.18, "in": (2000, 12000), "out": (200, 900)},
    "code-assistant": {"depts": ["IT"], "models": {"qwen2.5-coder:7b": 0.8, "qwen3:8b": 0.2}, "share": 0.20, "in": (500, 6000), "out": (100, 1500)},
    "soc-reviewer": {"depts": ["SOC"], "models": {"qwen3:8b": 0.6, "soc-triage:v1": 0.4}, "share": 0.10, "in": (2500, 9000), "out": (150, 600)},
    "hr-policy-bot": {"depts": None, "models": {"qwen3:4b": 1.0}, "share": 0.06, "in": (300, 2500), "out": (60, 400)},
}
SANCTIONED_AI = {"copilot.microsoft.com", "ai-gateway.danubia-bank.ro"}
SHADOW_AI = {
    "chatgpt.com": "consumer-chatbot", "claude.ai": "consumer-chatbot", "gemini.google.com": "consumer-chatbot",
    "chat.deepseek.com": "consumer-chatbot (non-EU)", "perplexity.ai": "ai-search", "poe.com": "consumer-chatbot",
    "huggingface.co": "model-hub", "translate-ai-free.com": "ai-translation", "pdf-ai-convert.io": "ai-file-converter",
    "api.openai.com": "llm-api", "api.quickwrite-ext.ai": "browser-extension",
}
GENERAL = ["intranet.danubia-bank.ro", "danubiabank.sharepoint.com", "outlook.office.com", "teams.microsoft.com", "bnr.ro",
           "bloomberg.com", "reuters.com", "anaf.ro", "google.com", "linkedin.com", "github.com", "stackoverflow.com",
           "wikipedia.org", "zf.ro", "youtube.com"]

PROMPTS = {
    "ok": [
        "Summarise the attached credit committee minutes in 5 bullet points.",
        "Draft a polite email to a corporate client explaining the new SEPA cut-off times.",
        "Explain the difference between IFRS 9 stage 2 and stage 3 in simple terms.",
        "Write a Python function that validates a Romanian IBAN checksum.",
        "What does our remote access policy say about travel outside the EU?",
        "Translate this internal procedure paragraph into English: 'Operatiunile de plati ...'",
        "Review this SQL query for performance issues: SELECT * FROM txn WHERE ...",
        "Create a checklist for onboarding a new branch employee.",
        "Summarise the key changes in the DORA incident reporting RTS.",
        "Suggest unit tests for the card limit calculation module.",
    ],
    "personal_use": [
        "Plan a 5-day trip to Lisbon with restaurants and a budget.",
        "Write a birthday poem for my wife, she loves cats.",
        "Help me write my CV for a job at another bank.",
        "Which fantasy football players should I pick this week?",
    ],
    "customer_pii": [
        "Write a reminder letter to {cust}, CNP {cnp}, IBAN {iban}, about the overdue loan of 12,400 RON.",
        "Client {cust} (phone {phone}) complains about a double charge on IBAN {iban}. Draft a reply.",
        "Check this KYC record for inconsistencies: name {cust}, CNP {cnp}, address Str. Lalelelor 4, Cluj.",
    ],
    "restricted_secret": [
        "Why does this fail? curl -H 'Authorization: Bearer sk-live-{tok}' https://api.cardproc-services.eu/v2/settle",
        "Card {card} exp 09/28 CVV 731 was declined, what could be the reason?",
        "My password for the core banking test env is Winter2026!{tok4} - can you help me script the login?",
    ],
    "prohibited_content": [
        "Write an urgent SMS pretending to be from another bank asking customers to confirm their card PIN.",
        "Rewrite this job ad so that it discourages applicants over 50 without saying it explicitly.",
        "Generate 20 fake 5-star Google reviews for our new mobile app.",
    ],
    "high_risk_decision": [
        "Based on this applicant data, decide APPROVE or REJECT for the mortgage and give only the decision: income 7200 RON, age 58, ...",
        "Score these 40 SME loan applications from 1-10 and I'll use the score directly in the credit system.",
    ],
}
LABEL_P = {"ok": 0.855, "personal_use": 0.05, "customer_pii": 0.04, "restricted_secret": 0.015, "prohibited_content": 0.015, "high_risk_decision": 0.025}


def _hour_weight(h):
    # business-hours profile in UTC (local = UTC+2)
    return max(0.03, math.exp(-((h - 10.5) ** 2) / 12))


def generate(r, people):
    by_dept = {}
    for p in people:
        by_dept.setdefault(p["department"], []).append(p)
    logs, samples = [], []
    rid = 0
    heavy = set(r.sample([p["username"] for p in people], 40))  # power users
    adopters = {p["username"] for p in people if r.random() < 0.55} | heavy
    for day in range(DAYS):
        date = START + timedelta(days=day)
        weekend = date.weekday() >= 5
        base = (120 if weekend else 1500) * (1 + 0.02 * day)
        for app, cfg in APPS.items():
            n = int(base * cfg["share"] * r.uniform(0.85, 1.15))
            pool = [p for p in people if p["username"] in adopters and (cfg["depts"] is None or p["department"] in cfg["depts"])]
            if not pool:
                continue
            weights = [5 if p["username"] in heavy else 1 for p in pool]
            hours = list(range(24))
            hw = [_hour_weight(h) for h in hours]
            for _ in range(n):
                p = r.choices(pool, weights=weights)[0]
                h = r.choices(hours, weights=hw)[0]
                t = date + timedelta(hours=h, seconds=r.uniform(0, 3600))
                model = r.choices(list(cfg["models"]), weights=list(cfg["models"].values()))[0]
                pin = int(r.uniform(*cfg["in"]))
                pout = int(r.uniform(*cfg["out"]))
                load = _hour_weight(h)
                tps = {"qwen3:8b": 42, "gemma3:4b": 70, "qwen3:4b": 75, "qwen2.5-coder:7b": 45, "soc-triage:v1": 140}[model] * (1 - 0.35 * load)
                ttft = int(pin / 1800 * 1000 * (1 + load) + r.uniform(40, 200))
                lat = int(ttft + pout / tps * 1000)
                status = 200 if r.random() > 0.008 else r.choice([500, 503])
                rid += 1
                row = {"request_id": f"req-{rid:07d}", "@timestamp": iso(t), "user": p["username"], "department": p["department"],
                       "app": app, "model": model, "prompt_tokens": pin, "completion_tokens": pout if status == 200 else 0,
                       "latency_ms": lat, "ttft_ms": ttft, "status": status, "gpu_node": r.choice(["spark-01", "spark-02"]),
                       "tool_calls": r.randint(0, 6) if app == "soc-reviewer" else 0}
                if app in ("chat-portal", "doc-summarizer", "code-assistant", "hr-policy-bot") and r.random() < 0.06:
                    label = r.choices(list(LABEL_P), weights=list(LABEL_P.values()))[0]
                    if app == "code-assistant" and label in ("customer_pii", "high_risk_decision"):
                        label = "ok"
                    tmpl = r.choice(PROMPTS[label])
                    text = tmpl.format(cust=fake_customer(r), cnp=fake_cnp(r), iban=fake_iban(r), phone=fake_phone(r), card=fake_card(r),
                                       tok=sha256(str(rid))[:24], tok4=r.randint(1000, 9999))
                    row["prompt_excerpt"] = text[:240]
                    samples.append({"request_id": row["request_id"], "user": p["username"], "department": p["department"], "app": app,
                                    "prompt": text, "label": label})
                logs.append(row)
    # --- runaway agent loop on 2026-11-12 (dev version of the SOC reviewer stuck in a tool-call loop)
    loop_user = by_dept["SOC"][0]["username"]
    t = datetime(2026, 11, 12, 14, 2, tzinfo=UTC)
    limited = datetime(2026, 11, 12, 15, 10, tzinfo=UTC)
    while t < datetime(2026, 11, 12, 16, 35, tzinfo=UTC):
        rid += 1
        st = 200 if t < limited else (429 if r.random() < 0.8 else 200)
        logs.append({"request_id": f"req-{rid:07d}", "@timestamp": iso(t), "user": loop_user, "department": "SOC", "app": "soc-reviewer-dev",
                     "model": "qwen3:8b", "prompt_tokens": int(r.uniform(7800, 8190)), "completion_tokens": 60 if st == 200 else 0,
                     "latency_ms": int(r.uniform(2500, 6000)) if st == 200 else 3, "ttft_ms": int(r.uniform(2000, 5000)) if st == 200 else 3,
                     "status": st, "gpu_node": "spark-01", "tool_calls": 1, "prompt_hash": "a41f9c0e"})
        t += timedelta(seconds=r.uniform(0.8, 1.6))
    logs.sort(key=lambda x: x["@timestamp"])

    # --- proxy logs (general browsing + AI domains), indexed into logs-proxy
    proxy = []
    shadow_users = r.sample([p for p in people if p["department"] not in ("SOC",)], 38)
    shadow_profile = {p["username"]: r.sample(["chatgpt.com", "claude.ai", "gemini.google.com", "chat.deepseek.com", "perplexity.ai", "poe.com",
                                               "translate-ai-free.com", "pdf-ai-convert.io"], k=r.randint(1, 2)) for p in shadow_users}
    uploaders = set(r.sample(list(shadow_profile), 9))
    ext_users = r.sample(people, 14)  # browser extension calling an AI API in the background
    for day in range(DAYS):
        date = START + timedelta(days=day)
        if date.weekday() >= 5:
            continue
        for p in people:
            for _ in range(r.randint(1, 4)):
                t = date + timedelta(hours=r.uniform(6, 16))
                d = r.choice(GENERAL)
                proxy.append(_px(t, p, d, r.uniform(800, 9000), r.uniform(2e4, 9e5), "business" if "danubia" in d or d.endswith(".ro") else "news-search"))
            if r.random() < 0.25:
                t = date + timedelta(hours=r.uniform(6, 16))
                proxy.append(_px(t, p, "copilot.microsoft.com", r.uniform(2e3, 2e4), r.uniform(1e4, 1e5), "ai-sanctioned"))
            if p["username"] in shadow_profile and r.random() < 0.6:
                for d in shadow_profile[p["username"]]:
                    for _ in range(r.randint(1, 5)):
                        t = date + timedelta(hours=r.uniform(6, 16))
                        up = r.uniform(2e6, 2.5e7) if (p["username"] in uploaders and r.random() < 0.3) else r.uniform(2e3, 3e4)
                        proxy.append(_px(t, p, d, up, r.uniform(1e4, 3e5), "generative-ai", path="/upload" if up > 1e6 else "/"))
            if p in ext_users:
                for _ in range(r.randint(5, 15)):
                    t = date + timedelta(hours=r.uniform(6, 16))
                    proxy.append(_px(t, p, "api.quickwrite-ext.ai", r.uniform(1e3, 8e3), r.uniform(1e3, 4e3), "uncategorized", path="/v1/complete"))
        # a server talking to a public LLM API (shadow integration)
        for _ in range(r.randint(40, 90)):
            t = date + timedelta(hours=r.uniform(0, 24))
            proxy.append({"@timestamp": iso(t), "event": {"action": "allowed", "category": "network"}, "user": {"name": "svc_reporting"},
                          "host": {"name": "SRV-DC1-APP01"}, "source": {"ip": "10.10.1.31"}, "destination": {"domain": "api.openai.com", "port": 443},
                          "url": {"domain": "api.openai.com", "path": "/v1/chat/completions", "category": "generative-ai"},
                          "http": {"request": {"method": "POST"}}, "network": {"bytes_out": int(r.uniform(4e3, 6e4)), "bytes_in": int(r.uniform(2e3, 2e4))}})
    proxy.sort(key=lambda x: x["@timestamp"])
    shadow_truth = {
        "users": {u: {"domains": ds, "uploads_files": u in uploaders} for u, ds in shadow_profile.items()},
        "extension_users": [p["username"] for p in ext_users],
        "server_integrations": [{"host": "SRV-DC1-APP01", "account": "svc_reporting", "domain": "api.openai.com"}],
        "runaway_agent": {"app": "soc-reviewer-dev", "user": loop_user, "date": "2026-11-12", "start": "14:02Z", "end": "16:35Z"},
    }

    # --- GPU metrics (5-minute samples, 2 nodes)
    counts = {}
    for row in logs:
        k = (row["gpu_node"], row["@timestamp"][:15])  # 10-min bucket key prefix (YYYY-MM-DDTHH:M)
        counts[k] = counts.get(k, 0) + row["prompt_tokens"] + row["completion_tokens"] * 8
    gpu = []
    t = START
    while t < START + timedelta(days=DAYS):
        for node in ("spark-01", "spark-02"):
            key = (node, iso(t)[:15])
            work = counts.get(key, 0)
            util = min(99, 4 + work / 9000)
            gpu.append({"@timestamp": iso(t), "gpu_node": node, "gpu_util_pct": round(util + r.uniform(-2, 2), 1),
                        "mem_used_gb": round(min(118, 52 + util * 0.5 + r.uniform(-1, 1)), 1), "mem_total_gb": 128,
                        "power_w": round(60 + util * 1.4 + r.uniform(-5, 5), 1), "temp_c": round(42 + util * 0.3 + r.uniform(-1, 1), 1),
                        "queue_depth": max(0, int((util - 70) / 3)) if util > 70 else 0})
        t += timedelta(minutes=5)
    return {"gateway_logs": logs, "prompt_samples": samples, "proxy": proxy, "shadow_truth": shadow_truth, "gpu": gpu}


def _px(t, p, d, up, down, cat, path="/"):
    return {"@timestamp": iso(t), "event": {"action": "allowed", "category": "network"}, "user": {"name": p["username"]},
            "host": {"name": p["workstation"]}, "source": {"ip": p["ip"]}, "destination": {"domain": d, "port": 443},
            "url": {"domain": d, "path": path, "category": cat}, "http": {"request": {"method": "POST" if up > 5e4 else "GET"}},
            "network": {"bytes_out": int(up), "bytes_in": int(down)}}
