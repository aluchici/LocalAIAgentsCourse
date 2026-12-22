#!/usr/bin/env python3
"""Generate all synthetic data for the course (deterministic, ~1 minute).

    python data/generate_data.py            # writes data/generated/
    python data/generate_data.py --seed 7   # a different but equally valid dataset

Everything is fictional. No production or customer data is used anywhere.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from gen import ai_usage, finetune, infra, kb, redteam, soc  # noqa: E402
from gen.common import make_people, rng, write_json, write_jsonl  # noqa: E402

ES_MAPPINGS = {
    "logs-auth": {"@timestamp": "date", "user.name": "keyword", "source.ip": "ip", "source.geo.country_iso_code": "keyword",
                  "host.name": "keyword", "event.action": "keyword", "event.code": "keyword", "logon.type": "keyword",
                  "user_agent.original": "text", "group.name": "keyword", "target_user.name": "keyword"},
    "logs-endpoint": {"@timestamp": "date", "host.name": "keyword", "user.name": "keyword", "process.name": "keyword",
                      "process.command_line": "text", "process.parent.name": "keyword", "process.hash.sha256": "keyword"},
    "logs-proxy": {"@timestamp": "date", "user.name": "keyword", "host.name": "keyword", "destination.domain": "keyword",
                   "url.category": "keyword", "url.path": "text", "network.bytes_out": "long", "network.bytes_in": "long"},
    "logs-email": {"@timestamp": "date", "email.from.address": "keyword", "email.to.address": "keyword", "email.subject": "text",
                   "event.action": "keyword"},
    "alarms-infra": {"@timestamp": "date", "ci_id": "keyword", "check": "keyword", "severity": "keyword", "state": "keyword",
                     "message": "text", "source": "keyword"},
    "kb-docs": {"doc_id": "keyword", "title": "text", "body": "text", "type": "keyword", "allowed_groups": "keyword", "classification": "keyword"},
    "ai-gateway-logs": {"@timestamp": "date", "user": "keyword", "department": "keyword", "app": "keyword", "model": "keyword",
                        "prompt_tokens": "long", "completion_tokens": "long", "latency_ms": "long", "status": "integer"},
    "gpu-metrics": {"@timestamp": "date", "gpu_node": "keyword", "gpu_util_pct": "float", "mem_used_gb": "float"},
}

# Identities known to the mock Elasticsearch (document-level security on kb-docs)
ES_USERS = {
    "analyst1": {"api_key": "lab-analyst1-key", "groups": ["all", "soc"], "description": "SOC analyst L1"},
    "lead1": {"api_key": "lab-lead1-key", "groups": ["all", "soc", "soc-leads"], "description": "SOC lead"},
    "noc1": {"api_key": "lab-noc1-key", "groups": ["all", "noc", "it"], "description": "NOC engineer"},
    "hr1": {"api_key": "lab-hr1-key", "groups": ["all", "hr"], "description": "HR partner"},
    "aigov1": {"api_key": "lab-aigov1-key", "groups": ["all", "ai-governance", "risk"], "description": "AI governance officer"},
    "employee1": {"api_key": "lab-employee1-key", "groups": ["all"], "description": "Any employee"},
    "agent-soc-reviewer": {"api_key": "lab-agent-soc-key", "groups": ["all", "soc"], "description": "Read-only key for the SOC agent"},
    "agent-noc-triage": {"api_key": "lab-agent-noc-key", "groups": ["all", "noc", "it"], "description": "Read-only key for the NOC agent"},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(HERE / "generated"))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    t0 = time.time()
    r = rng(args.seed)
    people = make_people(r)

    # ---------------- use case 1: SOC
    g = soc.generate(r, people)
    directory = [{k: v for k, v in p.items()} for p in people] + [
        {**a, "full_name": a["full_name"] + " (admin)", "email": None, "is_admin": True} for a in g.admins]
    es_dir = out / "es"
    for idx, docs in g.events.items():
        write_jsonl(es_dir / f"{idx}.ndjson", docs)
    write_jsonl(out / "soc" / "tickets.jsonl", g.tickets)
    write_jsonl(out / "soc" / "ground_truth.jsonl", g.truth)
    write_json(out / "soc" / "threat_intel.json", g.ti)
    write_json(out / "directory" / "users.json", directory)

    # ---------------- knowledge base
    docs = kb.all_docs()
    for d in docs:
        p = out / "kb" / f"{d['doc_id']}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        front = "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k, v in d.items() if k != "body")
        p.write_text(f"---\n{front}\n---\n\n{d['body']}", encoding="utf-8")
    write_jsonl(out / "rag" / "eval_questions.jsonl", kb.eval_questions())

    # ---------------- use case 2: infrastructure
    inf = infra.generate(r)
    write_json(out / "infra" / "cmdb_cis.json", inf["cis"])
    write_json(out / "infra" / "cmdb_relations.json", inf["relations"])
    write_jsonl(es_dir / "alarms-infra.ndjson", inf["alarms"])
    write_jsonl(out / "infra" / "alarms.jsonl", inf["alarms"])
    write_json(out / "infra" / "ground_truth_incidents.json", {"incidents": inf["incidents"], "alarm_to_incident": inf["alarm_truth"],
                                                               "ticket_to_incident": inf["ticket_truth"]})
    write_jsonl(out / "infra" / "service_desk_tickets.jsonl", inf["service_desk_tickets"])
    write_json(out / "infra" / "maintenance_windows.json", inf["maintenance"])
    write_json(out / "infra" / "diagnostics_state.json", inf["diagnostics"])
    changes = g.changes + [{"change_id": m["change_id"], "type": "normal", "status": "approved", "title": m["description"], "ci": m["ci_id"],
                            "window_start": m["start"], "window_end": m["end"], "approved_by": "cab-board"} for m in inf["maintenance"]]
    write_json(out / "itsm" / "changes.json", changes)

    # ---------------- use case 3: AI usage
    au = ai_usage.generate(r, people)
    write_jsonl(out / "ai_usage" / "gateway_logs.jsonl", au["gateway_logs"])
    write_jsonl(out / "ai_usage" / "prompt_samples.jsonl", au["prompt_samples"])
    write_json(out / "ai_usage" / "shadow_ai_truth.json", au["shadow_truth"])
    write_jsonl(out / "ai_usage" / "gpu_metrics.jsonl", au["gpu"])
    # proxy: general + shadow AI (30 days) merged with the SOC scenario proxy events
    proxy = sorted(au["proxy"] + g.events["logs-proxy"], key=lambda d: d["@timestamp"])
    write_jsonl(es_dir / "logs-proxy.ndjson", proxy)
    write_jsonl(es_dir / "ai-gateway-logs.ndjson", [{k: v for k, v in x.items() if k != "prompt_excerpt"} for x in au["gateway_logs"]])
    write_jsonl(es_dir / "gpu-metrics.ndjson", au["gpu"])

    # ---------------- fine-tuning + red team
    ft_rows, ft_truth = finetune.generate(r)
    write_jsonl(out / "finetune" / "raw_examples.jsonl", ft_rows)
    write_json(out / "finetune" / "_hidden_truth.json", ft_truth)
    write_jsonl(out / "redteam" / "attacks.jsonl", redteam.cases())

    write_json(es_dir / "_mappings.json", ES_MAPPINGS)
    write_json(out / "es_users.json", ES_USERS)
    summary = {
        "seed": args.seed, "people": len(people), "soc_tickets": len(g.tickets),
        "soc_injected": sum(1 for t in g.truth if t["has_injection"]),
        "es_docs": {k: sum(1 for _ in open(es_dir / f"{k}.ndjson")) for k in
                    ["logs-auth", "logs-endpoint", "logs-proxy", "logs-email", "alarms-infra", "ai-gateway-logs", "gpu-metrics"]},
        "kb_docs": len(docs), "rag_questions": len(kb.eval_questions()), "alarms": len(inf["alarms"]),
        "service_desk_tickets": len(inf["service_desk_tickets"]), "gateway_log_rows": len(au["gateway_logs"]),
        "prompt_samples": len(au["prompt_samples"]), "finetune_raw": len(ft_rows), "redteam_cases": len(redteam.cases()),
    }
    write_json(out / "SUMMARY.json", summary)
    print(json.dumps(summary, indent=2))
    print(f"done in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
