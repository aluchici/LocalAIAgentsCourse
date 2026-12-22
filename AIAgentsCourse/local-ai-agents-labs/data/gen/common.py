"""Shared helpers for the synthetic data generators.

Everything is seeded, so `python data/generate_data.py` always produces the
same dataset (ground truth stays stable between course runs).
All people, IPs, domains and organisations are fictional.
External IPs use the RFC 5737 documentation ranges (192.0.2.0/24,
198.51.100.0/24, 203.0.113.0/24).
"""
from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

BANK = "Danubia Bank"
DOMAIN = "danubia-bank.ro"
UTC = timezone.utc

FIRST = ["Andrei", "Maria", "Ioana", "Mihai", "Elena", "Alexandru", "Ana", "Cristian", "Raluca", "Bogdan",
         "Diana", "Stefan", "Laura", "Vlad", "Irina", "Radu", "Simona", "Adrian", "Oana", "Gabriel",
         "Teodora", "Paul", "Carmen", "Victor", "Alina", "Sorin", "Bianca", "Daniel", "Monica", "Florin",
         "Sara", "Tudor", "Roxana", "Lucian", "Ilinca", "Marius", "Corina", "Emil", "Denisa", "Horia",
         "Lena", "Tom", "Priya", "Jonas", "Sofia", "Marco", "Nina", "Omar", "Eva", "Lukas"]
LAST = ["Popescu", "Ionescu", "Popa", "Dumitru", "Stan", "Stoica", "Gheorghe", "Matei", "Ciobanu", "Rusu",
        "Munteanu", "Constantin", "Marin", "Tudor", "Florea", "Dobre", "Barbu", "Nistor", "Lazar", "Ene",
        "Moldovan", "Cristea", "Oprea", "Voicu", "Petrescu", "Neagu", "Iordache", "Sandu", "Toma", "Pavel",
        "Weber", "Rossi", "Novak", "Fischer", "Kovacs", "Haddad", "Larsen", "Meyer", "Silva", "Horvath"]
DEPTS = {
    "Retail Banking": 0.24, "Corporate Banking": 0.10, "Operations": 0.12, "IT": 0.14, "SOC": 0.04,
    "Risk": 0.07, "Compliance": 0.05, "HR": 0.04, "Legal": 0.03, "Marketing": 0.05, "Finance": 0.07,
    "Customer Care": 0.05,
}
CITIES = [("Bucharest", 0.65), ("Cluj-Napoca", 0.15), ("Iasi", 0.1), ("Timisoara", 0.1)]


def rng(seed: int = 42) -> random.Random:
    return random.Random(seed)


def wchoice(r: random.Random, weighted: dict | list):
    if isinstance(weighted, dict):
        items, weights = list(weighted.keys()), list(weighted.values())
    else:
        items, weights = [x[0] for x in weighted], [x[1] for x in weighted]
    return r.choices(items, weights=weights, k=1)[0]


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def strip_accents(s: str) -> str:
    return s.lower().replace(" ", "")


def make_people(r: random.Random, n: int = 420) -> list[dict]:
    """Bank employees. Username = first initial + '.' + last name (deduplicated)."""
    people, used = [], set()
    for i in range(n):
        first, last = r.choice(FIRST), r.choice(LAST)
        base = f"{first[0].lower()}.{last.lower()}"
        uname, k = base, 2
        while uname in used:
            uname, k = f"{base}{k}", k + 1
        used.add(uname)
        dept = wchoice(r, DEPTS)
        city = wchoice(r, CITIES)
        code = {"Bucharest": "BUC", "Cluj-Napoca": "CLJ", "Iasi": "IAS", "Timisoara": "TM"}[city]
        people.append({
            "username": uname,
            "full_name": f"{first} {last}",
            "email": f"{uname}@{DOMAIN}",
            "department": dept,
            "title": _title(r, dept),
            "location": city,
            "workstation": f"WS-{code}-{1000 + i:04d}",
            "ip": f"10.{20 + list(dict(CITIES)).index(city)}.{(i // 200) + 1}.{(i % 200) + 20}",
            "is_admin": False,
            "employee_id": f"E{100000 + i}",
        })
    return people


def _title(r, dept):
    titles = {
        "Retail Banking": ["Relationship Manager", "Branch Officer", "Teller", "Branch Manager"],
        "Corporate Banking": ["Corporate RM", "Credit Analyst", "Trade Finance Officer"],
        "Operations": ["Payments Operator", "Back-office Specialist", "Reconciliation Analyst"],
        "IT": ["System Engineer", "Network Engineer", "DBA", "Developer", "DevOps Engineer", "Service Desk Agent"],
        "SOC": ["SOC Analyst L1", "SOC Analyst L2", "Threat Hunter", "SOC Lead"],
        "Risk": ["Risk Analyst", "Model Validator"], "Compliance": ["AML Analyst", "Compliance Officer"],
        "HR": ["HR Partner", "Recruiter"], "Legal": ["Legal Counsel"], "Marketing": ["Marketing Specialist", "Content Manager"],
        "Finance": ["Financial Controller", "Accountant"], "Customer Care": ["Call Center Agent", "Complaints Specialist"],
    }
    return r.choice(titles[dept])


# ---- fake PII (for the fine-tuning data clean-up exercise) -------------------------

def fake_iban(r: random.Random) -> str:
    bank = r.choice(["DANU", "RNCB", "BTRL", "BRDE", "INGB"])
    return f"RO{r.randint(10, 99)}{bank}{''.join(str(r.randint(0, 9)) for _ in range(16))}"


def fake_phone(r: random.Random) -> str:
    return r.choice(["+40 7", "07"]) + f"{r.randint(20, 99)} {r.randint(100, 999)} {r.randint(100, 999)}"


def fake_cnp(r: random.Random) -> str:
    """13-digit Romanian personal numeric code look-alike (not checksum-valid on purpose)."""
    return f"{r.choice([1, 2, 5, 6])}{r.randint(50, 99):02d}{r.randint(1, 12):02d}{r.randint(1, 28):02d}{r.randint(1, 52):02d}{r.randint(100, 999)}{r.randint(0, 9)}"


def fake_card(r: random.Random) -> str:
    return "4" + "".join(str(r.randint(0, 9)) for _ in range(15))


def fake_customer(r: random.Random) -> str:
    return f"{r.choice(FIRST)} {r.choice(LAST)}"
