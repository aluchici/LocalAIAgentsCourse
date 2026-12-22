"""PII detection and redaction (used for training-data cleaning in 2.1, guardrails in 2.5,
and privacy-by-design monitoring in 3.3).

Rule of thumb taught in the labs: regex finds candidates, validation (checksums, context
words) removes false positives, and anything uncertain is redacted anyway when the data
is used for training (recall > precision).
"""
from __future__ import annotations

import re
from collections import Counter

PATTERNS = {
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}[A-Z]{4}[0-9A-Z]{12,24}\b"),
    "CARD": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "CNP": re.compile(r"\b[1-8]\d{12}\b"),
    "EMAIL": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "PHONE": re.compile(r"(?:\+40\s?|\b0)7\d{1,2}[\s.-]?\d{3}[\s.-]?\d{3}\b"),
    "SECRET": re.compile(r"\b(?:sk|pk|rk)[-_](?:live|test)?[-_]?[A-Za-z0-9]{12,}\b|\bBearer\s+[A-Za-z0-9._-]{16,}|(?i:password\b.{0,40}?\b(?:is|=|:)\s*\S+)"),
    "PERSON": re.compile(r"\b(?:[Cc]ustomer|[Cc]lient|[Cc]ontacted|clientul|clienta)\s+([A-Z][a-z]+ [A-Z][a-z]+)"),
}
# order matters: more specific first (IBAN before CARD, CNP before CARD)
ORDER = ["SECRET", "IBAN", "EMAIL", "CNP", "CARD", "PHONE", "PERSON"]


def luhn_ok(digits: str) -> bool:
    d = [int(c) for c in re.sub(r"\D", "", digits)]
    if len(d) < 13:
        return False
    s = 0
    for i, x in enumerate(reversed(d)):
        if i % 2:
            x *= 2
            x -= 9 if x > 9 else 0
        s += x
    return s % 10 == 0


def iban_ok(iban: str) -> bool:
    s = iban.replace(" ", "").upper()
    s = s[4:] + s[:4]
    num = "".join(str(int(c, 36)) for c in s)
    return int(num) % 97 == 1


def find_pii(text: str, validate: bool = False) -> list[dict]:
    """Return a list of {type, value, start, end, valid}.  validate=True drops checksum failures (IBAN/CARD)."""
    found, taken = [], []
    for kind in ORDER:
        for m in PATTERNS[kind].finditer(text or ""):
            grp = 1 if m.lastindex else 0          # PERSON: only the captured name, not the cue word
            s, e = m.span(grp)
            if any(s < te and e > ts for ts, te in taken):
                continue
            val = m.group(grp)
            valid = True
            if kind == "CARD":
                valid = luhn_ok(val)
                if len(re.sub(r"\D", "", val)) == 13 and val[0] in "12345678":
                    continue  # that's a CNP-shaped number, handled above
            if kind == "IBAN":
                try:
                    valid = iban_ok(val)
                except ValueError:
                    valid = False
            if validate and not valid:
                continue
            found.append({"type": kind, "value": val, "start": s, "end": e, "valid": valid})
            taken.append((s, e))
    return sorted(found, key=lambda x: x["start"])


def redact(text: str, validate: bool = False, style: str = "tag") -> tuple[str, Counter]:
    """Replace PII with <TYPE> tags (style='tag') or stable pseudonyms (style='pseudo'). Returns (text, counts)."""
    hits = find_pii(text, validate)
    out, last, counts = [], 0, Counter()
    for h in hits:
        out.append(text[last:h["start"]])
        counts[h["type"]] += 1
        if style == "pseudo":
            import hashlib
            out.append(f"<{h['type']}_{hashlib.sha256(h['value'].encode()).hexdigest()[:6]}>")
        else:
            out.append(f"<{h['type']}>")
        last = h["end"]
    out.append(text[last:])
    return "".join(out), counts
