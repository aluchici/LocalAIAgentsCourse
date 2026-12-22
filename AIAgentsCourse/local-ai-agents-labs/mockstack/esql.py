"""A small ES|QL interpreter for the mock Elasticsearch.

Supported:  FROM (with index patterns, METADATA), WHERE, EVAL, STATS ... BY, SORT, LIMIT,
            KEEP, DROP, RENAME, plus common functions and aggregations.
Not supported (raises a clear error): ENRICH, DISSECT, GROK, MV_EXPAND, LOOKUP JOIN.

The goal is realism *for agents*: the same queries work against a real
Elasticsearch 8.x/9.x cluster, and mistakes produce ES-like error messages that
an agent can read and recover from.
"""
from __future__ import annotations

import fnmatch
import ipaddress
import math
import re
import statistics
from datetime import datetime, timedelta, timezone

UTC = timezone.utc
DEFAULT_LIMIT = 1000
MAX_LIMIT = 10000


class EsqlError(Exception):
    def __init__(self, reason, etype="verification_exception"):
        super().__init__(reason)
        self.reason, self.etype = reason, etype


# ----------------------------------------------------------------------------- tokenizer
TOKEN_RE = re.compile(r"""
    (?P<ws>\s+)
  | (?P<str>"(?:[^"\\]|\\.)*")
  | (?P<num>\d+\.\d*(?:[eE][+-]?\d+)?|\d+(?:[eE][+-]?\d+)?)
  | (?P<op>==|!=|<=|>=|<|>|\+|-|\*|/|%|\(|\)|,|=)
  | (?P<bt>`[^`]+`)
  | (?P<id>[@A-Za-z_][\w.@*-]*\*?|\*)
""", re.VERBOSE)

TIME_UNITS = {"millisecond": 0.001, "milliseconds": 0.001, "ms": 0.001, "second": 1, "seconds": 1, "sec": 1, "s": 1,
              "minute": 60, "minutes": 60, "min": 60, "m": 60, "hour": 3600, "hours": 3600, "h": 3600,
              "day": 86400, "days": 86400, "d": 86400, "week": 604800, "weeks": 604800, "w": 604800,
              "month": 2592000, "months": 2592000, "year": 31536000, "years": 31536000}
KEYWORDS = {"AND", "OR", "NOT", "LIKE", "RLIKE", "IN", "IS", "NULL", "TRUE", "FALSE", "AS", "BY", "ASC", "DESC", "NULLS", "FIRST", "LAST"}


def tokenize(s):
    pos, out = 0, []
    while pos < len(s):
        m = TOKEN_RE.match(s, pos)
        if not m:
            raise EsqlError(f"line 1:{pos + 1}: token recognition error at: '{s[pos:pos + 10]}'", "parsing_exception")
        pos = m.end()
        kind = m.lastgroup
        val = m.group(kind)
        if kind == "ws":
            continue
        if kind == "str":
            out.append(("str", bytes(val[1:-1], "utf-8").decode("unicode_escape")))
        elif kind == "num":
            out.append(("num", float(val) if any(c in val for c in ".eE") else int(val)))
        elif kind == "bt":
            out.append(("id", val[1:-1]))
        elif kind == "id":
            out.append(("kw", val.upper()) if val.upper() in KEYWORDS else ("id", val))
        else:
            out.append(("op", val))
    out.append(("eof", None))
    return out


# ----------------------------------------------------------------------------- parser (Pratt)
class Parser:
    def __init__(self, tokens):
        self.t, self.i = tokens, 0

    def peek(self, k=0):
        return self.t[self.i + k]

    def next(self):
        tok = self.t[self.i]
        self.i += 1
        return tok

    def accept(self, kind, val=None):
        tok = self.peek()
        if tok[0] == kind and (val is None or tok[1] == val):
            self.i += 1
            return tok
        return None

    def expect(self, kind, val=None):
        tok = self.accept(kind, val)
        if not tok:
            got = self.peek()
            raise EsqlError(f"mismatched input '{got[1]}' expecting {val or kind}", "parsing_exception")
        return tok

    def expr(self, rbp=0):
        left = self.nud()
        while True:
            lbp, handler = self.led_info()
            if lbp <= rbp:
                break
            left = handler(left, lbp)
        return left

    def nud(self):
        tok = self.next()
        k, v = tok
        if k == "num":
            # time span literal: 1 hour, 30 minutes
            nxt = self.peek()
            if nxt[0] == "id" and nxt[1].lower() in TIME_UNITS:
                self.next()
                return ("span", v * TIME_UNITS[nxt[1].lower()])
            return ("lit", v)
        if k == "str":
            return ("lit", v)
        if k == "kw" and v in ("TRUE", "FALSE"):
            return ("lit", v == "TRUE")
        if k == "kw" and v == "NULL":
            return ("lit", None)
        if k == "kw" and v == "NOT":
            return ("not", self.expr(35))
        if k == "op" and v == "-":
            return ("neg", self.expr(70))
        if k == "op" and v == "(":
            e = self.expr()
            self.expect("op", ")")
            return e
        if k == "id":
            if self.peek() == ("op", "("):
                self.next()
                args = []
                if self.peek() == ("op", "*"):
                    self.next(); args.append(("star",))
                elif self.peek() != ("op", ")"):
                    args.append(self.expr())
                    while self.accept("op", ","):
                        args.append(self.expr())
                self.expect("op", ")")
                return ("call", v.upper(), args)
            return ("col", v)
        raise EsqlError(f"extraneous input '{v}'", "parsing_exception")

    def led_info(self):
        k, v = self.peek()
        if k == "kw" and v == "OR":
            return 10, self.binop
        if k == "kw" and v == "AND":
            return 20, self.binop
        if k == "kw" and v == "NOT" and self.peek(1)[0] == "kw" and self.peek(1)[1] in ("LIKE", "RLIKE", "IN"):
            return 40, self.not_special
        if k == "kw" and v in ("LIKE", "RLIKE"):
            return 40, self.like
        if k == "kw" and v == "IN":
            return 40, self.in_
        if k == "kw" and v == "IS":
            return 40, self.is_null
        if k == "op" and v in ("==", "!=", "<", "<=", ">", ">="):
            return 40, self.binop
        if k == "op" and v in ("+", "-"):
            return 50, self.binop
        if k == "op" and v in ("*", "/", "%"):
            return 60, self.binop
        return 0, None

    def binop(self, left, bp):
        op = self.next()[1]
        return ("bin", op, left, self.expr(bp))

    def like(self, left, bp, neg=False):
        op = self.next()[1]
        pat = self.expect("str")[1]
        node = ("like" if op == "LIKE" else "rlike", left, pat)
        return ("not", node) if neg else node

    def in_(self, left, bp, neg=False):
        self.next()
        self.expect("op", "(")
        items = [self.expr()]
        while self.accept("op", ","):
            items.append(self.expr())
        self.expect("op", ")")
        node = ("in", left, items)
        return ("not", node) if neg else node

    def not_special(self, left, bp):
        self.next()
        if self.peek()[1] == "IN":
            return self.in_(left, bp, neg=True)
        return self.like(left, bp, neg=True)

    def is_null(self, left, bp):
        self.next()
        neg = bool(self.accept("kw", "NOT"))
        self.expect("kw", "NULL")
        return ("isnull", left, neg)


# ----------------------------------------------------------------------------- evaluation
def _to_dt(v):
    if isinstance(v, datetime):
        return v
    if isinstance(v, str) and re.match(r"^\d{4}-\d{2}-\d{2}", v):
        try:
            d = datetime.fromisoformat(v.replace("Z", "+00:00"))
            return d if d.tzinfo else d.replace(tzinfo=UTC)
        except ValueError:
            return None
    return None


def _coerce_pair(a, b):
    if isinstance(a, datetime) or isinstance(b, datetime):
        da, db = _to_dt(a), _to_dt(b)
        if da is not None and db is not None:
            return da, db
    return a, b


def _like_to_re(pat):
    out = ""
    for ch in pat:
        out += ".*" if ch == "*" else "." if ch == "?" else re.escape(ch)
    return "^" + out + "$"


AGGS = {"COUNT", "COUNT_DISTINCT", "AVG", "SUM", "MIN", "MAX", "MEDIAN", "PERCENTILE", "VALUES", "STD_DEV"}


def _trunc(dt, seconds):
    if dt is None:
        return None
    if seconds >= 2592000:  # month / year calendar-ish
        return dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0) if seconds < 31536000 else dt.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
    epoch = dt.timestamp()
    return datetime.fromtimestamp(epoch - (epoch % seconds), tz=UTC)


def ev(node, row):
    t = node[0]
    if t == "lit":
        return node[1]
    if t == "span":
        return timedelta(seconds=node[1])
    if t == "col":
        return row.get(node[1])
    if t == "neg":
        v = ev(node[1], row)
        return None if v is None else -v
    if t == "not":
        v = ev(node[1], row)
        return None if v is None else (not v)
    if t == "bin":
        op = node[1]
        if op == "AND":
            a = ev(node[2], row)
            if a is False:
                return False
            b = ev(node[3], row)
            return None if a is None or b is None else bool(a and b)
        if op == "OR":
            a, b = ev(node[2], row), ev(node[3], row)
            return bool(a or b) if (a or b) else (None if a is None and b is None else False)
        a, b = ev(node[2], row), ev(node[3], row)
        if a is None or b is None:
            return None
        a, b = _coerce_pair(a, b)
        try:
            if op == "==": return a == b
            if op == "!=": return a != b
            if op == "<": return a < b
            if op == "<=": return a <= b
            if op == ">": return a > b
            if op == ">=": return a >= b
            if op == "+": return a + b
            if op == "-": return a - b
            if op == "*": return a * b
            if op == "/": return (a // b if isinstance(a, int) and isinstance(b, int) else a / b) if b else None
            if op == "%": return a % b if b else None
        except TypeError:
            raise EsqlError(f"first argument of [{op}] is [{type(a).__name__}] so second argument must also be [{type(a).__name__}] but was [{type(b).__name__}]")
    if t in ("like", "rlike"):
        v = ev(node[1], row)
        if v is None:
            return None
        pat = _like_to_re(node[2]) if t == "like" else "^(?:" + node[2] + ")$"
        return re.match(pat, str(v), re.S) is not None
    if t == "in":
        v = ev(node[1], row)
        return None if v is None else v in [ev(x, row) for x in node[2]]
    if t == "isnull":
        v = ev(node[1], row)
        return (v is not None) if node[2] else (v is None)
    if t == "call":
        return call(node[1], node[2], row)
    if t == "aggref":
        return row.get(node[1])
    raise EsqlError(f"cannot evaluate {t}")


def call(fn, args, row):
    if fn in AGGS:
        raise EsqlError(f"aggregate function [{fn}] is only allowed in STATS")
    a = [ev(x, row) for x in args]
    if fn == "TO_LOWER": return None if a[0] is None else str(a[0]).lower()
    if fn == "TO_UPPER": return None if a[0] is None else str(a[0]).upper()
    if fn == "LENGTH": return None if a[0] is None else len(str(a[0]))
    if fn == "CONCAT": return None if any(x is None for x in a) else "".join(str(x) for x in a)
    if fn == "SUBSTRING": return None if a[0] is None else str(a[0])[int(a[1]) - 1:(int(a[1]) - 1 + int(a[2])) if len(a) > 2 else None]
    if fn == "STARTS_WITH": return None if a[0] is None else str(a[0]).startswith(a[1])
    if fn == "ENDS_WITH": return None if a[0] is None else str(a[0]).endswith(a[1])
    if fn == "TO_STRING": return None if a[0] is None else (a[0].strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z" if isinstance(a[0], datetime) else str(a[0]))
    if fn in ("TO_INTEGER", "TO_LONG", "TO_INT"): return None if a[0] is None else int(float(a[0]))
    if fn in ("TO_DOUBLE",): return None if a[0] is None else float(a[0])
    if fn == "TO_DATETIME": return _to_dt(a[0])
    if fn == "ROUND": return None if a[0] is None else round(a[0], int(a[1]) if len(a) > 1 else 0)
    if fn == "ABS": return None if a[0] is None else abs(a[0])
    if fn == "LOG10": return None if not a[0] else math.log10(a[0])
    if fn == "COALESCE": return next((x for x in a if x is not None), None)
    if fn == "CASE":
        for i in range(0, len(a) - 1, 2):
            if a[i]:
                return a[i + 1]
        return a[-1] if len(a) % 2 == 1 else None
    if fn == "NOW": return datetime.now(UTC)
    if fn in ("DATE_TRUNC", "BUCKET"):
        span, field = (a[0], a[1]) if fn == "DATE_TRUNC" else (a[1], a[0])
        if not isinstance(span, timedelta):
            raise EsqlError(f"{fn} needs a time span such as 1 hour")
        return _trunc(_to_dt(field), span.total_seconds())
    if fn == "DATE_EXTRACT":
        part, d = str(a[0]).lower(), _to_dt(a[1])
        if d is None: return None
        return {"hour_of_day": d.hour, "day_of_week": d.isoweekday(), "day_of_month": d.day, "minute_of_hour": d.minute,
                "month_of_year": d.month, "year": d.year}.get(part)
    if fn == "DATE_DIFF":
        unit, d1, d2 = str(a[0]).lower(), _to_dt(a[1]), _to_dt(a[2])
        if d1 is None or d2 is None: return None
        return int((d2 - d1).total_seconds() / TIME_UNITS.get(unit, 1))
    if fn == "CIDR_MATCH":
        if a[0] is None: return None
        try:
            ip = ipaddress.ip_address(a[0])
        except ValueError:
            return False
        return any(ip in ipaddress.ip_network(c, strict=False) for c in a[1:])
    if fn == "MV_COUNT": return None if a[0] is None else (len(a[0]) if isinstance(a[0], list) else 1)
    raise EsqlError(f"Unknown function [{fn}]")


def agg_value(fn, args, rows):
    if fn == "COUNT":
        if args and args[0][0] == "star":
            return len(rows)
        return sum(1 for r in rows if ev(args[0], r) is not None)
    vals = [ev(args[0], r) for r in rows]
    vals = [v for v in vals if v is not None]
    if fn == "COUNT_DISTINCT": return len(set(map(str, vals)))
    if fn == "VALUES": return sorted(set(vals), key=str)
    if not vals: return None
    if fn == "MIN": return min(vals)
    if fn == "MAX": return max(vals)
    if fn == "SUM": return sum(vals)
    if fn == "AVG": return sum(vals) / len(vals)
    if fn == "MEDIAN": return statistics.median(vals)
    if fn == "STD_DEV": return statistics.pstdev(vals)
    if fn == "PERCENTILE":
        p = ev(args[1], {})
        s = sorted(vals)
        k = (len(s) - 1) * p / 100
        f, c = math.floor(k), math.ceil(k)
        return s[int(k)] if f == c else s[f] + (s[c] - s[f]) * (k - f)
    raise EsqlError(f"Unknown aggregate [{fn}]")


def collect_cols(node, out):
    if not isinstance(node, tuple):
        return
    if node[0] == "col":
        out.add(node[1])
    for x in node[1:]:
        if isinstance(x, tuple):
            collect_cols(x, out)
        elif isinstance(x, list):
            for y in x:
                collect_cols(y, out)


def extract_aggs(node, found):
    """Replace aggregate calls inside a STATS expression with references."""
    if not isinstance(node, tuple):
        return node
    if node[0] == "call" and node[1] in AGGS:
        key = f"__agg{len(found)}"
        found.append((key, node[1], node[2]))
        return ("aggref", key)
    return tuple(extract_aggs(x, found) if isinstance(x, tuple) else ([extract_aggs(y, found) for y in x] if isinstance(x, list) else x) for x in node)


def unparse(node):
    t = node[0]
    if t == "col": return node[1]
    if t == "lit": return repr(node[1])
    if t == "call": return f"{node[1]}({', '.join('*' if a[0] == 'star' else unparse(a) for a in node[2])})"
    if t == "bin": return f"{unparse(node[2])} {node[1]} {unparse(node[3])}"
    if t == "span": return f"{node[1]}s"
    return t


# ----------------------------------------------------------------------------- pipeline
def split_pipes(q):
    parts, cur, inq = [], "", False
    for ch in q:
        if ch == '"':
            inq = not inq
        if ch == "|" and not inq:
            parts.append(cur.strip()); cur = ""
        else:
            cur += ch
    parts.append(cur.strip())
    return [p for p in parts if p]


def run(query: str, source_rows) -> dict:
    """source_rows(index_patterns: list[str]) -> list[flat dict]"""
    cmds = split_pipes(query.strip())
    if not cmds or not cmds[0].upper().startswith(("FROM", "ROW", "SHOW")):
        raise EsqlError("query must start with FROM", "parsing_exception")
    rows, known, order = None, set(), None
    limit = DEFAULT_LIMIT
    for cmd in cmds:
        head = cmd.split(None, 1)[0].upper()
        rest = cmd[len(head):].strip()
        if head == "FROM":
            m = re.match(r"^(.*?)(?:\s+METADATA\s+(.*))?$", rest, re.I | re.S)
            pats = [p.strip() for p in m.group(1).split(",") if p.strip()]
            rows = source_rows(pats)
            for r_ in rows:
                known.update(r_.keys())
            if m.group(2):
                known.update(x.strip() for x in m.group(2).split(","))
        elif head == "WHERE":
            p = Parser(tokenize(rest)); e = p.expr(); p.expect("eof")
            _check(e, known)
            rows = [r_ for r_ in rows if ev(e, r_) is True]
        elif head == "EVAL":
            p = Parser(tokenize(rest))
            assigns = []
            while True:
                name = p.expect("id")[1]
                if p.accept("op", "="):
                    e = p.expr()
                else:
                    e = ("col", name)
                assigns.append((name, e))
                if not p.accept("op", ","):
                    break
            p.expect("eof")
            for name, e in assigns:
                _check(e, known)
                for r_ in rows:
                    r_[name] = ev(e, r_)
                known.add(name)
                if order is not None and name not in order:
                    order.append(name)
        elif head == "STATS":
            rows, known = _stats(rest, rows, known)
            order = list(rows[0].keys()) if rows else sorted(known)
        elif head == "SORT":
            keys = []
            for part in _split_commas(rest):
                toks = part.split()
                field, desc, nulls_first = toks[0].strip("`"), False, None
                for tk in toks[1:]:
                    if tk.upper() == "DESC": desc = True
                    if tk.upper() == "FIRST": nulls_first = True
                    if tk.upper() == "LAST": nulls_first = False
                if field not in known:
                    raise EsqlError(f"Unknown column [{field}]")
                keys.append((field, desc))
            for field, desc in reversed(keys):
                rows.sort(key=lambda r_: _sort_key(r_.get(field)), reverse=desc)
        elif head == "LIMIT":
            try:
                limit = min(int(rest), MAX_LIMIT)
            except ValueError:
                raise EsqlError(f"Invalid LIMIT [{rest}]", "parsing_exception")
            rows = rows[:limit]
        elif head in ("KEEP", "DROP"):
            pats = [x.strip().strip("`") for x in _split_commas(rest)]
            for pt in pats:
                if "*" not in pt and pt not in known:
                    raise EsqlError(f"Unknown column [{pt}]")
            if head == "KEEP":
                ordered = []
                for pt in pats:
                    ordered += [c for c in sorted(known) if fnmatch.fnmatchcase(c, pt) and c not in ordered]
                known_order = ordered
                rows = [{c: r_.get(c) for c in known_order} for r_ in rows]
                known = set(known_order)
                order = list(known_order)
            else:
                drop = {c for c in known if any(fnmatch.fnmatchcase(c, pt) for pt in pats)}
                rows = [{k: v for k, v in r_.items() if k not in drop} for r_ in rows]
                known -= drop
                if order is not None:
                    order = [c for c in order if c not in drop]
        elif head == "RENAME":
            for part in _split_commas(rest):
                a, b = re.split(r"\s+AS\s+", part, flags=re.I)
                a, b = a.strip().strip("`"), b.strip().strip("`")
                if a not in known:
                    raise EsqlError(f"Unknown column [{a}]")
                for r_ in rows:
                    r_[b] = r_.pop(a, None)
                known.discard(a); known.add(b)
                if order is not None:
                    order = [b if c == a else c for c in order]
        elif head in ("ENRICH", "DISSECT", "GROK", "MV_EXPAND", "LOOKUP", "INLINESTATS", "FORK", "CHANGE_POINT"):
            raise EsqlError(f"{head} is not supported by the lab mock (it is valid ES|QL on a real cluster)", "parsing_exception")
        else:
            raise EsqlError(f"mismatched input '{head}' expecting a processing command", "parsing_exception")
    rows = rows[:limit]
    return _to_response(rows, known, order)


def _sort_key(v):
    if v is None:
        return (1, "")
    if isinstance(v, datetime):
        return (0, v.timestamp())
    if isinstance(v, (int, float)):
        return (0, v)
    return (0, str(v))


def _split_commas(s):
    out, depth, cur, inq = [], 0, "", False
    for ch in s:
        if ch == '"': inq = not inq
        if not inq and ch == "(": depth += 1
        if not inq and ch == ")": depth -= 1
        if ch == "," and depth == 0 and not inq:
            out.append(cur.strip()); cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _check(e, known):
    cols = set()
    collect_cols(e, cols)
    for c in cols:
        if c not in known:
            close = [k for k in known if k.split(".")[-1] == c.split(".")[-1]][:3]
            hint = f", did you mean {close}?" if close else ""
            raise EsqlError(f"Unknown column [{c}]{hint}")


def _stats(rest, rows, known):
    m = re.search(r"\s+BY\s+", rest, re.I)
    agg_part, by_part = (rest[:m.start()], rest[m.end():]) if m else (rest, "")
    items = []
    for part in _split_commas(agg_part):
        mm = re.match(r"^([@\w.`]+)\s*=\s*(.+)$", part, re.S)
        name, ex = (mm.group(1).strip("`"), mm.group(2)) if mm else (None, part)
        p = Parser(tokenize(ex)); node = p.expr(); p.expect("eof")
        found = []
        node2 = extract_aggs(node, found)
        if not found:
            raise EsqlError(f"expected an aggregate function in STATS but got [{ex.strip()}]")
        for _, _, args in found:
            for a_ in args:
                if a_[0] != "star":
                    _check(a_, known)
        items.append((name or ex.strip(), node2, found))
    by = []
    for part in _split_commas(by_part):
        mm = re.match(r"^([@\w.`]+)\s*=\s*(.+)$", part, re.S)
        if mm:
            p = Parser(tokenize(mm.group(2))); node = p.expr()
            _check(node, known)
            by.append((mm.group(1).strip("`"), node))
        else:
            f = part.strip().strip("`")
            if f not in known:
                raise EsqlError(f"Unknown column [{f}]")
            by.append((f, ("col", f)))
    groups = {}
    for r_ in rows:
        key = tuple(_hashable(ev(n, r_)) for _, n in by)
        groups.setdefault(key, []).append(r_)
    if not by and not groups:
        groups[()] = []
    out = []
    for key, grp in groups.items():
        rec = {}
        for name, node2, found in items:
            ctx = {k: agg_value(fn, args, grp) for k, fn, args in found}
            rec[name] = ev(node2, ctx)
        for (bname, _), kv in zip(by, key):
            rec[bname] = kv
        out.append(rec)
    names = [i[0] for i in items] + [b[0] for b in by]
    out = [{n: rec.get(n) for n in names} for rec in out]
    return out, set(names)


def _hashable(v):
    return tuple(v) if isinstance(v, list) else v


def _typ(v):
    if isinstance(v, bool): return "boolean"
    if isinstance(v, int): return "long"
    if isinstance(v, float): return "double"
    if isinstance(v, datetime): return "date"
    return "keyword"


def _ser(v):
    if isinstance(v, datetime):
        return v.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if isinstance(v, list):
        return [_ser(x) for x in v]
    return v


def _to_response(rows, known, order=None):
    if order is not None:
        cols = [c for c in order if c in known]
    else:
        cols = sorted(known, key=lambda c: (c != "@timestamp", c))
    types = {}
    for c in cols:
        for r_ in rows:
            v = r_.get(c)
            if v is not None:
                types[c] = _typ(v[0] if isinstance(v, list) and v else v)
                break
        types.setdefault(c, "null")
    return {"columns": [{"name": c, "type": types[c]} for c in cols],
            "values": [[_ser(r_.get(c)) for c in cols] for r_ in rows]}
