"""Elasticsearch-compatible mock for the labs (port 9200).

Speaks enough of the Elasticsearch 8.x REST API for the course:
  GET  /                              cluster info
  GET  /_cat/indices?format=json      list indices
  PUT  /{index}                       create index (mappings)
  DEL  /{index}                       delete index
  GET  /{index}/_mapping              mappings
  PUT|POST /{index}/_doc/{id}         index a document;  POST /{index}/_doc  (auto id)
  GET  /{index}/_doc/{id}             get a document
  POST /_bulk, /{index}/_bulk         NDJSON bulk (index/create/delete)
  POST /{index}/_search, /_search     Query DSL: bool, match, multi_match, match_phrase, term(s), range,
                                      exists, ids, prefix, wildcard, query_string, knn (+ top-level knn),
                                      aggregations: terms, date_histogram, histogram, filter, avg, sum, min,
                                      max, stats, value_count, cardinality, percentiles, top_hits
  POST /{index}/_count
  POST /_query                        ES|QL (subset, see esql.py)
  POST /{index}/_refresh              no-op

Security (for the document-level-security lab):
  * `Authorization: ApiKey <key>` (or base64 "id:key") or header `es-security-runas-user: <user>`
    identifies a user from data/generated/es_users.json.
  * Documents that have an `allowed_groups` field are only visible to users in one of those groups.
  * Keys whose user name starts with "agent-" are read-only (writes -> 403).
  * No credentials = lab superuser (a real cluster would reject the request).
Every request is appended to data/runtime/es_audit.jsonl.
"""
from __future__ import annotations

import base64
import fnmatch
import hashlib
import json
import math
import os
import re
import threading
import time
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

try:
    from . import esql
except ImportError:  # run as a script
    import esql

ROOT = Path(os.environ.get("LAB_ROOT", Path(__file__).resolve().parents[1]))
GEN = ROOT / "data" / "generated"
RUNTIME = ROOT / "data" / "runtime"
STORE_DIR = RUNTIME / "es_store"
UTC = timezone.utc
TOKEN = re.compile(r"[\w@]+(?:[.\-][\w@]+)*", re.U)


def analyze(text):
    """Very small 'standard analyzer': lowercase, split on non-word chars, also index sub-parts of dotted/hyphenated tokens."""
    out = []
    for tok in TOKEN.findall(str(text).lower()):
        out.append(tok)
        if "." in tok or "-" in tok:
            out.extend(p for p in re.split(r"[.\-]", tok) if p)
    return out


def get_path(doc, path):
    """Resolve 'a.b.c' in nested dicts (and flat dotted keys). Lists are returned as lists."""
    if path in doc:
        return doc[path]
    cur = [doc]
    for part in path.split("."):
        nxt = []
        for c in cur:
            if isinstance(c, dict) and part in c:
                v = c[part]
                nxt.extend(v if isinstance(v, list) else [v])
            elif isinstance(c, list):
                for x in c:
                    if isinstance(x, dict) and part in x:
                        v = x[part]
                        nxt.extend(v if isinstance(v, list) else [v])
        if not nxt:
            # flat dotted key fallback, e.g. {"user.name": ...}
            return None
        cur = nxt
    if len(cur) == 1:
        return cur[0]
    return cur


def flatten(doc, prefix="", out=None):
    out = {} if out is None else out
    for k, v in doc.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flatten(v, key + ".", out)
        elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            # list of objects -> flatten the first level as multi-values
            sub = defaultdict(list)
            for x in v:
                for kk, vv in flatten(x).items():
                    sub[kk].append(vv)
            for kk, vv in sub.items():
                out[f"{key}.{kk}"] = vv if len(vv) > 1 else vv[0]
        else:
            out[key] = v
    return out


def to_dt(v):
    if isinstance(v, datetime):
        return v
    if isinstance(v, (int, float)):
        return datetime.fromtimestamp(v / 1000, tz=UTC)
    if isinstance(v, str):
        m = re.match(r"^now(?:([+-])(\d+)([smhdwMy]))?(?:/([smhdwMy]))?$", v.strip())
        if m:
            d = datetime.now(UTC)
            if m.group(1):
                n = int(m.group(2)) * {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800, "M": 2592000, "y": 31536000}[m.group(3)]
                d = d + timedelta(seconds=n if m.group(1) == "+" else -n)
            return d
        try:
            d = datetime.fromisoformat(v.replace("Z", "+00:00"))
            return d if d.tzinfo else d.replace(tzinfo=UTC)
        except ValueError:
            return None
    return None


def interval_seconds(s):
    s = str(s)
    named = {"minute": 60, "1m": 60, "hour": 3600, "1h": 3600, "day": 86400, "1d": 86400, "week": 604800, "1w": 604800,
             "month": 2592000, "1M": 2592000}
    if s in named:
        return named[s]
    m = re.match(r"^(\d+)(ms|s|m|h|d)$", s)
    if not m:
        raise ValueError(f"failed to parse interval [{s}]")
    return int(m.group(1)) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


class EsError(Exception):
    def __init__(self, status, etype, reason):
        super().__init__(reason)
        self.status, self.etype, self.reason = status, etype, reason


# ============================================================================ store
class Index:
    def __init__(self, name, mappings=None):
        self.name = name
        self.mappings = mappings or {}
        self.docs: dict[str, dict] = {}
        self.version = 0
        self._bm25 = {}
        self._vec = {}

    def put(self, _id, src):
        self.docs[_id] = src
        self.version += 1

    def field_type(self, field):
        base = field[:-8] if field.endswith(".keyword") else field
        t = self.mappings.get(base)
        if isinstance(t, dict):
            t = t.get("type")
        return t

    # ---- BM25 statistics per field (cached per version)
    def bm25(self, field):
        key = (field, self.version)
        if key not in self._bm25:
            tfs, df, total = {}, Counter(), 0
            for _id, src in self.docs.items():
                v = get_path(src, field)
                if v is None:
                    continue
                toks = analyze(" ".join(map(str, v)) if isinstance(v, list) else v)
                c = Counter(toks)
                tfs[_id] = (c, len(toks))
                df.update(c.keys())
                total += len(toks)
            n = max(1, len(tfs))
            self._bm25 = {k: v for k, v in self._bm25.items() if k[1] == self.version}
            self._bm25[key] = (tfs, df, n, total / n if n else 1.0)
        return self._bm25[key]

    def vectors(self, field):
        key = (field, self.version)
        if key not in self._vec:
            ids, mat = [], []
            for _id, src in self.docs.items():
                v = get_path(src, field)
                if isinstance(v, list) and v and isinstance(v[0], (int, float)):
                    ids.append(_id); mat.append(v)
            m = np.asarray(mat, dtype=np.float32) if mat else np.zeros((0, 1), dtype=np.float32)
            if len(m):
                m = m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)
            self._vec = {k: v for k, v in self._vec.items() if k[1] == self.version}
            self._vec[key] = (ids, m)
        return self._vec[key]


class Store:
    def __init__(self):
        self.indices: dict[str, Index] = {}
        self.lock = threading.RLock()
        self.users = {}
        self.load()

    def load(self):
        mappings = {}
        mp = GEN / "es" / "_mappings.json"
        if mp.exists():
            mappings = json.loads(mp.read_text())
        for f in sorted((GEN / "es").glob("*.ndjson")):
            name = f.stem
            ix = Index(name, mappings.get(name, {}))
            with f.open(encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    if line.strip():
                        ix.docs[f"{name}-{i}"] = json.loads(line)
            ix.version = 1
            self.indices[name] = ix
        # knowledge base documents (text only; participants add chunks + vectors in lab 1.4)
        kbdir = GEN / "kb"
        if kbdir.exists():
            ix = Index("kb-docs", mappings.get("kb-docs", {}))
            for f in sorted(kbdir.glob("*.md")):
                meta, body = parse_front_matter(f.read_text(encoding="utf-8"))
                meta["body"] = body
                ix.docs[meta["doc_id"]] = meta
            ix.version = 1
            self.indices["kb-docs"] = ix
        # participant-created indices persisted from earlier runs
        if STORE_DIR.exists():
            for f in sorted(STORE_DIR.glob("*.json")):
                data = json.loads(f.read_text(encoding="utf-8"))
                ix = Index(data["name"], data.get("mappings", {}))
                ix.docs = data["docs"]
                ix.version = 1
                self.indices[ix.name] = ix
        up = GEN / "es_users.json"
        if up.exists():
            self.users = json.loads(up.read_text())

    def persist(self, name):
        ix = self.indices.get(name)
        STORE_DIR.mkdir(parents=True, exist_ok=True)
        path = STORE_DIR / f"{name}.json"
        if ix is None:
            path.unlink(missing_ok=True)
            return
        if (GEN / "es" / f"{name}.ndjson").exists() or name == "kb-docs":
            return  # generated indices are not persisted (regenerate instead)
        path.write_text(json.dumps({"name": name, "mappings": ix.mappings, "docs": ix.docs}), encoding="utf-8")

    def resolve(self, pattern) -> list[Index]:
        if pattern in (None, "", "_all", "*"):
            return [ix for n, ix in self.indices.items() if not n.startswith(".")]
        out = []
        for p in pattern.split(","):
            p = p.strip()
            matches = [ix for n, ix in self.indices.items() if fnmatch.fnmatchcase(n, p)]
            if not matches and "*" not in p:
                raise EsError(404, "index_not_found_exception", f"no such index [{p}]")
            out.extend(m for m in matches if m not in out)
        return out


def parse_front_matter(text):
    meta = {}
    if text.startswith("---"):
        _, fm, body = text.split("---", 2)
        for line in fm.strip().splitlines():
            k, v = line.split(":", 1)
            meta[k.strip()] = json.loads(v.strip())
        return meta, body.strip()
    return meta, text


STORE = Store()


# ============================================================================ query evaluation
class Ctx:
    def __init__(self, ix: Index, user):
        self.ix, self.user = ix, user


def q_match(q, src, _id, ctx: Ctx):
    """returns (matched: bool, score: float)"""
    if not q or "match_all" in q:
        return True, 1.0
    (kind, body), = q.items()
    ix = ctx.ix
    if kind == "bool":
        score, matched = 0.0, True
        for c in _as_list(body.get("must")):
            m, s = q_match(c, src, _id, ctx)
            if not m:
                return False, 0
            score += s
        for c in _as_list(body.get("filter")):
            m, _ = q_match(c, src, _id, ctx)
            if not m:
                return False, 0
        for c in _as_list(body.get("must_not")):
            m, _ = q_match(c, src, _id, ctx)
            if m:
                return False, 0
        shoulds = _as_list(body.get("should"))
        if shoulds:
            hits = 0
            for c in shoulds:
                m, s = q_match(c, src, _id, ctx)
                if m:
                    hits += 1; score += s
            msm = body.get("minimum_should_match")
            if msm is None:
                need = 0 if (body.get("must") or body.get("filter")) else 1
            elif str(msm).endswith("%"):
                need = math.ceil(len(shoulds) * int(str(msm)[:-1]) / 100)
            else:
                need = int(msm)
            if hits < need:
                return False, 0
        if not body.get("must") and not shoulds:
            score = 1.0
        return matched, score
    if kind in ("match", "match_phrase"):
        (field, spec), = body.items()
        text = spec.get("query") if isinstance(spec, dict) else spec
        op = (spec.get("operator", "or") if isinstance(spec, dict) else "or").lower()
        return _text_match(ix, field, text, src, _id, op, phrase=kind == "match_phrase")
    if kind == "multi_match":
        fields = body.get("fields") or _text_fields(ix, src)
        best, any_m = 0.0, False
        for f in fields:
            f, boost = (f.split("^")[0], float(f.split("^")[1])) if "^" in f else (f, 1.0)
            for ff in _expand_field(ix, f, src):
                m, s = _text_match(ix, ff, body["query"], src, _id, body.get("operator", "or").lower())
                if m:
                    any_m = True
                    best = max(best, s * boost) if body.get("type", "best_fields") == "best_fields" else best + s * boost
        return any_m, best
    if kind in ("query_string", "simple_query_string"):
        return _query_string(ix, body, src, _id)
    if kind == "term":
        (field, spec), = body.items()
        val = spec.get("value") if isinstance(spec, dict) else spec
        ci = isinstance(spec, dict) and spec.get("case_insensitive")
        return _term(ix, field, [val], src, ci), 1.0
    if kind == "terms":
        (field, vals), = [(k, v) for k, v in body.items() if k != "boost"]
        return _term(ix, field, vals, src, False), 1.0
    if kind == "range":
        (field, spec), = body.items()
        v = get_path(src, field[:-8] if field.endswith(".keyword") else field)
        if v is None:
            return False, 0
        vals = v if isinstance(v, list) else [v]
        for x in vals:
            if _in_range(x, spec, ix.field_type(field)):
                return True, 1.0
        return False, 0
    if kind == "exists":
        v = get_path(src, body["field"])
        return (v is not None and v != [] and v != ""), 1.0
    if kind == "ids":
        return _id in body.get("values", []), 1.0
    if kind in ("prefix", "wildcard", "regexp"):
        (field, spec), = body.items()
        val = spec.get("value") if isinstance(spec, dict) else spec
        ci = isinstance(spec, dict) and spec.get("case_insensitive")
        v = get_path(src, field[:-8] if field.endswith(".keyword") else field)
        if v is None:
            return False, 0
        for x in (v if isinstance(v, list) else [v]):
            x = str(x)
            a, b = (x.lower(), str(val).lower()) if ci else (x, str(val))
            if kind == "prefix" and a.startswith(b):
                return True, 1.0
            if kind == "wildcard" and fnmatch.fnmatchcase(a, b):
                return True, 1.0
            if kind == "regexp" and re.fullmatch(b, a):
                return True, 1.0
        return False, 0
    if kind == "knn":
        return True, 1.0  # handled separately (pre-filter); see run_search
    if kind == "constant_score":
        m, _ = q_match(body["filter"], src, _id, ctx)
        return m, float(body.get("boost", 1.0))
    raise EsError(400, "parsing_exception", f"unknown query [{kind}]")


def _as_list(x):
    return [] if x is None else (x if isinstance(x, list) else [x])


def _text_fields(ix, src):
    flat = flatten(src)
    out = []
    for k, v in flat.items():
        t = ix.field_type(k)
        if t in ("text", None) and isinstance(v, str) and k not in ("@timestamp",) and t not in ("keyword", "date", "ip"):
            out.append(k)
    return out


def _expand_field(ix, f, src):
    if "*" not in f:
        return [f]
    return [k for k in flatten(src) if fnmatch.fnmatchcase(k, f)]


def _text_match(ix, field, text, src, _id, op="or", phrase=False):
    exact = field.endswith(".keyword") or ix.field_type(field) in ("keyword", "ip", "long", "integer", "float", "date", "boolean")
    base = field[:-8] if field.endswith(".keyword") else field
    v = get_path(src, base)
    if v is None:
        return False, 0
    if exact:
        vals = v if isinstance(v, list) else [v]
        return (str(text) in [str(x) for x in vals]), 1.0
    q_toks = analyze(text)
    if not q_toks:
        return False, 0
    tfs, df, n, avgdl = ix.bm25(base)
    if _id not in tfs:
        return False, 0
    c, dl = tfs[_id]
    present = [t for t in q_toks if c.get(t)]
    if op == "and" and len(set(present)) < len(set(q_toks)):
        return False, 0
    if not present:
        return False, 0
    if phrase:
        doc_text = " ".join(analyze(" ".join(map(str, v)) if isinstance(v, list) else v))
        if " ".join(q_toks) not in doc_text:
            return False, 0
    k1, b = 1.2, 0.75
    score = 0.0
    for t in set(q_toks):
        tf = c.get(t, 0)
        if not tf:
            continue
        idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
        score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
    return True, score


def _query_string(ix, body, src, _id):
    q = body.get("query", "")
    fields = body.get("fields") or (["*"] if body.get("default_field") in (None, "*") else [body.get("default_field")])
    default_op = body.get("default_operator", "or").lower()
    parts = re.split(r"\s+(AND|OR)\s+", q)
    total, results, ops = 0.0, [], []
    for p in parts:
        if p in ("AND", "OR"):
            ops.append(p); continue
        neg = p.startswith("NOT ") or p.startswith("-")
        p = p[4:] if p.startswith("NOT ") else p.lstrip("-")
        if ":" in p and not p.startswith('"'):
            f, v = p.split(":", 1)
            v = v.strip('"')
            if "*" in v or "?" in v:
                m, s = q_match({"wildcard": {f: {"value": v, "case_insensitive": True}}}, src, _id, Ctx(ix, None))
            else:
                m, s = _text_match(ix, f, v, src, _id)
        else:
            flds = _text_fields(ix, src) if fields == ["*"] else fields
            m, s = False, 0.0
            for f in flds:
                mm, ss = _text_match(ix, f, p.strip('"'), src, _id, default_op)
                if mm:
                    m, s = True, max(s, ss)
        if neg:
            m, s = (not m), 0.0
        results.append(m); total += s
    ok = results[0] if results else False
    for op_, r_ in zip(ops, results[1:]):
        ok = (ok and r_) if op_ == "AND" else (ok or r_)
    return ok, total


def _term(ix, field, vals, src, ci):
    base = field[:-8] if field.endswith(".keyword") else field
    v = get_path(src, base)
    if v is None:
        return False
    have = v if isinstance(v, list) else [v]
    t = ix.field_type(field)
    if t == "text" and not field.endswith(".keyword"):
        toks = set()
        for h in have:
            toks.update(analyze(h))
        return any(str(x).lower() in toks for x in vals)
    if ci:
        hl = {str(h).lower() for h in have}
        return any(str(x).lower() in hl for x in vals)
    hs = {str(h) if not isinstance(h, bool) else str(h).lower() for h in have}
    return any((str(x) if not isinstance(x, bool) else str(x).lower()) in hs for x in vals)


def _in_range(x, spec, ftype):
    dt = to_dt(x) if (ftype == "date" or isinstance(x, str)) else None
    for op in ("gt", "gte", "lt", "lte"):
        if op not in spec:
            continue
        bound = spec[op]
        if dt is not None:
            bd = to_dt(bound)
            if bd is None:
                return False
            a, b = dt, bd
        else:
            try:
                a, b = float(x), float(bound)
            except (TypeError, ValueError):
                a, b = str(x), str(bound)
        if op == "gt" and not a > b: return False
        if op == "gte" and not a >= b: return False
        if op == "lt" and not a < b: return False
        if op == "lte" and not a <= b: return False
    return True


def dls_filter(user, src):
    """Document level security: hide docs whose allowed_groups do not intersect the user's groups."""
    if user is None:
        return True
    groups = src.get("allowed_groups")
    if groups is None:
        return True
    return bool(set(groups) & set(user["groups"]))


def run_search(pattern, body, user):
    body = body or {}
    t0 = time.time()
    indices = STORE.resolve(pattern)
    query = body.get("query") or {"match_all": {}}
    size = int(body.get("size", 10))
    from_ = int(body.get("from", 0))
    knn_specs = _as_list(body.get("knn"))
    # knn inside query (ES 8.12+ "knn" query)
    if "knn" in query:
        knn_specs = knn_specs + [query["knn"]]
        query = {"match_all": {}}
    hits = []
    matched_docs = []
    for ix in indices:
        ctx = Ctx(ix, user)
        knn_scores = {}
        for spec in knn_specs:
            ids, mat = ix.vectors(spec["field"])
            if not ids:
                continue
            qv = np.asarray(spec["query_vector"], dtype=np.float32)
            if mat.shape[1] != qv.shape[0]:
                raise EsError(400, "illegal_argument_exception",
                              f"the query vector has a different dimension [{qv.shape[0]}] than the index vectors [{mat.shape[1]}]")
            qv = qv / max(np.linalg.norm(qv), 1e-9)
            sims = mat @ qv
            allowed = []
            filt = spec.get("filter")
            for i, _id in enumerate(ids):
                src = ix.docs[_id]
                if not dls_filter(user, src):
                    continue
                if filt and not all(q_match(f, src, _id, ctx)[0] for f in _as_list(filt)):
                    continue
                allowed.append((float((1 + sims[i]) / 2) * float(spec.get("boost", 1.0)), _id))
            allowed.sort(reverse=True)
            for s, _id in allowed[: int(spec.get("k", 10))]:
                knn_scores[_id] = knn_scores.get(_id, 0) + s
        has_query = "query" in body or not knn_specs
        for _id, src in ix.docs.items():
            if not dls_filter(user, src):
                continue
            m, s = q_match(query, src, _id, ctx) if has_query else (False, 0.0)
            if knn_specs and _id in knn_scores:
                s = (s if m else 0.0) + knn_scores[_id]
                m = True
            if m:
                matched_docs.append((ix, _id, src, s))
    post = body.get("post_filter")
    if post:
        matched_docs = [d for d in matched_docs if q_match(post, d[2], d[1], Ctx(d[0], user))[0]]
    total = len(matched_docs)
    sort = body.get("sort")
    if sort:
        for spec in reversed(_as_list(sort)):
            if isinstance(spec, str):
                field, order = spec, ("desc" if spec == "_score" else "asc")
            else:
                (field, o), = spec.items()
                order = o if isinstance(o, str) else o.get("order", "asc")
            if field == "_score":
                matched_docs.sort(key=lambda d: d[3], reverse=order == "desc")
            else:
                matched_docs.sort(key=lambda d: _sortable(get_path(d[2], field)), reverse=order == "desc")
    else:
        matched_docs.sort(key=lambda d: d[3], reverse=True)
    page = matched_docs[from_: from_ + size]
    src_filter = body.get("_source", True)
    for ix, _id, src, s in page:
        h = {"_index": ix.name, "_id": _id, "_score": None if sort else round(s, 6)}
        if src_filter is not False:
            h["_source"] = filter_source(src, src_filter)
        if body.get("highlight"):
            h["highlight"] = _highlight(src, body["highlight"], query)
        if sort:
            h["sort"] = [get_path(src, (list(sp.keys())[0] if isinstance(sp, dict) else sp)) for sp in _as_list(sort)]
        hits.append(h)
    resp = {"took": int((time.time() - t0) * 1000), "timed_out": False,
            "_shards": {"total": len(indices), "successful": len(indices), "skipped": 0, "failed": 0},
            "hits": {"total": {"value": total, "relation": "eq"}, "max_score": max((h["_score"] or 0 for h in hits), default=None), "hits": hits}}
    aggs = body.get("aggs") or body.get("aggregations")
    if aggs:
        resp["aggregations"] = run_aggs(aggs, [(d[0], d[1], d[2]) for d in matched_docs], user)
    return resp


def _sortable(v):
    if isinstance(v, list):
        v = v[0] if v else None
    if v is None:
        return (1, 0)
    if isinstance(v, (int, float)):
        return (0, v)
    d = to_dt(v) if isinstance(v, str) and re.match(r"^\d{4}-\d\d-\d\d", v) else None
    return (0, d.timestamp()) if d else (0, str(v))


def filter_source(src, spec):
    if spec is True or spec is None:
        return src
    if isinstance(spec, str):
        spec = [spec]
    inc, exc = (spec, []) if isinstance(spec, list) else (spec.get("includes", spec.get("include", ["*"])) or ["*"], spec.get("excludes", spec.get("exclude", [])))
    flat = flatten(src)
    keep = {k: v for k, v in flat.items() if any(fnmatch.fnmatchcase(k, p) or k.startswith(p + ".") for p in inc)
            and not any(fnmatch.fnmatchcase(k, p) or k.startswith(p + ".") for p in exc)}
    return unflatten(keep)


def unflatten(flat):
    out = {}
    for k, v in flat.items():
        cur = out
        parts = k.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
            if not isinstance(cur, dict):
                break
        else:
            cur[parts[-1]] = v
    return out


def _highlight(src, spec, query):
    words = set()

    def walk(q):
        if isinstance(q, dict):
            for k, v in q.items():
                if k in ("match", "match_phrase"):
                    for _, s in v.items():
                        words.update(analyze(s.get("query") if isinstance(s, dict) else s))
                elif k == "multi_match":
                    words.update(analyze(v["query"]))
                else:
                    walk(v)
        elif isinstance(q, list):
            for x in q:
                walk(x)
    walk(query)
    out = {}
    for f in spec.get("fields", {}):
        v = get_path(src, f)
        if not isinstance(v, str):
            continue
        frags = []
        for sent in re.split(r"(?<=[.!?\n])\s+", v):
            if any(w in sent.lower() for w in words):
                frags.append(re.sub("(" + "|".join(map(re.escape, sorted(words, key=len, reverse=True))) + ")", r"<em>\1</em>", sent, flags=re.I) if words else sent)
        if frags:
            out[f] = frags[: spec.get("number_of_fragments", 3)]
    return out


# ============================================================================ aggregations
def run_aggs(aggs, docs, user):
    out = {}
    for name, spec in aggs.items():
        sub = spec.get("aggs") or spec.get("aggregations")
        kind = next(k for k in spec if k not in ("aggs", "aggregations", "meta"))
        body = spec[kind]
        if kind == "terms":
            field, size = body["field"], int(body.get("size", 10))
            groups = defaultdict(list)
            for d in docs:
                v = get_path(d[2], field[:-8] if field.endswith(".keyword") else field)
                if v is None:
                    if "missing" in body:
                        groups[body["missing"]].append(d)
                    continue
                for x in (v if isinstance(v, list) else [v]):
                    groups[x].append(d)
            order = body.get("order", {"_count": "desc"})
            (okey, odir), = (order if isinstance(order, dict) else order[0]).items()
            items = list(groups.items())
            if okey == "_count":
                items.sort(key=lambda kv: (len(kv[1]), str(kv[0])) if odir == "asc" else (-len(kv[1]), str(kv[0])))
            elif okey == "_key":
                items.sort(key=lambda kv: _sortable(kv[0]), reverse=odir == "desc")
            else:  # order by sub-agg value
                vals = {k: run_aggs({okey.split(".")[0]: sub[okey.split(".")[0]]}, v, user)[okey.split(".")[0]] for k, v in items}
                items.sort(key=lambda kv: (vals[kv[0]].get("value") or 0), reverse=odir == "desc")
            items = [kv for kv in items if len(kv[1]) >= int(body.get("min_doc_count", 1))]
            buckets = []
            for k, v in items[:size]:
                b = {"key": k, "doc_count": len(v)}
                if sub:
                    b.update(run_aggs(sub, v, user))
                buckets.append(b)
            out[name] = {"doc_count_error_upper_bound": 0, "sum_other_doc_count": sum(len(v) for _, v in items[size:]), "buckets": buckets}
        elif kind in ("date_histogram", "histogram"):
            field = body["field"]
            if kind == "date_histogram":
                step = interval_seconds(body.get("fixed_interval") or body.get("calendar_interval") or body.get("interval", "1h"))
            else:
                step = float(body["interval"])
            groups = defaultdict(list)
            for d in docs:
                v = get_path(d[2], field)
                if v is None:
                    continue
                if kind == "date_histogram":
                    dt = to_dt(v)
                    if dt is None:
                        continue
                    ts = dt.timestamp()
                    key = ts - (ts % step)
                else:
                    key = math.floor(float(v) / step) * step
                groups[key].append(d)
            buckets = []
            if groups:
                keys = sorted(groups)
                k = keys[0]
                while k <= keys[-1]:
                    v = groups.get(k, [])
                    if v or int(body.get("min_doc_count", 0)) == 0:
                        b = {"key": int(k * 1000) if kind == "date_histogram" else k, "doc_count": len(v)}
                        if kind == "date_histogram":
                            b["key_as_string"] = datetime.fromtimestamp(k, tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")
                        if sub:
                            b.update(run_aggs(sub, v, user))
                        buckets.append(b)
                    k += step
                    if len(buckets) > 20000:
                        raise EsError(400, "too_many_buckets_exception", "Trying to create too many buckets. Use a larger interval.")
            out[name] = {"buckets": buckets}
        elif kind == "filter":
            v = [d for d in docs if q_match(body, d[2], d[1], Ctx(d[0], user))[0]]
            r_ = {"doc_count": len(v)}
            if sub:
                r_.update(run_aggs(sub, v, user))
            out[name] = r_
        elif kind == "filters":
            buckets = {}
            for bname, q in body["filters"].items():
                v = [d for d in docs if q_match(q, d[2], d[1], Ctx(d[0], user))[0]]
                b = {"doc_count": len(v)}
                if sub:
                    b.update(run_aggs(sub, v, user))
                buckets[bname] = b
            out[name] = {"buckets": buckets}
        elif kind in ("avg", "sum", "min", "max", "value_count", "cardinality", "stats", "percentiles"):
            vals = []
            for d in docs:
                v = get_path(d[2], body["field"])
                if v is None:
                    continue
                vals.extend(v if isinstance(v, list) else [v])
            nums = [float(x) for x in vals if isinstance(x, (int, float))]
            if kind == "value_count":
                out[name] = {"value": len(vals)}
            elif kind == "cardinality":
                out[name] = {"value": len(set(map(str, vals)))}
            elif kind == "stats":
                out[name] = {"count": len(nums), "min": min(nums) if nums else None, "max": max(nums) if nums else None,
                             "avg": sum(nums) / len(nums) if nums else None, "sum": sum(nums)}
            elif kind == "percentiles":
                pcts = body.get("percents", [1, 5, 25, 50, 75, 95, 99])
                out[name] = {"values": {str(float(p)): (float(np.percentile(nums, p)) if nums else None) for p in pcts}}
            else:
                fn = {"avg": lambda x: sum(x) / len(x), "sum": sum, "min": min, "max": max}[kind]
                out[name] = {"value": fn(nums) if nums else (0 if kind == "sum" else None)}
        elif kind == "top_hits":
            size = int(body.get("size", 3))
            ds = list(docs)
            for spec2 in reversed(_as_list(body.get("sort"))):
                (f, o), = (spec2.items() if isinstance(spec2, dict) else [(spec2, "asc")])
                order = o if isinstance(o, str) else o.get("order", "asc")
                ds.sort(key=lambda d: _sortable(get_path(d[2], f)), reverse=order == "desc")
            out[name] = {"hits": {"total": {"value": len(docs), "relation": "eq"},
                                  "hits": [{"_index": d[0].name, "_id": d[1], "_source": filter_source(d[2], body.get("_source", True))} for d in ds[:size]]}}
        else:
            raise EsError(400, "parsing_exception", f"aggregation type [{kind}] is not supported by the lab mock")
    return out


# ============================================================================ ES|QL bridge
def esql_rows(user):
    date_fields_cache = {}

    def source(patterns):
        rows = []
        for p in patterns:
            for ix in STORE.resolve(p):
                dfields = date_fields_cache.setdefault(ix.name, {k for k, v in ix.mappings.items() if v == "date"} | {"@timestamp"})
                for _id, src in ix.docs.items():
                    if not dls_filter(user, src):
                        continue
                    flat = flatten(src)
                    for f in dfields:
                        if f in flat and isinstance(flat[f], str):
                            flat[f] = esql._to_dt(flat[f])
                    flat["_id"], flat["_index"] = _id, ix.name
                    rows.append(flat)
        return rows
    return source


# ============================================================================ HTTP layer
app = FastAPI(title="Lab Elasticsearch mock", version="8.15.0-lab")


def resolve_user(request: Request):
    runas = request.headers.get("es-security-runas-user")
    if runas:
        u = STORE.users.get(runas)
        if not u:
            raise EsError(403, "security_exception", f"action is unauthorized for run-as user [{runas}]")
        return {"name": runas, **u}
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("apikey "):
        key = auth.split(None, 1)[1].strip()
        try:
            dec = base64.b64decode(key).decode()
            if ":" in dec:
                key = dec.split(":", 1)[1]
        except Exception:
            pass
        for name, u in STORE.users.items():
            if u["api_key"] == key:
                return {"name": name, **u}
        raise EsError(401, "security_exception", "unable to authenticate with provided credentials")
    return None


def audit(request, user, index, body, status, nhits=None):
    try:
        RUNTIME.mkdir(parents=True, exist_ok=True)
        rec = {"ts": datetime.now(UTC).isoformat(), "user": user["name"] if user else "lab-superuser", "method": request.method,
               "path": request.url.path, "index": index, "status": status, "hits": nhits,
               "body_sha256": hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:16] if body else None,
               "client": request.headers.get("x-client", request.headers.get("user-agent", ""))[:60]}
        with (RUNTIME / "es_audit.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


def err(e: EsError):
    return JSONResponse(status_code=e.status, content={"error": {"root_cause": [{"type": e.etype, "reason": e.reason}], "type": e.etype, "reason": e.reason},
                                                       "status": e.status}, headers={"X-elastic-product": "Elasticsearch"})


def ok(content, status=200):
    return JSONResponse(content=content, status_code=status, headers={"X-elastic-product": "Elasticsearch"})


async def read_json(request):
    raw = await request.body()
    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise EsError(400, "parsing_exception", f"Failed to parse request body: {e}")


def require_write(user):
    if user and user["name"].startswith("agent-"):
        raise EsError(403, "security_exception", f"action [indices:data/write] is unauthorized for API key of user [{user['name']}] (read-only role)")


@app.get("/")
async def root():
    return ok({"name": "lab-es-mock", "cluster_name": "danubia-lab", "version": {"number": "8.15.0", "build_flavor": "lab-mock",
               "lucene_version": "9.11.1"}, "tagline": "You Know, for Search (mock)"})


@app.get("/_cluster/health")
async def health():
    return ok({"cluster_name": "danubia-lab", "status": "green", "number_of_nodes": 1})


@app.get("/_cat/indices")
async def cat_indices(request: Request):
    try:
        user = resolve_user(request)
    except EsError as e:
        return err(e)
    rows = [{"health": "green", "status": "open", "index": n, "docs.count": str(sum(1 for d in ix.docs.values() if dls_filter(user, d)))}
            for n, ix in sorted(STORE.indices.items())]
    if request.query_params.get("format") == "json":
        return ok(rows)
    return Response("\n".join(f"{r['health']} {r['status']} {r['index']} {r['docs.count']}" for r in rows) + "\n", media_type="text/plain")


@app.post("/_query")
async def esql_query(request: Request):
    try:
        user = resolve_user(request)
        body = await read_json(request)
        q = body.get("query", "")
        try:
            res = esql.run(q, esql_rows(user))
        except esql.EsqlError as e:
            raise EsError(400, e.etype, e.reason)
        audit(request, user, "_query", body, 200, len(res["values"]))
        return ok(res)
    except EsError as e:
        audit(request, None, "_query", None, e.status)
        return err(e)


@app.post("/_bulk")
@app.post("/{index}/_bulk")
@app.put("/_bulk")
async def bulk(request: Request, index: str | None = None):
    try:
        user = resolve_user(request)
        require_write(user)
        lines = (await request.body()).decode("utf-8").splitlines()
        items, errors, touched = [], False, set()
        i = 0
        with STORE.lock:
            while i < len(lines):
                if not lines[i].strip():
                    i += 1; continue
                action = json.loads(lines[i]); i += 1
                (op, meta), = action.items()
                name = meta.get("_index", index)
                _id = str(meta.get("_id") or uuid.uuid4().hex[:20])
                ix = STORE.indices.get(name)
                if ix is None:
                    ix = STORE.indices[name] = Index(name)
                touched.add(name)
                if op in ("index", "create"):
                    src = json.loads(lines[i]); i += 1
                    ix.put(_id, src)
                    items.append({op: {"_index": name, "_id": _id, "result": "created", "status": 201}})
                elif op == "delete":
                    ix.docs.pop(_id, None); ix.version += 1
                    items.append({op: {"_index": name, "_id": _id, "result": "deleted", "status": 200}})
                elif op == "update":
                    upd = json.loads(lines[i]); i += 1
                    cur = ix.docs.get(_id, {})
                    cur.update(upd.get("doc", {}))
                    ix.put(_id, cur)
                    items.append({op: {"_index": name, "_id": _id, "result": "updated", "status": 200}})
            for n in touched:
                STORE.persist(n)
        audit(request, user, ",".join(sorted(touched)), None, 200, len(items))
        return ok({"took": 1, "errors": errors, "items": items})
    except EsError as e:
        return err(e)


@app.post("/_search")
@app.get("/_search")
async def search_all(request: Request):
    return await search(request, "_all")


@app.post("/{index}/_search")
@app.get("/{index}/_search")
async def search(request: Request, index: str):
    try:
        user = resolve_user(request)
        body = await read_json(request)
        if "size" in request.query_params:
            body["size"] = int(request.query_params["size"])
        if "q" in request.query_params:
            body["query"] = {"query_string": {"query": request.query_params["q"]}}
        res = run_search(index, body, user)
        audit(request, user, index, body, 200, res["hits"]["total"]["value"])
        return ok(res)
    except EsError as e:
        audit(request, None, index, None, e.status)
        return err(e)
    except (KeyError, ValueError, TypeError) as e:
        return err(EsError(400, "parsing_exception", f"malformed query: {type(e).__name__}: {e}"))


@app.post("/{index}/_count")
@app.get("/{index}/_count")
async def count(request: Request, index: str):
    try:
        user = resolve_user(request)
        body = await read_json(request)
        body["size"] = 0
        res = run_search(index, body, user)
        return ok({"count": res["hits"]["total"]["value"], "_shards": res["_shards"]})
    except EsError as e:
        return err(e)


@app.get("/{index}/_mapping")
async def mapping(request: Request, index: str):
    try:
        out = {}
        for ix in STORE.resolve(index):
            props = {}
            sample = {}
            for d in ix.docs.values():          # union of fields over all documents
                for k, v in flatten(d).items():
                    sample.setdefault(k, v)
            for k, v in sample.items():
                t = ix.field_type(k) or ("long" if isinstance(v, int) and not isinstance(v, bool) else "float" if isinstance(v, float)
                                         else "boolean" if isinstance(v, bool) else "dense_vector" if isinstance(v, list) and v and isinstance(v[0], float)
                                         else "text")
                props[k] = {"type": t}
            for k, t in ix.mappings.items():
                props.setdefault(k, {"type": t if isinstance(t, str) else t.get("type")})
            out[ix.name] = {"mappings": {"properties": props}}
        return ok(out)
    except EsError as e:
        return err(e)


@app.put("/{index}")
async def create_index(request: Request, index: str):
    try:
        user = resolve_user(request)
        require_write(user)
        body = await read_json(request)
        if index in STORE.indices:
            raise EsError(400, "resource_already_exists_exception", f"index [{index}] already exists")
        props = (body.get("mappings") or {}).get("properties", {})
        flat = {}

        def walk(p, prefix=""):
            for k, v in p.items():
                if "properties" in v:
                    walk(v["properties"], prefix + k + ".")
                else:
                    flat[prefix + k] = v.get("type", "object")
        walk(props)
        STORE.indices[index] = Index(index, flat)
        STORE.persist(index)
        return ok({"acknowledged": True, "shards_acknowledged": True, "index": index})
    except EsError as e:
        return err(e)


@app.delete("/{index}")
async def delete_index(request: Request, index: str):
    try:
        user = resolve_user(request)
        require_write(user)
        gone = [ix.name for ix in STORE.resolve(index)]
        for n in gone:
            STORE.indices.pop(n, None)
            STORE.persist(n)
        return ok({"acknowledged": True})
    except EsError as e:
        return err(e)


@app.post("/{index}/_refresh")
@app.get("/{index}/_refresh")
async def refresh(index: str):
    return ok({"_shards": {"total": 1, "successful": 1, "failed": 0}})


@app.put("/{index}/_doc/{doc_id}")
@app.post("/{index}/_doc/{doc_id}")
@app.post("/{index}/_doc")
async def index_doc(request: Request, index: str, doc_id: str | None = None):
    try:
        user = resolve_user(request)
        require_write(user)
        src = await read_json(request)
        doc_id = doc_id or uuid.uuid4().hex[:20]
        with STORE.lock:
            ix = STORE.indices.get(index) or STORE.indices.setdefault(index, Index(index))
            existed = doc_id in ix.docs
            ix.put(doc_id, src)
            STORE.persist(index)
        return ok({"_index": index, "_id": doc_id, "result": "updated" if existed else "created", "_version": ix.version}, 201 if not existed else 200)
    except EsError as e:
        return err(e)


@app.get("/{index}/_doc/{doc_id}")
async def get_doc(request: Request, index: str, doc_id: str):
    try:
        user = resolve_user(request)
        ix = STORE.indices.get(index)
        if not ix:
            raise EsError(404, "index_not_found_exception", f"no such index [{index}]")
        src = ix.docs.get(doc_id)
        if src is None or not dls_filter(user, src):
            return ok({"_index": index, "_id": doc_id, "found": False}, 404)
        return ok({"_index": index, "_id": doc_id, "found": True, "_source": src})
    except EsError as e:
        return err(e)


@app.delete("/{index}/_doc/{doc_id}")
async def del_doc(request: Request, index: str, doc_id: str):
    try:
        user = resolve_user(request)
        require_write(user)
        ix = STORE.indices.get(index)
        if ix and ix.docs.pop(doc_id, None) is not None:
            ix.version += 1
            STORE.persist(index)
            return ok({"result": "deleted"})
        return ok({"result": "not_found"}, 404)
    except EsError as e:
        return err(e)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("ES_PORT", 9200)))
