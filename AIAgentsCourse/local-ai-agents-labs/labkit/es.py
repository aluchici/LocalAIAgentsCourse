"""Tiny Elasticsearch client (works against the lab mock and a real 8.x cluster).

We use plain HTTP on purpose: participants see the exact JSON that goes over the wire,
which is also exactly what an agent tool sends.
"""
from __future__ import annotations

import json

import httpx
import pandas as pd

from .config import CFG


class ESError(RuntimeError):
    pass


class ES:
    def __init__(self, url: str | None = None, api_key: str | None = None, runas: str | None = None, timeout: float = 60):
        headers = {"Content-Type": "application/json", "x-client": "labkit"}
        if api_key:
            headers["Authorization"] = f"ApiKey {api_key}"
        if runas:
            headers["es-security-runas-user"] = runas
        self.base = (url or CFG.es_url).rstrip("/")
        self.http = httpx.Client(timeout=timeout, headers=headers)

    def _req(self, method, path, body=None, raw=None):
        r = self.http.request(method, self.base + path, json=body if raw is None else None, content=raw)
        data = r.json() if r.content else {}
        if r.status_code >= 400:
            reason = data.get("error", {}).get("reason") if isinstance(data.get("error"), dict) else data
            raise ESError(f"[{r.status_code}] {reason}")
        return data

    # ---- read
    def indices(self) -> pd.DataFrame:
        return pd.DataFrame(self._req("GET", "/_cat/indices?format=json"))

    def fields(self, index: str) -> dict:
        m = self._req("GET", f"/{index}/_mapping")
        return {f: v["type"] for name in m for f, v in m[name]["mappings"]["properties"].items()}

    def search(self, index: str, body: dict | None = None, **kw) -> dict:
        body = dict(body or {})
        body.update(kw)
        return self._req("POST", f"/{index}/_search", body)

    def hits(self, index: str, body: dict | None = None, **kw) -> pd.DataFrame:
        """Search and return the _source of hits as a flat DataFrame."""
        res = self.search(index, body, **kw)
        rows = [{"_id": h["_id"], "_score": h.get("_score"), **h.get("_source", {})} for h in res["hits"]["hits"]]
        return pd.json_normalize(rows) if rows else pd.DataFrame()

    def count(self, index: str, query: dict | None = None) -> int:
        return self._req("POST", f"/{index}/_count", {"query": query or {"match_all": {}}})["count"]

    def esql(self, query: str, as_df: bool = True):
        """Run ES|QL. Returns a DataFrame (or the raw {columns, values} response)."""
        res = self._req("POST", "/_query", {"query": query})
        if not as_df:
            return res
        return pd.DataFrame(res["values"], columns=[c["name"] for c in res["columns"]])

    # ---- write
    def create_index(self, index: str, mappings: dict | None = None, exist_ok: bool = True):
        try:
            return self._req("PUT", f"/{index}", {"mappings": mappings or {}})
        except ESError as e:
            if exist_ok and "already exists" in str(e):
                return {"acknowledged": True, "existing": True}
            raise

    def delete_index(self, index: str):
        try:
            return self._req("DELETE", f"/{index}")
        except ESError:
            return {"acknowledged": False}

    def bulk_index(self, index: str, docs: list[dict], id_field: str | None = None, chunk: int = 500) -> int:
        n = 0
        for i in range(0, len(docs), chunk):
            lines = []
            for d in docs[i:i + chunk]:
                meta = {"_index": index}
                if id_field:
                    meta["_id"] = str(d[id_field])
                lines.append(json.dumps({"index": meta}))
                lines.append(json.dumps(d, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
            res = self._req("POST", "/_bulk", raw=("\n".join(lines) + "\n").encode())
            n += len(res["items"])
        return n
