#!/usr/bin/env python3
"""Download (and verify) every model the labs need.  Reusable after the course.

Examples
    python scripts/download_models.py                    # auto-detect GPU -> profile, pull Ollama + HF models
    python scripts/download_models.py --profile gpu8     # explicit profile
    python scripts/download_models.py --profile all      # everything in every profile (trainer / mirror)
    python scripts/download_models.py --only ollama      # skip Hugging Face downloads
    python scripts/download_models.py --models qwen3:14b mistral-small3.2   # any extra Ollama models
    python scripts/download_models.py --list             # show what would be downloaded, and sizes
    python scripts/download_models.py --verify           # compare installed models with models.lock.json
    python scripts/download_models.py --lock             # write models.lock.json (name -> digest) after pulling

Mirrors / air-gapped networks
    OLLAMA_URL=http://ollama-mirror:11434 ...   pull through another Ollama server (e.g. a shared GPU box)
    --registry registry.internal:5000           pull 'registry.internal:5000/library/qwen3:8b' style names
    HF_ENDPOINT=https://hf-mirror.internal ...  Hugging Face mirror (huggingface_hub honours HF_ENDPOINT)
    HF_HUB_OFFLINE=1                            use only what is already in the cache

The lock file records the digest of each model. Re-running with --verify on another machine
proves both machines run byte-identical weights (a model supply-chain control, see module 3.4).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    import httpx
    import yaml
except ImportError:
    sys.exit("Install dependencies first:  pip install httpx pyyaml huggingface_hub")

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config" / "models.yaml").read_text())
LOCK = ROOT / "config" / "models.lock.json"
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
HF_DIR = ROOT / "models" / "hf"

APPROX_GB = {"qwen3:8b": 5.2, "qwen3:4b": 2.6, "qwen3:1.7b": 1.4, "qwen3:0.6b": 0.5, "llama3.2:3b": 2.0, "llama3.2:1b": 1.3,
             "gemma3:4b": 3.3, "granite3.1-moe:3b": 2.0, "granite3.1-moe:1b": 1.4, "nomic-embed-text": 0.27, "llama-guard3:1b": 1.6,
             "qwen2.5-coder:7b": 4.7}
HF_GB = {"Qwen/Qwen2.5-0.5B-Instruct": 1.0, "BAAI/bge-reranker-base": 1.1, "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit": 1.2}


def gpu_gb():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
        name, mem = out[0].split(",")
        print(f"GPU: {name.strip()}  {float(mem) / 1024:.1f} GB")
        return float(mem) / 1024
    except Exception:
        return None


def resolve_profile(p):
    if p != "auto":
        return p
    mem = gpu_gb()
    if mem is None:
        print("No NVIDIA GPU detected -> profile 'cpu'")
        return "cpu"
    return "gpu12" if mem >= 11 else "gpu8" if mem >= 7 else "cpu"


def ollama_models_for(profile):
    profs = CFG["profiles"] if profile == "all" else {profile: CFG["profiles"][profile]}
    names = []
    for prof in profs.values():
        for role, v in prof.items():
            for m in (v if isinstance(v, list) else [v]):
                if m not in names:
                    names.append(m)
    return names


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def check_ollama():
    try:
        v = httpx.get(OLLAMA + "/api/version", timeout=5).json()
        print(f"Ollama {v.get('version')} at {OLLAMA}")
        return True
    except Exception:
        print(f"!! Ollama is not reachable at {OLLAMA}.\n   Start it with `ollama serve` (or the Ollama app), or set OLLAMA_URL.")
        return False


def installed():
    try:
        return {m["name"]: m for m in httpx.get(OLLAMA + "/api/tags", timeout=10).json().get("models", [])}
    except Exception:
        return {}


def pull(name, registry=None, retries=3):
    src = f"{registry}/library/{name}" if registry else name
    for attempt in range(1, retries + 1):
        try:
            last_pct, t0 = -1, time.time()
            with httpx.stream("POST", OLLAMA + "/api/pull", json={"model": src, "stream": True}, timeout=None) as r:
                for line in r.iter_lines():
                    if not line:
                        continue
                    ev = json.loads(line)
                    if "error" in ev:
                        raise RuntimeError(ev["error"])
                    total, done = ev.get("total"), ev.get("completed")
                    if total and done:
                        pct = int(done * 100 / total)
                        if pct != last_pct and pct % 5 == 0:
                            rate = done / max(time.time() - t0, 1e-3)
                            print(f"\r   {name:<28} {pct:3d}%  {human(done)}/{human(total)}  {human(rate)}/s   ", end="", flush=True)
                            last_pct = pct
                    elif ev.get("status") and not total:
                        print(f"\r   {name:<28} {ev['status'][:50]:<50}", end="", flush=True)
            print()
            if registry:  # give it the plain name the labs use
                httpx.post(OLLAMA + "/api/copy", json={"source": src, "destination": name}, timeout=60)
            return True
        except Exception as e:
            print(f"\n   attempt {attempt}/{retries} failed for {name}: {e}")
            time.sleep(3 * attempt)
    return False


def hf_download(repo):
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("   huggingface_hub not installed -> pip install huggingface_hub   (skipping)")
        return False
    target = HF_DIR / repo.replace("/", "__")
    print(f"   {repo} -> {target.relative_to(ROOT)}")
    try:
        snapshot_download(repo_id=repo, local_dir=str(target),
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.py", "tokenizer*", "*.tiktoken", "merges.txt", "vocab*"])
        (target / ".complete").write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
        return True
    except Exception as e:
        print(f"   !! failed: {e}")
        return False


def write_lock(names):
    inst = installed()
    lock = {n: {"digest": inst[n]["digest"], "size": inst[n]["size"], "modified_at": inst[n].get("modified_at")}
            for n in names if n in inst}
    hf = {}
    for repo in CFG["hf_models"].values():
        d = HF_DIR / repo.replace("/", "__")
        if d.exists():
            import hashlib
            h = hashlib.sha256()
            for f in sorted(d.rglob("*.safetensors")):
                h.update(f.name.encode()); h.update(str(f.stat().st_size).encode())
            hf[repo] = {"files_fingerprint": h.hexdigest()[:32]}
    LOCK.write_text(json.dumps({"ollama": lock, "hf": hf}, indent=2))
    print(f"wrote {LOCK.relative_to(ROOT)} ({len(lock)} Ollama models)")


def verify():
    if not LOCK.exists():
        sys.exit("no config/models.lock.json yet - run with --lock on a reference machine first")
    lock = json.loads(LOCK.read_text())["ollama"]
    inst = installed()
    bad = 0
    for n, meta in lock.items():
        have = inst.get(n)
        status = "MISSING" if not have else ("OK" if have["digest"] == meta["digest"] else "DIGEST MISMATCH")
        bad += status != "OK"
        print(f"  {status:<16} {n:<28} {meta['digest'][:12]}  {'' if not have else have['digest'][:12]}")
    print("all models match the lock file" if not bad else f"{bad} problem(s)")
    return bad == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default=os.environ.get("LAB_PROFILE", "auto"), help="auto | gpu12 | gpu8 | cpu | all")
    ap.add_argument("--only", choices=["ollama", "hf"], help="download only one kind")
    ap.add_argument("--models", nargs="*", default=[], help="extra Ollama model names")
    ap.add_argument("--registry", help="internal registry host for Ollama pulls")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--lock", action="store_true", help="write config/models.lock.json after pulling")
    ap.add_argument("--skip-hf-finetune", action="store_true", help="skip the fine-tuning base model")
    a = ap.parse_args()

    if a.verify:
        sys.exit(0 if verify() else 1)
    profile = resolve_profile(a.profile)
    names = ollama_models_for(profile) + a.models
    hf = [v for k, v in CFG["hf_models"].items() if not (a.skip_hf_finetune and k == "finetune_base")]
    total = sum(APPROX_GB.get(n, 3) for n in names) + sum(HF_GB.get(h, 1) for h in hf)
    print(f"Profile: {profile}\nOllama models ({len(names)}): {', '.join(names)}\nHF models: {', '.join(hf)}\nApprox. download: {total:.1f} GB")
    free = shutil.disk_usage(ROOT).free / 1e9
    print(f"Free disk here: {free:.0f} GB")
    if a.list:
        return
    if free < total * 1.2:
        print("!! not enough free disk space for everything (need ~20% headroom)")

    ok_all = True
    if a.only != "hf":
        if not check_ollama():
            sys.exit(1)
        have = installed()
        for n in names:
            if n in have or (":" not in n and f"{n}:latest" in have):
                print(f" = {n:<28} already installed")
                continue
            print(f" + {n}")
            ok_all &= pull(n, a.registry)
    if a.only != "ollama":
        print("Hugging Face models:")
        for repo in hf:
            if (HF_DIR / repo.replace("/", "__") / ".complete").exists():
                print(f" = {repo:<45} already downloaded")
                continue
            ok_all &= hf_download(repo)
    if a.lock:
        write_lock(names)
    print("\nDONE" if ok_all else "\nFinished with errors - re-run to retry (downloads resume).")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
