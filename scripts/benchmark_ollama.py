"""Compare les modèles Ollama installés sur la machine (vitesse + VRAM utilisée).

Usage : .venv\\Scripts\\python.exe scripts\\benchmark_ollama.py [--models qwen3:8b,qwen3.5:9b]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stanley.config import DATA_DIR, env, load_env  # noqa: E402

PROMPTS = [
    ("chaud", "Bonjour"),
    ("raisonnement", "Un train part à 9h15 et roule 2h40. À quelle heure arrive-t-il ? Réponds en une phrase."),
    ("outil", "Donne l'heure qu'il est à Paris sous forme JSON strict {\"ville\":..., \"action\":...}."),
]


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip().splitlines()
        return int(out[0].strip()) if out else None
    except Exception:
        return None


def ask(client: httpx.Client, base: str, model: str, prompt: str, think: bool | None) -> tuple[dict, bool]:
    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Tu es Stanley, un assistant personnel francophone. Réponds brièvement."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.3},
    }
    if think is not None:
        payload["think"] = think
    response = client.post(f"{base}/api/chat", json=payload, timeout=300.0)
    if response.status_code == 400 and think is not None:
        payload.pop("think", None)
        response = client.post(f"{base}/api/chat", json=payload, timeout=300.0)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
    return response.json(), think is not None


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="")
    parser.add_argument("--think", choices=["off", "on", "default"], default="off")
    args = parser.parse_args()
    load_env()
    base = env("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
    if args.models.strip():
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        models = [m["name"] for m in httpx.get(f"{base}/api/tags", timeout=10).json().get("models", [])]
    if not models:
        print("Aucun modèle Ollama installé.")
        return 1
    think = {"off": False, "on": True, "default": None}[args.think]
    print(f"Benchmark Ollama — {datetime.now():%d/%m/%Y %H:%M} — think={args.think} — VRAM au repos : {gpu_used_mib()} Mio\n")
    results = []
    with httpx.Client() as client:
        for model in models:
            print(f"=== {model} ===")
            entry: dict = {"model": model, "runs": []}
            first = True
            for label, prompt in PROMPTS:
                t0 = time.perf_counter()
                try:
                    data, _ = ask(client, base, model, prompt, think)
                except Exception as exc:
                    print(f"  [{label}] ECHEC : {exc}")
                    entry["error"] = str(exc)
                    break
                wall = time.perf_counter() - t0
                msg = data.get("message", {})
                content = (msg.get("content") or "").strip().replace("\n", " ")
                eval_count = data.get("eval_count") or 0
                eval_s = (data.get("eval_duration") or 0) / 1e9
                total_s = (data.get("total_duration") or 0) / 1e9
                load_s = (data.get("load_duration") or 0) / 1e9
                tok_s = eval_count / eval_s if eval_s > 0 else 0.0
                think_chars = len(msg.get("thinking") or "")
                vram = gpu_used_mib()
                run = {
                    "label": label, "wall_s": round(wall, 2), "load_s": round(load_s, 2),
                    "total_s": round(total_s, 2), "tokens": eval_count, "tok_s": round(tok_s, 1),
                    "vram_mib": vram, "answer": content[:120],
                }
                entry["runs"].append(run)
                print(f"  [{label}] {wall:5.1f} s (chargement {load_s:4.1f} s) | {eval_count} jetons | {tok_s:5.1f} jetons/s | VRAM {vram} Mio | thinking {think_chars} car.")
                print(f"         -> {content[:130]}")
                first = False
            try:
                ps = client.get(f"{base}/api/ps", timeout=10).json().get("models", [])
                proc = next((m for m in ps if m.get("name") == model or m.get("model") == model), None)
                if proc:
                    size_gb = proc.get("size", 0) / 1e9
                    vram_gb = proc.get("size_vram", 0) / 1e9
                    print(f"  GPU : {vram_gb:.1f} / {size_gb:.1f} Go en VRAM ({100 * vram_gb / size_gb if size_gb else 0:.0f} %), contexte {proc.get('context_length', '?')}")
                    entry["gpu"] = {"size_gb": round(size_gb, 2), "vram_gb": round(vram_gb, 2), "context": proc.get("context_length")}
            except Exception:
                pass
            print()
            results.append(entry)

    report_dir = DATA_DIR / "rapports"
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / f"benchmark-ollama-{datetime.now():%Y%m%d-%H%M%S}.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Synthèse (moyenne des 3 requêtes) :")
    for entry in results:
        runs = entry.get("runs", [])
        if not runs:
            print(f"  {entry['model']:<14} ECHEC")
            continue
        avg_wall = sum(r["wall_s"] for r in runs) / len(runs)
        avg_tps = sum(r["tok_s"] for r in runs) / len(runs)
        gpu = entry.get("gpu", {})
        print(f"  {entry['model']:<14} {avg_wall:5.1f} s/requête | {avg_tps:5.1f} jetons/s | VRAM {gpu.get('vram_gb', '?')} Go / {gpu.get('size_gb', '?')} Go")
    print(f"\nRapport : {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
