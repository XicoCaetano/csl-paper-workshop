"""
Collects, through the Ollama HTTP API only, the facts needed for the paper's setup section:
Ollama version, and for each model: parameters, quantization, family, native context length,
default num_ctx and (if the model is loaded) the context and VRAM actually in use.

Run from the `tool/` folder (uses OLLAMA_ENDPOINT / OLLAMA_USERNAME / OLLAMA_PASSWORD from .env):
    python ollama_model_info.py
Output: prints a table and writes ollama_model_info.json (do not commit it if it contains anything private).
"""
import json

import requests

from src.config import OLLAMA_ENDPOINT, OLLAMA_PASSWORD, OLLAMA_USERNAME

MODELS = [
    "llama3.1:8b",
    "gpt-oss:20b",
    "gpt-oss:120b",
    "qwen3.8:27b",
    "qwen3-coder:30b",
    "gemma4:31b",
    "qwen2.5-coder:32b",
]

BASE = OLLAMA_ENDPOINT.rsplit("/api/", 1)[0]
AUTH = requests.auth.HTTPBasicAuth(OLLAMA_USERNAME, OLLAMA_PASSWORD)


def get(path):
    r = requests.get(f"{BASE}{path}", auth=AUTH, timeout=60)
    r.raise_for_status()
    return r.json()


def post(path, payload):
    r = requests.post(f"{BASE}{path}", json=payload, auth=AUTH, timeout=120)
    r.raise_for_status()
    return r.json()


def main():
    out = {"base": BASE}

    try:
        out["version"] = get("/api/version").get("version")
    except Exception as e:  # noqa: BLE001
        out["version"] = f"unavailable ({e})"
    print("Ollama version:", out["version"])

    # models installed on the server (name, size, details)
    tags = {m["name"]: m for m in get("/api/tags").get("models", [])}
    out["installed"] = sorted(tags)

    # models currently loaded in memory: this shows the context/VRAM really in use
    loaded = {m.get("name"): m for m in get("/api/ps").get("models", [])}

    rows = []
    for name in MODELS:
        row = {"model": name, "installed": name in tags}
        try:
            info = post("/api/show", {"model": name})
        except Exception as e:  # noqa: BLE001
            row["error"] = str(e)
            rows.append(row)
            continue
        d = info.get("details", {})
        mi = info.get("model_info", {})
        row.update(
            family=d.get("family"),
            parameter_size=d.get("parameter_size"),
            quantization=d.get("quantization_level"),
            format=d.get("format"),
            native_context=next((v for k, v in mi.items() if k.endswith(".context_length")), None),
            modelfile_parameters=info.get("parameters"),  # shows a default num_ctx, if one is set
            size_gib=round(tags[name]["size"] / 1024 ** 3, 1) if name in tags else None,
        )
        if name in loaded:
            row["loaded_context"] = loaded[name].get("context_length")
            row["loaded_vram_gib"] = round(loaded[name].get("size_vram", 0) / 1024 ** 3, 1)
        rows.append(row)
    out["models"] = rows

    print(f"\n{'model':20} {'params':8} {'quant':8} {'native ctx':11} {'size GiB':9}")
    for r in rows:
        print(f"{r['model']:20} {str(r.get('parameter_size')):8} {str(r.get('quantization')):8} "
              f"{str(r.get('native_context')):11} {str(r.get('size_gib')):9}"
              + (f"  ERROR {r['error']}" if "error" in r else ""))

    with open("ollama_model_info.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nWritten: ollama_model_info.json")


if __name__ == "__main__":
    main()
