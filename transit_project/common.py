"""Shared helpers: config, hashing, lineage manifests, task reports."""
import hashlib, json, time, subprocess
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
PKG = Path(__file__).resolve().parent


def load_config(path="config.yaml"):
    p = Path(path)
    cfg = yaml.safe_load(p.read_text())
    cfg["_hash"] = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    return cfg


def file_hash(p, n=16):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:n]


def dir_hash(d, pattern="*.parquet", n=12):
    h = hashlib.sha256()
    for p in sorted(Path(d).glob(pattern)):
        h.update(p.name.encode()); h.update(file_hash(p, 64).encode())
    return h.hexdigest()[:n]


def code_hash():
    h = hashlib.sha256()
    for p in sorted(PKG.glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def raw_hashes():
    src = json.loads((ROOT / "data/raw/SOURCES.json").read_text())
    return {k: v["sha256"][:16] for k, v in src.items()}


def write_manifest(path, cfg, task, graph_version=None, demand_version=None, scenario=None, extra=None):
    m = dict(artifact=str(path), task=task, code_hash=code_hash(), raw_hashes=raw_hashes(), graph_version=graph_version,
             demand_version=demand_version, config_hash=cfg.get("_hash"), seed=cfg.get("seed"), scenario=scenario,
             run_mode=cfg.get("mode"), created=time.strftime("%Y-%m-%dT%H:%M:%S"))
    m.update(extra or {})
    Path(str(path) + ".manifest.json").write_text(json.dumps(m, indent=2, default=str))
    return m


def write_report(run_dir, task, status, inputs, outputs, counts, timing_s, checks, deviations=""):
    d = Path(run_dir) / task
    d.mkdir(parents=True, exist_ok=True)
    lines = [f"# {task} — REPORT", "", f"**Status:** {status}", f"**Wall time:** {timing_s:.1f} s", "",
             "## Inputs", *[f"- {x}" for x in inputs], "", "## Outputs", *[f"- {x}" for x in outputs], "",
             "## Counts", "```json", json.dumps(counts, indent=2, default=str), "```", "", "## Checks"]
    for name, ok, note in checks:
        lines.append(f"- [{'x' if ok else ' '}] {name}{' — ' + str(note) if note else ''}")
    lines += ["", "## Deviations / notes", deviations or "None."]
    (d / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    (d / "summary.json").write_text(json.dumps(dict(task=task, status=status, counts=counts, timing_s=timing_s,
                                                    checks=[(a, bool(b), str(c)) for a, b, c in checks]), indent=2, default=str))
    return all(bool(c[1]) for c in checks)
