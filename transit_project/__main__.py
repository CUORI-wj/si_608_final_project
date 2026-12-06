"""CLI:  python -m transit_project run --config config.yaml --task T20
        python -m transit_project run --config config.yaml --through T40
        python -m transit_project status --config config.yaml"""
import argparse, json, sys, time, traceback
from pathlib import Path
from .common import load_config


def order_through(target, tasks):
    seen, out = set(), []
    def visit(t):
        if t in seen:
            return
        seen.add(t)
        for d in tasks[t][0]:
            visit(d)
        out.append(t)
    visit(target)
    return out


def last_status(runs, task):
    best = None
    for p in sorted(Path(runs).glob(f"*/{task}/summary.json"), key=lambda q: q.parent.parent.name.split("_", 1)[-1]):
        best = json.loads(p.read_text())
    return best


def write_status(cfg, tasks):
    lines = ["# STATUS", "", f"Updated {time.strftime('%Y-%m-%d %H:%M')}", "", "| Task | Status | Latest run |", "|---|---|---|"]
    nxt = None
    for t in tasks:
        s = last_status(cfg["paths"]["runs"], t)
        st = "not-run" if s is None else ("passed" if s["status"] == "passed" and all(c[1] for c in s["checks"]) else "failed")
        run = "" if s is None else next(iter(sorted(Path(cfg["paths"]["runs"]).glob(f"*/{t}/summary.json"))), Path("")).parent.parent.name
        runs = sorted(Path(cfg["paths"]["runs"]).glob(f"*/{t}/summary.json"), key=lambda q: q.parent.parent.name.split("_", 1)[-1])
        lines.append(f"| {t} | {st} | {runs[-1].parent.parent.name if runs else ''} |")
        if st != "passed" and nxt is None and all((last_status(cfg['paths']['runs'], d) or {}).get('status') == 'passed' for d in tasks[t][0]):
            nxt = t
    lines += ["", f"Next runnable task: {nxt or 'none (all passed)'}"]
    Path("STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return "\n".join(lines)


def main(argv=None):
    from .tasks import TASKS
    ap = argparse.ArgumentParser(prog="transit_project")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--config", default="config.yaml")
    g = r.add_mutually_exclusive_group(required=True); g.add_argument("--task"); g.add_argument("--through")
    s = sub.add_parser("status"); s.add_argument("--config", default="config.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "status":
        print(write_status(cfg, TASKS)); return 0
    target = a.task or a.through
    if target not in TASKS:
        sys.exit(f"unknown task {target}; known: {list(TASKS)}")
    plan = order_through(target, TASKS) if a.through else [target]
    if a.task:
        missing = [d for d in TASKS[target][0] if (last_status(cfg["paths"]["runs"], d) or {}).get("status") != "passed"]
        if missing:
            sys.exit(f"dependencies not passed: {missing} (use --through {target})")
    run_id = time.strftime(f"{cfg['mode']}_%Y%m%d_%H%M%S")
    run = Path(cfg["paths"]["runs"]) / run_id
    run.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    (run / "config_snapshot.json").write_text(json.dumps(cfg, indent=2))
    print("run", run, "plan", plan)
    for t in plan:
        t0 = time.time()
        try:
            ok = TASKS[t][1](cfg, run)
        except Exception:
            (run / t).mkdir(parents=True, exist_ok=True)
            (run / t / "REPORT.md").write_text(f"# {t} — REPORT\n\n**Status:** failed\n\n```\n{traceback.format_exc()}\n```\n")
            (run / t / "summary.json").write_text(json.dumps(dict(task=t, status="failed", checks=[])))
            traceback.print_exc(); write_status(cfg, TASKS); return 1
        print(f"{t}: {'passed' if ok else 'CHECK FAILED'} ({time.time() - t0:.1f}s)")
        if not ok:
            s = json.loads((run / t / "summary.json").read_text()); s["status"] = "failed"
            (run / t / "summary.json").write_text(json.dumps(s, indent=2)); write_status(cfg, TASKS); return 1
    write_status(cfg, TASKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
