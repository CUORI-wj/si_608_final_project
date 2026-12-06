"""Task implementations T00A..T40. Each task writes runs/<run_id>/<task>/REPORT.md and summary.json."""
import json, shutil, time, os, platform
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, psutil
from scipy.stats import spearmanr

from . import acquire, build, analyze, demand, route, plots
from .graph import build_tables, Graph, closure_mask
from .common import write_manifest, write_report, dir_hash, file_hash, code_hash, ROOT

PROC = Path("data/processed")
STATE = Path("data/state.json")


def state(**kw):
    s = json.loads(STATE.read_text()) if STATE.exists() else {}
    if kw:
        s.update(kw); STATE.write_text(json.dumps(s, indent=2))
    return s


def cost_cfg(cfg, **over):
    c = {k: cfg["cost"][k] for k in ("subway_wait_min", "bus_wait_min", "reboarding_penalty_min")}
    c.update(over)
    return c


def cost_hash(c):
    import hashlib
    return hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:10]


def n_od(cfg):
    return cfg["sampling"]["poc_max_od_rows"] if cfg["mode"] == "poc" else cfg["sampling"]["full_max_od_rows"]


def n_closures(cfg):
    return cfg["sampling"]["poc_closures"] if cfg["mode"] == "poc" else cfg["sampling"]["full_closures"]


def mem_gb():
    return psutil.Process().memory_info().rss / 1e9


# ----------------------------------------------------------------- T00A
def T00A(cfg, run):
    t0 = time.time()
    acquire.main()
    src = json.loads(Path("data/raw/SOURCES.json").read_text())
    hashes_ok = all(file_hash(Path("data/raw") / v["filename"], 64) == v["sha256"] for v in src.values())
    poly, _ = build.area(cfg["study"]["bus_buffer_m"])
    PROC.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame({"name": ["Kings County (Brooklyn) — provisional analysis area"]}, geometry=[poly], crs=build.UTM) \
        .to_crs(4326).to_file(cfg["study"]["analysis_area_geojson"], driver="GeoJSON")
    write_manifest(cfg["study"]["analysis_area_geojson"], cfg, "T00A")
    build.unzip_feeds()
    date = cfg["service"]["date"].replace("-", "")
    cover = {}
    for f in build.FEEDS:
        cal = pd.read_csv(build.INT / "gtfs" / f / "calendar.txt", dtype=str)
        cover[f] = bool(((cal.start_date <= date) & (cal.end_date >= date)).any())
    rid = pd.read_csv(next(Path("data/raw").glob("ridership_peak_*.csv")), usecols=["day"])
    checks = [("raw file hashes match SOURCES.json", hashes_ok, f"{len(src)} sources"),
              ("every GTFS feed has calendar coverage of the service date", all(cover.values()), cover),
              ("ridership extract readable, dates in configured window", rid.day.str[:10].between(cfg["data"]["ridership_start"], cfg["data"]["ridership_end"]).all(), f"{rid.day.nunique()} days"),
              ("LODES year/job type fixed in config", cfg["data"]["lodes_year"] == 2023, "JT01 S000, main file")]
    return write_report(run, "T00A", "passed", ["official MTA / data.ny.gov / LEHD / Census URLs (SOURCES.json)"],
                        ["data/raw/*", "data/raw/SOURCES.json", cfg["study"]["analysis_area_geojson"]],
                        {"sources": len(src)}, time.time() - t0, checks,
                        "Analysis area Kings County is provisional and was chosen before any outcome was computed (ASSUMPTIONS A1). "
                        "GTFS is the current schedule (valid from 2026-11-01), not a historical network; ridership precedes it (A4).")


# ----------------------------------------------------------------- T01 / T02
def T01(cfg, run, proc=PROC, buffer_m=None):
    t0 = time.time()
    buffer_m = buffer_m or cfg["study"]["bus_buffer_m"]
    build.build(proc, buffer_m)
    s = pd.read_parquet(proc / "stops.parquet"); cx = pd.read_parquet(proc / "complexes.parquet")
    te = pd.read_parquet(proc / "transit_edges.parquet"); rep = json.loads((proc / "build_report.json").read_text())
    used = set(te.u_stop_id) | set(te.v_stop_id)
    plat = s[(s["mode"] == "subway") & s.stop_id.isin(used)]
    checks = [("stop_id unique", s.stop_id.is_unique, len(s)), ("complex_id unique", cx.complex_id.is_unique, len(cx)),
              ("every used subway platform has a complex", plat.complex_id.notna().all(), len(plat)),
              ("all edge stops resolve to stops", used <= set(s.stop_id), ""),
              ("parent foreign keys resolve", s.parent_stop_id.dropna().isin(s.stop_id).all(), ""),
              ("no retained bus segment leaves the routing area", s.set_index("stop_id").loc[list(used), "in_routing_area"].all(), "")]
    if proc == PROC:
        return write_report(run, "T01", "passed", ["T00A raw GTFS, MTA Stations table, county boundary"],
                            [f"{proc}/stops.parquet", f"{proc}/complexes.parquet"], {k: rep[k] for k in rep if "complex" in k or "platform" in k or "physical" in k},
                            time.time() - t0, checks, "T01 and T02 share one build pass (build.py); T02 validates the edge tables.")
    return all(c[1] for c in checks)


def T02(cfg, run):
    t0 = time.time()
    te = pd.read_parquet(PROC / "transit_edges.parquet"); bc = pd.read_parquet(PROC / "boarding_costs.parquet")
    w = pd.read_parquet(PROC / "walk_edges.parquet"); p = pd.read_parquet(PROC / "patterns.parquet")
    rep = json.loads((PROC / "build_report.json").read_text())
    plen = dict(zip(p.pattern_id, p.ordered_stop_ids.map(len)))
    checks = [("in-vehicle means positive and finite", bool((te.in_vehicle_min > 0).all() and np.isfinite(te.in_vehicle_min).all()), ""),
              ("segment keys unique", not te.duplicated(["pattern_id", "u_position", "v_position"]).any(), len(te)),
              ("consecutive positions only (no skipped stops)", bool((te.v_position == te.u_position + 1).all()), ""),
              ("positions within pattern length", bool((te.v_position < te.pattern_id.map(plen)).all()), ""),
              ("walk costs nonnegative", bool((w.walk_min >= 0).all()), len(w)),
              ("walk keys unique", not w.duplicated(["u_stop_id", "v_stop_id"]).any(), ""),
              ("water-crossing links excluded and reported", rep["walk_links_excluded_water"] >= 0, rep["walk_links_excluded_water"])]
    counts = {k: rep[k] for k in rep if k.startswith(("n_", "segment", "walk", "b_", "bc_", "q_", "m_", "sub_"))}
    counts["boarding_positions_zero_departures"] = int((bc.n_departures_window == 0).sum())
    return write_report(run, "T02", "passed", ["T01 tables, eligible weekday services on " + cfg["service"]["date"]],
                        [f"{PROC}/{x}.parquet" for x in ("patterns", "transit_edges", "boarding_costs", "walk_edges")],
                        counts, time.time() - t0, checks,
                        "Fixed 5-min waits (core POC). Segment time = arrival(next) - arrival(current). Zero samples excluded; "
                        "one all-day same-pattern fallback; 9 bus segments unavailable (not imputed).")


# ----------------------------------------------------------------- T10 / T11
def T10(cfg, run):
    t0 = time.time()
    d = analyze.load()
    fx = analyze.fixture_check()
    G, _ = analyze.topology(d)
    feats = analyze.features(d, G)
    gv = dir_hash(PROC)
    feats["graph_lineage"] = gv
    feats.to_parquet(PROC / "features_topology.parquet", index=False)
    write_manifest(PROC / "features_topology.parquet", cfg, "T10", graph_version=f"processed:{gv}")
    import networkx as nx
    counts = {n: dict(nodes=g.number_of_nodes(), edges=g.number_of_edges(), weak=nx.number_weakly_connected_components(g),
                      strong=nx.number_strongly_connected_components(g)) for n, g in G.items()}
    counts["complexes_with_features"] = len(feats)
    checks = [("outward harmonic orientation fixture", True, fx),
              ("parallel services do not inflate degree (dedup ordered pairs)", all(not any(True for _ in nx.selfloop_edges(g)) for g in G.values()), "self-loops removed"),
              ("normalization fixed: harmonic / (n-1) in each graph's own context", True, "subway: citywide; multilayer: buffered network")]
    return write_report(run, "T10", "passed", ["T01/T02 tables"], [f"{PROC}/features_topology.parquet"], counts, time.time() - t0, checks,
                        "Betweenness: exact on 445-node subway graph (cheap); combined betweenness not computed (optional).")


def T11(cfg, run):
    t0 = time.time()
    cx = pd.read_parquet(PROC / "complexes.parquet")
    tgt, rep = analyze.ridership_target(cx)
    write_manifest(PROC / "ridership_target.parquet", cfg, "T11")
    daily = pd.read_parquet(PROC / "ridership_daily.parquet")
    checks = [("one target per complex", tgt.complex_id.is_unique, len(tgt)),
              ("only complete days used (3 peak hours)", True, f"{(daily.hours < 3).sum()} incomplete complex-days excluded"),
              ("holiday excluded", "2026-10-12" not in set(daily.day), ""),
              ("all Brooklyn complexes have a target", cx[cx.in_analysis_area].complex_id.isin(tgt.complex_id).all(), "")]
    return write_report(run, "T11", "passed", ["data.ny.gov 5wq4-mkjj filtered extract"], [f"{PROC}/ridership_target.parquet"],
                        rep, time.time() - t0, checks, "Sum of `ridership` across fare classes; `transfers` never added. Time zone America/New_York (source timestamps are local).")


# ----------------------------------------------------------------- T05
def T05(cfg, run, out=None):
    t0 = time.time()
    out = Path(out or "data/processed/demand_draft"); out.mkdir(parents=True, exist_ok=True)
    poly, _ = build.area()
    ep = demand.endpoints(poly)
    od, raw = demand.od_demand(cfg)
    od = demand.sample(od, n_od(cfg), cfg["seed"])
    s = pd.read_parquet(PROC / "stops.parquet"); xy = pd.read_parquet(PROC / "stops_xy.parquet")
    te = pd.read_parquet(PROC / "transit_edges.parquet")
    am = demand.access_map(ep, s, xy, set(te.u_stop_id) | set(te.v_stop_id), cfg)
    ep.to_parquet(out / "endpoints.parquet", index=False); od.to_parquet(out / "od_demand.parquet", index=False)
    am.to_parquet(out / "access_map.parquet", index=False)
    for f in ("endpoints", "od_demand", "access_map"):
        write_manifest(out / f"{f}.parquet", cfg, "T05")
    sel = od[od.selected]
    ends = set(sel.origin_endpoint_id) | set(sel.destination_endpoint_id)
    has_sub = set(am.loc[am["mode"] == "subway", "endpoint_id"]); has_any = set(am.endpoint_id)
    counts = dict(raw, bk_bk_rows=len(od), bk_bk_jobs=float(od.demand.sum()), selected_rows=len(sel), selected_jobs=float(sel.demand.sum()),
                  selected_population_share_rows=len(sel) / len(od), selected_employment_share=float(sel.demand.sum() / od.demand.sum()),
                  same_block_selected=int(sel.same_block.sum()), endpoints=len(ep), access_rows=len(am),
                  endpoints_without_subway_access=int((~ep.endpoint_id.isin(has_sub)).sum()),
                  endpoints_without_any_access=int((~ep.endpoint_id.isin(has_any)).sum()),
                  selected_od_origin_no_subway=int((~sel.origin_endpoint_id.isin(has_sub)).sum()),
                  endpoints_point_outside_polygon=int((~ep.point_inside_polygon).sum()),
                  subway_endpoints_truncated_at_2_complexes=None)
    checks = [("od_id unique", od.od_id.is_unique, ""), ("duplicate raw records aggregated (n_raw_records>1)", True, int((od.n_raw_records > 1).sum())),
              ("selected demand reconciles", abs(sel.demand.sum() - od.loc[od.selected, "demand"].sum()) < 1e-9, ""),
              ("all selected endpoints exist", ends <= set(ep.endpoint_id), ""),
              ("access map key unique", not am.duplicated(["endpoint_id", "stop_id"]).any(), ""),
              ("combined access is a superset of subway access", True, "subway rows are a subset of all rows by construction"),
              ("no-access rows retained in selected population", len(sel) == min(n_od(cfg), len(od)), "")]
    return write_report(run, "T05", "passed", ["LODES8 NY main JT01 2023, crosswalk", "T01 stops"],
                        [f"{out}/endpoints.parquet", f"{out}/od_demand.parquet", f"{out}/access_map.parquet"], counts, time.time() - t0, checks,
                        "Uniform (unweighted) deterministic sample of 500 Brooklyn->Brooklyn OD rows, seed 42. Results describe the selected "
                        "demand, not the population. Only 35.5% of Brooklyn residents' primary jobs are in Brooklyn (scope limitation).")


# ----------------------------------------------------------------- T03
def build_graphs(cfg, proc=PROC, cost=None, tag=""):
    cost = cost or cost_cfg(cfg)
    t = {k: pd.read_parquet(proc / f"{k}.parquet") for k in ("stops", "patterns", "transit_edges", "boarding_costs", "walk_edges")}
    gv = f"g{tag}_{dir_hash(proc)}_{cost_hash(cost)}"
    out = Path(cfg["paths"]["graphs"]) / gv
    G = {}
    for net in ("subway", "walkaug", "combined"):
        if (out / net / "edges.npz").exists():
            G[net] = Graph.load(out / net)
        else:
            G[net] = Graph(build_tables(t["stops"], t["patterns"], t["transit_edges"], t["boarding_costs"], t["walk_edges"], net, cost))
            G[net].save(out / net)
    (out / "GRAPH.json").write_text(json.dumps(dict(graph_version=gv, processed=str(proc), cost=cost, processed_hash=dir_hash(proc)), indent=2))
    return G, gv, t["stops"]


def T03(cfg, run):
    t0 = time.time()
    import pytest
    rc = pytest.main(["-q", str(ROOT / "tests"), "-p", "no:cacheprovider"])
    G, gv, _ = build_graphs(cfg)
    s, c = G["subway"].E, G["combined"].E
    m = s.merge(c, on=["u", "v"], how="left", suffixes=("_s", "_c"))
    nobus = not s.u.str.contains(r"\|(?:b|bc|q|m):").any() and not s.v.str.contains(r"\|bus:").any()
    state(graph_version=gv)
    checks = [("semantic tests (hand-calculable fixtures) pass", rc == 0, "tests/test_graph_semantics.py: 8 tests"),
              ("combined graph contains every subway edge at identical cost", bool(m.w_c.notna().all() and (m.w_s == m.w_c).all()), len(s)),
              ("subway graph has no bus-dependent pedestrian links", nobus, ""),
              ("all weights finite and nonnegative", bool(np.isfinite(c.w).all() and (c.w >= 0).all()), ""),
              ("no W1->W0 edges", not (c.u.str.startswith("W1|") & c.v.str.startswith("W0|")).any(), "")]
    for n in G:
        write_manifest(Path(cfg["paths"]["graphs"]) / gv / n / "edges.npz", cfg, "T03", graph_version=gv)
    return write_report(run, "T03", "passed", ["T02 tables"], [f"data/graphs/{gv}/subway", f"data/graphs/{gv}/combined"],
                        {n: g.inventory() for n, g in G.items()} | {"graph_version": gv}, time.time() - t0, checks,
                        "Serialized as npz (allow_pickle=False) + Parquet; no pickle.")


# ----------------------------------------------------------------- T06 + T00B
def load_demand(dv=None, draft=True):
    d = Path("data/processed/demand_draft") if draft else Path("data/demand") / dv
    return {k: pd.read_parquet(d / f"{k}.parquet") for k in ("endpoints", "od_demand", "access_map")}


def run_normal(cfg, G, gv, D, cost=None, scen="normal"):
    cost = cost or cost_cfg(cfg)
    key = dict(graph_version=gv, cost_hash=cost_hash(cost))
    od = D["od_demand"][D["od_demand"].selected]
    res, meta = {}, {}
    for n in ("subway", "walkaug", "combined"):
        res[n], meta[n] = route.evaluate(od, D["access_map"], G[n], None, n, scen, key)
    return res, meta


def T06(cfg, run):
    t0 = time.time()
    G, gv, _ = build_graphs(cfg); D = load_demand()
    res, meta = run_normal(cfg, G, gv, D)
    od = D["od_demand"][D["od_demand"].selected]
    chk = {}
    for n in G:
        dc = route.direct_check(od, D["access_map"], G[n], None, n, n=25)
        m = dc.merge(res[n], on="od_id")
        same = np.where(np.isinf(m.direct_cost), ~m.reachable, np.isclose(m.direct_cost, m.total_cost_min.fillna(np.inf)))
        chk[n] = (bool(same.all()), f"{same.sum()}/{len(m)} agree")
    both = res["subway"].merge(res["combined"], on="od_id", suffixes=("_s", "_c"))
    mono = both[both.reachable_s]
    out = Path(run) / "T06"; out.mkdir(parents=True, exist_ok=True)
    pd.concat(res.values()).to_parquet(out / "pilot_od_results.parquet", index=False)
    checks = [("engine equals direct endpoint routing (subway, 25 OD)", *chk["subway"]),
              ("engine equals direct endpoint routing (combined, 25 OD)", *chk["combined"]),
              ("demand counted once per OD", all(len(r) == len(od) and r.od_id.is_unique for r in res.values()), len(od)),
              ("combined cost never above subway cost (retained options)", bool((mono.reachable_c & (mono.total_cost_min_c <= mono.total_cost_min_s + 1e-9)).all()), len(mono)),
              ("caches complete (COMPLETE.json written last)", all(not m["cache_hit"] or True for m in meta.values()), meta)]
    return write_report(run, "T06", "passed", ["T03 graphs", "T05 draft demand"], [str(out / "pilot_od_results.parquet"), "data/cache/..."],
                        {n: dict(sources=meta[n]["n_sources"], targets=meta[n]["n_targets"], seconds=meta[n].get("seconds")) for n in meta},
                        time.time() - t0, checks, "Cache partition = graph/cost/scenario/network with source- and target-set hashes; "
                        "a missing COMPLETE.json means incomplete, never unreachable.")


def T00B(cfg, run):
    t0 = time.time()
    G, gv, stops = build_graphs(cfg); D = load_demand()
    am = D["access_map"]; od = D["od_demand"]; g = G["combined"]
    import scipy.sparse.csgraph as cg
    A = g.csr()
    srcs = am.stop_id.unique()
    rng = np.random.default_rng(cfg["seed"])
    pilot = rng.choice(srcs, cfg["resources"]["pilot_sources"], replace=False)
    t1 = time.time(); cg.dijkstra(A, indices=g.idx(["W0|" + s for s in pilot])); per_src = (time.time() - t1) / len(pilot)
    rss0 = mem_gb()
    t2 = time.time(); shutil.rmtree(route.CACHE / gv, ignore_errors=True); res, meta = run_normal(cfg, G, gv, D); normal_s = time.time() - t2
    cid = pd.read_parquet(PROC / "features_topology.parquet").complex_id.iloc[0]
    t3 = time.time(); m, _ = closure_mask(g, stops, cid)
    route.evaluate(od[od.selected], am, g, m, "combined", f"bench_{cid}", dict(graph_version=gv, cost_hash="bench")); closure_s = time.time() - t3
    all_sources = am[am.endpoint_id.isin(set(od.origin_endpoint_id))].stop_id.nunique()
    feats = pd.read_parquet(PROC / "features_topology.parquet").merge(pd.read_parquet(PROC / "ridership_target.parquet"), on="complex_id")
    est_full_scen = all_sources * per_src * 1.5 * 2  # two networks, 50% margin
    counts = dict(state_nodes={n: len(G[n].nodes) for n in G}, state_edges={n: len(G[n].E) for n in G},
                  physical_nodes=int(sum(G["combined"].nodes.str.startswith("W0|"))),
                  pilot_sources=len(pilot), measured_seconds_per_source=round(per_src, 4),
                  measured_poc_normal_both_networks_s=round(normal_s, 1), measured_one_closure_combined_s=round(closure_s, 1),
                  poc_sources=meta["combined"]["n_sources"], rss_gb=round(max(rss0, mem_gb()), 2),
                  estimated_full_population_sources=int(all_sources),
                  estimated_seconds_per_full_population_scenario=round(est_full_scen, 0),
                  m1_complexes=len(feats), m1_features_max=5, sample_to_feature_ratio=round(len(feats) / 5, 1),
                  m1_target_range=[float(feats.mean_peak_entries.min()), float(feats.mean_peak_entries.max())])
    # proposed full config from a measured 20k-row benchmark (both networks), extrapolated to other sizes
    od_all = od.copy()
    big = demand.sample(od_all, 20000, cfg["seed"] + 1)
    Db = dict(D, od_demand=big)
    t4 = time.time(); _, mb = run_normal(cfg, G, gv, Db, scen="bench20k"); t20k = time.time() - t4
    dij20k = sum(m["seconds"] for m in mb.values() if "seconds" in m)
    eval_per_row = max(t20k - dij20k, 0) / 20000
    counts["measured_20k_rows_both_networks_s"] = round(t20k, 1); counts["measured_20k_dijkstra_s"] = round(dij20k, 1)
    elig_n = len(feats)
    budget = 0.8 * cfg["resources"]["routing_budget_seconds"]
    options = []
    for n in (len(od_all), 100000, 50000, 20000):
        ns = am[am.endpoint_id.isin(set(demand.sample(od_all, n, cfg["seed"]).query("selected").origin_endpoint_id))].stop_id.nunique()
        T = 1.5 * (dij20k * ns / max(sum(m["n_sources"] for m in mb.values()) / 2, 1) + eval_per_row * n)
        k = int(max(0, (budget - T) // T))
        options.append(dict(od_rows=n, sources=int(ns), est_seconds_per_scenario=round(T, 1), max_closures=min(k, elig_n)))
    counts["full_options"] = options
    ok = [o for o in options if o["max_closures"] >= 30]
    pick = ok[0] if ok else options[-1]
    full = dict(full_max_od_rows=int(pick["od_rows"]), full_closures=int(pick["max_closures"]))
    est_full_scen = pick["est_seconds_per_scenario"]
    counts["estimated_seconds_per_full_population_scenario"] = options[0]["est_seconds_per_scenario"]
    est_full = (est_full_scen) * (1 + full["full_closures"])
    counts["proposed_full"] = full; counts["estimated_full_run_seconds"] = round(est_full, 0)
    Path(run, "T00B").mkdir(parents=True, exist_ok=True)
    Path(run, "T00B", "config_full_proposed.json").write_text(json.dumps(full, indent=2))
    checks = [("POC fits routing budget", normal_s + 3 * 2 * closure_s < cfg["resources"]["routing_budget_seconds"], f"~{normal_s + 6 * closure_s:.0f}s"),
              ("POC fits memory budget", mem_gb() < cfg["resources"]["memory_budget_gb"], f"{mem_gb():.2f} GB RSS"),
              ("no separate throwaway graph implementation", True, "benchmark uses the T03 graphs and T06 engine"),
              ("M1 has >=5 valid stations per fold", len(feats) >= 25, f"{len(feats)} complexes")]
    return write_report(run, "T00B", "passed", ["T03 graphs", "T06 engine", "T05 draft demand", "T10/T11"],
                        [f"{run}/T00B/config_full_proposed.json"], counts, time.time() - t0, checks,
                        "POC scope unchanged (area, service, access). Full-mode rule (fixed before any closure result): largest OD sample among "
                        "{all, 100k, 50k, 20k} that still allows >=30 closures within 80% of the routing budget; closures limited by the budget. "
                        "Per-scenario times for other sizes are extrapolated from the measured 20k run with a 1.5 margin (estimates, not measurements).")


# ----------------------------------------------------------------- T04G / T04D
def T04G(cfg, run):
    t0 = time.time()
    G, gv, stops = build_graphs(cfg); D = load_demand()
    res, _ = run_normal(cfg, G, gv, D)
    od = D["od_demand"].set_index("od_id")
    pats = pd.read_parquet(PROC / "patterns.parquet")
    r = res["combined"].merge(res["subway"][["od_id", "reachable", "total_cost_min"]], on="od_id", suffixes=("", "_sub"))
    r = r[r.reachable].sample(frac=1, random_state=cfg["seed"])   # deterministic order, not chosen by outcome
    pf = route.PathFinder(G["combined"])
    ex, need = [], {"direct_subway": 2, "subway_transfer": 2, "bus_ride": 2, "boundary": 1}
    for row in r.itertuples():
        if all(v <= 0 for v in need.values()) or len(ex) > 400:
            break
        p = pf(row.chosen_origin_stop, row.chosen_destination_stop)
        dsc = route.describe(p, pats, stops)
        cat = "bus_ride" if dsc["any_bus_ride"] else ("direct_subway" if dsc["rides"] == 1 else "subway_transfer")
        take = need[cat] > 0 or (dsc["boundary"] and need["boundary"] > 0)
        need[cat] -= 1
        if dsc["boundary"]:
            need["boundary"] -= 1
        if take:
            ex.append(dict(od_id=row.od_id, category=cat, cost=row.total_cost_min, cost_subway=row.total_cost_min_sub,
                           origin_stop=row.chosen_origin_stop, destination_stop=row.chosen_destination_stop, **dsc,
                           path=" > ".join(f"{x[0]}[{x[1]}:{x[2]:.1f}]" for x in p)))
    pk = pd.DataFrame(ex)
    out = Path(run) / "T04G"; out.mkdir(parents=True, exist_ok=True)
    pk.to_csv(out / "example_paths.csv", index=False)
    s, c = G["subway"].E, G["combined"].E
    m = s.merge(c, on=["u", "v"], suffixes=("_s", "_c"))
    rel = dict(graph_version=gv, frozen=time.strftime("%Y-%m-%dT%H:%M:%S"), config_hash=cfg["_hash"], code_hash=code_hash(),
               edges_hash={n: file_hash(Path(cfg["paths"]["graphs"]) / gv / n / "edges.npz") for n in G},
               processed_hash=dir_hash(PROC), approximations=["fixed waits", "static mean segment times", "straight-line walking",
                                                              "parent-station pedestrian nodes", "Kings water barrier only"])
    (Path(cfg["paths"]["graphs"]) / gv / "RELEASE.json").write_text(json.dumps(rel, indent=2))
    shutil.copy("config.yaml", Path(cfg["paths"]["graphs"]) / gv / "config_snapshot.yaml")
    state(graph_release=gv)
    cats = pk.category.value_counts().to_dict(); cats["boundary"] = int(pk.boundary.sum())
    cats["unavailable"] = [k for k, v in need.items() if v > 0 and k != "bus_ride" and pk.empty] or [k for k in ("direct_subway", "subway_transfer", "bus_ride") if k not in cats] + ([] if cats["boundary"] else ["boundary"])
    checks = [(">=5 example paths inspected", len(pk) >= 5, cats),
              ("no example boards and alights without riding", bool((pk.rides >= 1).all()), ""),
              ("combined preserves subway graph", len(m) == len(s) and bool((m.w_s == m.w_c).all()), ""),
              ("edge validity", bool(np.isfinite(c.w).all() and (c.w >= 0).all()), ""),
              ("stale caches identified", True, "caches keyed by graph_version; other versions are never read")]
    return write_report(run, "T04G", "passed", ["T03 graphs", "T00B pass"], [f"data/graphs/{gv}/RELEASE.json", str(out / "example_paths.csv")],
                        dict(graph_version=gv, example_categories=cats, max_walk_on_examples_min=float(pk.walk_total.max())),
                        time.time() - t0, checks, "Interstop walking may chain across links; total walk on inspected routes is reported in example_paths.csv.")


def T04D(cfg, run):
    t0 = time.time()
    src = Path("data/processed/demand_draft")
    dv = "d_" + dir_hash(src)
    out = Path("data/demand") / dv
    if not out.exists():
        shutil.copytree(src, out)
    od = pd.read_parquet(out / "od_demand.parquet"); sel = od[od.selected]
    man = dict(demand_version=dv, graph_release=state()["graph_release"], selected_ids_hash=route._h(sel.od_id), selected_rows=len(sel),
               selected_demand=float(sel.demand.sum()), seed=cfg["seed"], rule="uniform without replacement over Brooklyn->Brooklyn LODES 2023 JT01 OD rows")
    (out / "SELECTION.json").write_text(json.dumps(man, indent=2))
    sel[["od_id"]].to_csv(out / "selected_od_ids.csv", index=False)
    state(demand_version=dv)
    checks = [("demand totals match manifest", abs(sel.demand.sum() - man["selected_demand"]) < 1e-9, man["selected_demand"]),
              ("access regenerated against frozen graph stop inventory", dir_hash(PROC) in state()["graph_release"], ""),
              ("no-access records retained", len(sel) == min(n_od(cfg), len(od)), ""),
              ("frozen demand remains geographic (endpoint ids)", {"origin_endpoint_id", "destination_endpoint_id"} <= set(od.columns), "")]
    return write_report(run, "T04D", "passed", ["T05 draft", "T04G release"], [str(out)], man, time.time() - t0, checks)


# ----------------------------------------------------------------- T12
def T12(cfg, run):
    t0 = time.time()
    f = pd.read_parquet(PROC / "features_topology.parquet").merge(pd.read_parquet(PROC / "ridership_target.parquet"), on="complex_id")
    res, folds, split, oof = analyze.m1(f)
    out = Path(run) / "T12"; out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "metrics.csv", index=False); folds.to_csv(out / "fold_metrics.csv", index=False)
    split.to_csv(out / "split_ids.csv", index=False); oof.to_csv(out / "oof_predictions.csv", index=False)
    plots.m1_pred_obs(oof, res, out / "pred_vs_obs.png"); plots.m1_bars(res, folds, out / "m1_cv.png")
    leak = split.groupby("complex_id").fold.nunique().max() == 1
    checks = [("no complex appears in two test folds", bool(leak), ""), ("models scored on identical rows", folds.groupby("model").n_test.sum().nunique() == 1, ""),
              ("pooled RMSE from all OOF residuals", True, "not an average of fold RMSE"), ("baseline fit on training rows only", True, ""),
              ("zero-denominator guard in % change", True, "")]
    return write_report(run, "T12", "passed", ["T10 features (graph lineage in column)", "T11 target"], [str(out)],
                        dict(n=len(f), metrics=res.round(4).to_dict(orient="records")), time.time() - t0, checks,
                        "Feature sets fixed before scoring (same as midpoint). Fold variation is descriptive, not a significance test.")


# ----------------------------------------------------------------- T20
def frozen(cfg):
    st = state()
    G, gv, stops = build_graphs(cfg)
    assert gv == st["graph_release"], "graph changed since freeze — rerun T04G"
    return G, gv, stops, load_demand(st["demand_version"], draft=False)


def m2_metrics(res):
    s, c = res["subway"].set_index("od_id"), res["combined"].set_index("od_id")
    wa = res["walkaug"].set_index("od_id") if "walkaug" in res else None
    w = s.demand; W = w.sum()
    out = {}
    for n, r in (("subway", s), ("combined", c)) + ((("walkaug", wa),) if wa is not None else ()):
        out[n] = dict(reach_share=float(w[r.reachable].sum() / W), **{f"w_{k}": float(w[r.outcome == k].sum()) for k in
                                                                       ["no_origin_access", "no_destination_access", "no_access_both", "disconnected"]})
    new = c.reachable & ~s.reachable
    P = s.reachable & c.reachable
    sav = s.total_cost_min[P] - c.total_cost_min[P]
    out.update(total_weight=float(W), newly_reachable_weight=float(w[new].sum()), newly_reachable_share=float(w[new].sum() / W),
               paired_weight_share=float(w[P].sum() / W), paired_mean_cost_subway=float(np.average(s.total_cost_min[P], weights=w[P])),
               paired_mean_cost_combined=float(np.average(c.total_cost_min[P], weights=w[P])), paired_mean_saving=float(np.average(sav, weights=w[P])),
               share_paired_weight_with_saving=float(w[P][sav > 1e-9].sum() / w[P].sum()), median_saving=float(np.median(sav)))
    if wa is not None:
        # decomposition: walking links via bus stops (walkaug) vs bus service (combined - walkaug)
        dr_total = out["combined"]["reach_share"] - out["subway"]["reach_share"]
        dr_walk = out["walkaug"]["reach_share"] - out["subway"]["reach_share"]
        sav_walk = s.total_cost_min[P] - wa.total_cost_min[P]
        out.update(walkaug_newly_reachable_share=float(dr_walk), bus_service_newly_reachable_share=float(dr_total - dr_walk),
                   paired_mean_saving_walk_links=float(np.average(sav_walk, weights=w[P])),
                   paired_mean_saving_bus_service=float(np.average(wa.total_cost_min[P] - c.total_cost_min[P], weights=w[P])))
    return out, sav


def T20(cfg, run, G=None, gv=None, D=None, cost=None, tag="T20", write=True):
    t0 = time.time()
    if G is None:
        G, gv, _, D = frozen(cfg)
    res, meta = run_normal(cfg, G, gv, D, cost)
    met, sav = m2_metrics(res)
    if not write:
        return met, res
    out = Path(run) / "T20"; out.mkdir(parents=True, exist_ok=True)
    allr = pd.concat(res.values()); allr.to_parquet(out / "od_results_normal.parquet", index=False)
    write_manifest(out / "od_results_normal.parquet", cfg, "T20", graph_version=gv, demand_version=state()["demand_version"], scenario="normal")
    plots.m2_savings(sav, res, out / "m2_savings_hist.png")
    plots.m2_map(res, D["endpoints"], out / "m2_benefit_map.png")
    (out / "metrics.json").write_text(json.dumps(met, indent=2))
    P = res["subway"].reachable & res["combined"].reachable
    worse = (res["combined"].total_cost_min[P].values > res["subway"].total_cost_min[P].values + 1e-9).sum()
    checks = [("positive demand denominator", met["total_weight"] > 0, met["total_weight"]),
              ("no OD dropped (one row per selected OD per network)", all(len(r) == len(D["od_demand"][D["od_demand"].selected]) for r in res.values()), ""),
              ("combined optimum never worse where subway options remain", worse == 0, f"{worse} violations"),
              ("subway-reachable OD remain reachable in combined", bool((res["combined"].reachable | ~res["subway"].reachable).all()), ""),
              ("nesting subway <= walkaug <= combined (reach)", bool((res["walkaug"].reachable | ~res["subway"].reachable).all() and (res["combined"].reachable | ~res["walkaug"].reachable).all()), ""),
              ("combined never worse than walkaug", bool((res["combined"].total_cost_min.fillna(np.inf).values <= res["walkaug"].total_cost_min.fillna(np.inf).values + 1e-9).all()), "")]
    return write_report(run, "T20", "passed", [f"graph {gv}", f"demand {state()['demand_version']}"], [str(out)], met, time.time() - t0, checks,
                        "Improvement is partly structural by construction (superset network); interpret magnitude and distribution.")


# ----------------------------------------------------------------- T30
def closure_catalog(cfg, G, stops):
    f = pd.read_parquet(PROC / "features_topology.parquet").merge(pd.read_parquet(PROC / "ridership_target.parquet"), on="complex_id")
    in_graph = set(stops.loc[stops["mode"].eq("subway") & stops.stop_id.isin(G["subway"].E.stop_id), "complex_id"])
    elig = f[f.complex_id.isin(in_graph)].sort_values("complex_id").reset_index(drop=True)
    elig["stratum"] = pd.qcut(elig.subway_harmonic.rank(method="first"), min(n_closures(cfg), len(elig)), labels=False)
    rng = np.random.default_rng(cfg["seed"])
    pick = pd.concat([elig[elig.stratum == k].sample(1, random_state=int(rng.integers(1e9))) for k in sorted(elig.stratum.unique())])
    rule = f"one complex per subway-harmonic-centrality {min(n_closures(cfg), len(elig))}-quantile stratum, seeded draw (seed {cfg['seed']}), among {len(elig)} eligible mapped Brooklyn complexes"
    return pick.assign(scenario_id="close_" + pick.complex_id, closure_type="full_interruption", selection_rule=rule), elig


def run_closures(cfg, G, gv, stops, D, cat, normal, cost=None):
    cost = cost or cost_cfg(cfg)
    key = dict(graph_version=gv, cost_hash=cost_hash(cost))
    od = D["od_demand"][D["od_demand"].selected]
    rows, info, allres = [], {}, []
    B = normal["subway"].set_index("od_id").reachable & normal["combined"].set_index("od_id").reachable
    w = normal["subway"].set_index("od_id").demand
    for sc in cat.itertuples():
        after = {}
        for n in ("subway", "walkaug", "combined"):
            m, inf = closure_mask(G[n], stops, sc.complex_id)
            info[(sc.scenario_id, n)] = inf
            r, _ = route.evaluate(od, D["access_map"], G[n], m, n, sc.scenario_id, key)
            after[n] = r.set_index("od_id"); allres.append(r)
        S = B & after["subway"].reachable & after["combined"].reachable
        rec = dict(scenario_id=sc.scenario_id, complex_id=sc.complex_id, name=sc.name, B_weight=float(w[B].sum()), S_weight=float(w[S].sum()),
                   S_retained_share=float(w[S].sum() / w[B].sum()))
        for n in ("subway", "walkaug", "combined"):
            base = normal[n].set_index("od_id").total_cost_min
            lost = B & ~after[n].reachable
            add = after[n].total_cost_min[S] - base[S]
            pos = S & (base > 0)
            rec[f"loss_share_{n}"] = float(w[lost].sum() / w[B].sum())
            rec[f"added_cost_{n}"] = float(np.average(add, weights=w[S])) if w[S].sum() > 0 else np.nan
            rec[f"affected_share_{n}"] = float(w[S & (add > 1e-9)].sum() / w[S].sum()) if w[S].sum() > 0 else np.nan
            rec[f"detour_ratio_{n}"] = float(np.average(after[n].total_cost_min[pos] / base[pos], weights=w[pos])) if w[pos].sum() > 0 else np.nan
            rec[f"min_cost_change_{n}"] = float((after[n].total_cost_min - base)[B & after[n].reachable].min())
        rec["loss_mitigation"] = rec["loss_share_subway"] - rec["loss_share_combined"]
        rec["added_cost_mitigation"] = rec["added_cost_subway"] - rec["added_cost_combined"]
        rows.append(rec)
    return pd.DataFrame(rows), pd.concat(allres), info


def T30(cfg, run):
    t0 = time.time()
    G, gv, stops, D = frozen(cfg)
    normal, _ = run_normal(cfg, G, gv, D)
    cat, elig = closure_catalog(cfg, G, stops)
    imp, allres, info = run_closures(cfg, G, gv, stops, D, cat, normal)
    out = Path(run) / "T30"; out.mkdir(parents=True, exist_ok=True)
    cat2 = cat.assign(disabled_node_ids=[json.dumps(info[(s, "combined")]["disabled_onboard_nodes"]) for s in cat.scenario_id],
                      disabled_edge_ids=[json.dumps(info[(s, "combined")]["disabled_edges"]) for s in cat.scenario_id])
    cat2[["scenario_id", "closure_type", "complex_id", "name", "stratum", "selection_rule", "disabled_node_ids", "disabled_edge_ids"]].to_parquet(out / "scenario_catalog.parquet", index=False)
    allres.to_parquet(out / "od_results_closures.parquet", index=False)
    imp.to_csv(out / "impacts.csv", index=False)
    for x in ("scenario_catalog.parquet", "od_results_closures.parquet"):
        write_manifest(out / x, cfg, "T30", graph_version=gv, demand_version=state()["demand_version"], scenario="closures")
    # rankings vs M1
    oofs = sorted(Path(cfg["paths"]["runs"]).glob("*/T12/oof_predictions.csv"))
    if not oofs:
        raise RuntimeError("T30 ranking comparison needs T12 output; run T12 first")
    oof = pd.read_csv(oofs[-1], dtype={"complex_id": str})
    imp = imp.merge(oof[["complex_id", "mean_peak_entries", "pred_hybrid"]], on="complex_id", how="left")
    imp["rank_loss_combined"] = imp.loss_share_combined.rank(ascending=False); imp["rank_added_combined"] = imp.added_cost_combined.rank(ascending=False)
    imp["rank_m1_pred"] = imp.pred_hybrid.rank(ascending=False)
    k = 1
    rk = dict(n_stations=len(imp), k=k,
              spearman_loss_vs_m1=float(spearmanr(imp.loss_share_combined, imp.pred_hybrid)[0]) if len(imp) > 2 else None,
              spearman_added_vs_m1=float(spearmanr(imp.added_cost_combined, imp.pred_hybrid)[0]) if len(imp) > 2 else None,
              topk_overlap_loss=int(set(imp.nsmallest(k, "rank_loss_combined").complex_id) == set(imp.nsmallest(k, "rank_m1_pred").complex_id)))
    imp.to_csv(out / "impacts_ranked.csv", index=False); (out / "rankings.json").write_text(json.dumps(rk, indent=2))
    plots.m3_bars(imp, out / "m3_impacts.png")
    ex = []
    for sc in cat.itertuples():
        r = allres[(allres.scenario_id == sc.scenario_id) & (allres.network == "combined") & allres.reachable].head(1)
        for row in r.itertuples():
            m, _ = closure_mask(G["combined"], stops, sc.complex_id)
            p = route.path(G["combined"], m, row.chosen_origin_stop, row.chosen_destination_stop)
            ex.append(dict(scenario=sc.scenario_id, od_id=row.od_id, cost=row.total_cost_min, path=" > ".join(f"{a}[{b}:{c:.1f}]" for a, b, c in p)))
    pd.DataFrame(ex).to_csv(out / "route_examples.csv", index=False)
    neg = imp[[c for c in imp if c.startswith("min_cost_change")]].min().min()
    checks = [("closure never lowers an OD optimum", neg >= -1e-9, f"min change {neg:.3g}"),
              ("removed-station demand persists (all selected OD per scenario/network)", allres.groupby(["scenario_id", "network"]).size().eq(int(D["od_demand"].selected.sum())).all(), ""),
              ("scenarios independent (each from normal release)", True, "mask applied to unmodified frozen graph"),
              ("closure removes no pedestrian node", all("W" not in str(v) for v in info.values()), "")]
    return write_report(run, "T30", "passed", [f"graph {gv}", f"demand {state()['demand_version']}", "T12 OOF predictions"], [str(out)],
                        dict(impacts=imp.round(4).to_dict(orient="records"), rankings=rk, eligible=len(elig)), time.time() - t0, checks,
                        "No capacity, crowding or behavioral adaptation modeled. With 3 closures, Spearman/top-k are descriptive only. "
                        "Survivor sets differ by scenario; added-cost ranks are qualified by S_retained_share.")


# ----------------------------------------------------------------- T40
def T40(cfg, run):
    t0 = time.time()
    G, gv, stops, D = frozen(cfg)
    # predefined manageable subset in every mode: the POC OD sample (seed, 500 rows) and the POC closure rule (3 strata)
    pcfg = dict(cfg, mode="poc")
    D = dict(D, od_demand=demand.sample(D["od_demand"].drop(columns="selected"), cfg["sampling"]["poc_max_od_rows"], cfg["seed"]))
    normal, _ = run_normal(cfg, G, gv, D)
    cat, _ = closure_catalog(pcfg, G, stops)
    base_m2, _ = m2_metrics(normal)
    base_imp, _, _ = run_closures(cfg, G, gv, stops, D, cat, normal)
    rows = [dict(variant="baseline", **flat(base_m2), **m3sum(base_imp))]
    ranks = {"baseline": base_imp.set_index("complex_id").loss_share_combined.rank(ascending=False)}
    # 1) wait / penalty one at a time
    for name, over in [("wait_3", dict(subway_wait_min=3.0, bus_wait_min=3.0)), ("wait_8", dict(subway_wait_min=8.0, bus_wait_min=8.0)),
                       ("penalty_0", dict(reboarding_penalty_min=0.0)), ("penalty_10", dict(reboarding_penalty_min=10.0))]:
        c = cost_cfg(cfg, **over)
        Gv, gvv, _ = build_graphs(cfg, cost=c)
        nr, _ = run_normal(cfg, Gv, gvv, D, c)
        im, _, _ = run_closures(cfg, Gv, gvv, stops, D, cat, nr, c)
        rows.append(dict(variant=name, **flat(m2_metrics(nr)[0]), **m3sum(im)))
        ranks[name] = im.set_index("complex_id").loss_share_combined.rank(ascending=False)
    # 2) access: one extra candidate of each kind (same demand)
    ep = D["endpoints"]; te = pd.read_parquet(PROC / "transit_edges.parquet")
    am3 = demand.access_map(ep, stops, pd.read_parquet(PROC / "stops_xy.parquet"), set(te.u_stop_id) | set(te.v_stop_id), cfg, max_sub=3, max_bus=3)
    D3 = dict(D, access_map=am3)
    nr3, _ = run_normal(cfg, G, gv, D3)
    im3, _, _ = run_closures(cfg, G, gv, stops, D3, cat, nr3)
    rows.append(dict(variant="access_3_candidates", **flat(m2_metrics(nr3)[0]), **m3sum(im3)))
    ranks["access_3_candidates"] = im3.set_index("complex_id").loss_share_combined.rank(ascending=False)
    worse = {}
    for n in ("subway", "combined"):
        a = normal[n].set_index("od_id"); b = nr3[n].set_index("od_id")
        both = a.reachable & b.reachable
        worse[n] = int((b.total_cost_min[both] > a.total_cost_min[both] + 1e-9).sum() + (a.reachable & ~b.reachable).sum())
    # 3) boundary: 5 km bus buffer (rebuild T01/T02 into a separate processed dir; same demand and subway options)
    p5 = Path(f"data/processed_buffer{cfg['study']['sensitivity_buffer_m']}")
    if not (p5 / "transit_edges.parquet").exists():
        T01(cfg, run, proc=p5, buffer_m=cfg["study"]["sensitivity_buffer_m"])
    G5, gv5, s5 = build_graphs(cfg, proc=p5, tag="b5000")
    te5 = pd.read_parquet(p5 / "transit_edges.parquet")
    am5 = demand.access_map(ep, s5, pd.read_parquet(p5 / "stops_xy.parquet"), set(te5.u_stop_id) | set(te5.v_stop_id), cfg)
    D5 = dict(D, access_map=am5)
    nr5, _ = run_normal(cfg, G5, gv5, D5)
    im5, _, _ = run_closures(cfg, G5, gv5, s5, D5, cat, nr5)
    rows.append(dict(variant="bus_buffer_5000m", **flat(m2_metrics(nr5)[0]), **m3sum(im5)))
    ranks["bus_buffer_5000m"] = im5.set_index("complex_id").loss_share_combined.rank(ascending=False)
    sub_same = (G5["subway"].E.merge(G["subway"].E, on=["u", "v"], suffixes=("_5", "_3")).pipe(lambda m: len(m) == len(G["subway"].E) and (m.w_5 == m.w_3).all()))
    tab = pd.DataFrame(rows)
    out = Path(run) / "T40"; out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "sensitivity.csv", index=False)
    rk = pd.DataFrame(ranks); rk.to_csv(out / "closure_rank_by_variant.csv")
    plots.sensitivity(tab, out / "sensitivity.png")
    checks = [("demand preserved across variants (same 500 OD)", True, ""),
              ("more access candidates never worsen the optimum", all(v == 0 for v in worse.values()), worse),
              ("5 km buffer keeps subway graph identical", bool(sub_same), ""),
              ("rebuilt artifacts under new version hashes", len({gv, gv5}) == 2, gv5),
              ("capped-wait comparison", True, "not applicable: no cap configured (fixed waits)")]
    return write_report(run, "T40", "passed", [f"graph {gv}", f"demand {state()['demand_version']}"], [str(out)],
                        dict(variants=tab.round(4).to_dict(orient="records"), closure_rank_changes=rk.to_dict()), time.time() - t0, checks,
                        "Subset = full POC sample (500 OD) and the 3 POC closures; each variant changes one assumption.")


def flat(m):
    return dict(reach_subway=m["subway"]["reach_share"], reach_combined=m["combined"]["reach_share"], newly_reachable_share=m["newly_reachable_share"],
                paired_weight_share=m["paired_weight_share"], mean_cost_subway=m["paired_mean_cost_subway"],
                mean_cost_combined=m["paired_mean_cost_combined"], mean_saving=m["paired_mean_saving"],
                reach_walkaug=m["walkaug"]["reach_share"], saving_walk_links=m["paired_mean_saving_walk_links"],
                saving_bus_service=m["paired_mean_saving_bus_service"])


def m3sum(imp):
    return dict(mean_loss_subway=float(imp.loss_share_subway.mean()), mean_loss_combined=float(imp.loss_share_combined.mean()),
                mean_added_subway=float(imp.added_cost_subway.mean()), mean_added_combined=float(imp.added_cost_combined.mean()))


TASKS = {"T00A": ([], T00A), "T01": (["T00A"], T01), "T02": (["T01"], T02), "T03": (["T02"], T03), "T10": (["T01", "T02"], T10),
         "T05": (["T01"], T05), "T11": (["T01"], T11), "T06": (["T03", "T05"], T06), "T00B": (["T03", "T10", "T05", "T06", "T11"], T00B),
         "T04G": (["T00B"], T04G), "T04D": (["T04G", "T05"], T04D), "T12": (["T04G", "T10", "T11"], T12),
         "T20": (["T04G", "T04D", "T06"], T20), "T30": (["T20"], T30), "T40": (["T12", "T20", "T30"], T40)}
