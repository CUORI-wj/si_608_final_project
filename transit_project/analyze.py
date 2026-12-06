"""T10 topology features, T11 ridership target, LODES descriptive stats, preliminary M1 (midpoint)."""
import json
from pathlib import Path
from collections import deque
import duckdb, numpy as np, pandas as pd, networkx as nx
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

RAW, PROC, OUT = Path("data/raw"), Path("data/processed"), Path("runs/midpoint")
HOLIDAYS = {"2026-10-12"}  # Columbus Day / Indigenous Peoples' Day
SEED = 42


def load():
    r = {k: pd.read_parquet(PROC / f"{k}.parquet") for k in ["stops", "complexes", "transit_edges", "walk_edges"]}
    r["xy"] = pd.read_parquet(PROC / "stops_xy.parquet")
    return r


# ---------------- T11 ----------------
def ridership_target(cx):
    df = pd.read_csv(next(RAW.glob("ridership_peak_*.csv")), dtype={"station_complex_id": str})
    df["day"] = df.day.str[:10]
    df = df[~df.day.isin(HOLIDAYS)]
    n_days = df.day.nunique()
    daily = df.groupby(["station_complex_id", "day"]).agg(entries=("entries", "sum"), hours=("hh", "nunique")).reset_index()
    complete = daily[daily.hours == 3]
    tgt = complete.groupby("station_complex_id").agg(mean_peak_entries=("entries", "mean"),
                                                     n_complete_weekdays=("day", "nunique")).reset_index()
    tgt["coverage_fraction"] = tgt.n_complete_weekdays / n_days
    tgt = tgt.rename(columns={"station_complex_id": "complex_id"})
    rep = {"weekdays_in_window": n_days, "complexes_in_ridership": int(df.station_complex_id.nunique()),
           "matched_to_station_table": int(tgt.complex_id.isin(cx.complex_id).sum()),
           "unmatched_ids": sorted(set(tgt.complex_id) - set(cx.complex_id)),
           "total_peak_entries_sum_check": float(df.entries.sum())}
    daily.to_parquet(PROC / "ridership_daily.parquet", index=False)
    tgt.to_parquet(PROC / "ridership_target.parquet", index=False)
    return tgt, rep


# ---------------- T10 ----------------
def topology(d):
    s = d["stops"].set_index("stop_id")
    phys = s.physical_id.to_dict()
    cxid = s.complex_id.to_dict()
    node = lambda sid: ("C:" + cxid[sid]) if s.at[sid, "mode"] == "subway" else phys[sid]
    te = d["transit_edges"]
    e = pd.DataFrame({"u": [node(x) for x in te.u_stop_id], "v": [node(x) for x in te.v_stop_id], "mode": te["mode"].values})
    w = d["walk_edges"]
    pnode = {}
    for sid, row in s.iterrows():
        pnode[row.physical_id] = ("C:" + row.complex_id) if row["mode"] == "subway" and row.complex_id else row.physical_id
    w = pd.DataFrame({"u": w.u_stop_id.map(pnode), "v": w.v_stop_id.map(pnode), "mode": "walk_" + w.link_type})
    sub_e = pd.concat([e[e["mode"] == "subway"], w[w["mode"] == "walk_subway_interchange"]])
    all_e = pd.concat([e, w])
    G = {}
    for name, E in [("subway", sub_e), ("multilayer", all_e)]:
        E = E.dropna()
        E = E[E.u != E.v].drop_duplicates(["u", "v"])
        g = nx.DiGraph(); g.add_edges_from(zip(E.u, E.v))
        G[name] = g
    return G, e


def outward_harmonic(g, src):
    dist = {src: 0}; q = deque([src]); h = 0.0
    while q:
        u = q.popleft()
        for v in g.successors(u):
            if v not in dist:
                dist[v] = dist[u] + 1; h += 1.0 / dist[v]; q.append(v)
    return h / (g.number_of_nodes() - 1)


def features(d, G):
    cx = d["complexes"]
    bk = cx[cx.in_analysis_area].copy()
    bk["node"] = "C:" + bk.complex_id
    for name, g in G.items():
        bk[f"{name}_degree"] = [len(set(g.successors(n)) | set(g.predecessors(n))) if n in g else 0 for n in bk.node]
        bk[f"{name}_harmonic"] = [outward_harmonic(g, n) if n in g else 0 for n in bk.node]
    bt = nx.betweenness_centrality(G["subway"], normalized=True, seed=SEED)
    bk["subway_betweenness"] = bk.node.map(bt).fillna(0)
    # nearby physical bus stops (used in service) within 500 m of the complex's parent stations
    s, xy = d["stops"], d["xy"].set_index("stop_id")
    bus = s[(s["mode"] == "bus") & s.stop_id.isin(set(d["transit_edges"].u_stop_id) | set(d["transit_edges"].v_stop_id))]
    bxy = xy.loc[bus.stop_id].assign(p=bus.physical_id.values).drop_duplicates("p")
    tree = cKDTree(bxy[["x", "y"]].values)
    cnt = []
    for m in bk.member_stop_ids:
        pts = xy.loc[list(m), ["x", "y"]].values
        idx = set(i for pt in pts for i in tree.query_ball_point(pt, 500))
        cnt.append(len(idx))
    bk["bus_stops_500m"] = cnt
    return bk.drop(columns=["member_stop_ids"])


def fixture_check():
    g = nx.DiGraph([("a", "b"), ("b", "c")])  # a->b->c : outward harmonic of a = (1 + 1/2)/2
    assert abs(outward_harmonic(g, "a") - 0.75) < 1e-12 and outward_harmonic(g, "c") == 0
    return "outward harmonic fixture passed (a=0.75, c=0)"


# ---------------- LODES descriptive (T05 preview) ----------------
def lodes_stats():
    con = duckdb.connect()
    f = RAW / "ny_od_main_JT01_2023.csv.gz"
    r = con.execute(f"""
      SELECT count(*) rows_all, sum(S000) jobs_all,
             sum(CASE WHEN h_geocode::VARCHAR LIKE '36047%' THEN S000 END) jobs_home_bk,
             count(CASE WHEN h_geocode::VARCHAR LIKE '36047%' AND w_geocode::VARCHAR LIKE '36047%' THEN 1 END) rows_bk_bk,
             sum(CASE WHEN h_geocode::VARCHAR LIKE '36047%' AND w_geocode::VARCHAR LIKE '36047%' THEN S000 END) jobs_bk_bk,
             count(DISTINCT CASE WHEN h_geocode::VARCHAR LIKE '36047%' AND w_geocode::VARCHAR LIKE '36047%' THEN h_geocode END) h_blocks_bk,
             count(DISTINCT CASE WHEN h_geocode::VARCHAR LIKE '36047%' AND w_geocode::VARCHAR LIKE '36047%' THEN w_geocode END) w_blocks_bk,
             sum(CASE WHEN h_geocode::VARCHAR LIKE '36047%' AND w_geocode::VARCHAR LIKE '36061%' THEN S000 END) jobs_bk_to_manh
      FROM read_csv('{f}', types={{'h_geocode':'VARCHAR','w_geocode':'VARCHAR'}})""").df().iloc[0]
    return {k: int(v) for k, v in r.items()}


# ---------------- preliminary M1 ----------------
SETS = {
    "baseline_mean": [],
    "subway_only": ["subway_degree", "subway_harmonic"],
    "subway_plus_bus_count": ["subway_degree", "subway_harmonic", "bus_stops_500m"],
    "multilayer": ["multilayer_degree", "multilayer_harmonic"],
    "hybrid": ["subway_degree", "subway_harmonic", "bus_stops_500m", "multilayer_degree", "multilayer_harmonic"],
}


def m1(df):
    df = df.dropna(subset=["mean_peak_entries"]).reset_index(drop=True)
    y = np.log(df.mean_peak_entries.values)
    kf = KFold(5, shuffle=True, random_state=SEED)
    folds = list(kf.split(df))
    oof, rows = {}, []
    for name, cols in SETS.items():
        pred = np.zeros(len(df))
        for k, (tr, te) in enumerate(folds):
            if not cols:
                pred[te] = y[tr].mean()
            else:
                mdl = make_pipeline(StandardScaler(), LinearRegression()).fit(df.loc[tr, cols], y[tr])
                pred[te] = mdl.predict(df.loc[te, cols])
            rows.append(dict(model=name, fold=k, n_test=len(te),
                             rmse_log=float(np.sqrt(np.mean((pred[te] - y[te]) ** 2)))))
        oof[name] = pred
    res = []
    for name, p in oof.items():
        r = p - y; ent = np.exp(p) - np.exp(y)
        res.append(dict(model=name, pooled_mae_log=np.mean(np.abs(r)), pooled_rmse_log=np.sqrt(np.mean(r ** 2)),
                        pooled_mae_entries=np.mean(np.abs(ent)), pooled_rmse_entries=np.sqrt(np.mean(ent ** 2))))
    res = pd.DataFrame(res)
    b = res.loc[res.model == "baseline_mean", "pooled_rmse_log"].item()
    res["rmse_log_change_vs_baseline_pct"] = (res.pooled_rmse_log - b) / b * 100 if b > 0 else np.nan
    split = pd.DataFrame([(df.complex_id[i], k) for k, (_, te) in enumerate(folds) for i in te], columns=["complex_id", "fold"])
    oofdf = df[["complex_id", "name", "mean_peak_entries"]].assign(**{f"pred_{k}": np.exp(v) for k, v in oof.items()})
    return res, pd.DataFrame(rows), split, oofdf


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    rep = {"fixture": fixture_check()}
    tgt, rep["ridership"] = ridership_target(d["complexes"])
    G, _ = topology(d)
    for name, g in G.items():
        rep[f"graph_{name}"] = dict(nodes=g.number_of_nodes(), edges=g.number_of_edges(),
                                    weak_components=nx.number_weakly_connected_components(g),
                                    strong_components=nx.number_strongly_connected_components(g),
                                    largest_scc=len(max(nx.strongly_connected_components(g), key=len)))
        nx.write_edgelist(g, PROC / f"topology_{name}.edgelist", data=False)
    feats = features(d, G).merge(tgt, on="complex_id", how="left")
    feats.to_parquet(PROC / "features.parquet", index=False)
    rep["features_n_complexes"] = len(feats)
    rep["features_with_target"] = int(feats.mean_peak_entries.notna().sum())
    rep["min_complete_weekdays"] = int(feats.n_complete_weekdays.min())
    cols = ["subway_degree", "subway_harmonic", "multilayer_degree", "multilayer_harmonic", "bus_stops_500m", "subway_betweenness"]
    rep["spearman_vs_target"] = {c: round(float(spearmanr(feats[c], feats.mean_peak_entries, nan_policy="omit")[0]), 3) for c in cols}
    rep["lodes"] = lodes_stats()
    res, folds, split, oof = m1(feats)
    res.to_csv(OUT / "m1_prelim_metrics.csv", index=False); folds.to_csv(OUT / "m1_prelim_folds.csv", index=False)
    split.to_csv(OUT / "m1_split_ids.csv", index=False); oof.to_csv(OUT / "m1_oof_predictions.csv", index=False)
    rep["m1"] = res.round(3).to_dict(orient="records")
    rep["fold_sizes"] = folds.groupby("fold").n_test.first().tolist()
    (OUT / "analysis_report.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
