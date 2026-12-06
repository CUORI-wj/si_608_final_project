"""T06: cached OD route engine. One Dijkstra per distinct W0 access source per graph scenario; only distances to the
required W1 targets are kept. OD cost = min over eligible (origin access, destination access) of walk + network + walk."""
import hashlib, json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.sparse.csgraph import dijkstra

CACHE = Path("data/cache")


def _h(items):
    return hashlib.sha256("\n".join(sorted(map(str, items))).encode()).hexdigest()[:12]


def stop_costs(g, mask, sources, targets, key, batch=64):
    """Return DataFrame(source_stop_id, target_stop_id, min_cost_after_transit) for finite pairs.
    key = dict(graph_version, cost_hash, scenario, network). Cache is reused only if complete with identical hashes."""
    sources, targets = sorted(set(sources)), sorted(set(targets))
    meta = dict(key, source_set_hash=_h(sources), target_set_hash=_h(targets), n_sources=len(sources), n_targets=len(targets))
    d = CACHE / key["graph_version"] / key["cost_hash"] / key["scenario"] / key["network"]
    done = d / "COMPLETE.json"
    if done.exists():
        old = json.loads(done.read_text())
        if all(old.get(k) == v for k, v in meta.items()):
            return pd.read_parquet(d / "costs.parquet"), dict(old, cache_hit=True)
    d.mkdir(parents=True, exist_ok=True)
    if done.exists():
        done.unlink()  # stale or incomplete partition is never read
    t0 = time.time()
    A = g.csr(mask)
    si = g.idx(["W0|" + s for s in sources]); ti = g.idx(["W1|" + t for t in targets])
    out = []
    for k in range(0, len(sources), batch):
        rows = si[k:k + batch]; valid = rows >= 0
        D = np.full((len(rows), len(ti)), np.inf)
        if valid.any():
            Dv = dijkstra(A, directed=True, indices=rows[valid])
            sub = np.full((valid.sum(), len(ti)), np.inf)
            tv = ti >= 0
            sub[:, tv] = Dv[:, ti[tv]]
            D[valid] = sub
        r, c = np.nonzero(np.isfinite(D))
        out.append(pd.DataFrame({"source_stop_id": np.array(sources[k:k + batch])[r], "target_stop_id": np.array(targets)[c],
                                 "min_cost_after_transit": D[r, c]}))
    res = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["source_stop_id", "target_stop_id", "min_cost_after_transit"])
    res.to_parquet(d / "costs.parquet", index=False)
    meta.update(seconds=round(time.time() - t0, 2), cache_hit=False)
    done.write_text(json.dumps(meta, indent=2))
    return res, meta


def access_for(am, network):
    return am[am["mode"] == "subway"] if network == "subway" else am


def evaluate(od, am, g, mask, network, scenario, key):
    """od: selected OD rows. Returns one row per OD with explicit outcome; demand counted once."""
    a = access_for(am, network)
    oa = a.rename(columns={"endpoint_id": "origin_endpoint_id", "stop_id": "o_stop", "walk_min": "o_walk"})[["origin_endpoint_id", "o_stop", "o_walk"]]
    da = a.rename(columns={"endpoint_id": "destination_endpoint_id", "stop_id": "d_stop", "walk_min": "d_walk"})[["destination_endpoint_id", "d_stop", "d_walk"]]
    srcs = oa[oa.origin_endpoint_id.isin(od.origin_endpoint_id)].o_stop.unique()
    tgts = da[da.destination_endpoint_id.isin(od.destination_endpoint_id)].d_stop.unique()
    C, meta = stop_costs(g, mask, srcs, tgts, dict(key, scenario=scenario, network=network))
    x = od[["od_id", "origin_endpoint_id", "destination_endpoint_id", "demand"]].merge(oa, on="origin_endpoint_id").merge(da, on="destination_endpoint_id")
    x = x.merge(C, left_on=["o_stop", "d_stop"], right_on=["source_stop_id", "target_stop_id"])
    x["total"] = x.o_walk + x.min_cost_after_transit + x.d_walk
    best = x.sort_values("total").drop_duplicates("od_id").set_index("od_id")
    r = od[["od_id", "demand", "origin_endpoint_id", "destination_endpoint_id"]].copy()
    has_o = r.origin_endpoint_id.isin(oa.origin_endpoint_id); has_d = r.destination_endpoint_id.isin(da.destination_endpoint_id)
    r["reachable"] = r.od_id.isin(best.index)
    r["total_cost_min"] = r.od_id.map(best.total)
    r["chosen_origin_stop"] = r.od_id.map(best.o_stop); r["chosen_destination_stop"] = r.od_id.map(best.d_stop)
    r["outcome"] = np.select([r.reachable, ~has_o & ~has_d, ~has_o, ~has_d], ["reachable", "no_access_both", "no_origin_access", "no_destination_access"], "disconnected")
    r["network"], r["scenario_id"] = network, scenario
    return r, meta


def direct_check(od, am, g, mask, network, n=25, seed=0):
    """Independent check: add a virtual origin linked to W0 of every origin access stop and a virtual destination
    from W1 of every destination access stop; one Dijkstra per OD on the augmented graph."""
    import scipy.sparse as sp
    a = access_for(am, network)
    rows = od.sample(min(n, len(od)), random_state=seed)
    A = g.csr(mask).tocoo(); N = A.shape[0]
    out = []
    for r in rows.itertuples():
        o = a[a.endpoint_id == r.origin_endpoint_id]; d = a[a.endpoint_id == r.destination_endpoint_id]
        oi = g.idx("W0|" + o.stop_id); di = g.idx("W1|" + d.stop_id)
        ok_o, ok_d = oi >= 0, di >= 0
        uu = np.r_[A.row, np.full(ok_o.sum(), N), di[ok_d]]
        vv = np.r_[A.col, oi[ok_o], np.full(ok_d.sum(), N + 1)]
        ww = np.r_[A.data, o.walk_min.values[ok_o], d.walk_min.values[ok_d]]
        B = sp.csr_matrix((ww, (uu, vv)), shape=(N + 2, N + 2))
        out.append((r.od_id, float(dijkstra(B, indices=[N])[0, N + 1])))
    return pd.DataFrame(out, columns=["od_id", "direct_cost"])


class PathFinder:
    """Reconstruct example paths; builds the CSR and edge lookup once per graph/mask."""

    def __init__(self, g, mask=None):
        self.g, self.A = g, g.csr(mask)
        E = g.E.iloc[np.where(g.mask if mask is None else mask)[0]]
        self.lut = {(u, v): (et, w) for u, v, et, w in zip(E.u, E.v, E.etype, E.w)}
        self._cache = {}

    def __call__(self, src_stop, dst_stop):
        g = self.g
        s = g.idx(["W0|" + src_stop])[0]; t = g.idx(["W1|" + dst_stop])[0]
        if s not in self._cache:
            self._cache[s] = dijkstra(self.A, indices=[s], return_predecessors=True)
        D, P = self._cache[s]
        if not np.isfinite(D[0, t]):
            return None
        seq = [t]
        while seq[-1] != s:
            seq.append(P[0, seq[-1]])
        names = g.nodes[seq[::-1]]
        return [(names[0], "start", 0.0)] + [(names[i + 1], *self.lut[(names[i], names[i + 1])]) for i in range(len(names) - 1)]


def path(g, mask, src_stop, dst_stop):
    return PathFinder(g, mask)(src_stop, dst_stop)


def describe(p, patterns, stops):
    """Summarize a path: number of rides, ride modes, total walk, and whether any stop lies outside the analysis area."""
    seq = dict(zip(patterns.pattern_id, patterns.ordered_stop_ids))
    inside = dict(zip(stops.physical_id, stops.in_analysis_area)) | dict(zip(stops.stop_id, stops.in_analysis_area))
    rides = [n for n, et, _ in p if et in ("board0", "board1")]
    modes = ["subway" if n.split("|")[1].startswith("sub:") else "bus" for n in rides]
    out_area = False
    for n, et, _ in p:
        k, *rest = n.split("|")
        if k in ("W0", "W1"):
            out_area |= not inside.get(rest[0], True)
        else:
            out_area |= not inside.get(seq[rest[0]][int(rest[1])], True)
    return dict(rides=len(rides), ride_modes="+".join(modes), any_bus_ride="bus" in modes,
                walk_total=sum(w for _, et, w in p if et.startswith("walk")), boundary=out_area)
