"""T03: static weighted state graphs (W0 / W1 / onboard) and closure scenarios.

Node names:  W0|<physical stop>, W1|<physical stop>, B|<pattern_id>|<position> (on board, departing),
             O|<pattern_id>|<position> (on board, arriving)
Edge types:  board0 (W0->B, wait), board1 (W1->B, wait + reboarding penalty), ride (B->O), stay (O->B, 0),
             alight (O->W1, 0),
             walk0 (W0->W0), walk1 (W1->W1). There is no W1->W0 edge.
Serialization: numeric arrays in .npz (allow_pickle=False) + node table in Parquet. No pickle.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp

ETYPES = ["board0", "board1", "ride", "stay", "alight", "walk0", "walk1"]


def build_tables(stops, patterns, tedges, bcost, walk, network, cost):
    """Return edge DataFrame (u, v, w, etype, pattern_id, stop_id, link_type) for 'subway' or 'combined'."""
    if network == "subway":
        tedges = tedges[tedges["mode"] == "subway"]
        walk = walk[walk.link_type == "subway_interchange"]
    elif network == "walkaug":  # decomposition network: subway service + every walking link (incl. via bus stops), no bus service
        tedges = tedges[tedges["mode"] == "subway"]
    phys = dict(zip(stops.stop_id, stops.physical_id))
    mode = dict(zip(stops.stop_id, stops["mode"]))
    pat = patterns.set_index("pattern_id")
    pats = set(tedges.pattern_id)
    E = []
    # Onboard states are split so that alighting requires at least one ride segment:
    #   B(p,i) = on board, departing position i;  O(p,i) = on board, arriving at position i.
    #   ride B(p,i)->O(p,i+1); stay O(p,i)->B(p,i) (0, continue without new wait); alight O(p,i)->W1 only.
    ok = np.isfinite(tedges.in_vehicle_min) & (tedges.in_vehicle_min > 0)
    if not ok.all():
        raise ValueError("invalid in-vehicle time in transit_edges")
    key = lambda p, i: p + "|" + i.astype(str)
    E.append(pd.DataFrame({"u": "B|" + key(tedges.pattern_id, tedges.u_position), "v": "O|" + key(tedges.pattern_id, tedges.v_position),
                           "w": tedges.in_vehicle_min.values, "etype": "ride", "pattern_id": tedges.pattern_id.values,
                           "stop_id": tedges.u_stop_id.values, "v_stop_id": tedges.v_stop_id.values}))
    dep = tedges[["pattern_id", "u_position", "u_stop_id"]].set_axis(["pattern_id", "position", "stop_id"], axis=1).drop_duplicates(["pattern_id", "position"]).reset_index(drop=True)
    arr = tedges[["pattern_id", "v_position", "v_stop_id"]].set_axis(["pattern_id", "position", "stop_id"], axis=1).drop_duplicates(["pattern_id", "position"]).reset_index(drop=True)
    # stay on board where a position is both an arrival and a departure
    st = arr.merge(dep[["pattern_id", "position"]], on=["pattern_id", "position"])
    E.append(pd.DataFrame({"u": "O|" + key(st.pattern_id, st.position), "v": "B|" + key(st.pattern_id, st.position), "w": 0.0,
                           "etype": "stay", "pattern_id": st.pattern_id.values, "stop_id": st.stop_id.values}))
    # boarding at departure positions
    pick = np.array([pat.at[p, "pickup_rules"][i] != "1" for p, i in zip(dep.pattern_id, dep.position)], dtype=bool)
    nd = bcost.set_index(["pattern_id", "position"]).n_departures_window
    ndep = np.array([nd.get((p, i), 0) for p, i in zip(dep.pattern_id, dep.position)])
    ph = dep.stop_id.map(phys)
    wait = np.where(dep.stop_id.map(mode) == "subway", cost["subway_wait_min"], cost["bus_wait_min"]).astype(float)
    b = pick & (ndep > 0)  # zero window departures => no window boarding
    bn = "B|" + key(dep.pattern_id, dep.position)
    E.append(pd.DataFrame({"u": "W0|" + ph[b], "v": bn[b], "w": wait[b], "etype": "board0", "pattern_id": dep.pattern_id[b], "stop_id": dep.stop_id[b]}))
    E.append(pd.DataFrame({"u": "W1|" + ph[b], "v": bn[b], "w": wait[b] + cost["reboarding_penalty_min"], "etype": "board1",
                           "pattern_id": dep.pattern_id[b], "stop_id": dep.stop_id[b]}))
    # alighting at arrival positions
    drop = np.array([pat.at[p, "dropoff_rules"][i] != "1" for p, i in zip(arr.pattern_id, arr.position)], dtype=bool)
    on = "O|" + key(arr.pattern_id, arr.position)
    E.append(pd.DataFrame({"u": on[drop], "v": "W1|" + arr.stop_id.map(phys)[drop], "w": 0.0, "etype": "alight",
                           "pattern_id": arr.pattern_id[drop], "stop_id": arr.stop_id[drop]}))
    for lvl in ("0", "1"):
        E.append(pd.DataFrame({"u": f"W{lvl}|" + walk.u_stop_id, "v": f"W{lvl}|" + walk.v_stop_id, "w": walk.walk_min.values,
                               "etype": f"walk{lvl}", "link_type": walk.link_type.values, "walk_u": walk.u_stop_id.values,
                               "walk_v": walk.v_stop_id.values}))
    E = pd.concat(E, ignore_index=True)
    E = E.sort_values("w").drop_duplicates(["u", "v"]).reset_index(drop=True)
    if not (np.isfinite(E.w).all() and (E.w >= 0).all()):
        raise ValueError("non-finite or negative weight")
    return E


class Graph:
    def __init__(self, E, nodes=None):
        self.E = E.reset_index(drop=True)
        if nodes is None:
            nodes = pd.Index(pd.unique(pd.concat([E.u, E.v])))
        self.nodes = pd.Index(nodes)
        self.ui = self.nodes.get_indexer(self.E.u)
        self.vi = self.nodes.get_indexer(self.E.v)
        self.mask = np.ones(len(self.E), bool)

    def idx(self, names):
        return self.nodes.get_indexer(names)

    def csr(self, mask=None):
        m = self.mask if mask is None else mask
        n = len(self.nodes)
        return sp.csr_matrix((self.E.w.values[m], (self.ui[m], self.vi[m])), shape=(n, n))

    def save(self, d):
        d = Path(d); d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "edges.npz", u=self.ui, v=self.vi, w=self.E.w.values, etype=self.E.etype.map({e: i for i, e in enumerate(ETYPES)}).values)
        pd.DataFrame({"node": self.nodes}).to_parquet(d / "nodes.parquet", index=False)
        self.E.to_parquet(d / "edges_table.parquet", index=False)

    @classmethod
    def load(cls, d):
        d = Path(d)
        nodes = pd.read_parquet(d / "nodes.parquet").node
        g = cls(pd.read_parquet(d / "edges_table.parquet"), nodes)
        z = np.load(d / "edges.npz", allow_pickle=False)
        assert (z["u"] == g.ui).all() and (z["v"] == g.vi).all()
        return g

    def inventory(self):
        t = self.nodes.str.split("|").str[0].value_counts().to_dict()
        return {"nodes": len(self.nodes), "edges": int(len(self.E)), "node_types": t, "edge_types": self.E.etype.value_counts().to_dict()}


def closure_mask(g, stops, complex_id):
    """Full interruption of a subway complex: drop every edge incident to onboard nodes at the complex's platforms
    (board / ride / alight) and official internal interchange links touching its parent stations. Pedestrian W nodes,
    outdoor subway-bus walking links and bus options are preserved. Trains are not bridged across removed states."""
    plat = set(stops.loc[(stops["mode"] == "subway") & (stops.complex_id == complex_id), "stop_id"])
    parents = set(stops.loc[stops.stop_id.isin(plat), "physical_id"])
    E = g.E
    on_nodes = set(E.loc[E.etype.isin(["board0", "board1", "ride"]) & E.stop_id.isin(plat), "u"].where(lambda x: x.str.startswith("B|")).dropna())
    on_nodes |= set(E.loc[E.etype.isin(["board0", "board1"]) & E.stop_id.isin(plat), "v"])
    on_nodes |= set(E.loc[E.etype.eq("ride") & E.v_stop_id.isin(plat), "v"])
    on_nodes |= set(E.loc[E.etype.isin(["alight", "stay"]) & E.stop_id.isin(plat), "u"])
    # ride edges into a closed onboard node
    bad = E.u.isin(on_nodes) | E.v.isin(on_nodes)
    if "link_type" in E:
        bad |= E.link_type.eq("subway_interchange") & (E.walk_u.isin(parents) | E.walk_v.isin(parents))
    assert not any(n.startswith("W") for n in on_nodes)
    m = g.mask & ~bad.values
    return m, {"disabled_onboard_nodes": len(on_nodes), "disabled_edges": int(bad.sum()), "platforms": len(plat), "parents": sorted(parents)}
