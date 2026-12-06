"""T05: endpoints (2020 blocks), LODES OD demand, deterministic sample, candidate access map."""
from pathlib import Path
import duckdb, numpy as np, pandas as pd, geopandas as gpd
from scipy.spatial import cKDTree

RAW = Path("data/raw")
UTM = "EPSG:32618"
COUNTY = "36047"


def endpoints(poly):
    con = duckdb.connect()
    x = con.execute(f"""SELECT tabblk2020::VARCHAR block_id, blklatdd::DOUBLE lat, blklondd::DOUBLE lon
                        FROM read_csv('{RAW}/ny_xwalk.csv.gz', all_varchar=true)
                        WHERE tabblk2020 LIKE '{COUNTY}%'""").df()
    g = gpd.GeoSeries(gpd.points_from_xy(x.lon, x.lat), crs=4326).to_crs(UTM)
    x["x"], x["y"] = g.x.values, g.y.values
    x["endpoint_id"] = "blk:" + x.block_id
    x["geography_vintage"] = "2020 census blocks (LODES8 crosswalk internal point)"
    x["in_analysis_area"] = True  # by GEOID (Kings County)
    x["point_inside_polygon"] = g.within(poly.buffer(1)).values
    return x[["endpoint_id", "block_id", "geography_vintage", "lat", "lon", "in_analysis_area", "point_inside_polygon", "x", "y"]]


def od_demand(cfg):
    con = duckdb.connect()
    f = RAW / f"ny_od_main_{cfg['data']['lodes_job_type']}_{cfg['data']['lodes_year']}.csv.gz"
    col = cfg["data"]["lodes_weight_column"]
    raw = con.execute(f"""SELECT count(*) n, sum({col}) s FROM read_csv('{f}', types={{'h_geocode':'VARCHAR','w_geocode':'VARCHAR'}})""").fetchone()
    od = con.execute(f"""
        SELECT h_geocode h, w_geocode w, sum({col})::DOUBLE demand, count(*) n_raw_records
        FROM read_csv('{f}', types={{'h_geocode':'VARCHAR','w_geocode':'VARCHAR'}})
        WHERE h_geocode LIKE '{COUNTY}%' AND w_geocode LIKE '{COUNTY}%'
        GROUP BY h_geocode, w_geocode ORDER BY h_geocode, w_geocode""").df()
    od["od_id"] = od.h + ">" + od.w
    od["origin_endpoint_id"], od["destination_endpoint_id"] = "blk:" + od.h, "blk:" + od.w
    od["same_block"] = od.h == od.w
    return od.drop(columns=["h", "w"]), {"raw_rows_state": int(raw[0]), "raw_jobs_state": float(raw[1])}


def sample(od, n, seed):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(od), size=min(n, len(od)), replace=False)
    od = od.copy()
    od["selected"] = False
    od.loc[od.index[idx], "selected"] = True
    return od


def access_map(ep, stops, xy, used_stop_ids, cfg, max_sub=None, max_bus=None):
    """Candidate access per endpoint. Subway: up to K distinct complexes (nearest member parent station within
    endpoint_max_m), then every member parent station of each chosen complex within endpoint_max_m.
    Bus: up to K nearest physical bus stops (in service) within endpoint_max_m."""
    R = cfg["access"]["endpoint_max_m"]; v = cfg["access"]["walk_speed_mps"]
    max_sub = max_sub or cfg["access"]["max_subway_candidates"]; max_bus = max_bus or cfg["access"]["max_bus_candidates"]
    s = stops.merge(xy, on="stop_id")
    used_phys = set(s.loc[s.stop_id.isin(used_stop_ids), "physical_id"])
    par = s[(s["mode"] == "subway") & (s.location_type == "1") & s.complex_id.notna() & s.stop_id.isin(used_phys)]
    par = par[["stop_id", "complex_id", "x", "y"]].reset_index(drop=True)
    bus = s[(s["mode"] == "bus") & s.stop_id.isin(used_stop_ids)].drop_duplicates("physical_id")[["physical_id", "x", "y"]].reset_index(drop=True)
    E = ep[["endpoint_id", "x", "y"]].reset_index(drop=True)
    rows = []
    # subway
    tp = cKDTree(par[["x", "y"]].values)
    for i, nb in enumerate(tp.query_ball_point(E[["x", "y"]].values, R)):
        if not nb:
            continue
        c = par.iloc[nb].copy()
        c["d"] = np.hypot(c.x - E.x[i], c.y - E.y[i])
        cd = c.groupby("complex_id").d.min().sort_values().head(max_sub)
        for rank, (cid, _) in enumerate(cd.items(), 1):
            for r in c[c.complex_id == cid].itertuples():
                rows.append((E.endpoint_id[i], r.stop_id, "subway", cid, r.d / v / 60, rank, r.d,
                             f"complex_rank_{rank}_member_parent_within_{R}m"))
    tb = cKDTree(bus[["x", "y"]].values)
    dd, ii = tb.query(E[["x", "y"]].values, k=max_bus, distance_upper_bound=R)
    dd, ii = np.asarray(dd).reshape(len(E), max_bus), np.asarray(ii).reshape(len(E), max_bus)
    for i in range(len(E)):
        for rank in range(max_bus):
            if np.isfinite(dd[i, rank]):
                rows.append((E.endpoint_id[i], bus.physical_id[ii[i, rank]], "bus", None, dd[i, rank] / v / 60, rank + 1,
                             dd[i, rank], f"bus_rank_{rank + 1}_within_{R}m"))
    am = pd.DataFrame(rows, columns=["endpoint_id", "stop_id", "mode", "complex_id", "walk_min", "candidate_rank", "distance_m", "eligibility_reason"])
    return am.drop_duplicates(["endpoint_id", "stop_id"])
