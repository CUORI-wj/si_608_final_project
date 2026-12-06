"""T01 + T02 (midpoint scope): stops, complexes, patterns, transit edges, boarding opportunities, walk edges.

Service date: one representative weekday shared by all feeds (see ASSUMPTIONS.md).
Analysis area: Kings County (Brooklyn). Routing area: full subway + bus stops within 3 km of Brooklyn.
"""
import json, zipfile, hashlib, time
from pathlib import Path
import duckdb, numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import LineString
from scipy.spatial import cKDTree

RAW, INT, PROC = Path("data/raw"), Path("data/interim"), Path("data/processed")
FEEDS = {"sub": "gtfs_subway", "b": "gtfs_b", "bc": "gtfs_busco", "q": "gtfs_q", "m": "gtfs_m"}
SERVICE_DATE = "20261118"  # Wednesday; inside every feed's calendar range
WIN0, WIN1 = 7 * 3600, 10 * 3600  # half-open window [07:00, 10:00)
UTM = "EPSG:32618"
BUS_BUFFER_M, SUB_BUS_M, BUS_BUS_M, WALK_MPS = 3000, 500, 300, 1.3
GTFS_FILES = ["stops.txt", "routes.txt", "trips.txt", "stop_times.txt", "calendar.txt", "calendar_dates.txt", "transfers.txt"]


def unzip_feeds():
    for f, name in FEEDS.items():
        d = INT / "gtfs" / f
        if (d / "stop_times.txt").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(RAW / f"{name}.zip") as z:
            for m in z.namelist():
                if m in GTFS_FILES:
                    z.extract(m, d)


def manifest(path, deps, extra=None):
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    src = json.loads((RAW / "SOURCES.json").read_text())
    m = {"artifact": str(path), "code_hash": code, "raw_hashes": {k: v["sha256"][:16] for k, v in src.items() if k in deps},
         "service_date": SERVICE_DATE, "graph_version": None, "demand_version": None, "seed": 42, "run_mode": "poc-midpoint",
         "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    m.update(extra or {})
    Path(str(path) + ".manifest.json").write_text(json.dumps(m, indent=2))


def area(buffer_m=BUS_BUFFER_M):
    c = gpd.read_file(f"zip://{RAW}/cb_2023_us_county_500k.zip")
    bk = c[c.GEOID == "36047"].to_crs(UTM)
    poly = bk.geometry.union_all()
    return poly, poly.buffer(buffer_m)


def active_services(con, f):
    d = INT / "gtfs" / f
    dow = pd.Timestamp(SERVICE_DATE).day_name().lower()
    q = f"""
    WITH cal AS (SELECT service_id::VARCHAR s FROM read_csv('{d}/calendar.txt', all_varchar=true)
                 WHERE {dow}='1' AND start_date<='{SERVICE_DATE}' AND end_date>='{SERVICE_DATE}'),
         ex AS (SELECT service_id s, exception_type e FROM read_csv('{d}/calendar_dates.txt', all_varchar=true)
                WHERE date='{SERVICE_DATE}')
    SELECT s FROM cal WHERE s NOT IN (SELECT s FROM ex WHERE e='2')
    UNION SELECT s FROM ex WHERE e='1'"""
    return [r[0] for r in con.execute(q).fetchall()]


def load_stop_times(con, f, services):
    d = INT / "gtfs" / f
    con.execute("CREATE OR REPLACE TEMP TABLE svc(s VARCHAR)")
    con.executemany("INSERT INTO svc VALUES (?)", [(s,) for s in services])
    has_pu = "pickup_type" in open(d / "stop_times.txt").readline()
    pu = "coalesce(nullif(st.pickup_type,''),'0')" if has_pu else "'0'"
    do = "coalesce(nullif(st.drop_off_type,''),'0')" if has_pu else "'0'"
    secs = lambda c: (f"(split_part({c},':',1)::INT*3600 + split_part({c},':',2)::INT*60 + split_part({c},':',3)::INT)")
    return con.execute(f"""
      SELECT t.route_id, coalesce(t.direction_id,'0') direction_id, st.trip_id, st.stop_id,
             st.stop_sequence::INT seq, {secs('trim(st.arrival_time)')} arr, {secs('trim(st.departure_time)')} dep,
             {pu} pickup, {do} dropoff
      FROM read_csv('{d}/stop_times.txt', all_varchar=true) st
      JOIN read_csv('{d}/trips.txt', all_varchar=true) t USING (trip_id)
      WHERE t.service_id IN (SELECT s FROM svc)
      ORDER BY st.trip_id, seq""").df()


def build(proc=PROC, buffer_m=BUS_BUFFER_M):
    proc = Path(proc)
    t0 = time.time()
    proc.mkdir(parents=True, exist_ok=True)
    unzip_feeds()
    con = duckdb.connect()
    poly, routing = area(buffer_m)
    report = {"service_date": SERVICE_DATE, "bus_buffer_m": buffer_m}

    # ---------------- stops (T01) ----------------
    stops = []
    for f in FEEDS:
        s = pd.read_csv(INT / "gtfs" / f / "stops.txt", dtype=str)
        s["stop_lat"], s["stop_lon"] = s.stop_lat.str.strip().astype(float), s.stop_lon.str.strip().astype(float)
        s["feed_id"] = f
        stops.append(s)
    stops = pd.concat(stops, ignore_index=True)
    stops["raw_stop_id"] = stops.stop_id
    stops["stop_id"] = stops.feed_id + ":" + stops.raw_stop_id
    stops["mode"] = np.where(stops.feed_id == "sub", "subway", "bus")
    stops["parent_stop_id"] = np.where(stops.parent_station.notna() & (stops.parent_station != ""),
                                       stops.feed_id + ":" + stops.parent_station.fillna(""), None)
    g = gpd.GeoSeries(gpd.points_from_xy(stops.stop_lon, stops.stop_lat), crs=4326).to_crs(UTM)
    stops["x"], stops["y"] = g.x.values, g.y.values
    stops["in_analysis_area"] = g.within(poly).values
    stops["in_routing_area"] = np.where(stops["mode"] == "subway", True, g.within(routing).values)

    # station complexes from the official MTA Stations table (parent GTFS stop -> Complex ID)
    st = pd.read_csv(RAW / "mta_subway_stations.csv", dtype=str)
    st["parent"] = "sub:" + st["GTFS Stop ID"]
    cmap = dict(zip(st.parent, st["Complex ID"]))
    sub = stops["mode"] == "subway"
    key = np.where(stops.parent_stop_id.notna(), stops.parent_stop_id, stops.stop_id)
    stops["complex_id"] = [cmap.get(k) if m else None for k, m in zip(key, sub)]

    # ---------------- patterns, segments, boardings (T02) ----------------
    pats, edges, boards, invalid = [], [], [], []
    for f in FEEDS:
        svc = active_services(con, f)
        stt = load_stop_times(con, f, svc)
        report[f"{f}_active_services"] = len(svc)
        report[f"{f}_trips_on_date"] = int(stt.trip_id.nunique())
        stt["stop_id"] = f + ":" + stt.stop_id
        grp = stt.groupby("trip_id", sort=False)
        tr = grp.agg(route_id=("route_id", "first"), direction_id=("direction_id", "first"),
                     seq=("stop_id", tuple), pu=("pickup", tuple), do=("dropoff", tuple)).reset_index()
        tr["pkey"] = [hashlib.md5(repr((a, b, c, d, e)).encode()).hexdigest()[:10]
                      for a, b, c, d, e in zip(tr.route_id, tr.direction_id, tr.seq, tr.pu, tr.do)]
        tr["pattern_id"] = f + ":" + tr.route_id + ":" + tr.direction_id + ":" + tr.pkey
        P = tr.drop_duplicates("pattern_id")
        for r in P.itertuples():
            pats.append(dict(pattern_id=r.pattern_id, feed_id=f, route_id=f + ":" + r.route_id, direction_id=r.direction_id,
                             ordered_stop_ids=list(r.seq), pickup_rules=list(r.pu), dropoff_rules=list(r.do)))
        stt = stt.merge(tr[["trip_id", "pattern_id"]], on="trip_id")
        stt = stt.sort_values(["trip_id", "seq"]).reset_index(drop=True)
        stt["pos"] = stt.groupby("trip_id").cumcount()
        nxt = stt.groupby("trip_id")[["stop_id", "arr"]].shift(-1)
        stt["v_stop_id"], stt["arr_next"] = nxt.stop_id, nxt.arr
        seg = stt[stt.v_stop_id.notna()].copy()
        seg["dt"] = (seg.arr_next - seg.arr) / 60.0
        win = seg[(seg.dep >= WIN0) & (seg.dep < WIN1)]
        # sample classification (missing times cannot occur after parsing; report zero / negative / suspicious)
        win = win.assign(cls=np.select([win.dt < 0, win.dt == 0, win.dt > 60], ["negative", "zero", "suspicious_gt60"], "valid"))
        invalid.append(win.groupby("cls").size().rename(f))
        val = win[win.cls == "valid"]
        e = val.groupby(["pattern_id", "pos"]).agg(u_stop_id=("stop_id", "first"), v_stop_id=("v_stop_id", "first"),
                                                    in_vehicle_min=("dt", "mean"), n_valid_samples=("dt", "size")).reset_index()
        e["estimate_method"] = "window_mean"
        # same-pattern fallback for segments with only zero samples in window: all-day valid mean of that segment
        segall = seg[(seg.dt > 0) & (seg.dt <= 60)].groupby(["pattern_id", "pos"]).agg(
            u_stop_id=("stop_id", "first"), v_stop_id=("v_stop_id", "first"),
            in_vehicle_min=("dt", "mean"), n_valid_samples=("dt", "size")).reset_index()
        inwin = win.groupby(["pattern_id", "pos"]).size().reset_index()[["pattern_id", "pos"]]
        need = inwin.merge(e[["pattern_id", "pos"]], how="left", indicator=True).query("_merge=='left_only'").drop(columns="_merge")
        fb = need.merge(segall, on=["pattern_id", "pos"])
        fb["estimate_method"] = "same_pattern_allday_fallback"
        report[f"{f}_segments_window"] = len(inwin); report[f"{f}_segments_fallback"] = len(fb)
        report[f"{f}_segments_unavailable"] = len(need) - len(fb)
        e = pd.concat([e, fb], ignore_index=True)
        e["v_position"] = e.pos + 1
        edges.append(e.rename(columns={"pos": "u_position"}).assign(mode="subway" if f == "sub" else "bus"))
        b = stt[(stt.dep >= WIN0) & (stt.dep < WIN1)].groupby(["pattern_id", "pos"]).agg(
            stop_id=("stop_id", "first"), n_departures_window=("trip_id", "nunique"),
            can_board=("pickup", lambda x: (x != "1").any()), can_alight=("dropoff", lambda x: (x != "1").any())).reset_index()
        boards.append(b.rename(columns={"pos": "position"}))
        print(f, "done", round(time.time() - t0), "s")

    patterns = pd.DataFrame(pats)
    tedges = pd.concat(edges, ignore_index=True)
    bcost = pd.concat(boards, ignore_index=True)
    bcost["wait_min"], bcost["wait_method"] = 5.0, "fixed"

    # routing-area clipping for buses: keep only segments whose both ends are in the routing area (no gap reconnection)
    inr = set(stops.loc[stops.in_routing_area, "stop_id"])
    tedges = tedges[tedges.u_stop_id.isin(inr) & tedges.v_stop_id.isin(inr)].reset_index(drop=True)
    bcost = bcost[bcost.stop_id.isin(inr)].reset_index(drop=True)
    used = set(tedges.u_stop_id) | set(tedges.v_stop_id)
    patterns = patterns[patterns.pattern_id.isin(set(tedges.pattern_id))]

    # ---------------- physical bus stops shared across feeds ----------------
    # MTA bus feeds reuse a common stop-ID system; merge only when raw id AND coordinates (<5 m) agree.
    bus = stops[(stops["mode"] == "bus") & stops.stop_id.isin(used)].copy()
    first = bus.groupby("raw_stop_id")[["x", "y"]].transform("first")
    bus["phys_id"] = np.where(np.hypot(bus.x - first.x, bus.y - first.y) < 5, "bus:" + bus.raw_stop_id, bus.stop_id)
    report["bus_feed_stops_used"] = len(bus); report["bus_physical_stops"] = int(bus.phys_id.nunique())
    stops["physical_id"] = stops.stop_id
    stops.loc[bus.index, "physical_id"] = bus.phys_id
    subp = stops["mode"] == "subway"
    stops.loc[subp, "physical_id"] = np.where(stops.loc[subp, "parent_stop_id"].notna(), stops.loc[subp, "parent_stop_id"], stops.loc[subp, "stop_id"])

    # ---------------- walking edges ----------------
    water = gpd.read_file(f"zip://{RAW}/tl_2023_36047_areawater.zip").to_crs(UTM)
    water_u = water.geometry.union_all()
    ph = stops[stops.stop_id.isin(used) | (subp & stops.location_type.eq("1"))].drop_duplicates("physical_id")
    ph = ph[ph.physical_id.isin(set(stops.loc[stops.stop_id.isin(used), "physical_id"]))]
    walk = []
    # official subway interchanges from transfers.txt (parent level, directed, with min_transfer_time)
    trf = pd.read_csv(INT / "gtfs" / "sub" / "transfers.txt", dtype=str)
    trf = trf[trf.from_stop_id != trf.to_stop_id]
    for r in trf.itertuples():
        walk.append(("sub:" + r.from_stop_id, "sub:" + r.to_stop_id, np.nan, float(r.min_transfer_time) / 60, "subway_interchange", "verified", "gtfs_transfers"))
    P = ph.reset_index(drop=True)
    tree = cKDTree(P[["x", "y"]].values)
    pairs = tree.query_pairs(SUB_BUS_M, output_type="ndarray")
    excluded = 0
    for i, j in pairs:
        a, b = P.iloc[i], P.iloc[j]
        ma, mb = a["mode"], b["mode"]
        dist = float(np.hypot(a.x - b.x, a.y - b.y))
        if ma == "subway" and mb == "subway":
            continue  # subway-subway only via official transfers
        if ma == "bus" and mb == "bus" and dist > BUS_BUS_M:
            continue
        lt = "subway_bus" if ma != mb else "bus_bus"
        if LineString([(a.x, a.y), (b.x, b.y)]).intersects(water_u):
            excluded += 1
            continue
        for u, v in ((a.physical_id, b.physical_id), (b.physical_id, a.physical_id)):
            walk.append((u, v, dist, dist / WALK_MPS / 60, lt, "no_water_crossing", "kdtree_euclidean"))
    walk = pd.DataFrame(walk, columns=["u_stop_id", "v_stop_id", "distance_m", "walk_min", "link_type", "barrier_status", "source"])
    walk = walk.sort_values("walk_min").drop_duplicates(["u_stop_id", "v_stop_id"])
    report["walk_links_excluded_water"] = excluded
    report["walk_edges_by_type"] = walk.link_type.value_counts().to_dict()

    # ---------------- complexes ----------------
    cx = stops[subp & stops.complex_id.notna() & stops.location_type.eq("1")]
    complexes = cx.groupby("complex_id").agg(lat=("stop_lat", "mean"), lon=("stop_lon", "mean"),
                                             member_stop_ids=("stop_id", list), in_analysis_area=("in_analysis_area", "max")).reset_index()
    names = st.groupby("Complex ID")["Stop Name"].agg(lambda s: " / ".join(sorted(set(s))))
    complexes["name"] = complexes.complex_id.map(names)
    used_platforms = stops[subp & stops.stop_id.isin(used)]
    report["subway_platforms_used"] = len(used_platforms)
    report["subway_platforms_without_complex"] = int(used_platforms.complex_id.isna().sum())
    report["complexes_total"] = len(complexes); report["complexes_in_brooklyn"] = int(complexes.in_analysis_area.sum())

    inv = pd.concat(invalid, axis=1).fillna(0).astype(int)
    report["segment_samples_by_class"] = inv.to_dict()
    report["n_patterns"] = len(patterns); report["n_transit_edges"] = len(tedges)
    report["n_transit_edges_by_mode"] = tedges["mode"].value_counts().to_dict()
    report["n_boarding_rows"] = len(bcost); report["build_seconds"] = round(time.time() - t0, 1)

    out = {"stops": stops.drop(columns=["x", "y"]).astype({"location_type": str}), "complexes": complexes,
           "patterns": patterns, "transit_edges": tedges, "boarding_costs": bcost, "walk_edges": walk}
    stops[["stop_id", "x", "y"]].to_parquet(proc / "stops_xy.parquet")
    for k, df in out.items():
        p = proc / f"{k}.parquet"
        df.to_parquet(p, index=False)
        manifest(p, extra={"bus_buffer_m": buffer_m}, deps=["gtfs_subway", "gtfs_b", "gtfs_busco", "gtfs_q", "gtfs_m", "mta_subway_stations", "county_boundaries", "areawater_kings"])
    (proc / "build_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    build()
