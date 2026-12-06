"""T00A: download raw sources and record SOURCES.json (immutable raw files)."""
import hashlib, json, datetime as dt
from pathlib import Path
import requests

RAW = Path("data/raw")
GTFS = ["gtfs_subway", "gtfs_b", "gtfs_busco", "gtfs_q", "gtfs_m"]
RID_START, RID_END = "2026-09-14T00:00:00", "2026-10-24T00:00:00"
RIDERSHIP_SOQL = {
    "$select": "station_complex_id, station_complex, borough, latitude, longitude, "
               "date_trunc_ymd(transit_timestamp) AS day, date_extract_hh(transit_timestamp) AS hh, "
               "sum(ridership) AS entries, count(*) AS n_rows",
    "$where": f"transit_mode='subway' AND transit_timestamp >= '{RID_START}' AND transit_timestamp < '{RID_END}' "
              "AND date_extract_hh(transit_timestamp) IN (7,8,9) AND date_extract_dow(transit_timestamp) BETWEEN 1 AND 5",
    "$group": "station_complex_id, station_complex, borough, latitude, longitude, day, hh",
    "$limit": 500000,
}

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def fetch(url, out, params=None):
    out = RAW / out
    if out.exists():
        print("exists, kept:", out); return out
    r = requests.get(url, params=params, timeout=600, stream=True); r.raise_for_status()
    with open(out, "wb") as f:
        for c in r.iter_content(1 << 20): f.write(c)
    print("downloaded", out, out.stat().st_size); return out

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    items = []
    for g in GTFS:
        items.append(dict(id=g, kind="gtfs_static", url=f"https://rrgtfsfeeds.s3.amazonaws.com/{g}.zip", out=f"{g}.zip"))
    items.append(dict(id="mta_subway_stations", kind="station_reference",
                      url="https://data.ny.gov/api/views/39hk-dx4f/rows.csv?accessType=DOWNLOAD", out="mta_subway_stations.csv"))
    items.append(dict(id="ridership_peak_agg", kind="hourly_ridership_filtered",
                      url="https://data.ny.gov/resource/5wq4-mkjj.csv", out="ridership_peak_2026-09-14_2026-10-23.csv",
                      params=RIDERSHIP_SOQL, dataset="5wq4-mkjj MTA Subway Hourly Ridership: Beginning 2025"))
    items.append(dict(id="lodes_od_main_jt01_2023", kind="lodes_od",
                      url="https://lehd.ces.census.gov/data/lodes/LODES8/ny/od/ny_od_main_JT01_2023.csv.gz", out="ny_od_main_JT01_2023.csv.gz"))
    items.append(dict(id="lodes_xwalk_ny", kind="lodes_geography",
                      url="https://lehd.ces.census.gov/data/lodes/LODES8/ny/ny_xwalk.csv.gz", out="ny_xwalk.csv.gz"))
    items.append(dict(id="lodes_tech_doc", kind="documentation",
                      url="https://lehd.ces.census.gov/doc/help/onthemap/LODESTechDoc.pdf", out="LODESTechDoc.pdf"))
    items.append(dict(id="county_boundaries", kind="geography",
                      url="https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_county_500k.zip", out="cb_2023_us_county_500k.zip"))
    items.append(dict(id="areawater_kings", kind="geography",
                      url="https://www2.census.gov/geo/tiger/TIGER2023/AREAWATER/tl_2023_36047_areawater.zip", out="tl_2023_36047_areawater.zip"))
    man = RAW / "SOURCES.json"
    old = json.loads(man.read_text()) if man.exists() else {}
    for it in items:
        p = fetch(it["url"], it["out"], it.get("params"))
        rec = old.get(it["id"]) or {**{k: v for k, v in it.items() if k != "out"}, "filename": it["out"],
               "retrieved_utc": dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"}
        rec["sha256"] = sha256(p); rec["bytes"] = p.stat().st_size
        old[it["id"]] = rec
    man.write_text(json.dumps(old, indent=2))
    print("wrote", man)

if __name__ == "__main__":
    main()
