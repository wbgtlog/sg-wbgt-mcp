#!/usr/bin/env python3
"""Publish the WBGTLog derived daily dataset to Hugging Face.

Modes:
  validate   Check a staging dir (default: dataset/) against schema v1 gates.
  staging    Validate, then publish staging in ONE HF commit (HF_TOKEN env).
  daily      Fetch derived rows per date from the WBGTLog export endpoint
             (WBGTLOG_DATASET_EXPORT_URL + WBGTLOG_DATASET_EXPORT_TOKEN env),
             merge into the published month file(s), validate, one HF commit.
             Scheduled runs process ONLY the past 24h (yesterday, SGT); older
             gaps are never silently backfilled -- use --date manual dispatch
             for a single-day correction/backfill. Initial seed (from
             2027-01-01) is published via staging mode manual dispatch.
             Without the endpoint configured: notice + exit 0 on scheduled
             runs; --require-source makes it fail (manual dispatch).

Derived daily rows only. No raw readings, no other credentials.
"""
import argparse, hashlib, json, os, sys, tempfile, urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

SGT = ZoneInfo("Asia/Singapore")
REPO_ID = "wbgtlog/singapore-wbgt-daily-derived"
START = date(2027, 1, 1)
COLUMNS = ["date", "station_id", "station_slug", "station_name", "region",
           "peak_wbgt_c", "peak_at_sgt", "peak_hour_sgt",
           "hours_gte_31c", "hours_gte_32c", "hours_gte_33c",
           "peak_band", "island_rank_peak", "readings_observed",
           "readings_expected", "completeness_pct", "data_status",
           "schema_version"]


def band(peak):
    if peak is None: return None
    if peak < 31: return "low"
    if peak < 32: return "moderate"
    if peak < 33: return "10_min_rest"
    return "15_min_rest"


def validate_rows(rows):
    assert rows, "no rows"
    assert all(list(r) == COLUMNS for r in rows), "column allowlist/order"
    keys = [(r["date"], r["station_id"]) for r in rows]
    assert len(set(keys)) == len(keys), "duplicate (date, station_id)"
    by_date = defaultdict(list)
    for r in rows:
        by_date[r["date"]].append(r)
        assert r["readings_expected"] == 96
        assert 0 <= r["readings_observed"] <= 96
        assert r["hours_gte_31c"] >= r["hours_gte_32c"] >= r["hours_gte_33c"]
        assert all(0 <= r[f"hours_gte_{t}c"] <= 24 for t in (31, 32, 33))
        assert (r["data_status"] == "no_data") == (r["peak_wbgt_c"] is None)
        assert abs(r["completeness_pct"]
                   - r["readings_observed"] / 96 * 100) < 0.01
        if r["peak_wbgt_c"] is not None:
            assert 15 <= r["peak_wbgt_c"] <= 45, r
            assert r["peak_band"] == band(r["peak_wbgt_c"])
            assert r["peak_at_sgt"].date() == r["date"]
            assert r["peak_hour_sgt"] == r["peak_at_sgt"].hour
    dates = sorted(by_date)
    assert dates[0] >= START
    for d in dates:
        assert len(by_date[d]) == 29, (d, len(by_date[d]))
        peaks = sorted({r["peak_wbgt_c"] for r in by_date[d]
                        if r["peak_wbgt_c"] is not None}, reverse=True)
        rank = {p: i + 1 for i, p in enumerate(peaks)}
        for r in by_date[d]:
            expected = rank.get(r["peak_wbgt_c"]) \
                if r["peak_wbgt_c"] is not None else None
            assert r["island_rank_peak"] == expected, r
    return dates


def schema(pa):
    return pa.schema([
        ("date", pa.date32()), ("station_id", pa.string()),
        ("station_slug", pa.string()), ("station_name", pa.string()),
        ("region", pa.string()), ("peak_wbgt_c", pa.float64()),
        ("peak_at_sgt", pa.timestamp("us", tz="Asia/Singapore")),
        ("peak_hour_sgt", pa.int8()), ("hours_gte_31c", pa.int16()),
        ("hours_gte_32c", pa.int16()), ("hours_gte_33c", pa.int16()),
        ("peak_band", pa.string()), ("island_rank_peak", pa.int16()),
        ("readings_observed", pa.int16()), ("readings_expected", pa.int16()),
        ("completeness_pct", pa.float64()), ("data_status", pa.string()),
        ("schema_version", pa.int16()),
    ])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_staging(root):
    import pyarrow.parquet as pq
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["dataset"] == REPO_ID
    assert manifest["schema_version"] == 1
    all_rows = []
    for f in manifest["files"]:
        p = root / f["path"]
        assert p.exists(), f["path"]
        assert sha256(p) == f["sha256"], f"sha256 mismatch {f['path']}"
        table = pq.read_table(p)
        assert table.num_rows == f["rows"], f["path"]
        if f["path"].startswith("data/"):
            assert table.column_names == COLUMNS, table.column_names
            all_rows.extend(table.to_pylist())
    dates = validate_rows(sorted(all_rows, key=lambda r: (r["date"], r["station_id"])))
    cov = manifest["coverage"]
    assert cov["start"] == str(dates[0]) and cov["end"] == str(dates[-1]), cov
    assert cov["stations"] == 29 and cov["rows_per_day"] == 29
    # contiguous coverage, no silent gaps
    assert dates == [dates[0] + timedelta(days=i)
                     for i in range((dates[-1] - dates[0]).days + 1)], dates
    for name in ("README.md", "LICENSE"):
        assert (root / name).stat().st_size > 0, name
    print(f"staging OK: {len(all_rows)} rows, {dates[0]}..{dates[-1]}, "
          f"revision {manifest['revision']}")
    return manifest


def publish(root, message):
    from huggingface_hub import CommitOperationAdd, HfApi
    token = os.environ.get("HF_TOKEN")
    assert token, "HF_TOKEN secret is not set"
    root = Path(root)
    paths = ["README.md", "LICENSE", "manifest.json", "stations.parquet"] + \
        sorted(str(p.relative_to(root)) for p in (root / "data").glob("*.parquet"))
    ops = [CommitOperationAdd(p, str(root / p)) for p in paths]
    api = HfApi(token=token)
    result = api.create_commit(repo_id=REPO_ID, repo_type="dataset",
                               operations=ops, commit_message=message)
    print(f"published {len(paths)} files in one commit: {result}")


def fetch_day(url, token, d):
    req = urllib.request.Request(f"{url}?date={d.isoformat()}")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read())
    rows = []
    for r in payload["rows"]:
        r = {k: r[k] for k in COLUMNS}
        r["date"] = date.fromisoformat(r["date"])
        assert r["date"] == d
        if r["peak_at_sgt"]:
            r["peak_at_sgt"] = datetime.fromisoformat(r["peak_at_sgt"]).astimezone(SGT)
        rows.append(r)
    assert len(rows) == 29, (d, len(rows))
    return rows


def daily_targets(manifest_end, yesterday, explicit=None):
    """Past-24h only: scheduled daily targets yesterday alone.

    Returns [] when yesterday is already published. Raises ValueError on a
    gap older than yesterday (manual --date backfill required) or an
    explicit date outside [START, yesterday].
    """
    if explicit is not None:
        if explicit < START or explicit > yesterday:
            raise ValueError(f"date {explicit} outside {START}..{yesterday}")
        return [explicit]
    if manifest_end >= yesterday:
        return []
    if manifest_end < yesterday - timedelta(days=1):
        raise ValueError(
            f"gap: published through {manifest_end}, yesterday {yesterday}; "
            "daily runs only process the past 24h, backfill older dates "
            "one at a time via manual dispatch --date")
    return [yesterday]


def daily(args):
    url = os.environ.get("WBGTLOG_DATASET_EXPORT_URL", "").strip()
    if not url:
        msg = ("WBGTLOG_DATASET_EXPORT_URL not configured; derived export "
               "endpoint not live yet, nothing published.")
        if args.require_source:
            print(msg, file=sys.stderr); return 1
        print(msg); return 0
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    staging = Path(args.staging)
    manifest = validate_staging(staging)
    try:
        published = json.loads(Path(hf_hub_download(
            REPO_ID, "manifest.json", repo_type="dataset")).read_text())
        manifest = published
    except EntryNotFoundError:
        pass  # first publish: staging manifest is the base

    yesterday = datetime.now(SGT).date() - timedelta(days=1)
    try:
        targets = daily_targets(
            date.fromisoformat(manifest["coverage"]["end"]), yesterday,
            date.fromisoformat(args.date) if args.date else None)
    except ValueError as e:
        print(e, file=sys.stderr); return 1
    if not targets:
        print("already up to date through", manifest["coverage"]["end"])
        return 0

    token = os.environ.get("WBGTLOG_DATASET_EXPORT_TOKEN", "")
    new_rows = [r for d in targets for r in fetch_day(url, token, d)]

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "data").mkdir()
        for name in ("README.md", "LICENSE", "stations.parquet"):
            (work / name).write_bytes((staging / name).read_bytes())
        months = sorted({d.strftime("%Y-%m") for d in targets})
        files_meta = {f["path"]: f for f in manifest["files"]}
        all_dates = []
        for month in months:
            rel = f"data/{month}.parquet"
            rows = []
            try:
                existing = hf_hub_download(REPO_ID, rel, repo_type="dataset")
                rows = pq.read_table(existing).to_pylist()
            except EntryNotFoundError:
                local = staging / rel
                if local.exists():
                    rows = pq.read_table(local).to_pylist()
            keep = [r for r in rows if r["date"] not in targets]
            merged = sorted(keep + [r for r in new_rows
                                    if r["date"].strftime("%Y-%m") == month],
                            key=lambda r: (r["date"], r["station_id"]))
            all_dates.extend(validate_rows(merged))
            pq.write_table(pa.Table.from_pylist(merged, schema=schema(pa)),
                           work / rel, compression="zstd")
            files_meta[rel] = {"path": rel, "rows": len(merged),
                               "sha256": sha256(work / rel)}
        # carry forward untouched month files already published
        for rel in list(files_meta):
            if rel.startswith("data/") and not (work / rel).exists():
                src = hf_hub_download(REPO_ID, rel, repo_type="dataset")
                (work / rel).write_bytes(Path(src).read_bytes())
        files_meta["stations.parquet"] = {
            "path": "stations.parquet", "rows": 29,
            "sha256": sha256(work / "stations.parquet")}
        manifest = {
            "dataset": REPO_ID, "schema_version": 1,
            "revision": int(manifest.get("revision", 1)) + 1,
            "coverage": {"start": manifest["coverage"]["start"],
                         "end": str(max(targets + [date.fromisoformat(
                             manifest["coverage"]["end"])])),
                         "stations": 29, "rows_per_day": 29},
            "files": [files_meta[k] for k in sorted(files_meta)],
            "builder": "sg-wbgt-mcp/scripts/hf_dataset_publish.py",
            "source": "NEA via data.gov.sg (Singapore Open Data Licence v1.0)",
        }
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        validate_staging(work)
        publish(work, f"data: {targets[0]}..{targets[-1]} "
                      f"({len(new_rows)} rows)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["validate", "staging", "daily"])
    ap.add_argument("--staging", default="dataset")
    ap.add_argument("--date", help="single SGT date for daily backfill")
    ap.add_argument("--require-source", action="store_true")
    args = ap.parse_args()
    if args.mode == "validate":
        validate_staging(args.staging); return 0
    if args.mode == "staging":
        m = validate_staging(args.staging)
        publish(args.staging,
                f"data: {m['coverage']['start']}..{m['coverage']['end']} "
                f"(revision {m['revision']})")
        return 0
    return daily(args)


if __name__ == "__main__":
    sys.exit(main())
