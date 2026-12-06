"""Disk-backed post-export audit for one physical V8A monthly CSV; Python stdlib only."""
import csv, hashlib, json, math, sqlite3, sys
from datetime import datetime, timezone
from pathlib import Path

HEADER = ["timestamp_utc", "sequence_in_timestamp", "bid", "ask"]
UTC_CUTOFF = "2024-01-01T00:00:00.0000000Z"

def main(path_text: str) -> None:
    path = Path(path_text); db_path = path.with_suffix(path.suffix + ".audit.sqlite")
    # This path is reserved exclusively for this auditor; never delete the CSV or other artifacts.
    if db_path.exists(): db_path.unlink()
    con = sqlite3.connect(db_path); con.execute("CREATE TABLE seen (t TEXT,b TEXT,a TEXT, PRIMARY KEY(t,b,a)) WITHOUT ROWID")
    rows = repeats = duplicates = invalid = inverted = future = 0; first = last = prev_t = None; prev_seq = -1; max_gap = 0; min_inc = None
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER: raise ValueError("Unexpected header")
        for r in reader:
            if len(r) != 4: raise ValueError("Unexpected column count")
            t, seq_s, bid_s, ask_s = r; seq = int(seq_s); rows += 1
            if t >= UTC_CUTOFF: future += 1
            if prev_t is None and seq != 0: raise ValueError("First row sequence_in_timestamp must be 0")
            if prev_t is not None:
                if t < prev_t: raise ValueError("Non-monotonic timestamp")
                expected = prev_seq + 1 if t == prev_t else 0
                if seq != expected: raise ValueError("Invalid sequence_in_timestamp")
                if t == prev_t: repeats += 1
                gap = tick100ns(t) - tick100ns(prev_t)
                max_gap = max(max_gap, gap)
                if gap > 0: min_inc = gap if min_inc is None else min(min_inc, gap)
            bid, ask = float(bid_s), float(ask_s)
            if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0 and ask > 0): invalid += 1
            if ask < bid: inverted += 1
            try: con.execute("INSERT INTO seen VALUES(?,?,?)", (t,bid_s,ask_s))
            except sqlite3.IntegrityError: duplicates += 1
            first = first or t; last = t; prev_t, prev_seq = t, seq
    con.commit(); con.close()
    digest = sha256_streaming(path)
    report = {"csv": str(path), "rows": rows, "first_timestamp_utc": first, "last_timestamp_utc": last, "repeated_timestamps": repeats, "exact_duplicates": duplicates, "invalid_bid_ask": invalid, "ask_below_bid": inverted, "ticks_2024_plus": future, "max_gap_100ns": max_gap, "min_positive_increment_100ns": min_inc, "csv_bytes": path.stat().st_size, "csv_sha256": digest, "sqlite_audit_index": str(db_path)}
    out = path.with_suffix(path.suffix + ".full_audit.json"); out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8"); print(out)

def tick100ns(t: str) -> int:
    # Python datetime is microsecond-resolution; retain the seventh .NET digit explicitly.
    dt = datetime.strptime(t[:26], "%Y-%m-%dT%H:%M:%S.%f").replace(tzinfo=timezone.utc)
    epoch = datetime(1, 1, 1, tzinfo=timezone.utc)
    delta = dt - epoch
    return (delta.days * 86_400 + delta.seconds) * 10_000_000 + dt.microsecond * 10 + int(t[26])
def sha256_streaming(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
if __name__ == "__main__":
    if len(sys.argv) != 2: raise SystemExit("usage: python audit_tick_csv_v8a.py <monthly.csv>")
    main(sys.argv[1])
