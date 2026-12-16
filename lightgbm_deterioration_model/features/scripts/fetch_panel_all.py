"""Whole-stay monitor numerics for EVERY stay of the usable monitor cohort (panel_onsets.parquet).

Usage: fetch_panel_all.py [--limit N] [--headers-only] [--tag NAME]

2026-09-25: panel_onsets grew to 6,452 stays when FIDDLE was dropped; the run for the 533 new
stays was `--tag panel_mv` (full_records_panel_mv.parquet covers all 6,452).

Same three stages as fetch_full1000.py, but over all 5,919 stays (second stays included) instead
of head(N) of the one-stay-per-patient list, and writing NEW files so the n=3,000 artefacts that
work3000/ is built from are never overwritten:
  cohort/full_records_<tag>.parquet   one row per (record, stay) that truly overlaps the stay
Stage 0  candidate records of the cohort's patients (local RECORDS-numerics index).
Stage 1  header (~3 KB, cached in the mirror) -> start + duration -> keep records overlapping the stay.
         Prints the EXACT total size and how much of it is not yet on disk before any bulk download.
Stage 2  .dat files into the main mirror, skipping any already present (idempotent, restartable).

Crash safety - nothing is ever deleted:
  * every download is written to <file>.part and renamed only when complete, so a crash cannot
    leave a truncated .dat that looks finished;
  * files already on disk are checked against the size their header implies (nsig x nsamp x 2
    bytes, single-file records); a short one - e.g. from the older fetch scripts, which wrote in
    place - is renamed to .truncated (kept, not deleted) and downloaded again;
  * failures are listed in cohort/fetch_<tag>_failed.txt; rerunning the same command retries them;
  * stall-proof (2026-09-15, after an overnight hang at 100 files): each file is streamed in 64 KB
    chunks with a 120 s socket timeout AND an overall deadline (5 KB/s floor), so a trickling or
    dead connection is abandoned and retried instead of blocking a worker forever; progress is
    logged by wall clock, so a stall shows up in the log.
Everything lives in the project and the dataset mirror, never in /tmp.
"""
import argparse, concurrent.futures as cf, time, urllib.request
from pathlib import Path
import pandas as pd
import os

BASE = "https://physionet.org/files/mimic3wdb-matched/1.0"
MIRROR = Path(os.environ.get("MIMIC3_WFDB_DIR") or "~/!Developing_Code/Datasets/mimic3wdb-matched").expanduser()
COHORT = Path(__file__).parent.parent / "cohort"
WORKERS = 8                                        # 24 gave 17% failures; the cap is ~0.3 MB/s anyway
STALL_S = 120                                      # no bytes for this long -> abandon the attempt
MIN_BPS = 5_000                                    # slower than 5 KB/s on average -> abandon the attempt

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None, help="first N stays only (smoke test)")
ap.add_argument("--headers-only", action="store_true")
ap.add_argument("--tag", default="panel_all")
a = ap.parse_args()


def get(url, timeout=600):
    for _ in range(3):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception:
            continue
    return None


stays = pd.read_parquet(COHORT / "panel_onsets.parquet")[["icustay_id", "subject_id", "intime", "los_h"]]
if a.limit:
    stays = stays.head(a.limit)
stays["outtime"] = stays.intime + pd.to_timedelta(stays.los_h, unit="h")
subs = set(stays.subject_id)
recs = [l.strip() for l in open(COHORT / "RECORDS-numerics") if l.strip()]
cand = [r for r in recs if int(r.split("/")[1][1:]) in subs]
print(f"{len(stays):,} stays / {len(subs):,} patients -> {len(cand):,} candidate records", flush=True)


def header(rec):
    d, base = rec.rsplit("/", 1)
    local = MIRROR / d / f"{base}.hea"
    raw = local.read_bytes() if local.exists() else get(f"{BASE}/{rec}.hea", 60)
    if raw is None:
        return None
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(raw)
    L = [l for l in raw.decode("utf-8", "replace").splitlines() if l.strip() and not l.startswith("#")]
    f = L[0].split()
    try:
        nsig = int(f[1]); fs = float(f[2].split("/")[0]); nsamp = int(f[3])
    except Exception:
        return None
    p = base.split("-")
    start = pd.Timestamp(f"{p[1]}-{p[2]}-{p[3]} {p[4]}:{p[5][:2]}")
    return dict(record=rec, subject_id=int(rec.split("/")[1][1:]),
                dats=sorted({l.split()[0] for l in L[1:]}), nsig=nsig, fs=fs, nsamp=nsamp,
                start=start, end=start + pd.Timedelta(seconds=nsamp / fs), MB=nsig * nsamp * 2 / 1e6)


with cf.ThreadPoolExecutor(WORKERS) as ex:
    hdrs = [h for h in ex.map(header, cand) if h]
print(f"headers ok {len(hdrs):,} of {len(cand):,}", flush=True)
H = pd.DataFrame(hdrs).merge(stays, on="subject_id")          # one row per (record, stay) pair
H["ov_h"] = ((H[["end", "outtime"]].min(axis=1) - H[["start", "intime"]].max(axis=1))
             .dt.total_seconds() / 3600).clip(lower=0)
keep = H[H.ov_h > 0].copy()
keep.to_parquet(COHORT / f"full_records_{a.tag}.parquet")

# Exact size: every .dat a kept record needs, counted once, split by already-on-disk or not.
files, expected = {}, {}
for _, r in keep.iterrows():
    d = r.record.rsplit("/", 1)[0]
    for dat in r.dats:
        files[MIRROR / d / dat] = r.MB / max(1, len(r.dats))
        if len(r.dats) == 1:
            expected[MIRROR / d / dat] = r.nsig * r.nsamp * 2
truncated = [fp for fp, n in expected.items() if fp.exists() and fp.stat().st_size != n]
for fp in truncated:                                           # keep the evidence, fetch a fresh copy
    fp.rename(fp.with_suffix(fp.suffix + ".truncated"))
print(f"size check on {sum(fp.exists() for fp in expected):,} single-file records already on disk: "
      f"{len(truncated)} truncated (renamed to .truncated, will be re-downloaded)", flush=True)
on_disk = sum(mb for fpath, mb in files.items() if fpath.exists())
missing = sum(mb for fpath, mb in files.items() if not fpath.exists())
n_missing = sum(1 for fpath in files if not fpath.exists())
print(f"stays with >=1 overlapping record: {keep.icustay_id.nunique():,} of {len(stays):,} "
      f"({keep.subject_id.nunique():,} patients)", flush=True)
print(f"EXACT SIZE: {len(files):,} .dat files, {(on_disk + missing)/1000:.2f} GB total; "
      f"already on disk {on_disk/1000:.2f} GB; TO DOWNLOAD {n_missing:,} files / {missing/1000:.2f} GB "
      f"(~{missing/0.3/3600:.1f} h at 0.3 MB/s)", flush=True)
if a.headers_only:
    raise SystemExit(0)


def pull(fpath):
    if fpath.exists():
        return ("skip", 0)
    rel = fpath.relative_to(MIRROR).as_posix()
    want = expected.get(fpath)
    deadline_s = max(900, (want or 5e6) / MIN_BPS)
    fpath.parent.mkdir(parents=True, exist_ok=True)
    tmp = fpath.with_suffix(fpath.suffix + ".part")
    for _ in range(3):
        try:
            t0, n = time.time(), 0
            with urllib.request.urlopen(f"{BASE}/{rel}", timeout=STALL_S) as r, open(tmp, "wb") as fh:
                while True:
                    chunk = r.read(1 << 16)
                    if not chunk:
                        break
                    fh.write(chunk); n += len(chunk)
                    if time.time() - t0 > deadline_s:
                        raise TimeoutError(f"{rel}: {n} B in {deadline_s:.0f} s")
            if want is not None and n != want:
                raise IOError(f"{rel}: got {n} B, header says {want}")
            tmp.replace(fpath)                     # only a complete file gets the real name
            return ("ok", n)
        except Exception:
            continue
    return ("fail", 0)


todo = [fp for fp in files if not fp.exists()]
res, tot, t_start, last = {}, 0, time.time(), 0.0
with cf.ThreadPoolExecutor(WORKERS) as ex:
    futures = [ex.submit(pull, fp) for fp in todo]
    for i, fut in enumerate(cf.as_completed(futures), 1):
        st, n = fut.result()
        res[st] = res.get(st, 0) + 1; tot += n
        now = time.time()
        if now - last >= 60 or i == len(todo):
            rate = tot / max(1, now - t_start)
            left = max(0, missing * 1e6 - tot)
            print(f"  [{time.strftime('%H:%M:%S')}] {i:,}/{len(todo):,} files  {tot/1e9:.2f} GB  "
                  f"{rate/1e6:.2f} MB/s  ETA {left/max(rate, 1)/3600:.1f} h  {res}", flush=True)
            last = now
failed = [fp.relative_to(MIRROR).as_posix() for fp in todo if not fp.exists()]
(COHORT / f"fetch_{a.tag}_failed.txt").write_text("\n".join(failed) + ("\n" if failed else ""))
print(f"\nDONE {res}  {tot/1e9:.2f} GB downloaded; {len(failed)} still missing "
      f"(listed in cohort/fetch_{a.tag}_failed.txt - rerun the same command to retry)", flush=True)
