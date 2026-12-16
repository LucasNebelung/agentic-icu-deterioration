#!/usr/bin/env bash
#
# One-command download of everything the multimodal MIMIC-III cohort needs.
# Asks for the PhysioNet password ONCE, then runs unattended.
#
#   ./tools/fetch_mimic_bundle.sh
#   ./tools/fetch_mimic_bundle.sh --check-access     # which projects can I reach?
#   ./tools/fetch_mimic_bundle.sh --minimal          # skip CHARTEVENTS first pass
#   ./tools/fetch_mimic_bundle.sh --stage waveforms  # re-run one stage
#
# ---------------------------------------------------------------------------
# What it fetches, and why each piece is needed
# ---------------------------------------------------------------------------
#
#   1. MIMIC-III v1.4              credentialed   ~6.2 GB gz / ~47 GB raw
#      The clinical database. NOTEEVENTS.csv.gz is the reason this exists -
#      the open demo ships it as a header-only file with zero notes.
#
#   2. FIDDLE feature release      credentialed   ~2 MB (populations only)
#      physionet.org/content/mimic-eicu-fiddle-feature/1.0.0/
#      Gives the ARF / Shock / mortality cohorts and labels *directly*, so the
#      FIDDLE pipeline never has to be run. That matters: FIDDLE's own README
#      says full processing "requires a machine with many CPU cores and a very
#      large RAM", and this machine has 15 GB.
#      Five files: ARF_4h, ARF_12h, Shock_4h, Shock_12h, mortality_48h.
#      Note the released schema differs from the repo's: the id column is `ID`,
#      and mortality_48h additionally carries `partition` (FIDDLE's own
#      train/val/test) and `stay` (which encodes the subject id).
#
#   3. mimic3-benchmarks testset   OPEN (GitHub)  ~264 KB
#      The published subject-level split: 5,070 of 33,798 subjects held out.
#      FIDDLE adopted it for the mortality task, so it is the split to report
#      against. ARF and Shock are NOT fully covered by it - about 13% of those
#      cohorts fall outside, which build_multimodal_cohort.py reports.
#
#   4. Waveform matched subset     OPEN (ODbL)    indices ~1 MB, then per-record
#      physionet.org/files/mimic3wdb-matched/1.0/
#      No credentials needed - unlike the clinical database.
#
#      **NUMERICS ONLY.** The subset holds two kinds of record: 22,317
#      high-frequency signal records (125 Hz - essentially all of the 2.4 TB)
#      and 22,247 `numerics` records (vital-sign trends at 1 sample per second
#      or per minute). This script reads RECORDS-numerics, downloads only
#      `*n.hea` and the `*n.dat` those name, for the selected cohort only, and
#      refuses to proceed if anything else reaches the manifest.
#      RECORDS-waveforms is not even fetched.
#
# Stages 1-4 are downloads; stage 5 computes the cohort and fetches the
# waveforms it selected. Every stage is idempotent, resumable (wget -c) and
# writes a .done marker, so re-running costs nothing.
#
# ---------------------------------------------------------------------------
# On the password
# ---------------------------------------------------------------------------
# Read once with `read -s`, written to a temporary $HOME/.wgetrc at mode 600,
# and deleted by an EXIT trap. It is never passed on a command line (which would
# put it in `ps` output for every user on the box), never echoed, never logged.
#
# .wgetrc rather than .netrc on purpose: the .netrc parser stops the password at
# the first space, so a password containing one authenticates as the part before
# it and fails with no useful message. Verified against a test server.
#
set -Eeuo pipefail

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
DATASETS="${DATASETS_ROOT:-$HOME/!Developing_Code/Datasets}"

MIMIC3_DIR="${MIMIC3_DIR:-$DATASETS/mimic-iii-clinical-database-1.4}"
FIDDLE_DIR="${FIDDLE_DIR:-$DATASETS/fiddle-mimic3-population}"   # outside the repo since 2026-12-03
WFDB_DIR="${MIMIC3_WFDB_DIR:-$DATASETS/mimic3wdb-matched}"
BENCH_DIR="${BENCH_DIR:-$DATASETS/mimic3-benchmarks-split}"
COHORT_DIR="${COHORT_DIR:-$REPO/src/raw/cohort}"

PN="https://physionet.org/files"
MIMIC3_URL="$PN/mimiciii/1.4"
FIDDLE_URL="$PN/mimic-eicu-fiddle-feature/1.0.0"
WFDB_URL="$PN/mimic3wdb-matched/1.0"
BENCH_URL="https://raw.githubusercontent.com/YerevaNN/mimic3-benchmarks/master/mimic3benchmark/resources/testset.csv"

LOG_DIR="$REPO/src/raw/logs"
LOG="$LOG_DIR/fetch_$(date +%Y%m%d_%H%M%S).log"

PYTHON="${PYTHON:-$REPO/.venv-wfdb/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="$(command -v python3)"

CORE_TABLES=(
  ADMISSIONS PATIENTS ICUSTAYS TRANSFERS SERVICES CALLOUT
  D_ITEMS D_LABITEMS D_ICD_DIAGNOSES D_ICD_PROCEDURES D_CPT
  LABEVENTS NOTEEVENTS MICROBIOLOGYEVENTS PRESCRIPTIONS
  INPUTEVENTS_MV PROCEDUREEVENTS_MV OUTPUTEVENTS DATETIMEEVENTS
  DIAGNOSES_ICD PROCEDURES_ICD CPTEVENTS DRGCODES CAREGIVERS
)
HEAVY_TABLES=( CHARTEVENTS INPUTEVENTS_CV )
FIDDLE_POPULATIONS=( ARF_4h ARF_12h Shock_4h Shock_12h mortality_48h )

MINIMAL=0
WITH_FIDDLE_FEATURES=0
SKIP_WAVEFORMS=0
CHECK_ACCESS=0
ONLY_STAGE=""
DRY_RUN=0

# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------

log()  { printf '%s  %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$LOG"; }
warn() { printf '%s  !! %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$LOG" >&2; }
die()  { warn "$*"; exit 1; }

usage() {
  sed -n '2,60p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Options
  --check-access            ask for the password, report which PhysioNet
                            projects it can actually reach, and stop. Use this
                            to tell "wrong password" from "not approved for
                            this project" - a 403 alone cannot.
  --minimal                 skip CHARTEVENTS and INPUTEVENTS_CV (~4.7 GB less).
  --with-fiddle-features    also pull FIDDLE's precomputed feature tensors.
                            Rarely wanted: D is 4,045-7,307 features covering
                            the whole chart, and they carry no storetime
                            boundary.
  --skip-waveforms          stop after the cohort; fetch no numerics.
  --stage <name>            one stage only: mimic3 | fiddle | benchmark |
                            wfdb-index | cohort | waveforms
  --dry-run                 print what would be fetched; create nothing.
  -h, --help                this text.

Environment
  PHYSIONET_USER            skip the username prompt
  MAX_WAVEFORM_MB           abort the sample download above this estimate
  DATASETS_ROOT MIMIC3_DIR FIDDLE_DIR MIMIC3_WFDB_DIR BENCH_DIR COHORT_DIR
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --minimal) MINIMAL=1; shift ;;
    --with-fiddle-features) WITH_FIDDLE_FEATURES=1; shift ;;
    --skip-waveforms) SKIP_WAVEFORMS=1; shift ;;
    --check-access) CHECK_ACCESS=1; shift ;;
    --stage) ONLY_STAGE="${2:-}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (try --help)" ;;
  esac
done

mkdir -p "$LOG_DIR" "$COHORT_DIR"
: > "$LOG"

want_stage() { [[ -z "$ONLY_STAGE" || "$ONLY_STAGE" == "$1" ]]; }
mark()   { touch "$COHORT_DIR/.done_$1"; }
done_p() { [[ -f "$COHORT_DIR/.done_$1" && -z "$ONLY_STAGE" ]]; }

# ---------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------

CRED_HOME=""

cleanup() {
  local rc=$?
  [[ -n "$CRED_HOME" && -d "$CRED_HOME" ]] && rm -rf -- "$CRED_HOME"
  return $rc
}
trap cleanup EXIT INT TERM

need_credentials() {
  [[ -n "$CRED_HOME" ]] && return 0
  (( DRY_RUN )) && return 0

  [[ -r /dev/tty ]] || die "no terminal available for the password prompt.
    Run this from an interactive shell - the password is deliberately not
    accepted from an environment variable or a command-line flag."

  local user password
  user="${PHYSIONET_USER:-}"
  [[ -n "$user" ]] || read -r -p "PhysioNet username: " user < /dev/tty
  [[ -n "$user" ]] || die "no username given"
  read -r -s -p "PhysioNet password for '$user': " password < /dev/tty
  echo

  CRED_HOME="$(mktemp -d "${TMPDIR:-/tmp}/pn-cred.XXXXXXXX")"
  chmod 700 "$CRED_HOME"
  umask 077
  printf 'user=%s\npassword=%s\n' "$user" "$password" > "$CRED_HOME/.wgetrc"
  chmod 600 "$CRED_HOME/.wgetrc"
  unset password

  log "verifying credentials against physionet.org ..."
  local code
  code="$(probe "$MIMIC3_URL/ICUSTAYS.csv.gz")"
  case "$code" in
    200|206) log "credentials OK for MIMIC-III v1.4" ;;
    401|403)
      warn "PhysioNet returned HTTP $code for MIMIC-III v1.4."
      warn "Working out which of the two causes this is:"
      check_access
      die "see the table above" ;;
    000) die "could not reach physionet.org - check the network" ;;
    *) die "unexpected HTTP $code from PhysioNet" ;;
  esac
}

# One authenticated request against the real file.
#
# Probing with wget is not incidental. PhysioNet issues its Basic-auth challenge
# **only to Wget**: measured against MIMIC-III v1.4 with deliberately wrong
# credentials,
#
#     UA=Wget/1.21.4   -> 401 + WWW-Authenticate: Basic realm="PhysioNet"
#     UA=curl/8.5.0    -> 403, no challenge
#     UA=Mozilla/5.0   -> 403, no challenge
#     UA absent        -> 403, no challenge
#
# so a curl probe returns 403 whether the password is right or wrong and
# reports every correct credential as a failure. That is not hypothetical: it
# is what this script did on its first real run against a valid account.
probe() {
  local out code
  out="$(HOME="$CRED_HOME" wget -S --spider --auth-no-challenge \
           --tries=1 --timeout=45 "$1" 2>&1 || true)"
  # Last status line: wget prints one per redirect and one per retry.
  code="$(printf '%s\n' "$out" | grep -oE '^ *HTTP/[0-9.]+ [0-9]{3}' | tail -1 \
          | grep -oE '[0-9]{3}$')"
  printf '%s' "${code:-000}"
}

# Probe several projects at once. A password that is simply wrong fails
# everywhere; a password that is right but unapproved for MIMIC-III succeeds on
# whatever else the account holds. That distinction is the whole diagnostic and
# cannot be made from a single 403.
check_access() {
  need_credentials
  log ""
  log "  project                                     status"
  log "  ------------------------------------------- ------"
  local name url code verdict any_ok=0
  while IFS='|' read -r name url; do
    [[ -z "$name" ]] && continue
    code="$(probe "$url")"
    case "$code" in
      200|206) verdict="OK"; any_ok=1 ;;
      401|403) verdict="denied ($code)" ;;
      404)     verdict="probe path missing (account may still be fine)" ;;
      *)       verdict="HTTP $code" ;;
    esac
    printf '  %-43s %s\n' "$name" "$verdict" | tee -a "$LOG"
  done <<EOF
MIMIC-III v1.4 (needed)|$MIMIC3_URL/ICUSTAYS.csv.gz
FIDDLE features v1.0.0 (needed)|$FIDDLE_URL/FIDDLE_mimic3/population/ARF_4h.csv
eICU-CRD v2.0 (control)|$PN/eicu-crd/2.0/patient.csv.gz
MIMIC-IV v3.1 (control)|$PN/mimiciv/3.1/hosp/patients.csv.gz
MIMIC-IV-Note v2.2 (control)|$PN/mimic-iv-note/2.2/note/discharge.csv.gz
EOF
  log ""
  if (( any_ok )); then
    log "  At least one project answered OK, so the username and password are"
    log "  correct. Any 'denied' row is an approval problem, not a login one:"
    log "  PhysioNet grants access per project. Open the project page, sign its"
    log "  data use agreement, wait for it to appear on"
    log "  https://physionet.org/settings/credentialing/ and re-run."
  else
    log "  Nothing answered OK, so this looks like the credentials themselves:"
    log "    - use your PhysioNet *username*, not the email you log in with"
    log "    - confirm the account is credentialed at all (CITI training on file)"
  fi
  log ""
  log "  https://physionet.org/content/mimiciii/1.4/"
  log "  https://physionet.org/content/mimic-eicu-fiddle-feature/1.0.0/"
}

# --auth-no-challenge sends Basic on the first request instead of waiting for
# the 401. Not required - PhysioNet does challenge wget - but it halves the
# request count over ~26 files.
pnget() {
  local url="$1" dest="$2"
  if (( DRY_RUN )); then log "  [dry-run] $url -> $dest"; return 0; fi
  mkdir -p "$dest"
  HOME="$CRED_HOME" wget -q --show-progress --progress=dot:giga \
      --auth-no-challenge -c -N -P "$dest" "$url" 2>&1 | tee -a "$LOG"

  # A 403 body is ~12 KB of HTML that wget saves happily under the expected
  # filename, with exit code 0. Catch it on the first file rather than after
  # the whole download.
  local file="$dest/$(basename "$url")"
  if [[ -f "$file" ]] && head -c 512 "$file" | grep -qi "<!doctype html\|<html"; then
    rm -f "$file"
    die "PhysioNet returned an HTML error page instead of $(basename "$url")."
  fi
}

# Open-access fetch: no credentials, so the real $HOME is used and no
# Authorization header is ever sent to github.com or anywhere else.
openget() {
  local url="$1" dest="$2"
  if (( DRY_RUN )); then log "  [dry-run] $url -> $dest"; return 0; fi
  mkdir -p "$dest"
  wget -q --show-progress --progress=dot:giga -c -N -P "$dest" "$url" 2>&1 | tee -a "$LOG"
}

# ---------------------------------------------------------------------------
# Stage 1 - MIMIC-III v1.4
# ---------------------------------------------------------------------------

stage_mimic3() {
  want_stage mimic3 || return 0
  if done_p mimic3; then log "stage mimic3: already done"; return 0; fi

  local tables=( "${CORE_TABLES[@]}" )
  (( MINIMAL )) || tables+=( "${HEAVY_TABLES[@]}" )

  log "=== stage 1/5  MIMIC-III v1.4 -> $MIMIC3_DIR"
  log "    ${#tables[@]} tables$( (( MINIMAL )) && echo ' (--minimal)')"
  need_credentials

  pnget "$MIMIC3_URL/SHA256SUMS.txt" "$MIMIC3_DIR"
  local t
  for t in "${tables[@]}"; do
    log "  $t.csv.gz"
    pnget "$MIMIC3_URL/$t.csv.gz" "$MIMIC3_DIR"
  done
  (( DRY_RUN )) && return 0

  # Verify what we pulled. A truncated CHARTEVENTS is the failure mode that
  # would otherwise surface days later as a quietly short cohort - it happened
  # once here, at 2.44 GB of 4.29 GB, looking perfectly plausible.
  if [[ -f "$MIMIC3_DIR/SHA256SUMS.txt" ]]; then
    log "  verifying checksums ..."
    local bad=0 f
    for t in "${tables[@]}"; do
      f="$t.csv.gz"
      [[ -f "$MIMIC3_DIR/$f" ]] || { warn "  MISSING $f"; bad=1; continue; }
      if grep -q " $f\$" "$MIMIC3_DIR/SHA256SUMS.txt"; then
        ( cd "$MIMIC3_DIR" && grep " $f\$" SHA256SUMS.txt | sha256sum -c --quiet - ) \
          || { warn "  CHECKSUM FAILED: $f"; bad=1; }
      else
        warn "  no checksum listed for $f"
      fi
    done
    (( bad == 0 )) || die "verification failed - delete the bad files and re-run"
    log "  all checksums OK"
  fi
  mark mimic3
}

# ---------------------------------------------------------------------------
# Stage 2 - FIDDLE populations
# ---------------------------------------------------------------------------

stage_fiddle() {
  want_stage fiddle || return 0
  if done_p fiddle; then log "stage fiddle: already done"; return 0; fi

  log "=== stage 2/5  FIDDLE cohorts + labels -> $FIDDLE_DIR"
  need_credentials
  local pop="$FIDDLE_DIR"
  local p
  for p in "${FIDDLE_POPULATIONS[@]}"; do
    log "  $p.csv"
    pnget "$FIDDLE_URL/FIDDLE_mimic3/population/$p.csv" "$pop"
  done
  pnget "$FIDDLE_URL/SHA256SUMS.txt" "$pop"
  (( DRY_RUN )) && return 0

  if (( WITH_FIDDLE_FEATURES )); then
    log "  mirroring FIDDLE feature tensors (large) ..."
    HOME="$CRED_HOME" wget -q --show-progress --progress=dot:giga \
      --auth-no-challenge -c -np -r -nH --cut-dirs=3 -P "$FIDDLE_DIR" \
      "$FIDDLE_URL/FIDDLE_mimic3/features/" 2>&1 | tee -a "$LOG" || true
  fi

  log "  population files:"
  find "$FIDDLE_DIR" -name '*.csv' -printf '    %P  (%s bytes)\n' | tee -a "$LOG"
  mark fiddle
}

# ---------------------------------------------------------------------------
# Stage 3 - the published test split (open)
# ---------------------------------------------------------------------------

stage_benchmark() {
  want_stage benchmark || return 0
  if done_p benchmark; then log "stage benchmark: already done"; return 0; fi

  log "=== stage 3/5  mimic3-benchmarks test split -> $BENCH_DIR"
  log "    open access; the split FIDDLE adopted for the mortality task"
  openget "$BENCH_URL" "$BENCH_DIR"
  (( DRY_RUN )) && return 0
  [[ -s "$BENCH_DIR/testset.csv" ]] || die "testset.csv did not download"
  log "    $(wc -l < "$BENCH_DIR/testset.csv") subjects, "\
"$(awk -F, '$2==1' "$BENCH_DIR/testset.csv" | wc -l) held out for test"
  mark benchmark
}

# ---------------------------------------------------------------------------
# Stage 4 - waveform indices (open)
# ---------------------------------------------------------------------------

stage_wfdb_index() {
  want_stage wfdb-index || return 0
  if done_p wfdb-index; then log "stage wfdb-index: already done"; return 0; fi

  log "=== stage 4/5  waveform matched-subset indices -> $WFDB_DIR"
  log "    open access (ODbL); indices only, ~1 MB"
  openget "$WFDB_URL/RECORDS" "$WFDB_DIR"
  openget "$WFDB_URL/RECORDS-numerics" "$WFDB_DIR"
  # RECORDS-waveforms is deliberately NOT fetched. It indexes the
  # high-frequency signal records - 22,317 of them, and the bulk of the
  # subset's 2.4 TB. Nothing here reads them.
  (( DRY_RUN )) && return 0
  [[ -s "$WFDB_DIR/RECORDS-numerics" ]] || die "RECORDS-numerics did not download"
  log "    $(wc -l < "$WFDB_DIR/RECORDS") patients, "\
"$(wc -l < "$WFDB_DIR/RECORDS-numerics") numerics records"
  mark wfdb-index
}

# ---------------------------------------------------------------------------
# Stage 5 - build the cohort, then fetch its waveforms
# ---------------------------------------------------------------------------

stage_cohort() {
  want_stage cohort || return 0
  log "=== stage 5/5  building the multimodal cohort"
  (( DRY_RUN )) && { log "  [dry-run] skipping"; return 0; }

  MIMIC3_DIR="$MIMIC3_DIR" FIDDLE_DIR="$FIDDLE_DIR" \
  MIMIC3_WFDB_DIR="$WFDB_DIR" BENCH_DIR="$BENCH_DIR" \
  "$PYTHON" "$HERE/build_multimodal_cohort.py" --out "$COHORT_DIR" 2>&1 | tee -a "$LOG"
}

stage_waveforms() {
  want_stage waveforms || return 0
  (( SKIP_WAVEFORMS )) && { log "stage waveforms: skipped"; return 0; }
  (( DRY_RUN )) && return 0

  local manifest="$COHORT_DIR/waveform_download_manifest.txt"
  [[ -s "$manifest" ]] || { warn "no manifest at $manifest - run the cohort stage first"; return 0; }

  # Belt and braces. The manifest is built from RECORDS-numerics, so every entry
  # should already be a numerics record, but this is the one place where a bug
  # could start pulling multi-gigabyte high-frequency files.
  if grep -vqE 'n(\.hea)?$' "$manifest"; then
    warn "manifest contains non-numerics records:"
    grep -vE 'n(\.hea)?$' "$manifest" | head -5 | tee -a "$LOG"
    die "refusing to download; only *n numerics records are ever wanted"
  fi

  local n; n=$(wc -l < "$manifest")
  log "=== fetching NUMERICS ONLY for the selected cohort (open access)"
  log "  never the high-frequency waveform records - those are the 2.4 TB"
  log "  pass 1/2: $n headers"
  local i=0 rel
  while IFS= read -r rel; do
    [[ -z "$rel" ]] && continue
    i=$((i+1))
    printf '  [%d/%d] %s\n' "$i" "$n" "$rel" | tee -a "$LOG"
    openget "$WFDB_URL/$rel" "$WFDB_DIR/$(dirname "$rel")" || warn "    failed: $rel"
  done < "$manifest"

  # A WFDB record does not name its own data file: the .dat filenames are listed
  # inside the header, so headers have to land before data files can be named.
  local datlist="$COHORT_DIR/waveform_data_files.txt"
  : > "$datlist"
  while IFS= read -r rel; do
    [[ -z "$rel" ]] && continue
    [[ -f "$WFDB_DIR/$rel" ]] || continue
    awk -v dir="$(dirname "$rel")" \
        'NR>1 && NF && $1 !~ /^#/ {print dir"/"$1}' "$WFDB_DIR/$rel"
  done < "$manifest" | sort -u > "$datlist"

  if grep -vqE 'n\.dat$' "$datlist"; then
    warn "resolved data files include non-numerics signals:"
    grep -vE 'n\.dat$' "$datlist" | head -5 | tee -a "$LOG"
    die "refusing to download; numerics data files end in n.dat"
  fi

  local m; m=$(wc -l < "$datlist")

  # Size the second pass before running it. n_samples x n_signals x 2 bytes,
  # both on line 1 of the header just fetched, so the cost is knowable before
  # any samples move. It varies by two orders of magnitude: a 1/min record is
  # ~0.15 MB, a 1 Hz record with 25 signals is ~5 MB and up to 26.
  local est
  est=$(while IFS= read -r rel; do
          [[ -f "$WFDB_DIR/$rel" ]] || continue
          awk -v dir="$(dirname "$rel")" '
            NR==1 { bytes = $2 * $4 * 2; next }
            NF && $1 !~ /^#/ { print dir"/"$1, bytes; exit }
          ' "$WFDB_DIR/$rel"
        done < "$manifest" | sort -u -k1,1 | awk '{s+=$2} END {printf "%.0f", s/1048576}')
  log "  pass 2/2: $m data files, roughly ${est} MB"
  if [[ -n "${MAX_WAVEFORM_MB:-}" ]] && (( est > MAX_WAVEFORM_MB )); then
    warn "  ${est} MB exceeds MAX_WAVEFORM_MB=${MAX_WAVEFORM_MB}; skipping samples."
    warn "  Headers are cached, so mimic_waveforms still knows which stays have"
    warn "  monitor data - it will fetch samples on demand instead."
    return 0
  fi
  i=0
  while IFS= read -r rel; do
    [[ -z "$rel" ]] && continue
    i=$((i+1))
    if [[ -f "$WFDB_DIR/$rel" ]]; then
      printf '  [%d/%d] %s (cached)\n' "$i" "$m" "$rel" | tee -a "$LOG"
      continue
    fi
    printf '  [%d/%d] %s\n' "$i" "$m" "$rel" | tee -a "$LOG"
    openget "$WFDB_URL/$rel" "$WFDB_DIR/$(dirname "$rel")" || warn "    failed: $rel"
  done < "$datlist"
  log "  waveform cache: $(du -sh "$WFDB_DIR" 2>/dev/null | cut -f1)"
}

# ---------------------------------------------------------------------------

main() {
  log "log: $LOG"

  if (( CHECK_ACCESS )); then
    check_access
    exit 0
  fi

  local need=7
  (( MINIMAL )) && need=3
  local avail_gb
  avail_gb=$(df -PBG "$DATASETS" 2>/dev/null | awk 'NR==2{gsub("G","",$4); print $4}')
  if [[ -n "$avail_gb" ]] && (( avail_gb < need )); then
    die "need ~${need} GB free, have ${avail_gb} GB"
  fi
  log "free space: $(df -Ph "$DATASETS" | awk 'NR==2{print $4}')"

  stage_mimic3
  stage_fiddle
  stage_benchmark
  stage_wfdb_index
  stage_cohort
  stage_waveforms

  log ""
  log "=== done"
  log "  MIMIC-III : $MIMIC3_DIR"
  log "  FIDDLE    : $FIDDLE_DIR"
  log "  test split: $BENCH_DIR/testset.csv"
  log "  waveforms : $WFDB_DIR"
  log "  cohort    : $COHORT_DIR"
  log ""
  log "next:"
  log "  python tools/convert_mimic_iii_to_parquet.py   # required before any sweep"
  log "  python src/MimicIIIEnums/make_enums.py         # regenerate vocabularies"
}

main "$@"
