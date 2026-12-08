"""Download the open-access data the quick demo needs (no credentials, ~20 MB).

    python scripts/get_demo_data.py                 # into ./demo_data
    python scripts/get_demo_data.py --dest DIR

Downloads:
  - MIMIC-IV Clinical Database Demo v2.2 (open access, PhysioNet), only the six hosp tables
    this project reads: https://physionet.org/content/mimic-iv-demo/2.2/
  - AHRQ HCUP CCSR for ICD-10-CM diagnoses, v2026.1 (public):
    https://hcup-us.ahrq.gov/toolssoftware/ccsr/ccs_refined.jsp
and writes configs/paths.demo.yaml pointing at them (work outputs go to DEST/work).

Uses only the Python standard library. Files that already exist are kept. If a download is
blocked on your network, download the same files in a browser into the folders printed below
and rerun this script: it will find them and only write the config.
"""

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

DEMO_URL = "https://physionet.org/files/mimic-iv-demo/2.2/"
TABLES = ["admissions", "patients", "diagnoses_icd", "d_labitems", "labevents", "prescriptions"]
CCSR_VERSION = "v2026-1"
CCSR_URL = f"https://hcup-us.ahrq.gov/toolssoftware/ccsr/DXCCSR-{CCSR_VERSION}.zip"


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"   have {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"   downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "structural-fairness-gnn demo"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def verify(hosp: Path) -> None:
    """Check the tables against PhysioNet's SHA256SUMS.txt when it can be fetched."""
    sums = hosp.parent / "SHA256SUMS.txt"
    try:
        fetch(DEMO_URL + "SHA256SUMS.txt", sums)
    except Exception as e:                       # checksums are a bonus, not a requirement
        print(f"   (could not fetch checksums: {e}; skipping verification)")
        return
    expected = {}
    for line in sums.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            expected[parts[1]] = parts[0]
    for t in TABLES:
        want = expected.get(f"hosp/{t}.csv.gz")
        if want is None:
            continue
        got = hashlib.sha256((hosp / f"{t}.csv.gz").read_bytes()).hexdigest()
        if got != want:
            sys.exit(f"Checksum mismatch for {t}.csv.gz: delete it and rerun.")
    print("   checksums OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default="demo_data")
    ap.add_argument("--config", default="configs/paths.demo.yaml")
    args = ap.parse_args()
    dest = Path(args.dest).resolve()
    hosp = dest / "mimic-iv-demo" / "2.2" / "hosp"
    ref = dest / "ref"
    ccsr_csv = ref / f"DXCCSR-{CCSR_VERSION}" / f"DXCCSR_{CCSR_VERSION}.csv"

    print(f"MIMIC-IV Demo tables -> {hosp}")
    for t in TABLES:
        fetch(f"{DEMO_URL}hosp/{t}.csv.gz", hosp / f"{t}.csv.gz")
    verify(hosp)

    print(f"CCSR mapping -> {ccsr_csv.parent}")
    if not ccsr_csv.exists():
        z = ref / f"DXCCSR-{CCSR_VERSION}.zip"
        fetch(CCSR_URL, z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(ccsr_csv.parent)
        if not ccsr_csv.exists():                # zip layout differs: find the csv
            found = sorted(ccsr_csv.parent.rglob("DXCCSR*.csv"))
            if not found:
                sys.exit(f"No DXCCSR csv inside {z}")
            ccsr_csv = found[0]
    print(f"   {ccsr_csv}")

    cfg = Path(args.config)
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(f"# Written by scripts/get_demo_data.py (open-access demo data only)\n"
                   f"mimic_dir: {hosp}\nmimic_demo_dir: {hosp}\n"
                   f"work_dir: {dest / 'work'}\nccsr_file: {ccsr_csv}\n")
    print(f"Wrote {cfg}")


if __name__ == "__main__":
    main()
