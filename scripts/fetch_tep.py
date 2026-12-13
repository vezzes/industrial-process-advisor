"""Download the Tennessee Eastman Process benchmark files (Braatz group, UIUC) into data/tep/.

The data is NOT stored in this repository. It is fetched from a public GitHub mirror of the original files
(https://github.com/camaramm/tennessee-eastman-profBraatz, licence: University of Illinois, redistribution allowed
with notice). Original files: http://brahms.scs.uiuc.edu (Large Scale Systems Research Laboratory).

Citations (required by the licence):
  J.J. Downs and E.F. Vogel, "A plant-wide industrial process control problem", Computers & Chemical Engineering 17:245-255 (1993).
  L.H. Chiang, E.L. Russell, R.D. Braatz, "Fault Detection and Diagnosis in Industrial Systems", Springer (2001).

Usage: python scripts/fetch_tep.py            # downloads 44 small files (~18 MB), verifies them against scripts/tep_sha256.txt
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PINNED = Path(__file__).resolve().parent / "tep_sha256.txt"   # recorded from the mirror files used for the published results
OUT = ROOT / "data" / "tep"
BASE = "https://raw.githubusercontent.com/camaramm/tennessee-eastman-profBraatz/master"
FILES = ["d00.dat", "d00_te.dat"] + [f"d{k:02d}{suffix}.dat" for k in range(1, 22) for suffix in ("", "_te")] + ["LICENSE", "readme.txt"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dst = OUT / name
        if dst.exists() and dst.stat().st_size > 0:
            continue
        print("downloading", name, flush=True)
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=60) as r:
            dst.write_bytes(r.read())
    pinned = dict(line.split()[::-1] for line in PINNED.read_text().splitlines() if line.strip())
    bad = [n for n in FILES if pinned.get(n) != sha256(OUT / n)]
    if bad:
        print("CHECKSUM MISMATCH (the files differ from those used for the published results):", bad)
        return 1
    print("all", len(FILES), "files match the pinned checksums")
    return 0


if __name__ == "__main__":
    sys.exit(main())
