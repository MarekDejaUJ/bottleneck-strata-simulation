"""Download the files of the replication archive of the application from Harvard Dataverse
(https://doi.org/10.7910/DVN/3BSS5C, version 1.0, CC0 1.0), check every file against the
MD5 checksum of the repository, unpack the archive and write a manifest with SHA-256
checksums.

Usage:
    python download.py [target folder]        (default: ../raw beside scripts/)

The script needs the Python standard library only.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

SERVER = "https://dataverse.harvard.edu"
DOI = "doi:10.7910/DVN/3BSS5C"
RAW_FILE = "01_data/01_raw/abortion_raw.rda"


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def digest(data: bytes, name: str) -> str:
    return hashlib.new(name, data).hexdigest()


def main() -> None:
    target = (Path(sys.argv[1]) if len(sys.argv) > 1
              else Path(__file__).resolve().parents[1] / "raw")
    target.mkdir(parents=True, exist_ok=True)
    record = json.loads(fetch(f"{SERVER}/api/datasets/:persistentId/?persistentId={DOI}"))
    version = record["data"]["latestVersion"]
    lines = [f"# {DOI}, version {version['versionNumber']}.{version['versionMinorNumber']}"]
    for entry in version["files"]:
        info = entry["dataFile"]
        data = fetch(f"{SERVER}/api/access/datafile/{info['id']}")
        if digest(data, "md5") != info["md5"]:
            raise SystemExit(f"checksum of {info['filename']} differs from the repository")
        (target / info["filename"]).write_bytes(data)
        lines.append(f"{digest(data, 'sha256')}  {info['filename']}  {len(data)} bytes")
        if info["filename"].endswith(".zip"):
            with zipfile.ZipFile(target / info["filename"]) as archive:
                member = next(n for n in archive.namelist() if n.endswith(RAW_FILE))
                raw = archive.read(member)
            (target / Path(RAW_FILE).name).write_bytes(raw)
            lines.append(f"{digest(raw, 'sha256')}  {member}  {len(raw)} bytes")
    (target / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8",
                                            newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
