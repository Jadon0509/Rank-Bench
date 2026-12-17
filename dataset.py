"""Fetch only pinned input files. Check the local cache on every run."""
import hashlib
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/lorainemg/information-retrieval-system/c87a743f47bd7f59174fca2835b34c26aa5a1028/resources/corpus/cran/"
DIGESTS = {
    "cran.all.1400": "b234544b6ceccd131520df4a3cb6d42aee6576eb577933d047e722bbfe7b0b09",
    "cran.qry": "99578ceb88941ef89c14faf7c63c23776a376d8fba319b990f01d0c601d8b03f",
    "cranqrel": "92e54b58dac0b980152178f350d892fae66c8a239b8a11715b835fb8d2f6bc0e",
}


def dataset(root=Path("data")):
    root.mkdir(exist_ok=True)
    for name, expected in DIGESTS.items():
        path = root / name
        if path.exists():
            data = path.read_bytes()
        else:
            with urllib.request.urlopen(BASE + name, timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}. Remove {path} to download again.")
        if not path.exists():
            path.write_bytes(data)
    return root
