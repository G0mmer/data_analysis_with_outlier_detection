"""Pobierz trzy publiczne zbiory ODDS, bez modyfikowania ich wartości."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
CATALOG = {
    "cardio": {
        "page": "https://shebuti.com/cardiotocogrpahy-dataset/",
        "url": "https://www.dropbox.com/scl/fi/a1v7m3p1kbcnte1/cardio.mat?rlkey=84oboq7oqussys4iqi2b3kgv2&dl=1",
        "shape": (1831, 21), "outliers": 176,
        "description": "ODDS: normalne kardiotokogramy vs patologiczne; klasa suspect pominięta.",
    },
    "musk": {
        "page": "https://shebuti.com/musk-dataset/",
        "url": "https://www.dropbox.com/scl/fi/o9nk6gv7pgeouop/musk.mat?rlkey=cjp9trvd1sulnt5u1apg2j46p&dl=1",
        "shape": (3062, 166), "outliers": 97,
        "description": "ODDS: non-musk j146, j147, 252 jako norma; musk 213 i 211 jako anomalie.",
    },
    "satimage-2": {
        "page": "https://shebuti.com/satimage-2-dataset/",
        "url": "https://www.dropbox.com/scl/fi/s4uymhnzj1ec1hu/satimage-2.mat?rlkey=f40h6so1cy2njmvz3nuu57vhy&dl=1",
        "shape": (5803, 36), "outliers": 71,
        "description": "ODDS: połączone źródłowe train/test; klasa 2 ograniczona do 71 anomalii, reszta to norma.",
    },
}


def validate_mat(path: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    data = loadmat(path)
    X = np.asarray(data["X"], dtype=float)
    y = np.asarray(data["y"]).reshape(-1)
    spec = CATALOG[name]
    if X.shape != spec["shape"] or len(y) != len(X):
        raise ValueError(f"Nieoczekiwane wymiary {name}: {X.shape}, y={y.shape}")
    if set(np.unique(y)) != {0, 1} or int(y.sum()) != spec["outliers"]:
        raise ValueError(f"Nieoczekiwane etykiety/liczba anomalii w {name}")
    return X, y.astype(int)


def main() -> None:
    folder = ROOT / "data/raw/odds"
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder / "sources.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest = {}
    for name, spec in CATALOG.items():
        path = folder / f"{name}.mat"
        if not path.exists():
            request = Request(spec["url"], headers={"User-Agent": "DAWOD-EDA/1.0"})
            with urlopen(request, timeout=90) as response:
                payload = response.read()
            temporary = path.with_suffix(".download.mat")
            temporary.write_bytes(payload)
            validate_mat(temporary, name)
            temporary.replace(path)
        X, y = validate_mat(path, name)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if name in previous and previous[name]["sha256"] != digest:
            raise ValueError(f"Zmieniła się suma kontrolna {path}; sprawdź pochodzenie pliku.")
        manifest[name] = {**spec, "path": path.relative_to(ROOT).as_posix(), "sha256": digest,
                          "label_mapping": {"0": "inlier", "1": "outlier"}}
        print(f"{name}: X={X.shape}, anomalie={y.sum()}, SHA256={digest}")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
