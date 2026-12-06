"""Export TalentGuard using the repository's pinned Shinylive browser assets."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

VERSION = "1.0.0"
ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs"
APP = ROOT / "TalentGuard"
ASSET_SHA256 = "7df4d8249fc54439441a8deab4f6ebb346530737bb4c953bb28032241aeeb7b6"
MODEL_SHA256 = {
    "models/attrition_model.joblib": "3c939c400ae160f37e2581595a1f3dfb381cfaff53fba297a5accc6b792da290",
    "models/talentguard_clustering.json": "ea4c0e2c1ef05d2f1d8b35dd19451f41df4793c0fc8614adf288f41a784c8c73",
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def runtime_assets() -> dict[str, bytes]:
    paths = [ASSETS / name for name in (".nojekyll", "chart-layout.js", "index.html", "shinylive-sw.js")]
    for directory in ("edit", "shinylive"):
        paths.extend(path for path in (ASSETS / directory).rglob("*") if path.is_file())
    files = {}
    for path in sorted(paths, key=lambda p: p.relative_to(ASSETS).as_posix()):
        data = path.read_bytes()
        if path.suffix in {".css", ".html", ".js", ".json", ".map", ".txt"}:
            data = data.replace(b"\r\n", b"\n")
        files[path.relative_to(ASSETS).as_posix()] = data
    manifest = "".join(f"{name} {digest(data)}\n" for name, data in files.items())
    if digest(manifest.encode("utf-8")) != ASSET_SHA256:
        raise ValueError("Shinylive assets differ from the validated runtime snapshot.")
    return files


def app_files() -> list[dict]:
    paths = [APP / name for name in ("app.py", "README.md", "data/employee_attrition.csv", *MODEL_SHA256)]
    for directory, patterns in {
        "pages": ("*.py",), "src": ("*.py",), "www": ("*.css", "*.js", "*.svg"),
    }.items():
        for pattern in patterns:
            paths.extend((APP / directory).glob(pattern))

    browser_pins = Path(__file__).with_name("browser-requirements.txt").read_text(encoding="utf-8")
    lock = json.loads((ASSETS / "shinylive/pyodide/pyodide-lock.json").read_text(encoding="utf-8"))
    for line in browser_pins.splitlines():
        if not line or line.startswith("#"):
            continue
        name, version = line.split("==")
        if lock["packages"][name]["version"] != version:
            raise ValueError(f"Browser pin for {name} does not match the bundled runtime.")
    rows = [{"name": "requirements.txt", "type": "text", "content": browser_pins}]
    for path in sorted(paths, key=lambda p: p.relative_to(APP).as_posix()):
        name = path.relative_to(APP).as_posix()
        data = path.read_bytes()
        if path.suffix != ".joblib":
            data = data.replace(b"\r\n", b"\n")
        if name in MODEL_SHA256 and digest(data) != MODEL_SHA256[name]:
            raise ValueError(f"Unexpected checksum for {name}.")
        if path.suffix == ".joblib":
            kind, content = "binary", base64.b64encode(data).decode("ascii")
        else:
            kind, content = "text", data.decode("utf-8-sig")
        rows.append({"name": name, "type": kind, "content": content})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"TalentGuard Shinylive exporter {VERSION}")
    parser.add_argument("destination", type=Path, help="New output directory outside the repository")
    dest = parser.parse_args().destination.resolve()
    if dest.is_relative_to(ROOT) or dest.exists():
        parser.error("Choose a new destination directory outside the repository.")
    assets, rows = runtime_assets(), app_files()
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in assets.items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (dest / "app.json").write_bytes(json.dumps(rows, ensure_ascii=False).encode("utf-8"))
    print(f"Exported TalentGuard to {dest}")


if __name__ == "__main__":
    main()
