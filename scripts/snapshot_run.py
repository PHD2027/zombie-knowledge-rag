from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def count_rows(path: Path) -> int | None:
    if path.suffix.lower() != ".csv" or not path.exists() or path.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(path)
        return int(len(df.dropna(how="all")))
    except Exception:
        return None


def collect_files(directory: Path, label: str, dest_dir: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    if not directory.exists():
        return records
    dest_dir.mkdir(parents=True, exist_ok=True)
    for file_path in sorted(directory.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.name.startswith("run_"):
            continue
        rel = file_path.relative_to(directory)
        target = dest_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file_path, target)
        records[str(rel).replace("\\", "/")] = {
            "bytes": file_path.stat().st_size,
            "rows": count_rows(file_path),
            "sha256": sha256_file(file_path),
            "snapshot_path": f"{label}/{str(rel).replace(chr(92), '/')}",
        }
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture immutable run snapshot and manifest.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    run_dir = Path(args.runs_dir) / f"run_{args.run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    inputs_meta = collect_files(Path(args.data_dir), "inputs", run_dir / "inputs")
    outputs_meta = collect_files(Path(args.outputs_dir), "outputs", run_dir / "outputs")

    manifest = {
        "run_id": args.run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": inputs_meta,
        "outputs": outputs_meta,
    }

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Snapshot captured at: {run_dir}")


if __name__ == "__main__":
    main()
