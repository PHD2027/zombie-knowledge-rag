from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Markdown summary for pipeline outputs.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    outputs_dir = Path(args.outputs_dir)
    out_md = Path(args.out_md)

    lines = ["# Zombie Knowledge Run Summary", ""]

    chunks_path = data_dir / "chunks.csv"
    pairs_path = data_dir / "golden_pairs.csv"
    if chunks_path.exists():
        lines.append(f"- Chunks rows: {len(pd.read_csv(chunks_path))}")
    if pairs_path.exists():
        lines.append(f"- Golden pairs rows: {len(pd.read_csv(pairs_path))}")

    for csv_name in ("triage_queue.csv", "ablation_results.csv"):
        p = outputs_dir / csv_name
        if p.exists():
            lines.append(f"- `{csv_name}` rows: {len(pd.read_csv(p))}")

    stats_path = outputs_dir / "agreement_stats.json"
    if stats_path.exists():
        try:
            data = json.loads(stats_path.read_text(encoding="utf-8"))
            lines.append(f"- `agreement_stats.json` keys: {len(data) if isinstance(data, dict) else 'non-dict'}")
        except Exception as exc:
            lines.append(f"- `agreement_stats.json` parse error: {exc}")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summary written to: {out_md}")


if __name__ == "__main__":
    main()
