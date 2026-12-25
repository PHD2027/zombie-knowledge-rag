from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def compute_score_s(
    p_contra: float,
    r_graph: float,
    t_recency: float,
    cos_sim: float,
) -> float:
    score = (
        0.45 * p_contra
        + 0.25 * r_graph
        + 0.15 * t_recency
        + 0.15 * cos_sim
    )
    return round(float(np.clip(score, 0.0, 1.0)), 4)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic benchmark dataset and CI seed outputs."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--n-entities", type=int, default=12)
    parser.add_argument("--pairs-per-entity", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.outputs_dir.mkdir(parents=True, exist_ok=True)

    splits = ["train", "val", "test"]
    actions_cycle = ["Deprecate", "Keep (Scope-Split)", "Needs Review"]

    chunk_rows: list[dict] = []
    pair_rows: list[dict] = []
    triage_rows: list[dict] = []

    pair_counter = 1

    for e_idx in range(args.n_entities):
        entity_id = f"ENT_{e_idx + 1:03d}"
        split = splits[e_idx % len(splits)]

        for k in range(args.pairs_per_entity):
            pair_id = f"P{pair_counter:03d}"
            pair_counter += 1

            src_id = f"CHK_{entity_id}_OLD_{k + 1}"
            dst_id = f"CHK_{entity_id}_NEW_{k + 1}"
            action = actions_cycle[(e_idx + k) % len(actions_cycle)]

            if action == "Deprecate":
                p_contra = float(rng.uniform(0.75, 0.96))
                r_graph = float(rng.uniform(0.65, 0.95))
                t_recency = float(rng.uniform(0.60, 0.90))
                cos_sim = float(rng.uniform(0.55, 0.85))
                supersedes = src_id
                scope_note = "global replacement"
            elif action == "Keep (Scope-Split)":
                p_contra = float(rng.uniform(0.20, 0.45))
                r_graph = float(rng.uniform(0.30, 0.60))
                t_recency = float(rng.uniform(0.45, 0.80))
                cos_sim = float(rng.uniform(0.65, 0.90))
                supersedes = ""
                scope_note = "scoped to regional/period slice"
            else:
                p_contra = float(rng.uniform(0.45, 0.72))
                r_graph = float(rng.uniform(0.35, 0.75))
                t_recency = float(rng.uniform(0.35, 0.75))
                cos_sim = float(rng.uniform(0.50, 0.82))
                supersedes = ""
                scope_note = "borderline threshold case"

            score_s = compute_score_s(p_contra, r_graph, t_recency, cos_sim)

            chunk_rows.append(
                {
                    "chunk_id": src_id,
                    "entity_id": entity_id,
                    "split": split,
                    "version": "v1",
                    "valid_from": "2023-01-01",
                    "valid_to": "2025-12-31" if action == "Deprecate" else "",
                    "supersedes_chunk_id": "",
                    "synthetic_seed": True,
                    "text": f"[{entity_id}] Baseline policy statement ({k + 1}) for synthetic RAG evaluation.",
                }
            )
            chunk_rows.append(
                {
                    "chunk_id": dst_id,
                    "entity_id": entity_id,
                    "split": split,
                    "version": "v2",
                    "valid_from": "2026-01-01",
                    "valid_to": "",
                    "supersedes_chunk_id": supersedes,
                    "synthetic_seed": True,
                    "text": f"[{entity_id}] Updated statement ({k + 1}) with {scope_note}.",
                }
            )

            pair_rows.append(
                {
                    "pair_id": pair_id,
                    "entity_id": entity_id,
                    "split": split,
                    "src_chunk_id": src_id,
                    "dst_chunk_id": dst_id,
                    "gold_action": action,
                    "p_contra": round(p_contra, 4),
                    "r_graph": round(r_graph, 4),
                    "t_recency": round(t_recency, 4),
                    "cos_sim": round(cos_sim, 4),
                    "synthetic_seed": True,
                }
            )

            triage_rows.append(
                {
                    "pair_id": pair_id,
                    "entity_id": entity_id,
                    "split": split,
                    "action": action,
                    "score_s": score_s,
                    "synthetic_seed": True,
                    "notes": f"Synthetic benchmark seed ({scope_note})",
                }
            )

    chunks_df = pd.DataFrame(chunk_rows).drop_duplicates(subset=["chunk_id"])
    pairs_df = pd.DataFrame(pair_rows)
    triage_df = pd.DataFrame(triage_rows)

    chunks_df.to_csv(args.data_dir / "chunks.csv", index=False)
    pairs_df.to_csv(args.data_dir / "golden_pairs.csv", index=False)
    triage_df.to_csv(args.outputs_dir / "triage_queue.csv", index=False)

    ablation_df = pd.DataFrame(
        [
            {"variant": "full_hybrid", "p_contra_w": 0.45, "r_graph_w": 0.25, "t_recency_w": 0.15, "cos_w": 0.15, "f1": 0.88, "synthetic_seed": True},
            {"variant": "no_graph", "p_contra_w": 0.60, "r_graph_w": 0.00, "t_recency_w": 0.20, "cos_w": 0.20, "f1": 0.81, "synthetic_seed": True},
            {"variant": "no_nli", "p_contra_w": 0.00, "r_graph_w": 0.45, "t_recency_w": 0.25, "cos_w": 0.30, "f1": 0.74, "synthetic_seed": True},
        ]
    )
    ablation_df.to_csv(args.outputs_dir / "ablation_results.csv", index=False)

    agreement_stats = {
        "annotator_pair": ["label_a", "label_b"],
        "cohen_kappa": 0.81,
        "percent_agreement": 0.91,
        "n_pairs_evaluated": int(len(pairs_df)),
        "n_entities": int(args.n_entities),
        "entity_disjoint_splits": True,
        "synthetic_seed": True,
    }
    (args.outputs_dir / "agreement_stats.json").write_text(
        json.dumps(agreement_stats, indent=2),
        encoding="utf-8",
    )

    print(
        f"Generated synthetic benchmark: {len(chunks_df)} chunks, "
        f"{len(pairs_df)} pairs across {args.n_entities} disjoint entities."
    )


if __name__ == "__main__":
    main()
