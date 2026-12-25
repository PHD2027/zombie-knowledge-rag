from pathlib import Path
import pandas as pd


def compute_zombie_score(p_contra: float, r_graph: float, t_recency: float, cos_sim: float) -> float:
    return round(
        0.45 * p_contra + 0.25 * r_graph + 0.15 * t_recency + 0.15 * cos_sim,
        4,
    )


def test_golden_pairs_reference_valid_chunks() -> None:
    chunks_df = pd.read_csv(Path("data/chunks.csv"))
    pairs_df = pd.read_csv(Path("data/golden_pairs.csv"))

    chunk_ids = set(chunks_df["chunk_id"].astype(str).str.strip())
    assert set(pairs_df["src_chunk_id"].astype(str).str.strip()).issubset(chunk_ids)
    assert set(pairs_df["dst_chunk_id"].astype(str).str.strip()).issubset(chunk_ids)


def test_zombie_score_and_scope_split_semantics() -> None:
    pairs_df = pd.read_csv(Path("data/golden_pairs.csv"))
    required = {"p_contra", "r_graph", "t_recency", "cos_sim", "expected_action"}
    assert required.issubset(pairs_df.columns)

    for _, row in pairs_df.iterrows():
        score = compute_zombie_score(
            float(row["p_contra"]),
            float(row["r_graph"]),
            float(row["t_recency"]),
            float(row["cos_sim"]),
        )
        assert 0.0 <= score <= 1.0
        if row["relation_type"] == "scopes_supersedes":
            assert row["expected_action"] == "Keep (Scope-Split)"
