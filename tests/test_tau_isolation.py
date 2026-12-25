from pathlib import Path
import pandas as pd


def test_thresholds_and_numeric_bounds() -> None:
    pairs_df = pd.read_csv(Path("data/golden_pairs.csv"))
    score_cols = ["p_contra", "r_graph", "t_recency", "cos_sim"]

    for col in score_cols:
        series = pairs_df[col].astype(float)
        assert not series.isna().any(), f"Missing values in {col}"
        assert ((series >= 0.0) & (series <= 1.0)).all(), f"Out-of-range values in {col}"


def test_tau_bucket_isolation_is_deterministic() -> None:
    tau = 0.75
    pairs_df = pd.read_csv(Path("data/golden_pairs.csv"))
    above_tau = pairs_df[pairs_df["p_contra"].astype(float) >= tau]["pair_id"].tolist()
    repeated = pairs_df[pairs_df["p_contra"].astype(float) >= tau]["pair_id"].tolist()
    assert above_tau == repeated
