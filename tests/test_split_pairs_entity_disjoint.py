from pathlib import Path
import pandas as pd


def test_golden_pairs_entity_disjoint_across_splits() -> None:
    pairs_df = pd.read_csv(Path("data/golden_pairs.csv"))
    assert {"entity_id", "split"}.issubset(pairs_df.columns)

    split_entities = {
        split: set(group["entity_id"].dropna().astype(str).str.strip())
        for split, group in pairs_df.groupby("split")
    }
    splits = list(split_entities.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            overlap = split_entities[splits[i]] & split_entities[splits[j]]
            assert not overlap, f"Pair entity overlap between {splits[i]} and {splits[j]}: {overlap}"
