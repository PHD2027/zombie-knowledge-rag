from pathlib import Path
import pandas as pd


def test_chunks_entity_disjoint_across_splits() -> None:
    chunks_df = pd.read_csv(Path("data/chunks.csv"))
    if "split" not in chunks_df.columns or "entity_id" not in chunks_df.columns:
        return

    split_entities = {
        split: set(group["entity_id"].dropna().astype(str).str.strip())
        for split, group in chunks_df.groupby("split")
    }
    splits = list(split_entities.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            overlap = split_entities[splits[i]] & split_entities[splits[j]]
            assert not overlap, f"Entity overlap between {splits[i]} and {splits[j]}: {overlap}"
