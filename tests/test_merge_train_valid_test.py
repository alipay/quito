from pathlib import Path

import pandas as pd
import pytest

from examples.data_analysis.merge_train_valid_test import merge_train_valid_test


@pytest.mark.parametrize("folder", ["release.v2", "series [1]"])
@pytest.mark.parametrize("prefix, unit", [("", "min"), ("hour_", "hour")])
def test_merge_split_paths(tmp_path: Path, folder: str, prefix: str, unit: str) -> None:
    source = tmp_path / folder
    source.mkdir()
    output = tmp_path / "new" / "merged"
    for part in ("p1", "p2"):
        for split in ("train", "valid", "test_label"):
            path = source / f"{prefix}{split}_{unit}_{part}.parquet"
            pd.DataFrame({"part": [part], "split": [split]}).to_parquet(path)

    merge_train_valid_test(str(source), str(output))

    for part in ("p1", "p2"):
        merged = pd.read_parquet(output / f"open_{unit}_{part}.parquet")
        assert merged["part"].tolist() == [part] * 3
        assert merged["split"].tolist() == ["train", "valid", "test_label"]
        assert merged.index.tolist() == [0, 1, 2]
