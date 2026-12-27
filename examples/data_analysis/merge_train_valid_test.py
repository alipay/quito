#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd


def merge_train_valid_test(data_dir: str, output_dir: str) -> None:
    """Combine the three splits of each minute or hour partition in order."""
    source = Path(data_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    for prefix, unit in (("", "min"), ("hour_", "hour")):
        train_prefix = f"{prefix}train_{unit}_"
        for train in sorted(source.glob(f"{train_prefix}p*.parquet")):
            part = train.stem[len(train_prefix) :]
            valid = source / f"{prefix}valid_{unit}_{part}.parquet"
            test = source / f"{prefix}test_label_{unit}_{part}.parquet"
            print(
                f"processing {train}, part {part}, test name {test.name}, valid name {valid.name}"
            )

            frames = [pd.read_parquet(path) for path in (train, valid, test)]
            full_df = pd.concat(frames, ignore_index=True)
            full_df.to_parquet(output / f"open_{unit}_{part}.parquet")


def main() -> None:
    """Merge partitioned Parquet files from the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir", type=str, default="datasets/parquet_data", help="data directory for full data"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="datasets/full_data",
        help="output data directory for cluster data",
    )
    args = parser.parse_args()

    merge_train_valid_test(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
