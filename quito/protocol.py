"""Validation of the QuitoBench panel evaluation protocol."""

from pathlib import Path


def check_benchmark_protocol(data_config):
    """Reject nonstandard panel settings unless explicitly opted out."""
    if data_config.allow_nonstandard_protocol:
        return
    if not any(Path(ds.file_name).name in {"open_min_data.parquet", "open_hour_data.parquet"}
               for ds in data_config.ds_config_dict.values()):
        return
    allowed = {
        "global_test_point": {"2023-07-28 00:00:00"},
        "seq_len": {96, 576, 1024},
        "forecast_horizon": {48, 288, 512},
        "features": {"M", "S"},
    }
    for field, values in allowed.items():
        value = getattr(data_config, field)
        if value not in values:
            raise ValueError(f"Nonstandard benchmark protocol: {field}={value!r}; expected {values}")
