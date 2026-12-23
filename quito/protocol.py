"""Validation of the QuitoBench panel evaluation protocol."""

from pathlib import Path


def check_benchmark_protocol(data_config):
    """Reject nonstandard panel settings unless explicitly opted out."""
    if data_config.allow_nonstandard_protocol:
        return
    files = {Path(ds.file_name).name for ds in data_config.ds_config_dict.values()}
    v1 = bool(files & {"open_min_data.parquet", "open_hour_data.parquet"})
    v2 = bool(files & {"panel_v2_min.parquet", "panel_v2_hour.parquet"})
    if v1 and v2:
        raise ValueError("Cannot mix v1 and v2 benchmark files")
    if not (v1 or v2):
        return
    allowed = {
        "global_test_point": {"2023-08-20 00:00:00" if v2 else "2023-07-28 00:00:00"},
        "global_valid_point": {"2023-07-28 00:00:00" if v2 else None},
        "seq_len": {96, 576, 1024},
        "forecast_horizon": {48, 288, 512},
        "features": {"M", "S"},
    }
    for field, values in allowed.items():
        value = getattr(data_config, field)
        if value not in values:
            raise ValueError(f"Nonstandard benchmark protocol: {field}={value!r}; expected {values}")
