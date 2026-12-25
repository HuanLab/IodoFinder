"""Validated, portable run configuration; JSON paths resolve beside the config."""
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class RunConfig:
    feature_table: Path
    raw_directory: Path
    model: Path
    output_directory: Path
    mode: str = "N"
    pattern: str = "*.mzML"
    sample_map: Path | None = None
    rt_tolerance: float = 0.2
    mz_tolerance_ppm: float = 10.0
    fragment_tolerance_da: float = 0.01
    annotation_rt_tolerance: float = 0.05
    annotation_mz_tolerance_ppm: float = 20.0

    def __post_init__(self):
        if self.mode not in {"N", "P"}:
            raise ValueError("mode must be N (negative) or P (positive)")
        for name in ("feature_table", "model", "sample_map"):
            value = getattr(self, name)
            if value is not None and not value.is_file():
                raise ValueError(f"{name} does not exist: {value}")
        if not self.raw_directory.is_dir():
            raise ValueError(f"raw_directory does not exist: {self.raw_directory}")
        for item in fields(self):
            if "tolerance" in item.name:
                value = getattr(self, item.name)
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{item.name} must be finite and positive")

    @classmethod
    def from_json(cls, path: Path):
        path = path.resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        for key in ("feature_table", "raw_directory", "model", "output_directory", "sample_map"):
            if data.get(key) is not None:
                data[key] = (path.parent / data[key]).resolve()
        return cls(**data)
