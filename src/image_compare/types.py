from dataclasses import dataclass, field
import numpy as np


@dataclass
class RegionResult:
    region_id: int
    area_px: int
    mean_i_a: float
    mean_ct_a: float
    mean_cp_a: float
    mean_i_b: float
    mean_ct_b: float
    mean_cp_b: float
    std_i_a: float
    std_ct_a: float
    std_cp_a: float
    std_i_b: float
    std_ct_b: float
    std_cp_b: float
    delta_i: float
    delta_ct: float
    delta_cp: float
    delta_total: float
    in_bounds: bool
    color_space: str = "ictcp"

    @property
    def ch_names(self):
        from .ictcp import COLOR_SPACE_NAMES
        return COLOR_SPACE_NAMES.get(self.color_space, ("Ch0", "Ch1", "Ch2"))

    def to_dict(self):
        return {
            "region_id": self.region_id,
            "area_px": self.area_px,
            "mean_i_a": round(self.mean_i_a, 4),
            "mean_ct_a": round(self.mean_ct_a, 4),
            "mean_cp_a": round(self.mean_cp_a, 4),
            "mean_i_b": round(self.mean_i_b, 4),
            "mean_ct_b": round(self.mean_ct_b, 4),
            "mean_cp_b": round(self.mean_cp_b, 4),
            "delta_i": round(self.delta_i, 4),
            "delta_ct": round(self.delta_ct, 4),
            "delta_cp": round(self.delta_cp, 4),
            "delta_total": round(self.delta_total, 4),
            "in_bounds": self.in_bounds,
            "color_space": self.color_space,
        }


@dataclass
class CompareResult:
    inliers: int
    overlap_ratio: float
    regions: list = field(default_factory=list)
