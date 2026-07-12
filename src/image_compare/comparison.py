import cv2
import numpy as np

from .ictcp import rgb_to_ictcp, rgb_to_lab
from .types import RegionResult


def compare_regions(img_a_bgr, img_b_bgr, H_inv, masks, color_mode="ictcp"):
    h_a, w_a = img_a_bgr.shape[:2]
    rgb_a = cv2.cvtColor(img_a_bgr, cv2.COLOR_BGR2RGB)

    rgb_b_warped = cv2.warpPerspective(
        cv2.cvtColor(img_b_bgr, cv2.COLOR_BGR2RGB),
        H_inv, (w_a, h_a), borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    valid = np.ones((h_a, w_a), dtype=np.uint8) * 255
    valid_warped = cv2.warpPerspective(
        valid, H_inv, (w_a, h_a), borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    ) > 0

    convert = rgb_to_ictcp if color_mode == "ictcp" else rgb_to_lab

    results = []
    for i, mask in enumerate(masks):
        region = (mask > 0) & valid_warped
        if region.sum() < 50:
            results.append(RegionResult(
                region_id=i, area_px=int(region.sum()),
                mean_i_a=0, mean_ct_a=0, mean_cp_a=0,
                mean_i_b=0, mean_ct_b=0, mean_cp_b=0,
                std_i_a=0, std_ct_a=0, std_cp_a=0,
                std_i_b=0, std_ct_b=0, std_cp_b=0,
                delta_i=0, delta_ct=0, delta_cp=0, delta_total=0,
                in_bounds=False, color_space=color_mode,
            ))
            continue

        pixels_a = rgb_a[region].astype(np.float64) / 255.0
        pixels_b = rgb_b_warped[region].astype(np.float64) / 255.0

        cs_a = convert(pixels_a)
        cs_b = convert(pixels_b)

        mean_a = cs_a.mean(axis=0)
        mean_b = cs_b.mean(axis=0)
        std_a = cs_a.std(axis=0)
        std_b = cs_b.std(axis=0)
        delta = mean_a - mean_b

        results.append(RegionResult(
            region_id=i,
            area_px=int(region.sum()),
            mean_i_a=float(mean_a[0]), mean_ct_a=float(mean_a[1]), mean_cp_a=float(mean_a[2]),
            mean_i_b=float(mean_b[0]), mean_ct_b=float(mean_b[1]), mean_cp_b=float(mean_b[2]),
            std_i_a=float(std_a[0]), std_ct_a=float(std_a[1]), std_cp_a=float(std_a[2]),
            std_i_b=float(std_b[0]), std_ct_b=float(std_b[1]), std_cp_b=float(std_b[2]),
            delta_i=float(delta[0]), delta_ct=float(delta[1]), delta_cp=float(delta[2]),
            delta_total=float(np.sqrt((delta ** 2).sum())),
            in_bounds=True, color_space=color_mode,
        ))

    return results
