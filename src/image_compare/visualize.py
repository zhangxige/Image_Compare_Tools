import io
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

from .types import RegionResult

# ---------- CJK font setup ----------
_cjk_dirs = [
    Path("/mnt/c/Windows/Fonts"),
]
_cjk_keywords = ["yahei", "jhenghei", "simsun", "simhei", "dengxian",
                 "noto.*cjk", "noto.*sc", "wqy", "wenquanyi", "fang",
                 "kai", "song", "hei", "ming", "yuan"]
for _d in _cjk_dirs:
    if _d.is_dir():
        for _f in _d.iterdir():
            name = _f.name.lower()
            if _f.suffix.lower() in (".ttf", ".ttc", ".otf") and \
               any(__kw in name for __kw in _cjk_keywords):
                try:
                    fm.fontManager.addfont(str(_f))
                except Exception:
                    pass

_cjk_names = [
    "Microsoft YaHei", "Microsoft JhengHei", "SimSun", "SimHei",
    "DengXian", "Noto Sans CJK SC", "Noto Sans SC",
    "WenQuanYi Zen Hei", "WenQuanYi Micro Hei",
]
for _name in _cjk_names:
    if any(f.name == _name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = _name
        break

plt.rcParams["axes.unicode_minus"] = False


def _region_value_image(h, w, masks, results, key, valid_only=True):
    img = np.full((h, w), np.nan, dtype=np.float32)
    for r, m in zip(results, masks):
        if valid_only and not r.in_bounds:
            continue
        val = getattr(r, key)
        img[(m > 0)] = val
    return img


def _cs_labels(results):
    if results:
        ch0, ch1, ch2, _ = results[0].ch_names
    else:
        ch0, ch1, ch2 = "Ch0", "Ch1", "Ch2"
    return ch0, ch1, ch2


def build_report(results):
    valid = [r for r in results if r.in_bounds]
    if not valid:
        return "无有效区域可比较。"
    deltas = np.array([r.delta_total for r in valid])
    ch0, ch1, ch2 = _cs_labels(results)
    lines = [
        "=" * 60,
        "  图像对比报告",
        "=" * 60,
        f"有效区域: {len(valid)} / {len(results)}",
        f"平均综合差异: {deltas.mean():.4f}",
        f"最大综合差异: {deltas.max():.4f}",
        f"最小综合差异: {deltas.min():.4f}",
        "",
        f"--- Delta {ch0} (亮度) ---",
        f"  均值: {np.mean([r.delta_i for r in valid]):.4f}",
        f"  范围: [{min(r.delta_i for r in valid):.4f}, {max(r.delta_i for r in valid):.4f}]",
        "",
        f"--- Delta {ch1} (色温) ---",
        f"  均值: {np.mean([r.delta_ct for r in valid]):.4f}",
        f"  范围: [{min(r.delta_ct for r in valid):.4f}, {max(r.delta_ct for r in valid):.4f}]",
        "",
        f"--- Delta {ch2} (色度) ---",
        f"  均值: {np.mean([r.delta_cp for r in valid]):.4f}",
        f"  范围: [{min(r.delta_cp for r in valid):.4f}, {max(r.delta_cp for r in valid):.4f}]",
        "",
        "--- 区域详情 ---",
    ]
    for r in results:
        if r.in_bounds:
            lines.append(
                f"  #{r.region_id:3d}  area={r.area_px:6d}  "
                f"Δ{ch0}={r.delta_i:+.4f}  Δ{ch1}={r.delta_ct:+.4f}  Δ{ch2}={r.delta_cp:+.4f}  "
                f"total={r.delta_total:.4f}"
            )
        else:
            lines.append(f"  #{r.region_id:3d}  out of bounds")
    lines.append("=" * 60)
    return "\n".join(lines)


def build_figures(rgb_a, masks, results):
    h, w = rgb_a.shape[:2]
    valid = [r for r in results if r.in_bounds]
    ch0, ch1, ch2 = _cs_labels(results)
    figs = {}

    for key, title, cmap in [
        ("delta_i", f"亮度差异 (Δ{ch0})", "RdYlBu_r"),
        ("delta_ct", f"色温差异 (Δ{ch1})", "RdYlBu_r"),
        ("delta_cp", f"色度差异 (Δ{ch2})", "RdYlBu_r"),
        ("delta_total", "综合差异", "hot"),
    ]:
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(rgb_a)
        val_img = _region_value_image(h, w, masks, results, key)
        if valid:
            vals = [getattr(r, key) for r in valid]
            if key == "delta_total":
                vmax = max(vals) or 1
                vmin = 0
            else:
                vmax = max(abs(v) for v in vals) or 1
                vmin = -vmax
            overlay = ax.imshow(val_img, cmap=cmap, alpha=0.55, vmin=vmin, vmax=vmax)
            plt.colorbar(overlay, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=14)
        ax.axis("off")
        fig.tight_layout()
        figs[key] = fig

    fig_seg, ax_seg = plt.subplots(figsize=(12, 8))
    ax_seg.imshow(rgb_a)
    seg_overlay = np.zeros((h, w, 4), dtype=np.float32)
    colors = plt.cm.tab20(np.linspace(0, 1, min(len(masks), 20)))
    for i, m in enumerate(masks):
        c = colors[i % 20, :3]
        seg_overlay[m > 0] = (*c, 0.35)
    ax_seg.imshow(seg_overlay)
    ax_seg.set_title("SAM 分割区域", fontsize=14)
    ax_seg.axis("off")
    fig_seg.tight_layout()
    figs["segmentation"] = fig_seg

    return figs


def fig_to_bytes(fig, dpi=80):
    if fig is None:
        return None
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return buf
