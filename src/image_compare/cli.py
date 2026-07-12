import os
import json
import sys
from pathlib import Path

_src = Path(__file__).resolve().parent.parent.parent
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

import cv2
import typer
from matplotlib import pyplot as plt

from image_compare.registration import find_homography, compute_overlap
from image_compare.segmentation import segment_image
from image_compare.comparison import compare_regions
from image_compare.ictcp import detect_color_space
from image_compare.visualize import build_figures, build_report

app = typer.Typer(help="区域化图像颜色亮度对比工具")


def _resize(img, max_dim):
    h, w = img.shape[:2]
    if max_dim <= 0 or max(h, w) <= max_dim:
        return img, 1.0
    scale = max_dim / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA), scale


@app.command()
def compare(
    img_a: Path = typer.Argument(..., help="参考图片路径"),
    img_b: Path = typer.Argument(..., help="待比较图片路径"),
    match_method: str = typer.Option("sift", "--match", "-m", help="特征匹配方法: sift 或 lightglue"),
    sam_model: str = typer.Option("sam_b.pt", "--sam-model", help="SAM 模型变体"),
    max_regions: int = typer.Option(50, "--max-regions", help="最大分割区域数"),
    max_size: int = typer.Option(1280, "--max-size", help="处理最大边长(px), 0=原始"),
    output: Path = typer.Option("./output", "--output", "-o", help="输出目录"),
):
    os.makedirs(output, exist_ok=True)

    a = cv2.imread(str(img_a))
    b = cv2.imread(str(img_b))
    if a is None:
        typer.echo(f"无法加载图片 A: {img_a}", err=True)
        raise typer.Exit(1)
    if b is None:
        typer.echo(f"无法加载图片 B: {img_b}", err=True)
        raise typer.Exit(1)

    color_mode = detect_color_space(a, str(img_a))
    color_label = "ICtCp" if color_mode == "ictcp" else "LAB"
    typer.echo(f"检测色彩空间: {color_label}")

    a_resized, sa = _resize(a, max_size)
    b_resized, sb = _resize(b, max_size)
    if max_size > 0:
        typer.echo(f"原始尺寸: A={a.shape[1]}×{a.shape[0]}, B={b.shape[1]}×{b.shape[0]}")
        typer.echo(f"处理后尺寸: A={a_resized.shape[1]}×{a_resized.shape[0]}, B={b_resized.shape[1]}×{b_resized.shape[0]}")

    typer.echo(f"特征匹配（{match_method}）与图像对齐...")
    H, inliers = find_homography(a_resized, b_resized, method=match_method)
    if H is None:
        typer.echo(f"图像对齐失败（内点数: {inliers}）", err=True)
        raise typer.Exit(1)

    mask_a, _, H_inv = compute_overlap(
        a_resized.shape[0], a_resized.shape[1],
        b_resized.shape[0], b_resized.shape[1],
        H,
    )
    overlap = mask_a.sum() / (a_resized.shape[0] * a_resized.shape[1])
    typer.echo(f"  内点数: {inliers}, 重叠率: {overlap:.1%}")

    typer.echo("SAM 分割中...")
    masks = segment_image(a_resized, sam_model, max_regions)
    typer.echo(f"  区域数: {len(masks)}")

    typer.echo(f"区域对比中（{color_label}色彩空间）...")
    results = compare_regions(a_resized, b_resized, H_inv, masks, color_mode=color_mode)

    typer.echo("生成可视化...")
    rgb_a = cv2.cvtColor(a_resized, cv2.COLOR_BGR2RGB)
    figs = build_figures(rgb_a, masks, results)
    for key, fig in figs.items():
        fig.savefig(str(output / f"{key}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    report = build_report(results)
    (output / "report.txt").write_text(report, encoding="utf-8")

    data = [r.to_dict() for r in results]
    data.insert(0, {"inliers": inliers, "overlap_ratio": round(overlap, 4)})
    (output / "results.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    typer.echo(f"完成！结果保存在: {output}")
    typer.echo(report)


@app.command()
def app_serve(
    port: int = typer.Option(8501, "--port", "-p", help="Streamlit 端口"),
):
    """启动 Streamlit Web 界面。"""
    import subprocess
    app_path = Path(__file__).parent / "app.py"
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", str(app_path),
        "--server.port", str(port),
    ])


if __name__ == "__main__":
    app()
