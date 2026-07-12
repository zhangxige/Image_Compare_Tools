import base64
import io
import json
import os
import sys
from pathlib import Path

_src = Path(__file__).resolve().parent.parent.parent
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from image_compare.registration import find_homography, compute_overlap
from image_compare.segmentation import segment_image
from image_compare.comparison import compare_regions
from image_compare.ictcp import detect_color_space, COLOR_SPACE_NAMES
from image_compare.visualize import build_figures, build_report

st.set_page_config(page_title="Image Compare — 区域化颜色亮度对比", page_icon="🎯", layout="wide")

_LOGO_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 100" width="400" height="100">
  <defs>
    <linearGradient id="g1" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#4A90D9"/>
      <stop offset="100%" stop-color="#67B8F7"/>
    </linearGradient>
    <linearGradient id="g2" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#5BA0E8"/>
      <stop offset="100%" stop-color="#3A7BD5"/>
    </linearGradient>
  </defs>
  <!-- Image frame A -->
  <rect x="8" y="12" width="52" height="52" rx="6" fill="none" stroke="url(#g1)" stroke-width="3" opacity="0.7"/>
  <rect x="14" y="18" width="40" height="40" rx="4" fill="url(#g2)" opacity="0.08"/>
  <!-- Mountain-like shape in A -->
  <polyline points="18,52 30,30 38,40 48,26 54,52" fill="none" stroke="url(#g1)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" opacity="0.6"/>
  <!-- Sun circle in A -->
  <circle cx="44" cy="26" r="5" fill="none" stroke="url(#g1)" stroke-width="2" opacity="0.5"/>

  <!-- Image frame B (slightly shifted) -->
  <rect x="44" y="30" width="52" height="52" rx="6" fill="none" stroke="#E8796B" stroke-width="3" opacity="0.7"/>
  <rect x="50" y="36" width="40" height="40" rx="4" fill="#E8796B" opacity="0.06"/>
  <!-- Shape in B -->
  <polyline points="54,70 66,48 74,58 84,44 90,70" fill="none" stroke="#E8796B" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" opacity="0.6"/>
  <!-- Sun circle in B -->
  <circle cx="80" cy="44" r="5" fill="none" stroke="#E8796B" stroke-width="2" opacity="0.5"/>

  <!-- Overlap indicator -->
  <line x1="46" y1="62" x2="50" y2="68" stroke="#E8796B" stroke-width="2" stroke-linecap="round" opacity="0.6"/>

  <!-- Feature matching dots -->
  <circle cx="32" cy="28" r="2.5" fill="#4A90D9" opacity="0.8"/>
  <circle cx="36" cy="36" r="2.5" fill="#4A90D9" opacity="0.8"/>
  <circle cx="62" cy="46" r="2.5" fill="#E8796B" opacity="0.8"/>
  <circle cx="66" cy="54" r="2.5" fill="#E8796B" opacity="0.8"/>
  <!-- Connection lines -->
  <line x1="34" y1="28" x2="61" y2="46" stroke="#999" stroke-width="1" stroke-dasharray="3,3" opacity="0.4"/>
  <line x1="38" y1="36" x2="65" y2="54" stroke="#999" stroke-width="1" stroke-dasharray="3,3" opacity="0.4"/>

  <!-- Color spectrum bar -->
  <defs>
    <linearGradient id="spec" x1="0" y1="0" x2="1" y2="0" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="100" y2="0">
      <stop offset="0%" stop-color="#3498db"/>
      <stop offset="25%" stop-color="#2ecc71"/>
      <stop offset="50%" stop-color="#f1c40f"/>
      <stop offset="75%" stop-color="#e67e22"/>
      <stop offset="100%" stop-color="#e74c3c"/>
    </linearGradient>
  </defs>
  <rect x="108" y="36" width="100" height="10" rx="5" fill="url(#spec)" opacity="0.7"/>
  <text x="108" y="60" font-family="Arial, sans-serif" font-size="10" fill="#888" font-weight="500">ΔI ΔCt ΔCp</text>

  <!-- Title text -->
  <text x="108" y="82" font-family="Arial, Helvetica, sans-serif" font-size="22" font-weight="700" fill="#1A1A2E">Image Compare</text>
  <text x="230" y="82" font-family="Arial, Helvetica, sans-serif" font-size="13" font-weight="400" fill="#888" dy="-2">区域化颜色亮度对比</text>
</svg>
"""


def _inject_css():
    st.markdown("""
<style>
/* Card containers */
div.card {
    background: #fff;
    border-radius: 12px;
    padding: 20px 24px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.07);
    margin-bottom: 16px;
    border: 1px solid #f0f0f0;
}

/* Metric cards */
div.metric-card {
    background: #fff;
    border-radius: 12px;
    padding: 18px 16px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.07);
    text-align: center;
    border: 1px solid #f0f0f0;
    transition: transform 0.15s, box-shadow 0.15s;
}
div.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 14px rgba(0,0,0,0.1);
}
div.metric-card .label {
    font-size: 13px;
    color: #888;
    margin-bottom: 4px;
}
div.metric-card .value {
    font-size: 26px;
    font-weight: 700;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #F4F7FC 0%, #FAFBFF 100%);
}
[data-testid="stSidebar"] .stExpander {
    background: #fff;
    border-radius: 10px;
    border: 1px solid #eef0f4;
    margin-bottom: 8px;
}

/* Progress bar */
div.stProgress > div > div > div {
    background: linear-gradient(90deg, #4A90D9, #67B8F7) !important;
    border-radius: 4px;
}

/* Tabs */
div.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: #f5f7fa;
    border-radius: 10px;
    padding: 4px;
}
div.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 6px 18px;
    font-size: 14px;
}
div.stTabs [aria-selected="true"] {
    background: #fff;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08);
}

/* Buttons */
div.stButton > button {
    border-radius: 8px;
    font-weight: 600;
    transition: all 0.15s;
    height: 44px;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid #eef0f4;
}

/* Info/Error boxes */
div.stAlert {
    border-radius: 10px;
    border-left-width: 4px;
}

/* Comparison slider wrapper */
div.cmp-wrapper {
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 2px 12px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)


def _delta_color(value, threshold_low=0.05, threshold_high=0.15):
    if value < threshold_low:
        return "#28a745"
    if value < threshold_high:
        return "#e67e22"
    return "#dc3545"


def _metric_card(label, value, color="#1A1A2E"):
    st.markdown(f"""
<div class="metric-card">
    <div class="label">{label}</div>
    <div class="value" style="color:{color};">{value}</div>
</div>
""", unsafe_allow_html=True)


def _comparison_slider(img_a_rgb, img_b_rgb, height=480):
    _, buf_a = cv2.imencode(".jpg", cv2.cvtColor(img_a_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    _, buf_b = cv2.imencode(".jpg", cv2.cvtColor(img_b_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    b64_a = base64.b64encode(buf_a).decode()
    b64_b = base64.b64encode(buf_b).decode()
    h_slider = min(height, int(img_a_rgb.shape[0] * 560 / img_a_rgb.shape[1])) if img_a_rgb.shape[1] > 0 else height
    html = f"""
<div id="cmp-wrap" style="border-radius:12px;overflow:hidden;box-shadow:0 2px 12px rgba(0,0,0,0.08);position:relative;width:100%;height:{h_slider}px;user-select:none;background:#000;">
  <img src="data:image/jpeg;base64,{b64_b}" style="position:absolute;top:0;left:0;width:100%;height:100%;object-fit:contain;">
  <div id="cmp-overlay" style="position:absolute;top:0;left:0;width:50%;height:100%;overflow:hidden;">
    <img src="data:image/jpeg;base64,{b64_a}" style="position:absolute;top:0;left:0;width:100%;height:100%;object-fit:contain;">
  </div>
  <div id="cmp-handle" style="position:absolute;top:50%;left:50%;width:44px;height:44px;border-radius:50%;background:rgba(255,255,255,0.95);box-shadow:0 2px 10px rgba(0,0,0,0.3);cursor:ew-resize;transform:translate(-50%,-50%);display:flex;align-items:center;justify-content:center;z-index:2;border:2px solid #fff;">
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#555" stroke-width="2.5" stroke-linecap="round"><path d="M8 3l-6 9 6 9"/><path d="M16 3l6 9-6 9"/></svg>
  </div>
  <div id="cmp-line" style="position:absolute;top:0;left:50%;width:3px;height:100%;background:rgba(255,255,255,0.85);transform:translateX(-1.5px);z-index:1;"></div>
  <div style="position:absolute;bottom:12px;left:12px;background:rgba(0,0,0,0.55);color:#fff;padding:4px 12px;border-radius:6px;font-size:12px;z-index:3;">图片 A</div>
  <div style="position:absolute;bottom:12px;right:12px;background:rgba(0,0,0,0.55);color:#fff;padding:4px 12px;border-radius:6px;font-size:12px;z-index:3;">图片 B</div>
</div>
<script>
(function(){{
  var w = document.getElementById('cmp-wrap');
  if (!w) return;
  var o = document.getElementById('cmp-overlay');
  var h = document.getElementById('cmp-handle');
  var l = document.getElementById('cmp-line');
  if (!o || !h || !l) return;
  var d = false;
  function m(c){{
    var r = w.getBoundingClientRect();
    var p = Math.max(0, Math.min(100, (c - r.left) / r.width * 100));
    o.style.width = p + '%';
    h.style.left = p + '%';
    l.style.left = p + '%';
  }}
  h.onmousedown = function(e){{d=true;e.preventDefault();}};
  document.onmousemove = function(e){{if(d)m(e.clientX);}};
  document.onmouseup = function(){{d=false;}};
  w.ontouchstart = function(e){{d=true;m(e.touches[0].clientX);}};
  document.ontouchmove = function(e){{if(d)m(e.touches[0].clientX);}};
  document.ontouchend = function(){{d=false;}};
}})();
</script>
"""
    st.iframe(src=html, height=h_slider + 20)

SAM_MODELS = ["sam_b.pt", "sam_l.pt"]

QUALITY_PRESETS = {
    "极速 (≤768px)": 768,
    "快速 (≤1280px)": 1280,
    "标准 (≤1920px)": 1920,
    "原始分辨率": 0,
}


def load_image_from_bytes(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def load_image_from_path(path):
    if not os.path.isfile(path):
        return None
    return cv2.imread(path)


def resize_for_processing(img, max_dim):
    h, w = img.shape[:2]
    if max_dim <= 0 or max(h, w) <= max_dim:
        return img, 1.0
    scale = max_dim / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA), scale


@st.cache_resource
def _load_sam_model(model_name):
    from ultralytics import SAM
    return SAM(model_name)


def _check_cuda():
    try:
        return torch.cuda.is_available() and torch.zeros(1).cuda().is_cuda
    except Exception:
        return False


_inject_css()

# ---------- sidebar ----------
with st.sidebar:
    st.markdown(_LOGO_SVG, unsafe_allow_html=True)
    st.caption("基于 SAM 分割的色彩空间区域化图像对比")

    img_a_bgr_orig = None
    img_b_bgr_orig = None
    img_a_name = ""
    img_b_name = ""

    with st.expander("📷 图片上传", expanded=True):
        input_mode = st.radio("输入方式", ["文件上传", "本地路径"], horizontal=True, label_visibility="collapsed")

        if input_mode == "文件上传":
            fa = st.file_uploader("图片 A（参考，较宽 FOV 优先）", type=["png", "jpg", "jpeg", "tif", "bmp"])
            fb = st.file_uploader("图片 B（待比较）", type=["png", "jpg", "jpeg", "tif", "bmp"])
            if fa and fb:
                img_a_bgr_orig = load_image_from_bytes(fa.read())
                img_b_bgr_orig = load_image_from_bytes(fb.read())
                img_a_name = fa.name
                img_b_name = fb.name
        else:
            pa = st.text_input("图片 A 路径", "", placeholder=r"/path/to/image_a.jpg")
            pb = st.text_input("图片 B 路径", "", placeholder=r"/path/to/image_b.jpg")
            if pa:
                img_a_bgr_orig = load_image_from_path(pa)
                img_a_name = Path(pa).name
            if pb:
                img_b_bgr_orig = load_image_from_path(pb)
                img_b_name = Path(pb).name

    with st.expander("⚙️ 模型参数", expanded=False):
        match_method = st.selectbox("特征匹配", ["sift", "lightglue"], index=0,
                                    help="sift=传统方法，lightglue=深度学习匹配（需 GPU，精度更高）")
        sam_model = st.selectbox("SAM 模型", SAM_MODELS, index=0,
                                 help="b=base(轻量), l=large(精度高，需更多显存)")
        max_regions = st.slider("最大区域数", 5, 200, 50)

    with st.expander("🎛️ 处理设置", expanded=False):
        quality_label = st.selectbox("处理速度", list(QUALITY_PRESETS.keys()), index=1)
        max_dim = QUALITY_PRESETS[quality_label]
        _cuda = _check_cuda()
        if _cuda:
            st.caption("✅ GPU 就绪")
        else:
            st.caption("⚠️ CPU 模式（未检测到 CUDA）")

    run_disabled = img_a_bgr_orig is None or img_b_bgr_orig is None
    run_btn = st.button("🚀 开始对比", type="primary", width="stretch", disabled=run_disabled)

# ---------- main ----------
if not run_btn or img_a_bgr_orig is None or img_b_bgr_orig is None:
    col_logo, col_msg = st.columns([2, 3])
    with col_logo:
        st.markdown(f'<div style="display:flex;justify-content:center;align-items:center;height:200px;">{_LOGO_SVG}</div>',
                    unsafe_allow_html=True)
    with col_msg:
        st.markdown(
            "<div style='display:flex;flex-direction:column;justify-content:center;height:200px;'>"
            "<h3 style='margin-bottom:8px;'>欢迎使用 Image Compare</h3>"
            "<p style='color:#666;font-size:15px;'>请从左侧边栏上传两张图片后点击「开始对比」</p>"
            "<ul style='color:#888;font-size:13px;margin-top:12px;line-height:1.8;'>"
            "<li>两张图片应包含相同场景，允许不同的视角和分辨率</li>"
            "<li>支持 JPG / PNG / TIFF / BMP 格式</li>"
            "<li>自动检测 HDR / SDR 并选择最佳色彩空间</li>"
            "<li>可选 SIFT 或 LightGlue（深度学习）特征匹配</li>"
            "</ul></div>",
            unsafe_allow_html=True,
        )
    st.stop()

# ---------- color space detection ----------
color_mode = detect_color_space(img_a_bgr_orig, img_a_name)
cs_ch0, cs_ch1, cs_ch2, cs_name = COLOR_SPACE_NAMES.get(color_mode, ("?", "?", "?", "?"))

# ---------- pipeline ----------
h_orig, w_orig = img_a_bgr_orig.shape[:2]
h_b_orig, w_b_orig = img_b_bgr_orig.shape[:2]

with st.sidebar:
    st.caption(f"原始尺寸  A: {w_orig}×{h_orig}   B: {w_b_orig}×{h_b_orig}")

# downscale for processing
if max_dim > 0:
    img_a, scale_a = resize_for_processing(img_a_bgr_orig, max_dim)
    img_b, scale_b = resize_for_processing(img_b_bgr_orig, max_dim)
    with st.sidebar:
        wa, ha = img_a.shape[1], img_a.shape[0]
        wb, hb = img_b.shape[1], img_b.shape[0]
        st.caption(f"处理尺寸  A: {wa}×{ha}   B: {wb}×{hb}")
else:
    img_a, scale_a = img_a_bgr_orig, 1.0
    img_b, scale_b = img_b_bgr_orig, 1.0

st.markdown('<div class="card">', unsafe_allow_html=True)
status_bar = st.progress(0, "初始化...")
status_text = st.empty()
st.markdown('</div>', unsafe_allow_html=True)
err_placeholder = st.empty()

try:
    # ----- step 1: registration -----
    status_text.text("步骤 1/4: 特征匹配与图像对齐...")
    H, inliers = find_homography(img_a, img_b, method=match_method)
    if H is None:
        err_placeholder.error(f"图像对齐失败 — 匹配内点不足 ({inliers})。请确保两张图有足够重叠内容。")
        st.stop()

    h_a, w_a = img_a.shape[:2]
    h_b, w_b = img_b.shape[:2]
    mask_a, mask_b, H_inv = compute_overlap(h_a, w_a, h_b, w_b, H)
    overlap_ratio = float(mask_a.sum()) / (h_a * w_a)
    status_bar.progress(25)

    # ----- step 2: segmentation -----
    status_text.text(f"步骤 2/4: SAM 分割 ({sam_model})...")
    if not _check_cuda():
        st.sidebar.warning("CPU 推理中（速度较慢）")

    # load model once (cached)
    model = _load_sam_model(sam_model)
    masks = segment_image(img_a, model=model, max_regions=max_regions)

    if not masks:
        err_placeholder.error("SAM 未生成有效分割区域，请尝试其他模型或调低区域数。")
        st.stop()
    status_bar.progress(50)

    # ----- step 3: comparison -----
    status_text.text(f"步骤 3/4: {cs_name} 色彩空间对比...")
    results = compare_regions(img_a, img_b, H_inv, masks, color_mode=color_mode)
    status_bar.progress(75)

    # ----- step 4: visualize -----
    status_text.text("步骤 4/4: 生成可视化报告...")
    rgb_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB)
    figs = build_figures(rgb_a, masks, results)
    report = build_report(results)
    status_bar.progress(100)
    status_text.text("")

    # ---------- results ----------
    valid_res = [r for r in results if r.in_bounds]
    avg_delta = float(np.mean([r.delta_total for r in valid_res])) if valid_res else 0
    if valid_res:
        avg_delta_i = float(np.mean([r.delta_i for r in valid_res]))
        avg_delta_ct = float(np.mean([r.delta_ct for r in valid_res]))
        avg_delta_cp = float(np.mean([r.delta_cp for r in valid_res]))
    else:
        avg_delta_i = avg_delta_ct = avg_delta_cp = 0

    cs_label = cs_name if color_mode == "ictcp" else "LAB"
    st.markdown('<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px;">', unsafe_allow_html=True)
    _metric_card("特征内点", inliers)
    _metric_card("重叠率", f"{overlap_ratio:.1%}")
    _metric_card("分割区域", len(masks))
    _metric_card(f"平均 Δ ({cs_label})", f"{avg_delta:.4f}", _delta_color(avg_delta))
    st.markdown('</div>', unsafe_allow_html=True)

    tabs = st.tabs(["📷 概览", "🎨 分割", "🌡️ 热力图", "📊 数据", "📋 报告"])

    with tabs[0]:
        with st.container():
            st.subheader("📸 图片对比浏览")
            rgb_a_orig = cv2.cvtColor(img_a_bgr_orig, cv2.COLOR_BGR2RGB)
            rgb_b_orig = cv2.cvtColor(img_b_bgr_orig, cv2.COLOR_BGR2RGB)
            _comparison_slider(rgb_a_orig, rgb_b_orig, height=500)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📋 对比概要")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**原始尺寸**  A: {w_orig}×{h_orig}  B: {w_b_orig}×{h_b_orig}")
            st.markdown(f"**处理尺寸**  A: {w_a}×{h_a}  B: {w_b}×{h_b}（{quality_label}）")
            st.markdown(f"**特征匹配**  {match_method}（内点: {inliers}）")
        with col2:
            st.markdown(f"**空间重叠率**  {overlap_ratio:.1%}")
            st.markdown(f"**SAM 分割区域**  {len(masks)}（有效 {len(valid_res)}）")
            st.markdown(f"**{cs_name} 综合差异**  {avg_delta:.4f}")
        st.markdown('<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-top:12px;">', unsafe_allow_html=True)
        _metric_card(f"Δ{cs_ch0}（亮度）", f"{avg_delta_i:+.4f}", _delta_color(abs(avg_delta_i)))
        _metric_card(f"Δ{cs_ch1}（色温）", f"{avg_delta_ct:+.4f}", _delta_color(abs(avg_delta_ct)))
        _metric_card(f"Δ{cs_ch2}（色度）", f"{avg_delta_cp:+.4f}", _delta_color(abs(avg_delta_cp)))
        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with tabs[1]:
        st.subheader("SAM 区域分割（参考图 A）")
        if "segmentation" in figs:
            st.pyplot(figs["segmentation"])

    with tabs[2]:
        st.subheader(f"亮度差异（Δ{cs_ch0}）")
        if "delta_i" in figs:
            st.pyplot(figs["delta_i"])
        cols = st.columns(2)
        with cols[0]:
            st.subheader(f"色温差异（Δ{cs_ch1}）")
            if "delta_ct" in figs:
                st.pyplot(figs["delta_ct"])
        with cols[1]:
            st.subheader(f"色度差异（Δ{cs_ch2}）")
            if "delta_cp" in figs:
                st.pyplot(figs["delta_cp"])
        st.subheader("综合差异")
        if "delta_total" in figs:
            st.pyplot(figs["delta_total"])
    plt.close("all")

    with tabs[3]:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("区域对比明细")
        df = pd.DataFrame([r.to_dict() for r in results])
        st.dataframe(df, width="stretch", hide_index=True)
        csv_buf = io.BytesIO()
        df.to_csv(csv_buf, index=False)
        st.download_button("⬇ 下载 CSV", csv_buf.getvalue(), "image_compare_results.csv", "text/csv", width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)

    with tabs[4]:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("📋 对比报告")
        st.text(report)
        json_str = json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2)
        col_json, _ = st.columns([1, 3])
        with col_json:
            st.download_button("⬇ 下载 JSON", json_str, "image_compare_results.json", "application/json", width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)

except Exception as e:
    err_placeholder.error(f"处理出错: {e}")
    st.exception(e)
