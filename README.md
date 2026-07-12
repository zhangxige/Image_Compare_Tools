# Image Compare

<div align="center">
  <img src="docs/logo.svg" alt="Image Compare" width="480">
</div>

基于 SAM 分割的色彩空间图像颜色/亮度分区域对比工具。给定两张拍摄内容相同但 FOV 和分辨率有差异的图片，自动对齐、分割、逐区域对比颜色和亮度差异。

系统自动检测 HDR/SDR：HDR 图像（EXR/HDR/PFM、float32、uint16）使用 ICtCp（ITU-R BT.2124），SDR 图像（8-bit）使用 CIELAB。

## 功能

- **双模式特征匹配** — SIFT（快速传统方法）或 **LightGlue + SuperPoint**（深度学习，对视角变化更鲁棒）
- **SAM 区域分割** — 用 Meta SAM 模型对参考图做语义分割，支持 `sam_b` / `sam_l` 两种模型
- **自动色彩空间选择** — HDR（EXR/HDR/PFM/float32/uint16）→ ICtCp；SDR（8-bit）→ CIELAB
- **逐区域差异量化** — 对每个分割区域计算 ΔI/ΔL\*, ΔCt/Δa\*, ΔCp/Δb\*, Δtotal 四项差异指标
- **可视化热力图** — 亮度/色温/色度/综合差异四张热力图叠加在参考图上
- **数据导出** — CSV / JSON / 文本报告 / PNG 图片
- **卡片化 UI** — 差异值颜色映射、拖拽图片对比滑块、侧边栏分组折叠
- **双入口** — Typer CLI + Streamlit Web UI

## 快速开始

### 安装依赖

推荐使用 `uv`（本项目自带 `uv.lock`）：

```bash
cd image-compare
uv sync
```

或用 pip 直接安装：

```bash
pip install -e .
```

首次运行时会自动下载 SAM 模型权重（~360 MB for sam_b.pt）及 LightGlue 权重（~50 MB）。

### CLI 使用

```bash
# 基本用法（自动缩小到 1280px，SIFT 匹配）
uv run image-compare compare ref.jpg comp.jpg

# 使用 LightGlue 深度学习匹配
uv run image-compare compare ref.jpg comp.jpg --match lightglue

# 指定输出目录和参数
uv run image-compare compare ref.jpg comp.jpg \
  --match lightglue \
  --sam-model sam_b.pt \
  --max-regions 50 \
  --max-size 1280 \
  --output ./result

# 启动 Web 界面
uv run image-compare app-serve --port 8501
```

### Web UI 使用

```bash
uv run streamlit run src/image_compare/app.py
```

打开浏览器访问 `http://localhost:8501`，在侧边栏上传或输入两张图片路径，选择参数后点击"开始对比"。

**侧边栏参数：**
- 📷 **图片上传** — 支持文件上传或本地路径输入（JPG / PNG / TIFF / BMP）
- ⚙️ **模型参数** — 特征匹配方式（SIFT / LightGlue）、SAM 模型（sam_b / sam_l）、最大区域数
- 🎛️ **处理设置** — 4 档速度（极速≤768px / 快速≤1280px / 标准≤1920px / 原始分辨率）+ GPU 状态

**结果标签页：**
- 📷 **概览** — 拖拽滑块对比原图 + 差异指标彩色卡片
- 🎨 **分割** — SAM 区域分割可视化的参考图
- 🌡️ **热力图** — 四张差异热力图叠加在参考图上
- 📊 **数据** — 可排序数据表，支持 CSV 下载
- 📋 **报告** — 文本报告，支持 JSON 下载

## 输出说明

### CLI 输出目录

```
output/
├── report.txt          # 文本报告（汇总 + 逐区域差异）
├── results.json        # JSON 数据（机器可读）
├── segmentation.png    # SAM 分割区域图
├── delta_i.png         # 亮度差异热力图
├── delta_ct.png        # 色温差异热力图
├── delta_cp.png        # 色度差异热力图
└── delta_total.png     # 综合差异热力图
```

### Web UI 标签页

| 标签 | 内容 |
|------|------|
| 📷 概览 | 拖拽滑块对比 A/B 图 + 概要 + 色彩空间通道差异卡片 |
| 🎨 分割 | 参考图的 SAM 区域分割结果 |
| 🌡️ 热力图 | ΔI(ΔL\*) / ΔCt(Δa\*) / ΔCp(Δb\*) / Δtotal 四张热力图 |
| 📊 数据 | 逐区域差异数据表（可排序、下载 CSV） |
| 📋 报告 | 文本报告（可下载 JSON） |

### 差异指标

色彩空间自动检测，指标名称随色彩空间变化：

| 色彩空间 | 亮度 | 色温 | 色度 | 综合 |
|----------|------|------|------|------|
| ICtCp (HDR) | ΔI | ΔCt | ΔCp | Δtotal |
| CIELAB (SDR) | ΔL\* | Δa\* | Δb\* | Δtotal |

每个分割区域输出：

| 指标 | 含义 |
|------|------|
| Δ亮度 | 亮度通道均值差（I 或 L\*）|
| Δ色温 | 色温通道均值差（Ct 或 a\*）|
| Δ色度 | 色度通道均值差（Cp 或 b\*）|
| Δtotal | 综合差异 = √(Δch0² + Δch1² + Δch2²) |
| in_bounds | 该区域是否在两张图重叠范围内 |

## 架构

```
src/image_compare/
├── cli.py            # Typer CLI 入口
├── app.py            # Streamlit Web UI（卡片化布局、拖拽滑块、差异颜色映射）
├── registration.py   # SIFT + FLANN + RANSAC / LightGlue + SuperPoint 单应性估计
├── segmentation.py   # SAM 模型包装（ultralytics）
├── ictcp.py          # sRGB→ICtCp (BT.2124) + rgb_to_lab + HDR 检测
├── comparison.py     # H_inv 对齐 → 区域像素提取 → [ICtCp|LAB] 统计量
├── visualize.py      # Matplotlib 热力图 + 文本报告
└── types.py          # RegionResult 数据类（含 color_space 字段）
```

### 处理流程

```
加载原图
  │
  ├─ 0. HDR 检测 → ICtCp (HDR) / CIELAB (SDR)
  │
  ├─ [可选] 按质量模式缩小处理分辨率
  │
  ├─ 1. 特征匹配（SIFT+FLANN+RANSAC 或 LightGlue+SuperPoint）→ 单应性 H
  │
  ├─ 2. 计算重叠区域（mask_a, mask_b）
  │
  ├─ 3. SAM 分割参考图 → N 个二进制掩码
  │
  ├─ 4. H_inv 将图像 B warp 到 A 坐标系
  │
  ├─ 5. 对每个掩码提取 A/B 对应像素 → RGB → [ICtCp|LAB] → 统计量
  │
  └─ 6. 生成热力图 + 文本报告
```

## 注意事项

- **配准要求**：两张图必须有足够的特征点重叠（≥4 个内点），否则报错。LightGlue 对视角变化和弱纹理场景更鲁棒
- **LightGlue 首次运行**：自动下载 SuperPoint（~5MB）和 LightGlue（~44MB）权重至 `~/.cache/torch/hub/`
- **显存**：`sam_l.pt` 约需 2.5 GB VRAM，CPU 或无 GPU 环境建议用 `sam_b.pt`
- **首次安装**：torch + ultralytics 下载量较大，请耐心等待
- **WSL2 用户**：自动复用 Windows 字体内置的中文字体用于图表渲染
- **大图处理**：建议用"快速"或"极速"模式，4K 图可提速 5-10 倍
- **UI 美化**：`.streamlit/config.toml` 配置主题色，卡片化布局、差异值颜色映射（绿/橙/红）、图片拖拽对比滑块

## 依赖

| 包 | 用途 |
|----|------|
| opencv-python-headless | 图像 I/O、SIFT、图像变形 |
| torch | SAM + LightGlue 推理 |
| ultralytics | SAM 模型（自动下载权重）|
| lightglue | SuperPoint + LightGlue 特征匹配 |
| numpy | 数值计算 |
| matplotlib | 热力图渲染 |
| typer | CLI 交互 |
| streamlit | Web UI |
| pillow | 图像格式支持 |

## 许可证

MIT
