# 天眼云 — 多尺度光伏功率预测

基于 LightGBM 的光伏功率预测系统，覆盖单点到中期共 5 个时间尺度。

## 预测尺度

| 尺度 | 时域 | 模型架构 | 特征维度 | 目标类型 |
|------|------|---------|---------|---------|
| 单点 | 1/2/5/15 min | per_horizon（4 个独立模型） | 61 | residual |
| 超短期 | 15 min – 4 h | multi_horizon_unified | 84 | residual |
| 日前 | 24 h | single_model | 35 | direct_csi |
| 短期 | 96 h (384 点) | single_model | 35 | direct_csi |
| 中期 | 256 h (1024 点) | single_model | 35 | direct_csi |

## 验证站点

| 站点 | 装机容量 | 时区 |
|------|---------|------|
| 杭研 (Hangyan) | 110.0 kW | Asia/Shanghai |
| 斯坦福 (Stanford) | 30.1 kW | America/Los_Angeles |

## 数据与模型

大文件不在本仓库内（GitHub 单文件上限 2GB，本项目最大数据文件 6.3GB），托管在 HuggingFace：

| 内容 | 大小 | 位置 |
|------|------|------|
| `data/` — 原始数据 + 特征 CSV | ~11 GB | HuggingFace Dataset 仓库 |
| 模型权重、`prediction_records.*`、`forecast.parquet` | ~250 MB | HuggingFace Model 仓库 |

```bash
pip install "huggingface_hub[cli]"
hf auth login

# 下载数据集到 data/
hf download <HF_USER>/tianyancloud-solar-data --repo-type dataset --local-dir data/

# 下载模型到 outputs/candidates/20260730_retrain_v2/
hf download <HF_USER>/tianyancloud-solar-models --local-dir outputs/candidates/20260730_retrain_v2/
```

首次上传（或数据更新后重新上传）用：

```bash
HF_USER=<你的HF用户名> ./scripts/upload_to_huggingface.sh
```

仓库内保留的是代码、配置、文档、评估指标与 HTML 报告——不下载大文件也能读懂全部结论。

## 快速开始

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 标准化原始数据
export RAW_DATA_ROOT=/path/to/raw-data
solar-forecast ingest configs/ingest/hangyan.yaml
solar-forecast ingest configs/ingest/stanford.yaml

# 天气与 NWP 数据获取
solar-forecast fetch-weather configs/build/hangyan_day_ahead.yaml
solar-forecast fetch-nwp configs/build/hangyan_day_ahead.yaml
solar-forecast build-dataset configs/build/hangyan_day_ahead.yaml

# 单站单尺度训练
solar-forecast run-config configs/hangyan_day_ahead.yaml

# 两站 10 包全量训练
solar-forecast multi-run configs/hangyan_single_point.yaml configs/hangyan_ultra_short.yaml configs/hangyan_day_ahead.yaml configs/hangyan_short_term.yaml configs/hangyan_medium_term.yaml configs/stanford_single_point.yaml configs/stanford_ultra_short.yaml configs/stanford_day_ahead.yaml configs/stanford_short_term.yaml configs/stanford_medium_term.yaml

# 生成 HTML 候选报告
solar-forecast generate-report <run_id>
```

## 共同测试集指标

五尺度使用同一组测试集目标时刻进行横向比较，λ = (1 − RMSE / 装机容量) × 100%，仅在发电时段计算。

**杭研** · 110.0 kW · 测试窗口 2026-04-20 — 2026-05-10 · 1,073 个发电样本

| 尺度 | RMSE (kW) | 准确率 λ (%) |
|------|-----------|-------------|
| 单点 | 5.15 | 95.32 |
| 超短期 | 10.67 | 90.30 |
| 日前 | 12.68 | 88.47 |
| 短期 | 12.56 | 88.58 |
| 中期 | 12.85 | 88.32 |

**Stanford** · 30.1 kW · 测试窗口 2019-10-05 — 2019-10-25 · 907 个发电样本

| 尺度 | RMSE (kW) | 准确率 λ (%) |
|------|-----------|-------------|
| 单点 | 1.06 | 96.48 |
| 超短期 | 1.89 | 93.74 |
| 日前 | 2.33 | 92.27 |
| 短期 | 2.14 | 92.90 |
| 中期 | 2.15 | 92.87 |

## 测试

```bash
pytest tests/
```

## 文档

| 文档 | 内容 |
|------|------|
| [交接文档](docs/交接文档.md) | 项目概述、目录结构、复现步骤、设计决策 |
| [算法澄清文档](docs/算法澄清文档.md) | CSI 定义、模型架构、特征工程、在线推理 |
| [重训规格](docs/spec/) | 数据源、测试窗口、防泄露规则 |
