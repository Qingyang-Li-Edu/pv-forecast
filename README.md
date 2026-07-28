# 天眼云 — 多尺度光伏功率预测

基于 LightGBM 的光伏功率预测系统，覆盖超短期到中期共 5 个时间尺度。

## 预测尺度

| 尺度 | 时域 | 模型架构 | 目标类型 |
|------|------|---------|---------|
| 超短期单点 | 1/2/5/15 min | per_horizon（4 个独立模型） | residual |
| 超短期多点 | 15–240 min | multi_horizon_unified | residual |
| 日前 | 15–1440 min (24h) | single_model | direct_csi |
| 短期 | 15–4320 min (72h) | single_model | direct_csi |
| 中期 | 15–14400 min (240h) | single_model | direct_csi |

## 验证站点

| 站点 | 装机容量 | 时区 |
|------|---------|------|
| 杭研 (Hangyan) | 110.0 kW | Asia/Shanghai |
| 斯坦福 (Stanford) | 30.1 kW | America/Los_Angeles |

## 快速开始

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 标准化原始数据
export RAW_DATA_ROOT=/path/to/raw-data
solar-forecast ingest configs/ingest/hangyan.yaml
solar-forecast ingest configs/ingest/stanford.yaml

# 拉取天气并构建特征数据集
solar-forecast fetch-weather configs/dataset_build/hangyan_day_ahead.yaml
solar-forecast build-dataset configs/dataset_build/hangyan_day_ahead.yaml --scale day_ahead

# 运行单个实验
solar-forecast run-config configs/hangyan_day_ahead.yaml

# 运行全部 10 个实验
solar-forecast multi-run configs/hangyan_single_point.yaml configs/hangyan_ultra_short.yaml configs/hangyan_day_ahead.yaml configs/hangyan_short_term.yaml configs/hangyan_medium_term.yaml configs/stanford_single_point.yaml configs/stanford_ultra_short.yaml configs/stanford_day_ahead.yaml configs/stanford_short_term.yaml configs/stanford_medium_term.yaml
```

## 21 天共同测试集指标

| 实验 | BAF RMSE (kW) | BAF λ (%) |
|------|---------------|-----------|
| hangyan/single_point | 4.907 | 95.54 |
| hangyan/ultra_short | 8.940 | 91.87 |
| hangyan/day_ahead | 18.631 | 83.06 |
| hangyan/short_term | 30.114 | 72.62 |
| hangyan/medium_term | 29.664 | 73.03 |
| stanford/single_point | 0.828 | 97.25 |
| stanford/ultra_short | 1.755 | 94.17 |
| stanford/day_ahead | 2.563 | 91.48 |
| stanford/short_term | 2.801 | 90.69 |
| stanford/medium_term | 2.808 | 90.67 |

BAF 对每个目标时刻选择最近一次可用预测。λ = (1 − RMSE / 装机容量) × 100%，仅在发电时段计算。杭研窗口为 2026-04-20 至 2026-05-10，Stanford 窗口为 2019-10-05 至 2019-10-25。

## 测试

```bash
pytest tests/ -x -q
```

90 个测试，覆盖 unit 与 integration；端到端测试包含离线/在线预测一致性校验。

## 文档

| 文档 | 内容 |
|------|------|
| [数据处理全链路](docs/01_数据处理全链路.md) | Ingest、Enrich、Build、数据契约和流程图 |
| [模型训练与评估](docs/02_模型训练与评估.md) | 预测尺度、三种架构、训练流程、指标和在线推理 |
| [方法有效性分析](docs/03_方法有效性分析.md) | 天气分组、跨站点、基线对比、电网口径和已知边界 |
| [项目复现指南](docs/项目复现指南.md) | 环境搭建、运行步骤、输出结构、常见问题 |
| [算法澄清文档](docs/算法澄清文档.md) | CSI 定义、3 种模型架构、特征工程、训练流程、在线推理接口 |
| [旧数据构建入口](docs/Dataset_Build_Pipeline.md) | 重定向至数据处理全链路 |
