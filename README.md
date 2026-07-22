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

# 运行单个实验
solar-forecast run-config configs/hangyan_day_ahead.yaml

# 运行全部 10 个实验
solar-forecast multi-run configs/hangyan_single_point.yaml configs/hangyan_ultra_short.yaml configs/hangyan_day_ahead.yaml configs/hangyan_short_term.yaml configs/hangyan_medium_term.yaml configs/stanford_single_point.yaml configs/stanford_ultra_short.yaml configs/stanford_day_ahead.yaml configs/stanford_short_term.yaml configs/stanford_medium_term.yaml
```

## 预期指标

| 实验 | RMSE (kW) | λ (%) |
|------|-----------|-------|
| hangyan/single_point | 7.12 | 93.53 |
| hangyan/ultra_short | 12.63 | 88.51 |
| hangyan/day_ahead | 18.63 | 83.06 |
| hangyan/short_term | 33.50 | 69.55 |
| hangyan/medium_term | 31.26 | 71.58 |
| stanford/single_point | 1.33 | 95.59 |
| stanford/ultra_short | 2.07 | 93.12 |
| stanford/day_ahead | 2.51 | 91.68 |
| stanford/short_term | 2.83 | 90.61 |
| stanford/medium_term | 3.01 | 90.00 |

λ = (1 − RMSE / 装机容量) × 100%，仅在发电时段计算。

## 测试

```bash
pytest tests/ -x -q
```

122 个测试，含 10 个端到端 pipeline 测试（离线/在线预测一致性校验）。

## 文档

| 文档 | 内容 |
|------|------|
| [项目复现指南](docs/项目复现指南.md) | 环境搭建、运行步骤、输出结构、常见问题 |
| [算法澄清文档](docs/算法澄清文档.md) | CSI 定义、3 种模型架构、特征工程、训练流程、在线推理接口 |
| [代码修改计划](docs/代码修改计划.md) | 架构重构记录（BaseForecastModel ABC、模型注册表、数据契约） |
| [数据构建流程](docs/Dataset_Build_Pipeline.md) | 从原始数据到特征 Parquet 的加工流程 |
