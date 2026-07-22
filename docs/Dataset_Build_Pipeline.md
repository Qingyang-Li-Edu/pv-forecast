# 数据加工流程：原始数据 → Feature Parquet

本节说明如何把原始 PV 发电日志、天气数据（可选：鱼眼云图）加工为
[Model_Specification_v1.md](Model_Specification_v1.md) §2.1 所要求的 Feature
Parquet，供训练 pipeline（`solar-forecast run-config`）直接消费。

这是一套独立于训练/推理代码的批处理工具（`solar_power_forecast.data`
子包 + 两个新增 CLI 子命令），不修改、不依赖现有的 `pipeline/` 训练逻辑或
`inference/` 在线推理逻辑。加入新数据的方式是：把新的原始数据追加/替换到源
CSV（可以放在外置磁盘上），重新跑一遍构建命令，全量重新生成 Parquet。当前不
支持模型的增量/热启动训练——重训练仍然是用新 Parquet 完整重跑
`run-config`。

## 两种构建器，按 scale 选择

| scale | 命令 `--scale` | 入口函数 | 特点 |
|---|---|---|---|
| `ultra_short` / `single_point` | `ultra_short` | `build_ultra_short_dataset` | CSI 滞后/滚动历史、GMM 软天气标签、**可选**鱼眼云图特征（`sun_region_*`/`cloud_flow_*`），target 为 residual CSI |
| `day_ahead` / `medium_term` / `short_term` | `day_ahead` | `build_day_ahead_dataset` | 发报时刻观测天气（`obs_*_issue_hour`）、历史日统计特征（`R_cs_daily*`、`VI_60min*`）、GMM 软天气标签，target 为 direct CSI |

`day_ahead` / `medium_term` / `short_term` 三个尺度共用同一个构建函数，仅
`time.horizon_minutes`、`split` 等配置不同。

## 用法

```bash
# 1. 拉取历史天气（Open-Meteo archive API）
solar-forecast fetch-weather configs/dataset_build/hangyan_day_ahead.yaml

# 2. 构建 Feature Parquet
solar-forecast build-dataset configs/dataset_build/hangyan_day_ahead.yaml --scale day_ahead
solar-forecast build-dataset configs/dataset_build/hangyan_ultra_short.yaml --scale ultra_short
```

新增新数据：把新的原始 PV/天气 CSV 追加到 `paths.pv_path` / `paths.weather_source_path`
指向的文件（可以是外置磁盘上的路径），重新执行第 2 步即可得到全量重建的新
Parquet。

## 配置文件

配置放在 `configs/dataset_build/`（与训练用的 `configs/*.yaml` 分开目录，避免
同名文件混淆——训练配置和数据构建配置是两类不同的 schema）。核心 section：

- `paths`：原始文件/输出文件路径。可以指向任意本地路径，包括外置磁盘（例如
  `/Volumes/ExtDrive/...`）。
- `site` / `time` / `split` / `clear_sky`：站点坐标、时间范围、切分方式、晴空
  模型参数。
- `image`（仅 `ultra_short`）：鱼眼云图相关参数。`image.enabled: false` 可以
  完全跳过云图特征（例如尚未部署摄像头，或做无图像数据的本地测试）。
- `weather_fetch`：仅 `fetch-weather` 命令使用，指定拉取的时间范围和变量列表。

由 `solar_power_forecast.configs.DatasetBuildConfig.from_yaml()` 加载并做最基本的
必需 section / scale 合法性校验；内部各构建函数直接消费解析出的原始 dict（与
`PipelineConfig.raw` 的设计思路一致），因为 `paths`/`split`/`image` 这些
section 的形状本身就因 scale 而异，强行套用嵌套 dataclass 收益不大。

## 输出 schema 与训练配置的对应关系

构建产物的必需列与 `Model_Specification_v1.md` §2.1 所列一致：
`split`, `issue_time`, `target_time`, `horizon_min`, `target`, `csi_target`,
`csi_issue`, `p_clear_target`, `is_generation_time`。

构建完成后，把 `paths.dataset_path` 填入对应训练配置（如
`configs/hangyan_day_ahead.yaml`）的 `data.path`，即可直接 `solar-forecast
run-config` 训练，训练侧代码零改动。
