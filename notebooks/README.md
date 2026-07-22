# Notebooks

本项目的手动验证与复现入口。所有 notebook 仅依赖 `solar_power_forecast.*` 模块。

## 文件说明

- `01_run_all_pipelines.ipynb`：全量 Pipeline 重跑。对 2 站点 × 5 尺度 = 10 个实验执行完整的 训练→预测→评估 流程，验证输出文件完整性。
- `02_online_offline_parity.ipynb`：特征一致性验证（Feature Parity）。从原始数据重建特征，与离线 pipeline 产出的 parquet 对比，验证特征计算逻辑一致性。依赖外部磁盘上的原始数据，不可用时按站点/尺度 SKIP。在线/离线预测值一致性（Prediction Parity）已内置到 `pytest`，见 `tests/pipeline/pipeline_helpers.py::_check_prediction_parity`，无需在此重复验证。
- `03_reproduce_report_metrics.ipynb`：报告指标复现。Part A 从已有 forecast parquet 重算并汇总 BAF、MHA、horizon_table；Part B / Part C 验证相关 metrics JSON 可复现。不需要重新训练。两个站点的测试集天数一致，均为 21 天：杭研 `2026-04-20 ~ 2026-05-10`，Stanford `2019-10-05 ~ 2019-10-25`。

## 执行顺序建议

1. **先跑 03**（最轻量，不需要训练，重算报告指标并验证已有 metrics JSON 可复现）
2. **再跑 02**（特征一致性，需要外部磁盘原始数据，SKIP 是正常结果）
3. **最后跑 01**（需要跑 10 个完整 pipeline，耗时最长）

## 运行方式

从项目根目录启动 Jupyter：

```bash
cd /path/to/project
PYTHONPATH=src jupyter notebook notebooks/
```

训练数据集位于 `SOLAR_DATA_ROOT` 环境变量指向的目录，默认使用项目内
`data/`。所有尺度都按站点归档在 `data/hangyan/features/` 和
`data/stanford/features/`；`common_window` 只表示测试集切分口径，不单独作为
数据来源目录。

仓库内的 `data/` 只保留目录骨架，完整训练数据需要通过 `SOLAR_DATA_ROOT`
提供。`artifacts/baseline/data/` 保存少量基准特征快照，用于审计与复现基准报告，
不覆盖 2 个站点乘以 5 个尺度的全部训练输入。

`02_online_offline_parity.ipynb` 重建历史特征时还需要旧版数据构建配置。通过
`SOLAR_SOURCE_CONFIG_ROOT` 指向包含 `hangyan/`、`stanford/` 的配置目录；未设置
时默认检查 `configs/dataset_build/source/`，目录不可用时 Feature Parity 显示
SKIP。

Notebook 不保留历史运行产物。运行后如生成大体积中间输出，应以 `outputs/` 为准，并在提交前删除 `notebooks/outputs/` 与 `.ipynb_checkpoints/`。
