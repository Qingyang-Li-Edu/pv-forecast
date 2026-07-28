# Spec 3 执行结果

## 交付文件

- `docs/01_数据处理全链路.md`
- `docs/02_模型训练与评估.md`
- `docs/03_方法有效性分析.md`
- `docs/Dataset_Build_Pipeline.md`
- `README.md`
- `docs/assets/data_pipeline.svg`
- `docs/assets/ingest_archive_flow.svg`
- `docs/assets/architecture_comparison.svg`
- `docs/assets/training_flow.svg`
- `docs/assets/weather_performance.svg`
- `docs/assets/model_vs_sp.svg`
- `docs/assets/grid_metric_comparison.svg`

## 指标口径

- 杭研共同测试集：2026-04-20 至 2026-05-10，共 21 天。
- Stanford 共同测试集：2019-10-05 至 2019-10-25，共 21 天。
- 跨尺度主指标采用 BAF 和发电时段口径。
- Stanford 天气分组采用超短期多点 BAF：cloudy 2 天、sunny 6 天、overcast 13 天。
- 杭研中期 LightGBM λ 为 73.03%，Smart Persistence λ 为 83.34%。

## 验证结果

- 两站点五个尺度的 BAF 指标与主报告一致。
- Stanford 天气分组结果与预测产物一致。
- 两站点 Smart Persistence 对比与预测产物一致。
- Markdown 本地链接有效。
- 7 个 SVG 文件通过 XML 与渲染检查。
- 完整测试：90 passed，无 pandas DtypeWarning。
