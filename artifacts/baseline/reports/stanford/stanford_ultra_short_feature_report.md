# Stanford ultra-short feature report

Test window: 2019-10-05 to 2019-10-25.

- mean SS_ClimPer: 0.2276
- mean lambda: 93.0661
- feature_count: 84
- prediction_path: artifacts/baseline/reports/stanford/stanford_common_window_feature_engineering_predictions.parquet

## Horizon

| horizon_min | SS_ClimPer | RMSE model | RMSE ClimPer | lambda |
| ---: | ---: | ---: | ---: | ---: |
| 15 | 0.1037 | 1.7546 | 1.9577 | 94.1709 |
| 30 | 0.1259 | 1.8790 | 2.1497 | 93.7575 |
| 45 | 0.1699 | 1.9382 | 2.3348 | 93.5607 |
| 60 | 0.2129 | 1.9295 | 2.4514 | 93.5897 |
| 75 | 0.2339 | 1.9474 | 2.5420 | 93.5302 |
| 90 | 0.2655 | 2.0416 | 2.7794 | 93.2173 |
| 105 | 0.2615 | 2.0970 | 2.8395 | 93.0331 |
| 120 | 0.2840 | 2.1178 | 2.9576 | 92.9642 |
| 135 | 0.2944 | 2.1401 | 3.0328 | 92.8902 |
| 150 | 0.3105 | 2.1550 | 3.1255 | 92.8405 |
| 165 | 0.2828 | 2.2078 | 3.0785 | 92.6650 |
| 180 | 0.2617 | 2.2243 | 3.0127 | 92.6103 |
| 195 | 0.2389 | 2.2171 | 2.9131 | 92.6341 |
| 210 | 0.2098 | 2.2338 | 2.8270 | 92.5788 |
| 225 | 0.1980 | 2.2419 | 2.7954 | 92.5520 |
| 240 | 0.1885 | 2.2684 | 2.7954 | 92.4637 |

## Top Feature Importance

| rank | feature | gain_pct |
| ---: | --- | ---: |
| 1 | `csi_issue` | 0.2804 |
| 2 | `weather_soft_0` | 0.1640 |
| 3 | `weather_soft_2` | 0.0804 |
| 4 | `hour_cos` | 0.0798 |
| 5 | `csi_lag_1` | 0.0657 |
| 6 | `p_clear_target` | 0.0468 |
| 7 | `target_solar_elevation` | 0.0363 |
| 8 | `hour_sin` | 0.0241 |
| 9 | `horizon_min` | 0.0222 |
| 10 | `month_cos` | 0.0217 |
| 11 | `weather_temperature_2m_lag_0h` | 0.0179 |
| 12 | `csi_rollmean_5` | 0.0175 |
| 13 | `month_sin` | 0.0161 |
| 14 | `weather_soft_1` | 0.0159 |
| 15 | `csi_rollstd_60` | 0.0150 |
| 16 | `weather_cloud_cover_lag_0h` | 0.0094 |
| 17 | `csi_lag_240` | 0.0089 |
| 18 | `csi_d1_rollstd_30` | 0.0083 |
| 19 | `csi_d2_rollstd_15` | 0.0063 |
| 20 | `csi_lag_2` | 0.0058 |
| 21 | `weather_shortwave_radiation_lag_3h` | 0.0054 |
| 22 | `csi_d1_rollstd_15` | 0.0050 |
| 23 | `csi_lag_120` | 0.0046 |
| 24 | `csi_rollmean_60` | 0.0043 |
| 25 | `weather_cloud_cover_lag_2h` | 0.0041 |
| 26 | `csi_delta_1` | 0.0030 |
| 27 | `csi_lag_3` | 0.0030 |
| 28 | `weather_shortwave_radiation_lag_0h` | 0.0027 |
| 29 | `csi_d1_rollstd_5` | 0.0027 |
| 30 | `weather_shortwave_radiation_lag_1h` | 0.0024 |
