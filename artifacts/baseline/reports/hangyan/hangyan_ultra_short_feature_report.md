# Hangyan ultra-short feature report

Test window: 2026-04-20 to 2026-05-10.

- mean SS_ClimPer: 0.2551
- mean lambda: 88.6449
- feature_count: 84
- prediction_path: artifacts/baseline/reports/hangyan/hangyan_common_window_feature_engineering_predictions.parquet

## Horizon

| horizon_min | SS_ClimPer | RMSE model | RMSE ClimPer | lambda |
| ---: | ---: | ---: | ---: | ---: |
| 15 | 0.1002 | 8.9395 | 9.9353 | 91.8732 |
| 30 | 0.1507 | 9.7629 | 11.4949 | 91.1247 |
| 45 | 0.1351 | 10.0574 | 11.6281 | 90.8569 |
| 60 | 0.1663 | 10.6359 | 12.7575 | 90.3310 |
| 75 | 0.1989 | 11.0624 | 13.8097 | 89.9433 |
| 90 | 0.2131 | 11.6287 | 14.7770 | 89.4285 |
| 105 | 0.2215 | 12.0423 | 15.4682 | 89.0525 |
| 120 | 0.2527 | 12.5640 | 16.8126 | 88.5782 |
| 135 | 0.2598 | 13.1342 | 17.7441 | 88.0598 |
| 150 | 0.2844 | 13.4770 | 18.8337 | 87.7481 |
| 165 | 0.3024 | 13.8297 | 19.8255 | 87.4276 |
| 180 | 0.3189 | 14.1903 | 20.8335 | 87.0998 |
| 195 | 0.3462 | 14.3569 | 21.9591 | 86.9482 |
| 210 | 0.3651 | 14.5307 | 22.8863 | 86.7902 |
| 225 | 0.3760 | 14.7295 | 23.6056 | 86.6095 |
| 240 | 0.3897 | 14.9080 | 24.4288 | 86.4472 |

## Top Feature Importance

| rank | feature | gain_pct |
| ---: | --- | ---: |
| 1 | `csi_rollstd_60` | 0.3258 |
| 2 | `weather_soft_0` | 0.1247 |
| 3 | `csi_issue` | 0.1118 |
| 4 | `csi_rollmean_60` | 0.0566 |
| 5 | `csi_delta_30` | 0.0445 |
| 6 | `p_clear_target` | 0.0425 |
| 7 | `weather_soft_1` | 0.0339 |
| 8 | `weather_cloud_cover_mid_lag_0h` | 0.0307 |
| 9 | `target_solar_elevation` | 0.0251 |
| 10 | `hour_sin` | 0.0198 |
| 11 | `weather_cloud_cover_lag_2h` | 0.0167 |
| 12 | `csi_lag_1` | 0.0151 |
| 13 | `month_sin` | 0.0150 |
| 14 | `weather_cloud_cover_lag_0h` | 0.0138 |
| 15 | `csi_d1_rollmean_30` | 0.0115 |
| 16 | `weather_cloud_cover_mid_lag_2h` | 0.0104 |
| 17 | `weather_temperature_2m_lag_0h` | 0.0075 |
| 18 | `hour_cos` | 0.0071 |
| 19 | `weather_relative_humidity_2m_lag_0h` | 0.0065 |
| 20 | `horizon_min` | 0.0064 |
| 21 | `csi_delta_60` | 0.0049 |
| 22 | `cloud_coverage_proxy` | 0.0045 |
| 23 | `weather_shortwave_radiation_lag_1h` | 0.0043 |
| 24 | `csi_rollmean_5` | 0.0043 |
| 25 | `weather_cloud_cover_high_lag_2h` | 0.0040 |
| 26 | `csi_lag_240` | 0.0032 |
| 27 | `weather_shortwave_radiation_lag_2h` | 0.0032 |
| 28 | `month_cos` | 0.0030 |
| 29 | `weather_shortwave_radiation_lag_3h` | 0.0030 |
| 30 | `weather_direct_normal_irradiance_lag_3h` | 0.0027 |
