# Ablation Summary

## Overview
- Best model: **lighting_cnn_classifier+light_relevance_cnn**
- Models evaluated: **8**
- Segments evaluated: **255** (each segment = one labeled clip or 30s chunk)
- Segments skipped by trim: **15**

## Top 3 Models (mean metrics)
| model | score | accuracy | precision | recall | fpr | lat_mean_s | infer_ms_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| lighting_cnn_classifier+light_relevance_cnn | 0.219 | 0.773 | 0.773 | 0.976 | 0.471 | 0.000 | 14.6 |
| lighting_classifier_smooth+light_relevance_cnn | 0.219 | 0.773 | 0.773 | 0.976 | 0.471 | 0.000 | 32.5 |
| lighting_v3_2 | 0.185 | 0.753 | 0.793 | 0.861 | 0.354 | 0.939 | 20.4 |

## Best Settings (per model)
| model | best_settings |
|---|---|
| lighting_classifier_smooth+car_front_back | hold, thr=0.40, avg=10, hold=0.5, flicker=3.0s |
| lighting_classifier_smooth+light_relevance_cnn | hold, thr=0.30, avg=10, hold=0.5, flicker=2.0s |
| lighting_cnn_classifier+car_front_back | hold, thr=0.40, avg=10, hold=0.5, flicker=3.0s |
| lighting_cnn_classifier+light_relevance_cnn | hold, thr=0.30, avg=10, hold=0.5, flicker=2.0s |
| lighting_cnn_multi | hold, thr=0.30, avg=20, hold=1.0, flicker=2.0s |
| lighting_v3 | hold, thr=0.30, avg=20, hold=1.0, flicker=2.0s |
| lighting_v3_1 | hold, thr=0.30, avg=20, hold=1.0, flicker=2.0s |
| lighting_v3_2 | hold, thr=0.30, avg=20, hold=1.0, flicker=2.0s |

## Metrics (mean over segments)
| model | score | accuracy | precision | recall | fpr | lat_mean_s | infer_ms_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| lighting_cnn_classifier+light_relevance_cnn | 0.219 | 0.773 | 0.773 | 0.976 | 0.471 | 0.000 | 14.6 |
| lighting_classifier_smooth+light_relevance_cnn | 0.219 | 0.773 | 0.773 | 0.976 | 0.471 | 0.000 | 32.5 |
| lighting_v3_2 | 0.185 | 0.753 | 0.793 | 0.861 | 0.354 | 0.939 | 20.4 |
| lighting_v3 | 0.168 | 0.725 | 0.802 | 0.813 | 0.314 | 1.537 | 20.5 |
| lighting_v3_1 | 0.168 | 0.730 | 0.796 | 0.808 | 0.306 | 1.485 | 20.4 |
| lighting_cnn_multi | 0.124 | 0.695 | 0.788 | 0.658 | 0.150 | 0.753 | 11.1 |
| lighting_classifier_smooth+car_front_back | -0.190 | 0.287 | 0.089 | 0.020 | 0.004 | 0.002 | 91.9 |
| lighting_cnn_classifier+car_front_back | -0.190 | 0.287 | 0.089 | 0.020 | 0.004 | 0.002 | 70.8 |

## Calibration Ranges (hazard score)
| model | p05 | p95 |
|---|---:|---:|
| lighting_classifier_smooth+car_front_back | 0.000 | 0.875 |
| lighting_classifier_smooth+light_relevance_cnn | 0.347 | 0.557 |
| lighting_cnn_classifier+car_front_back | 0.000 | 0.875 |
| lighting_cnn_classifier+light_relevance_cnn | 0.347 | 0.557 |
| lighting_cnn_multi | 0.052 | 0.978 |
| lighting_v3 | 0.015 | 0.924 |
| lighting_v3_1 | 0.014 | 0.921 |
| lighting_v3_2 | 0.013 | 0.922 |

## Notes
- Composite score = 0.55*recall - 0.25*fpr - 0.20*latency_norm.
- latency_norm = min(latency/5.0s, 1). If no transitions matched, latency=10.0s is used.
- Why these weights (safety-first):
  - recall = how often dimming occurs when a hazard is present (most critical for avoiding glare).
  - fpr = unnecessary dimming (causes flicker and reduces rider visibility).
  - latency_norm = slow response penalty (dimming too late still risks blinding).
  - The 0.55/0.25/0.20 split prioritizes safety recall while still discouraging false positives and sluggish response.
- GT/pred stability windows searched: 1.0, 2.0, 3.0 s.
- Raw model outputs are cached per segment under ablation_artifacts/segment_cache/*__raw.json
- Metrics/plots are computed from cached raw outputs (no re-inference).