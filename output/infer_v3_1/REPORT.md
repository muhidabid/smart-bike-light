# Test Report
- Model: `/home/hpc/v123be/v123be23/perception-for-smart-bike-lights/models/lighting_v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348.pth`
- Test size: **18482**
- Test loss: **0.285161**
- Test accuracy: **93.9887%**

## Per-class metrics
- **off**: P=99.39%, R=98.99%, F1=99.19%, support=10446
- **dim**: P=94.40%, R=88.58%, F1=91.39%, support=6451
- **high**: P=64.99%, R=83.03%, F1=72.91%, support=1585

## Artifacts
- `classification_report.txt`
- `metrics.json`
- `per_sample_predictions.csv`
- `confusion_matrix.png`
- `per_class_f1.png`, `per_class_precision.png`, `per_class_recall.png`
- `confidence_hist.png`, `reliability_diagram.png` (if confidence available)
- Random annotated images: `viz_random_10/`
