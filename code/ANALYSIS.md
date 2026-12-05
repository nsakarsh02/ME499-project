# Reading the Weld Strength Lab results

The project answers three questions. **Strength regression** estimates the force a coupon can withstand, in newtons. **Curve classification** estimates whether its tensile-test curve was recorded. **July 23 batch inference** applies the final model to coupons whose strength is unknown. Only the first two have measured outcomes available for evaluation.

## How well did the model predict strength?

Across the five test splits, fusion predicted **147 of 240 test appearances within ±10%** of measured strength. Its mean absolute error was **149.20 N**, compared with **179.69 N** for predicting the training median for every held-out coupon in its split. The 240 appearances represent 219 different coupons. Each test prediction was made with that coupon held out of fitting. The same 13 experiments supply the training and test coupons.

| Pooled fusion measure | Result | What it tells you |
| --- | ---: | --- |
| MAE | 149.20 N | Average size of a miss, counting overshoots and undershoots equally. |
| MSE | 41,687.63 N² | Average squared error. Large misses have greater influence. |
| RMSE | 204.18 N | Square root of MSE, in the same units as the tensile measurement. |
| Mean signed error | +1.74 N | Predictions average slightly high. Positive and negative errors can cancel. |
| R² | 0.372 | Squared error is about 37% lower than using the pooled test mean as a constant reference. The app’s baseline uses the training median of each split. |
| Within ±10% | 61.25% | At a measured 1,500 N, any estimate from 1,350 N through 1,650 N counts as a hit. The app lets you change the percentage. |

### What to look for in the graphs

1. Open the [measured-versus-predicted figure](measured_vs_predicted_fusion_all_splits.png). The top panel sorts test appearances from weakest to strongest by **measured** force. Follow the two lines at the same horizontal position to see a coupon's error. The horizontal order represents strength rank. In the agreement panel, the diagonal means predicted = measured. In the residual panel, zero means exact agreement and a positive value means the model estimated too high.
2. Open the [strength dashboard](course_strength_dashboard.png). The histogram and per-experiment boxplots show the spread of measured strengths among the test appearances. The agreement panel marks ±10% around the diagonal. The residual panel shows whether errors grow or consistently point in one direction over parts of the strength range.
3. Open the [split dashboard](course_validation_dashboard.png) or [fusion split plot](fusion_split_metrics.png). Every split evaluates a newly fitted model on 48 coupons. The five fusion RMSEs were **234.02, 141.76, 160.42, 247.65 and 215.67 N**. Variation reflects different test coupons and fits. Split 5 is another evaluation with the same training size. Training sets overlap and 21 coupons appear in testing twice.
4. Open the [sensor comparison](course_sensor_comparison.png). Each sensor can score only coupons with that input, so the bars use different sets of cases. For a fairer comparison, run `analyze_strength.py` and read **Fusion MAE** on the same cases as each sensor. The [metrics CSV](course_strength_metrics.csv) gives the pooled and split results at full precision.

| Sensor | Held-out appearances with that sensor | Sensor MAE (N) | Fusion MAE on the same appearances (N) |
| --- | ---: | ---: | ---: |
| Depth | 97 | 110.71 | 121.50 |
| Surface image | 89 | 203.17 | 175.96 |
| DDC0 | 168 | 156.33 | 145.26 |

The depth model had lower average error on the depth-available subset. Averaging improved on image alone and DDC0 alone on their respective subsets. A coupon with only one sensor has identical fusion and individual estimates. The plotted `sensor_average` and `fusion` bars coincide because they calculate the same strength.

The scripts also report approximate 95% bootstrap intervals for the aggregate errors. They resample the saved test appearances with replacement. Repeated coupons and shared training data limit how precisely those intervals describe performance on genuinely new experiments. They do not give an uncertainty range for an individual weld.

## What does the confusion matrix classify?

The classes are **curve recorded** and **no curve recorded**, from the workbook’s `has_curve` field. A predicted probability of 0.5 or above produces “curve recorded.” Rows represent the workbook label and columns represent the predicted class. Both [the curve confusion matrix](curve_confusion_matrix.png) and [the course version](course_curve_confusion_matrix.png) use the saved fusion classifier results.

| Workbook label | Predicted no curve | Predicted curve |
| --- | ---: | ---: |
| No curve | 78 | 38 |
| Curve recorded | 84 | 40 |

The diagonal gives **118 correct out of 240 (49.2%)**. Of 124 actual recorded curves, the classifier identified 40 (32.3% recall). This classifier missed many recorded curves. The pooled Brier score of **0.258** is the mean squared difference between the predicted probability and the binary outcome, with lower values indicating better probability estimates. These results describe the availability of a tensile trace. Strength is evaluated separately in newtons. A low/high strength classification would require defining and evaluating a force cutoff.

## What can we say about July 23?

There are **28 coupons and 27 final estimates**. Eighteen coupons have one usable sensor, nine have two, and one has no usable model input. The nine two-sensor coupons each yield two single-sensor estimates and a combined estimate. That gives **45 sensor-subset predictions** overall.

| File | How to use it |
| --- | --- |
| [Predictions CSV](0723_GapVariation_predictions.csv) | Find the coupon ID and read `final_strength_N` for its combined estimate. Check `available_inputs`, sensor-specific strengths and file paths to see what contributed. |
| [Combinations CSV](0723_GapVariation_combinations.csv) | Compare different input selections for the **same** coupon. The row marked `is_final` uses all its selected sensors. These rows are alternative estimates of the same weld. |
| [July 23 heatmap and sensor differences](0723_GapVariation_prediction_analysis.png) | Read gap down the side and replicate across the top for predicted force. The bars show highest minus lowest sensor prediction on multi-input coupons. This is a measure of disagreement, not a measured error or a confidence interval. |

For example, coupon `240723_0.2mmGap_2` has an image-based estimate of **1,868.10 N**. Coupon `240723_0.0mmGap_2` has a DDC0 settings file but lacks DDC0 measurements and usable depth/image inputs. Its heatmap cell has no estimate. Computing July 23 MAE, accuracy within tolerance or a measured-versus-predicted line requires tensile measurements matched to these exact coupon IDs.

## Recreate the figures

After [setting up Python](../README.md), run the commands below from the repository root. These examples use the project’s Windows Python environment. On macOS or Linux use `.venv/bin/python`. The default outputs are beside these scripts.

```powershell
.\.venv\Scripts\python.exe code/analyze_strength.py
.\.venv\Scripts\python.exe code/course_analysis.py
.\.venv\Scripts\python.exe code/predict_experiment.py 0723_GapVariation
```

For a single sensor and split, add `--model depth --fold 2` to the first command. For separate output directories, the course analysis and batch commands both accept `--output`. Follow the [model and data guide](README.md) to rebuild the saved models after a workbook or sensor update.
