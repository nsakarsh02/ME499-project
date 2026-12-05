# Weld Strength Lab model and data guide

The model estimates tensile strength in newtons for one welded coupon from a surface depth map, a surface photograph, a DDC0 recording, or any combination of the three. It also estimates the probability that a tensile curve was recorded for the coupon. Use the [project README](../README.md) to install the project and open the interface.

## How a coupon enters the model

Each row of the [workbook](../Laser%20Weld%20Strength%20Data.xlsx) identifies a coupon by the pair `group` and `sample_id`. The group names match experiment directories at the project root. For training, [train.py](train.py) reads the flags and labels from the workbook, then [features.py](features.py) reads the measurements from disk.

| Workbook field | How the code uses it |
| --- | --- |
| `group`, `sample_id` | Identify the experiment directory and coupon within it. Use the entire ID, including the replicate number. |
| `has_depth`, `has_image`, `has_ddc0` | A true flag selects that input for extraction. False or blank skips it. Different coupons can supply different sets of inputs. |
| `depth_path`, `image_path`, `ddc0_path` | When present, the workbook path picks the file beneath the named group. A missing file at a recorded path is reported. When the path is blank, the code searches the expected location below. |
| `strength_N` | Measured tensile strength in newtons, the regression target. A missing measurement excludes the coupon from fitting and scoring that target. |
| `has_curve` | Whether a tensile curve was recorded, the classification target. False is a valid negative label. A blank label excludes the coupon from fitting and scoring this target. |
| `split`, `test` | A zero or blank split excludes a coupon from training and evaluation. For eligible rows, a test marker determines the experiment's holdout **count**. New coupon assignments are made for each outer split. |

The loader recognizes `train`, `trained`, and `test` in the split column. A separate `test` cell containing `test` also marks an eligible row as a reference test coupon. The current workbook has 512 rows. Of those, 293 have split zero, 171 are train rows without the test marker, and 48 are train rows with it. All 219 eligible coupons have both labels and at least one readable input. Of those 219, 89 have depth, 83 have images, and 151 have DDC0. These counts overlap because coupons can have several inputs.

### File discovery and features

| Input | Default location under the experiment | What the model receives |
| --- | --- | --- |
| Depth | `Keyence_Surface_Depth_Image/*.csv` | 29 values. Skip the 22 header rows of the Keyence height map. Compute the fraction of finite cells, then seven summary statistics in each of four vertical bands. |
| Image | `Keyence_Surface_Image/*.png` | 49 values. Convert to RGB, resize to 96 × 96 and scale colors to 0–1. Compute seven summaries for each color channel. Compute seven more per vertical band from horizontal grayscale intensity changes. |
| DDC0 | `Laser_Welding_Spectrum/<sample_id>/<recording>/*_ddc0.db` | 96 values. Read channels 16–31 and 48–63 from SQLite table `Messwerte` in `id` order. Keep rows whose mean absolute departure from the channel medians is at least the recording's median departure. For each of the 32 channels, compute the mean, standard deviation and 95th percentile over those rows. |

The seven depth and image statistics are mean, standard deviation and the 5th, 25th, 50th, 75th and 95th percentiles. Depth and image filename matching ignores case, underscores, spaces and terminal `top` or `bottom` labels. Training requires exactly one selected file per sensor. If several DDC0 recordings exist and the workbook leaves the path blank, the first sorted recording is selected. A missing, ambiguous or unreadable flagged input is recorded in the training bundle's `issues` list. Remaining readable inputs can still be used.

## How the models learn

[model.py](model.py) fits two independent predictors for each sensor. One uses **ridge regression** to estimate strength. Ridge penalizes large coefficients, which limits how much the estimate can change in response to noisy features. The other uses **logistic regression** with a fixed penalty of 10 to estimate the probability of a recorded curve. Each predictor learns its feature means and scales from its own fitting rows and uses the same transformation at prediction time. Both outputs can be produced from the same input even if the predicted probability is low.

**Fusion strength** gives every available sensor estimate equal weight. For example, a depth estimate of 1,560 N and an image estimate of 1,520 N give a fusion estimate of 1,540 N. With one sensor, fusion returns that sensor's estimate. With no usable sensor, the batch output leaves strength blank. A trained coupon can have a nonzero prediction error because the regressions learn relationships across coupons.

**Fusion curve probability** comes from a separate learned logistic regression. For each sensor, it receives the predicted curve probability, predicted strength and a presence indicator for each prediction. A missing prediction is encoded as zero alongside an indicator of zero. To train this classifier, the code first predicts each training coupon using sensor models that held that coupon out. This gives the classifier examples of the kinds of sensor predictions it will receive for unseen coupons. A probability of at least 0.5 yields the class “curve recorded.”

## How the five splits work

Within each experiment, the code shuffles the eligible coupon IDs once using seed `4992026`. On each split it holds out the next block in that shuffled order and wraps around at the end. Block size equals the workbook's reference test count for that experiment. Each coupon stays together across all of its sensors. The table gives the current workbook counts.

| Experiment | Eligible coupons | Test coupons per split |
| --- | ---: | ---: |
| 0328_GapVariation | 38 | 8 |
| 0416_GapVariation | 8 | 2 |
| 0509_GapPowerVariation | 3 | 1 |
| 0521_CoverGlass | 3 | 1 |
| 0531_Baseline | 25 | 5 |
| 0604_PowerVariation | 7 | 2 |
| 0611_LaserBeamDefocusVariation | 8 | 2 |
| 0614_PowerGapDefocus | 24 | 5 |
| 0618_PowerGapDefocus | 13 | 3 |
| 0620_PowerGapDefocus | 20 | 4 |
| 0716_PowerGapDefocus | 25 | 5 |
| 0719_Baseline | 7 | 2 |
| 0725_DefocusVariation | 38 | 8 |
| **Total** | **219** | **48** |

1. **Fit each split independently.** Each outer split has 171 training coupons and 48 held-out coupons. Inside the training portion only, the code tries sensor strength ridge penalties of 1, 10, 100 and 1,000 using five inner folds (seed `2026`). The tuning score is pooled strength MSE from a temporary learned ridge fusion predictor. That predictor uses out-of-fold sensor estimates and is discarded after tuning. The deployed arithmetic mean can have a different MSE. The current splits selected 1, 10, 10, 1 and 1 respectively.
2. **Score the 48 held-out coupons.** The code refits the sensors on the outer training portion using the selected penalty, fits the outer curve classifier from out-of-fold sensor predictions within that portion, then predicts the held-out rows. For comparison the baseline uses the training median strength and training fraction with curves. Each split starts a fresh fit, so split 5 has no expected advantage over split 1.
3. **Fit the upload model.** The most frequently selected strength penalty is 1 in the saved run. The final depth, image and DDC0 regressions and classifiers use every eligible coupon with the appropriate input and label. The final fusion classifier learns from the outer held-out sensor predictions, averaging repeated prediction vectors per coupon so each coupon contributes once.

The **Test evaluation** tab uses the saved outer test results. There are 240 test appearances, covering 198 coupons once and 21 twice. The pooled view counts every appearance. Sensor comparisons can cover different subsets because files are missing. Compare models on the same coupons when judging which sensor performs better. The split design tests new coupons *within* the represented experiments. Prediction accuracy on a new experiment needs measurements from that experiment.

The **Predict strength** tab uses the saved final fit. A new upload affects only its displayed prediction. The evaluation tab's strength tolerance sets the maximum allowed absolute error as a percentage of the measured strength. With a 10% tolerance, a measured strength of 1,500 N counts as a hit for predictions from 1,350 through 1,650 N. Changing this setting only recalculates the displayed hit rate.

## Running training and batch predictions

Run these commands from the **project root** using the Python environment with [the requirements](requirements.txt) installed. The example commands use an activated environment.

```powershell
python code/train.py "Laser Weld Strength Data.xlsx"
python code/predict_experiment.py 0723_GapVariation
```

Training rebuilds [results.json](results.json) with the learned models, selected penalties, split assignments, per-coupon predictions, metrics and input issues. The optional positional argument is the workbook path. When omitted, training first looks for `code/workbook.xlsx`, then uses the root workbook. The app and batch script read the saved schema-3 bundle.

[predict_experiment.py](predict_experiment.py) accepts an optional experiment name (default `0723_GapVariation`), `--workbook` (default root workbook), and `--output` (default `code/`). It reads every workbook row for the selected experiment, including split-zero rows, and uses its input flags. A flagged file that cannot be resolved or read stops the batch and reports the coupon. Upload mode instead uses the files the user selects. Choose files from the **same coupon** and supply an actual DDC0 measurement database for the spectrum input.

```powershell
python code/predict_experiment.py 0723_GapVariation --workbook "Laser Weld Strength Data.xlsx" --output code/batch
```

| Batch output | How to read it |
| --- | --- |
| `<experiment>_predictions.csv` | One row per workbook coupon, including those with zero eligible inputs. `final_strength_N` uses all available inputs. The row also lists each sensor estimate, the selected input paths, curve probability, DDC0 status and spectrum file inventory. |
| `<experiment>_combinations.csv` | One row per nonempty subset of the coupon's selected inputs. Two sensors give three rows, and three sensors give seven. `is_final` marks the subset using every available input. |
| `<experiment>_prediction_analysis.png` | Final predicted strength by gap and replicate when the IDs encode them, plus the highest minus lowest estimate for coupons with multiple sensors. This spread measures disagreement among sensors. Computing prediction error requires a measured strength. |

For example, `240723_0.0mmGap_2` has a DDC0 `.info` settings file, two DDC1 databases and two FFT databases. The DDC0 settings contain a channel mask. The trained spectrum model needs a `*_ddc0.db` containing the measurements. With neither a selected depth map nor image, this coupon has no strength estimate. The [July 23 batch CSV](0723_GapVariation_predictions.csv) records the distinction between files present and inputs used.

## Held-out analysis scripts

The [analysis guide](ANALYSIS.md) explains every published figure, the measured error by sensor, the curve confusion matrix and how to interpret the unmeasured July 23 batch.

[analyze_strength.py](analyze_strength.py) plots measured and predicted strength and prints matched-coupon comparisons. [course_analysis.py](course_analysis.py) generates the strength, split-validation, sensor-comparison and curve-classification figures. Both read saved held-out results, so they can run without training or opening the app.

```powershell
python code/analyze_strength.py
python code/analyze_strength.py --fold 2 --model depth
python code/course_analysis.py --results code/results.json --output code
```
