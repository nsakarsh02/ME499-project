# Weld Strength Lab

From the project directory, run the following with Python 3.10 or later.

```powershell
python -m pip install -r code/requirements.txt
python code/train.py
python code/app.py
```

The launcher selects an available port and opens the browser. You can also Ctrl+click the printed URL in VS Code. A copy of the manifest at `code/workbook.xlsx` takes precedence over the project workbook. To choose a workbook explicitly, pass its path to train.py. Training replaces results.json only after a full successful run. The app reads the saved results on each request.

The depth, image and DDC0 branches each fit ridge regression for measured strength in newtons and regularized logistic regression for the workbook's curve-availability flag. Blank target cells are omitted from the corresponding fit. Fusion uses out-of-fold branch predictions and indicators of available predictions. Split 0 and blank splits are skipped. Test rows are reserved for final scoring. The earliest timestamped DDC0 file is selected when there are repeat recordings. Missing or ambiguous files are recorded in the results.

In the supplied workbook, the separate Test column overrides a train entry in split. That leaves 171 training coupons and 48 held-out coupons. The workbook's explicit sensor paths take precedence over filename matching.

Upload any subset of the three file types for one coupon. The test tab shows branch and fusion metrics, per-row errors, and a training-median strength baseline. Squared error is per sample, and MSE is its average over scored samples. Baseline curve probability is the fraction of training labels that are true. Different branches can have different evaluation denominators. Curve classification predicts whether a curve was recorded. The app does not estimate a force–displacement trace.


