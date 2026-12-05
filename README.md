# Weld Strength Lab

Weld Strength Lab estimates the force in newtons (N) that a laser-welded test piece, called a *coupon*, can withstand. You can make a prediction from a depth scan, a surface image, a DDC0 recording, or any combination from the same coupon. The saved model, experiment data, results and presentation figures are included in this repository.

**New to the project?** Follow steps 1–5 to reproduce a prediction using a file in this repository. For the workbook columns, feature extraction and training procedure, read the [model and data guide](code/README.md). For the measured-versus-predicted charts, confusion matrix, error statistics and July 23 results, read the [analysis guide](code/ANALYSIS.md).

## 1. Install the tools

You’ll need **Git**, **Python 3.10 or newer**, and **Visual Studio Code (VS Code)**. Open PowerShell and check that Git and Python are available:

```powershell
git --version
py --version
```

Each command should print a version number.

## 2. Clone the project

Cloning downloads a copy of the project to your computer.

From a terminal you can run these commands, then open the downloaded folder in VS Code using **File → Open Folder**.

```sh
git clone https://github.com/nsakarsh02/ME499-project.git
cd ME499-project
```

Alternatively, use the VS Code menu.

1. Open the project’s GitHub page.
2. Click **Code**, choose **HTTPS**, and copy the repository URL.
3. Open VS Code and press **Ctrl+Shift+P**.
4. Type **Git: Clone**, select it, and paste the URL.
5. Choose where to save the project. When VS Code finishes downloading it, click **Open**.

## 3. Set up Python

In VS Code, choose **Terminal → New Terminal**. The terminal should open in the project folder. Type `dir` and check that you see the `code` folder.

Run these commands one at a time. You only need to do this setup once:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r code\requirements.txt
```

The first command creates a Python environment for this project. The second installs the packages the app needs.

On **macOS or Linux**, use the following terminal commands for setup and launch. For subsequent commands in this README, substitute `.venv/bin/python` for `.\.venv\Scripts\python.exe`.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r code/requirements.txt
.venv/bin/python code/app.py
```

## 4. Start the app

Run this command in the same terminal:

```powershell
.\.venv\Scripts\python.exe code\app.py
```

The app opens in your browser. If it doesn’t open automatically, **Ctrl+click the URL printed in the terminal**. The port number can change each time.

Keep the terminal open while using the app. Press **Ctrl+C** in the terminal when you want to stop it. Next time, open the project in VS Code and run just the command in this step.

## 5. Try the two tabs

- **Predict strength** accepts one or more files from the same coupon. For a first run, choose [240723_0.2mmGap_2.png](0723_GapVariation/Keyence_Surface_Image/240723_0.2mmGap_2.png) in the **Surface image** field, leave the other two fields empty and click **Run prediction**. The saved model gives about **1,868.10 N** in both the image and fusion rows. Fusion takes the equal-weight mean of the available strength estimates. The other output is the probability that a tensile curve was recorded.
- **Test evaluation** displays saved comparisons against measurements. Choose a split or pool all five, then select a prediction source to see individual coupon IDs, measured and predicted force, error and squared error. Changing the upload in the first tab does not change these test cases. The default tolerance of ±10% counts, for example, 1,350–1,650 N as a hit for a 1,500 N measurement.

## Where the numbers come from

| Stage | What happens |
| --- | --- |
| Prepare | The [workbook](Laser%20Weld%20Strength%20Data.xlsx) matches coupon IDs to experiment folders, labels, sensor availability and reference test counts. Of 14 experiments, 13 have measured strengths. They contribute 219 eligible coupons. |
| Evaluate | Within each of the 13 experiments the code rotates the held-out coupons while preserving the workbook’s test count for that experiment. Each of five splits fits on 171 coupons and tests on 48. All 219 appear in testing at least once. Each test prediction comes from a fit that excluded that coupon. |
| Predict | The app uses the final sensor models refitted using all eligible coupons with the corresponding sensor and label. Strength is a regression output. The separate classifier answers whether a tensile curve was recorded. |
| Apply to a new experiment | July 23 has no measured strengths. The final models produced 27 estimates for its 28 coupons. Its heatmap shows predicted force. The measured experiments supply the evidence about error. |

## Reproduce the analyses

Run these commands from the project folder. Each command writes its default outputs to `code/`. They work with the saved model and can run with the app closed.

```powershell
.\.venv\Scripts\python.exe code/analyze_strength.py
.\.venv\Scripts\python.exe code/course_analysis.py
.\.venv\Scripts\python.exe code/predict_experiment.py 0723_GapVariation
```

Open the [strength dashboard](code/course_strength_dashboard.png) to compare predictions with tensile measurements. Open the [July 23 results CSV](code/0723_GapVariation_predictions.csv) for the final force estimate and input files for each coupon. The [analysis guide](code/ANALYSIS.md) explains the other figures, metrics and sensor combinations.

## Common setup and input mistakes

| Symptom | What to do |
| --- | --- |
| The browser did not open, or an old tab says connection refused | Keep the terminal running and paste the full URL printed by the current process into the browser. To choose a fixed port, launch with `code/app.py --port 8499` using the same Python interpreter. |
| Python reports a missing package | Run the install command from step 3 and use that same environment’s Python to launch the app. |
| The command cannot find `code/app.py` | Open the folder containing both `Laser Weld Strength Data.xlsx` and `code/` in VS Code. Start a terminal there. |
| A prediction looks unusual | Match the complete coupon ID, including the replicate number, across files. Use a Keyence depth grid for the CSV input and a `*_ddc0.db` for spectrum. A tensile-test CSV is an outcome file. A `.info` file stores settings. |
| A known training coupon gives a different value from the measurement | The model estimates relationships across coupons. Use the held-out test results to judge accuracy. Use July 23 to demonstrate inference on unmeasured coupons. |

## If the app says “Training results are unavailable”

The app uses saved models and test results in `code\results.json`. If that file came with your clone, you can use the app immediately.

If the file is missing, you’ll need the **Laser Weld Strength Data.xlsx** workbook and the experiment data folders. Place them beside the `code` folder, keeping their original names. Then run:

```powershell
.\.venv\Scripts\python.exe code\train.py
```

Wait for the `Final fit:` and pooled RMSE messages. Then start the app using step 4, or refresh the browser if it is already running. Retraining replaces `code/results.json`. Rerun the three analysis commands above after changing the training data or model to keep their CSVs and figures in sync.
