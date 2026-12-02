# How to run Weld Strength Lab on Windows

Weld Strength Lab predicts laser weld strength from a depth scan, a surface image, or a DDC0 recording. You can try a prediction with just one of these files.

## 1. Install the tools

You’ll need **Git**, **Python 3.10 or newer**, and **Visual Studio Code (VS Code)**. Open PowerShell and check that Git and Python are available:

```powershell
git --version
py --version
```

Each command should print a version number.

## 2. Clone the project

Cloning downloads a copy of the project to your computer.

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

## 4. Start the app

Run this command in the same terminal:

```powershell
.\.venv\Scripts\python.exe code\app.py
```

The app opens in your browser. If it doesn’t open automatically, **Ctrl+click the URL printed in the terminal**. The port number can change each time.

Keep the terminal open while using the app. Press **Ctrl+C** in the terminal when you want to stop it. Next time, open the project in VS Code and run just the command in this step.

## 5. Try the two tabs

- **Predict strength** — Choose a depth `.csv`, a surface image `.png`, or a DDC0 `.db` recording, then click **Run prediction**. If you choose multiple files, use files from the **same weld sample**. The **fusion** row shows the combined strength prediction in newtons (N).
- **Test evaluation** — View predictions for the held-out test samples and compare them with measured strengths. **Strength within tolerance** shows the percentage of predictions close enough to the measured value. The default tolerance is ±10%. This tab also shows the five-fold validation results.

## If the app says “Training results are unavailable”

The app uses saved models and test results in `code\results.json`. If that file came with your clone, you can use the app immediately.

If the file is missing, you’ll need the **Laser Weld Strength Data.xlsx** workbook and the experiment data folders. Place them beside the `code` folder, keeping their original names. Then run:

```powershell
.\.venv\Scripts\python.exe code\train.py
```

Wait for the `Trained on ...` message. Then start the app using Step 4, or refresh the browser if it’s already running.
