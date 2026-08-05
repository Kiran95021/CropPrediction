# Complete VS Code Setup Guide

## A. Install required software

1. Install **Python 3.11 or 3.12** from https://www.python.org/downloads/.
2. During installation, select **Add Python to PATH**.
3. Install Visual Studio Code from https://code.visualstudio.com/.
4. In VS Code, install the **Python** extension published by Microsoft.

## B. Open the project

1. Extract `CropPrediction.zip` to a simple location such as `Documents`.
2. Open VS Code.
3. Select **File → Open Folder** and choose the extracted `CropPrediction` folder.
4. Select **Terminal → New Terminal**.

## C. Create and activate the project environment

Run these commands in the VS Code PowerShell terminal, one at a time:

```powershell
python --version
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The terminal should show `(.venv)` at the beginning after activation.

In VS Code press `Ctrl+Shift+P`, choose **Python: Select Interpreter**, then select `.venv\\Scripts\\python.exe`.

## D. Add the dataset

1. Download the Crop Recommendation Dataset from https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset.
2. Extract the downloaded ZIP.
3. Copy `Crop_recommendation.csv` into this project folder:

```text
dataset/Crop_recommendation.csv
```

4. Open the CSV and check that its first row is:

```text
N,P,K,temperature,humidity,ph,rainfall,label
```

## E. Configure Gemini

1. Open https://aistudio.google.com/app/apikey and create a Gemini API key.
2. Open the project's `.env` file.
3. Enter the key after `GEMINI_API_KEY=`. For example:

```env
FLASK_SECRET_KEY=replace-this-with-a-long-random-private-value
GEMINI_API_KEY=AIza-your-private-key-goes-here
GEMINI_MODEL=gemini-2.5-flash
FLASK_DEBUG=true
```

Never share the key or upload `.env` to GitHub.

## F. Train the model

With the virtual environment active, run:

```powershell
python train_model.py
```

This creates `model/crop_model.pkl` and `model/label_encoder.pkl`. It also prints validation accuracy.

## G. Run the website

Run:

```powershell
python app.py
```

Open this address in a browser:

```text
http://127.0.0.1:5000
```

To stop the application, click the terminal and press `Ctrl+C`.

## H. Test values

Enter the following values on the website:

| Input | Value |
|---|---:|
| Nitrogen | 90 |
| Phosphorus | 42 |
| Potassium | 43 |
| Temperature | 20.88 |
| Humidity | 82.00 |
| pH | 6.50 |
| Rainfall | 202.94 |

The expected prediction is `rice` when using the standard dataset.

## Troubleshooting

- **`python is not recognized`**: reinstall Python and select “Add Python to PATH”.
- **`ModuleNotFoundError`**: activate `.venv`, then run `pip install -r requirements.txt`.
- **`Dataset not found`**: verify the filename and location are exactly `dataset/Crop_recommendation.csv`.
- **`Model files are missing`**: run `python train_model.py` before `python app.py`.
- **Gemini guidance uses fallback text**: verify `GEMINI_API_KEY` in `.env`, save the file, and restart the server.
