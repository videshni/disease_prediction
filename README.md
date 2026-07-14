# Disease Prediction App - Setup Instructions

This is a Flask-based disease prediction app that uses machine learning to predict diseases based on symptoms.

## Prerequisites
- Python 3.8 to 3.11 (avoid 3.14 due to known import issues with libraries like scipy/numpy).
- A web browser for accessing the app.

## Setup Steps
1. **Unzip the folder:** Extract `disease_prediction_project.zip` to a location on your laptop (e.g., Desktop).

2. **Install Python:** If not already installed, download and install Python from https://www.python.org/downloads/. Choose a version between 3.8 and 3.11.

3. **Create a virtual environment:** Open a terminal (Command Prompt or PowerShell on Windows) and navigate to the unzipped folder:
   ```
   cd path\to\unzipped\disease_prediction
   python -m venv .venv
   ```

4. **Activate the virtual environment:**
   - On Windows: `.venv\Scripts\activate`
   - On macOS/Linux: `source .venv/bin/activate`

5. **Install dependencies:** Run this command (it may take a few minutes):
   ```
   pip install -r requirements.txt
   ```

6. **Run the app:** Start the Flask server:
   ```
   python app.py
   ```
   - Open a browser and go to `http://127.0.0.1:5000/` to use the app.
   - Enter symptoms (e.g., "fever, cough") and submit to get predictions.

## Notes
- If you encounter import errors (e.g., with nltk), the app uses lazy imports to avoid startup issues.
- The model is pre-trained (files: model.pkl, vectorizer.pkl, model_info.json), but you can retrain by running `python train_model.py` if needed.
- For testing, run `python -m pytest tests/` (requires pytest, which is in requirements.txt).
- If issues persist, ensure your Python version is compatible and try updating pip: `python -m pip install --upgrade pip`.

## Troubleshooting
- **App won't start:** Check for errors in the terminal. Common issues: missing dependencies or Python version mismatch.
- **Model accuracy low:** The model shows ~97% accuracy; if predictions seem off, retrain the model.
- **Cross-platform:** This works on Windows, macOS, and Linux, but test on the recipient's OS.

Contact [your email/name] if you need help!

This repo includes pre-commit hooks to keep formatting and lint checks local and consistent.

Install locally in your venv and enable the hooks:

```powershell
pip install pre-commit
pre-commit install
# Optional: run on all files once
pre-commit run --all-files
```

A GitHub Action (`.github/workflows/pre-commit.yml`) also runs `pre-commit` on push and PRs so CI enforces the same checks.

---
