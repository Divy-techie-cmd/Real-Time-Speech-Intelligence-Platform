# Speech Intelligence

## Overview
Uses simulated call features. No audio processing or transcription.

The project generates 2,000 synthetic records and predicts `escalation_risk` (classification). Scores show how well models recover simulated patterns, not real-world performance.

## Features
- Inputs: pitch_hz, speech_rate_wpm, silence_ratio, sentiment
- Engineered features: `pitch_rate = pitch_hz*speech_rate_wpm`, `negative_silence = (1-sentiment)*silence_ratio`
- Compares Logistic Regression, Random Forest, Extra Trees and Gradient Boosting
- Picks the best model by 3-fold cross-validated ROC-AUC, then reports held-out test scores
- Saves a leaderboard, results CSV, charts and the best model to `outputs/`
- Streamlit dashboard with prediction form, analytics and CSV download

## Project structure
```
Speech-Intelligence/
├── README.md
├── app.py
├── main.py
├── requirements.txt
├── LICENSE
├── .gitignore
├── outputs/.gitkeep
└── src/
    ├── __init__.py
    ├── generate_data.py
    ├── data_loader.py
    └── model.py
```

## Run
Requires Python 3.10 or newer.
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.generate_data
python main.py
streamlit run app.py
```

## Tech stack
Python, pandas, NumPy, scikit-learn, Matplotlib, Streamlit, joblib

## Author
Divytosh Upadhyay, [GitHub](https://github.com/Divya-techie-cmd)
