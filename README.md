<div align="center">

# 🎙️ Speech Intelligence

### Predicting call escalation risk from simulated speech features

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## 📌 Overview

This project predicts whether a call is likely to escalate (`escalation_risk`, a binary classification problem) from speech-style signals such as pitch, speaking rate, silence and sentiment.

> ⚠️ **Note:** No audio processing or transcription is performed. The project uses **2,000 synthetic records** with simulated call features, so scores show how well models recover *simulated* patterns, not real-world performance.

## ✨ Features

- 🧪 **Synthetic data generator** that creates 2,000 simulated call records
- 🛠️ **Feature engineering** with two derived signals (below)
- 🏆 **Model comparison** across 4 algorithms, with the winner picked by 3-fold cross-validated ROC-AUC
- 📊 **Held-out test evaluation** with a saved leaderboard, results CSV, charts and the best model in `outputs/`
- 🖥️ **Streamlit dashboard** with a prediction form, analytics and CSV download

## 🧮 Data & Features

| Type | Feature | Description |
|------|---------|-------------|
| Input | `pitch_hz` | Voice pitch in Hz |
| Input | `speech_rate_wpm` | Speaking rate in words per minute |
| Input | `silence_ratio` | Share of the call spent in silence |
| Input | `sentiment` | Sentiment score of the call |
| Engineered | `pitch_rate` | `pitch_hz * speech_rate_wpm` |
| Engineered | `negative_silence` | `(1 - sentiment) * silence_ratio` |
| **Target** | `escalation_risk` | 1 = likely to escalate, 0 = not |

## 🤖 Models Compared

| Model | Family |
|-------|--------|
| Logistic Regression | Linear baseline |
| Random Forest | Bagging ensemble |
| Extra Trees | Randomized ensemble |
| Gradient Boosting | Boosting ensemble |

## 🔄 Workflow

```
Generate data → Engineer features → Cross-validate 4 models → Pick best by ROC-AUC → Test on held-out set → Save outputs → Dashboard
```

## 📁 Project Structure

```
Speech-Intelligence/
├── README.md
├── app.py               # Streamlit dashboard
├── main.py              # Training & evaluation pipeline
├── requirements.txt
├── LICENSE
├── .gitignore
├── outputs/             # Leaderboard, results CSV, charts, best model
│   └── .gitkeep
└── src/
    ├── __init__.py
    ├── generate_data.py # Synthetic data generation
    ├── data_loader.py   # Loading & feature engineering
    └── model.py         # Model training & selection
```

## 🚀 Quick Start

Requires **Python 3.10 or newer**.

```bash
# 1. Clone the repository
git clone https://github.com/Divya-techie-cmd/Speech-Intelligence.git
cd Speech-Intelligence

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate the dataset
python -m src.generate_data

# 5. Train and evaluate the models
python main.py

# 6. Launch the dashboard
streamlit run app.py
```

## 📤 Outputs

After running `main.py`, the `outputs/` folder contains:

- 🏅 Model leaderboard
- 📄 Results CSV
- 📈 Charts
- 💾 The best trained model (saved with joblib)

## 🧰 Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python |
| Data | pandas, NumPy |
| Machine Learning | scikit-learn, joblib |
| Visualization | Matplotlib |
| App | Streamlit |

## 🔭 Future Improvements

- Extract real acoustic features from audio (e.g. librosa)
- Add speech-to-text and text-based sentiment scoring
- Add hyperparameter tuning and SHAP-based explanations
- Validate against real call-center data

## 👤 Author

**Divytosh Upadhyay**
[![GitHub](https://img.shields.io/badge/GitHub-Divya--techie--cmd-181717?logo=github)](https://github.com/Divya-techie-cmd)

---

<div align="center">

⭐ If you found this project useful, consider giving it a star!

</div>
