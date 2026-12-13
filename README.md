<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=230&section=header&text=Speech%20Intelligence&fontSize=52&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Predicting%20call%20escalation%20risk&descSize=20&descAlignY=60" width="100%" alt="Speech Intelligence banner"/>

<a href="https://github.com/Divya-techie-cmd/Speech-Intelligence">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&duration=3000&pause=900&color=36BCF7&center=true&vCenter=true&width=720&lines=🎙️+Simulated+call+features+→+escalation+risk;🏆+4+models+compared+by+ROC-AUC;📊+Interactive+Streamlit+dashboard;⚡+Train+%7C+Evaluate+%7C+Predict" alt="Typing animation"/>
</a>

<br/>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge)

</div>

---

## 📌 Overview

This project predicts whether a call is likely to escalate (`escalation_risk`, a binary classification problem) from speech-style signals such as pitch, speaking rate, silence and sentiment.

> [!WARNING]
> No audio processing or transcription is performed. The project uses **2,000 synthetic records** with simulated call features, so scores show how well models recover *simulated* patterns, not real-world performance.

## ✨ Features

| | Feature |
|---|---------|
| 🧪 | **Synthetic data generator** creating 2,000 simulated call records |
| 🛠️ | **Feature engineering** with two derived signals |
| 🏆 | **Model comparison** across 4 algorithms, best picked by 3-fold cross-validated ROC-AUC |
| 📊 | **Held-out test evaluation** with leaderboard, results CSV, charts and the best model saved to `outputs/` |
| 🖥️ | **Streamlit dashboard** with prediction form, analytics and CSV download |

## 🔄 Pipeline

```mermaid
flowchart LR
    A[🧪 Generate<br/>2,000 records] --> B[🛠️ Engineer<br/>features]
    B --> C[🔁 3-fold CV<br/>4 models]
    C --> D[🏆 Best model<br/>by ROC-AUC]
    D --> E[📊 Held-out<br/>test scores]
    E --> F[💾 Save to<br/>outputs/]
    F --> G[🖥️
