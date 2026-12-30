# AI-Based Online Learning Platform

An interactive, local-first online learning web application powered by open-source machine learning—no paid API keys, cloud accounts, or subscriptions required.

## Overview
This project demonstrates how an ed-tech platform can combine content-based course retrieval, an offline extractive study helper, interactive quizzes, and unsupervised learner segmentation inside a single Streamlit app.

## Features
- **AI Course Recommender:** Ranks courses using TF-IDF vectorization (unigrams & bigrams) and cosine similarity with difficulty filtering.
- **Interactive Classroom & Study Tutor:** Displays lesson summaries, an offline sentence-retrieval Q&A helper, and instant multiple-choice quizzes.
- **Learner Analytics:** Segments learners into study cohorts (*Foundational Support*, *Steady Explorer*, *Fast-Track Achiever*) using `StandardScaler` and `KMeans`.
- **Zero-Setup Data:** Ships with sample CSV datasets and an automatic synthetic data fallback generator.

## Tech Stack
- **UI:** Streamlit, Altair
- **Data & ML:** pandas, NumPy, scikit-learn

## Project Structure
```text
ai_learning_platform/
├── app.py
├── recommender.py
├── data_generator.py
├── requirements.txt
├── README.md
└── data/
    ├── courses.csv
    └── learner_progress.csv
```

## Setup & Run
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
