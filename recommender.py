"""ML engines for course recommendations, extractive study Q&A, and learner clustering."""

from __future__ import annotations
import re
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


def recommend_courses(
    courses_df: pd.DataFrame,
    query: str,
    level_filter: str = "All",
    top_k: int = 4,
) -> pd.DataFrame:
    """Rank courses using TF-IDF + cosine similarity against a learner query or goal."""
    df = courses_df.copy()
    if level_filter != "All":
        df = df[df["level"] == level_filter].reset_index(drop=True)
    if df.empty:
        return df

    corpus = (
        df["title"].fillna("")
        + " "
        + df["category"].fillna("")
        + " "
        + df["skills"].fillna("")
        + " "
        + df["description"].fillna("")
    )

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    doc_matrix = vectorizer.fit_transform(corpus)

    clean_query = query.strip() if query and query.strip() else "python data science machine learning"
    query_vec = vectorizer.transform([clean_query])
    scores = cosine_similarity(query_vec, doc_matrix).flatten()

    df["match_score"] = np.round(scores * 100, 1)
    return df.sort_values(by=["match_score", "rating"], ascending=[False, False]).head(top_k)


def answer_from_lesson(lesson_text: str, question: str) -> str:
    """Offline extractive study assistant using sentence-level TF-IDF similarity."""
    if not question or not question.strip():
        return "Ask a specific question about this lesson to retrieve the most relevant sentence."

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", lesson_text.strip()) if s.strip()]
    if not sentences:
        return lesson_text

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(sentences + [question])
    sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    best_idx = int(np.argmax(sims))

    if sims[best_idx] == 0.0:
        return f"No exact keyword overlap found. Key takeaway: {sentences[0]}"
    return f"Relevant takeaway ({sims[best_idx]*100:.0f}% match): {sentences[best_idx]}"


def segment_learners(learners_df: pd.DataFrame, n_clusters: int = 3) -> pd.DataFrame:
    """Cluster learners into study-path cohorts using scaled engagement metrics."""
    features = ["weekly_study_hours", "avg_quiz_score", "completion_rate"]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(learners_df[features])

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    labels = model.fit_predict(scaled)

    result = learners_df.copy()
    result["cluster_id"] = labels

    # Label clusters deterministically by average quiz score rank
    cluster_means = result.groupby("cluster_id")["avg_quiz_score"].mean().sort_values()
    cohort_names = ["Foundational Support", "Steady Explorer", "Fast-Track Achiever"]
    mapping = {
        cid: cohort_names[min(rank, len(cohort_names) - 1)]
        for rank, cid in enumerate(cluster_means.index)
    }
    result["cohort"] = result["cluster_id"].map(mapping)
    return result
