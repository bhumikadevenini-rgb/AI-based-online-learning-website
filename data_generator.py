"""Synthetic dataset generator for the AI-based online learning platform."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_learner_progress(n_learners: int = 120, seed: int = 42) -> pd.DataFrame:
    """Generate realistic learner engagement and quiz performance records."""
    rng = np.random.default_rng(seed)
    categories = [
        "Programming",
        "Data Science",
        "Machine Learning",
        "NLP",
        "Data Engineering",
        "AI Systems",
        "MLOps & Apps",
    ]
    rows = []
    for idx in range(1, n_learners + 1):
        cohort = idx % 3
        if cohort == 0:
            hours = float(np.clip(rng.normal(14.0, 3.0), 6.0, 25.0))
            quiz = float(np.clip(rng.normal(88.0, 6.5), 65.0, 100.0))
            completion = float(np.clip(rng.normal(0.86, 0.09), 0.5, 1.0))
        elif cohort == 1:
            hours = float(np.clip(rng.normal(7.5, 2.0), 3.0, 13.0))
            quiz = float(np.clip(rng.normal(74.0, 8.0), 50.0, 95.0))
            completion = float(np.clip(rng.normal(0.58, 0.12), 0.25, 0.85))
        else:
            hours = float(np.clip(rng.normal(3.2, 1.2), 1.0, 7.0))
            quiz = float(np.clip(rng.normal(54.0, 9.0), 30.0, 75.0))
            completion = float(np.clip(rng.normal(0.28, 0.10), 0.05, 0.55))

        rows.append(
            {
                "learner_id": f"LRN-{idx:03d}",
                "weekly_study_hours": round(hours, 1),
                "avg_quiz_score": round(quiz, 1),
                "completion_rate": round(completion, 2),
                "favorite_category": categories[idx % len(categories)],
            }
        )
    return pd.DataFrame(rows)


def ensure_datasets(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load CSV datasets if present; otherwise generate fallback data."""
    data_dir.mkdir(parents=True, exist_ok=True)
    courses_path = data_dir / "courses.csv"
    learners_path = data_dir / "learner_progress.csv"

    if courses_path.exists():
        courses_df = pd.read_csv(courses_path)
    else:
        courses_df = pd.DataFrame(
            [
                {
                    "course_id": "CRS-101",
                    "title": "Python Fundamentals for Data Science",
                    "category": "Programming",
                    "level": "Beginner",
                    "duration_hours": 8.0,
                    "rating": 4.8,
                    "skills": "python variables loops functions",
                    "description": "Core Python for data analysis.",
                    "lesson_summary": "Python uses indentation and rich built-in collections.",
                    "quiz_q": "Which type stores key-value pairs?",
                    "quiz_options": "List|Tuple|Dictionary|Set",
                    "quiz_answer": "Dictionary",
                }
            ]
        )
        courses_df.to_csv(courses_path, index=False)

    if learners_path.exists():
        learners_df = pd.read_csv(learners_path)
    else:
        learners_df = generate_learner_progress()
        learners_df.to_csv(learners_path, index=False)

    return courses_df, learners_df
