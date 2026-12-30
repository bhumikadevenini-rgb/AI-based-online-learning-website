"""
AI-Based Online Learning Platform (Streamlit App)
------------------------------------------------
A local, zero-API-key learning portal featuring:
  1. TF-IDF + Cosine Similarity course recommendations
  2. Lesson reader, offline extractive study tutor, and interactive quizzes
  3. K-Means learner cohort segmentation & engagement analytics
"""

from pathlib import Path
import altair as alt
import streamlit as st

from data_generator import ensure_datasets
from recommender import answer_from_lesson, recommend_courses, segment_learners

st.set_page_config(
    page_title="AI Learning Studio",
    page_icon="🎓",
    layout="wide",
)


@st.cache_data
def load_data():
    """Cache course catalog and learner progress datasets."""
    data_dir = Path(__file__).parent / "data"
    return ensure_datasets(data_dir)


def main():
    st.title("🎓 AI-Based Online Learning Platform")
    st.caption("100% open-source & offline-ready • TF-IDF Recommendations • Study Tutor • K-Means Analytics")

    courses_df, learners_df = load_data()

    # Sidebar controls
    with st.sidebar:
        st.header("Learning Preferences")
        goal_query = st.text_input(
            "What do you want to learn?",
            placeholder="e.g., machine learning pipelines, sql joins, streamlit",
        )
        level_filter = st.selectbox("Difficulty Level", ["All", "Beginner", "Intermediate"])
        top_k = st.slider("Recommendations to show", min_value=2, max_value=6, value=4)
        st.divider()
        st.metric("Total Courses", len(courses_df))
        st.metric("Active Learners", len(learners_df))

    tab_recs, tab_classroom, tab_analytics = st.tabs(
        ["🔍 AI Course Recommender", "📖 Lesson & AI Tutor", "📊 Learner Analytics"]
    )

    # Tab 1: Course Recommendations
    with tab_recs:
        st.subheader("Personalized Course Matches")
        recs = recommend_courses(courses_df, goal_query, level_filter=level_filter, top_k=top_k)

        if recs.empty:
            st.info("No courses match that filter combination.")
        else:
            for _, row in recs.iterrows():
                with st.container(border=True):
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        st.markdown(f"### {row['title']}")
                        st.write(row["description"])
                        st.caption(
                            f"Category: **{row['category']}** • Level: **{row['level']}** • "
                            f"Duration: **{row['duration_hours']}h** • Rating: ⭐ {row['rating']}"
                        )
                    with col2:
                        st.metric("Match Score", f"{row['match_score']}%")

    # Tab 2: Classroom, Offline Tutor & Quiz
    with tab_classroom:
        st.subheader("Interactive Classroom")
        selected_title = st.selectbox("Select a course", courses_df["title"].tolist())
        course = courses_df[courses_df["title"] == selected_title].iloc[0]

        st.markdown(f"**Lesson Summary:** {course['lesson_summary']}")

        st.markdown("#### Offline AI Study Tutor")
        tutor_q = st.text_input("Ask a question grounded in this lesson")
        if tutor_q:
            st.success(answer_from_lesson(course["lesson_summary"], tutor_q))

        st.markdown("#### Quick Knowledge Check")
        options = str(course["quiz_options"]).split("|")
        chosen = st.radio(course["quiz_q"], options, index=None)
        if st.button("Check Answer"):
            if chosen is None:
                st.warning("Please choose an option first.")
            elif chosen == course["quiz_answer"]:
                st.success("Correct! Great job.")
            else:
                st.error(f"Not quite. Correct answer: **{course['quiz_answer']}**")

    # Tab 3: Learner Analytics & K-Means Segmentation
    with tab_analytics:
        st.subheader("Learner Cohort Segmentation (K-Means)")
        segmented = segment_learners(learners_df, n_clusters=3)

        c1, c2, c3 = st.columns(3)
        c1.metric("Avg Weekly Hours", f"{segmented['weekly_study_hours'].mean():.1f}h")
        c2.metric("Avg Quiz Score", f"{segmented['avg_quiz_score'].mean():.1f}%")
        c3.metric("Avg Completion", f"{segmented['completion_rate'].mean()*100:.1f}%")

        chart = (
            alt.Chart(segmented)
            .mark_circle(size=75, opacity=0.8)
            .encode(
                x=alt.X("weekly_study_hours:Q", title="Weekly Study Hours"),
                y=alt.Y("avg_quiz_score:Q", title="Average Quiz Score (%)"),
                color=alt.Color("cohort:N", title="Learner Cohort"),
                tooltip=["learner_id", "cohort", "weekly_study_hours", "avg_quiz_score", "completion_rate"],
            )
            .properties(height=380)
        )
        st.altair_chart(chart, use_container_width=True)

        st.dataframe(segmented.head(15), use_container_width=True)


if __name__ == "__main__":
    main()
