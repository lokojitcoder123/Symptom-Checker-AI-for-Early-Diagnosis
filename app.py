"""Streamlit interface for preliminary symptom-condition insights.

Run with:
    streamlit run app.py

This application intentionally stores no user symptom selections or predictions.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.predict import load_prediction_artifacts, predict_top3

DISCLAIMER = (
    "This tool provides preliminary insights only and is NOT a medical diagnosis. "
    "Consult a qualified doctor."
)
EMERGENCY_SYMPTOMS = {"shortness_of_breath", "chest_pain"}
PRIMARY_BLUE = "#257de0"
INK = "#191919"
GRID = "#e7e7e7"


def display_name(symptom: str) -> str:
    """Convert a stored snake_case symptom name to a reader-friendly label."""
    return symptom.replace("_", " ").title()


@st.cache_resource(show_spinner="Loading the trained model...")
def load_app_metadata() -> tuple[str, ...]:
    """Cache model loading and expose its saved training feature order."""
    _, _, feature_columns = load_prediction_artifacts()
    return feature_columns


def prediction_chart(results: list[tuple[str, float]]) -> plt.Figure:
    """Create an accessible horizontal bar chart for the three probabilities."""
    labels = [condition for condition, _ in results][::-1]
    percentages = [probability * 100 for _, probability in results][::-1]

    figure, axis = plt.subplots(figsize=(8, 3.5))
    bars = axis.barh(labels, percentages, color=PRIMARY_BLUE, height=0.55)
    for bar, percentage in zip(bars, percentages):
        axis.text(
            min(percentage + 1.5, 98),
            bar.get_y() + bar.get_height() / 2,
            f"{percentage:.1f}%",
            va="center",
            ha="left",
            color=INK,
            fontsize=10,
        )

    axis.set_xlim(0, 100)
    axis.set_xlabel("Predicted likelihood (%)", color=INK)
    axis.set_title("Top 3 Preliminary Condition Insights", color=INK, weight="bold", pad=12)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(colors=INK)
    figure.tight_layout()
    return figure


def main() -> None:
    """Render the symptom selector and preliminary top-three prediction display."""
    st.set_page_config(page_title="Symptom Checker AI", page_icon="🩺", layout="wide")
    st.title("🩺 Symptom Checker AI")
    st.write("Select symptoms to receive top-three condition likelihoods from a demonstration ML model.")
    st.error(DISCLAIMER, icon="⚠️")

    with st.sidebar:
        st.header("About this project")
        st.write(
            "MediScan Diagnostics' beginner ML demonstration uses a scikit-learn "
            "classifier to compare selected symptoms with training patterns."
        )
        st.subheader("Important limitations")
        st.markdown(
            "- Demonstration data may be synthetic\n"
            "- Only a small set of symptoms is considered\n"
            "- Symptom severity and duration are not captured\n"
            "- This app does not store user data"
        )
        st.error("For urgent or worsening symptoms, contact a qualified healthcare professional.")

    try:
        feature_columns = load_app_metadata()
    except FileNotFoundError as error:
        st.warning("No trained model is available yet.")
        st.code("python -m src.generate_data\npython -m src.train")
        st.stop()
    except Exception as error:  # Keep user-facing model-load errors actionable.
        st.error(f"Could not load the prediction model: {error}")
        st.stop()

    selected_symptoms = st.multiselect(
        "Which symptoms are you experiencing?",
        options=list(feature_columns),
        format_func=display_name,
        help="Choose symptoms only; the application does not save your choices.",
    )

    if EMERGENCY_SYMPTOMS.intersection(selected_symptoms):
        st.error("Seek medical attention immediately.", icon="🚨")

    if st.button("Check Symptoms", type="primary"):
        if len(selected_symptoms) < 2:
            st.info("Please select at least 2 symptoms for a more useful preliminary insight.")
            return

        results = predict_top3(selected_symptoms)
        top_probability = results[0][1]
        if top_probability < 0.50:
            st.warning("Results uncertain - please consult a doctor.", icon="⚠️")

        st.pyplot(prediction_chart(results), clear_figure=True)
        results_table = pd.DataFrame(results, columns=["Condition", "Probability"])
        results_table.insert(0, "Rank", range(1, len(results_table) + 1))
        results_table["Likelihood"] = results_table["Probability"].map(lambda value: f"{value:.1%}")
        st.dataframe(
            results_table[["Rank", "Condition", "Likelihood"]],
            use_container_width=True,
            hide_index=True,
        )
        st.caption(DISCLAIMER)


if __name__ == "__main__":
    main()
