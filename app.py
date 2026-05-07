import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path("student_dropout_model.pkl")
FEATURES_PATH = Path("feature_columns.pkl")
MODEL_INFO_PATH = Path("best_model_info.json")
DEFAULT_FEATURE_COLUMNS = [
    "total_clicks",
    "number_of_activities",
    "unique_materials",
    "days_since_last",
    "avg_score",
    "num_assessments",
]
DEFAULT_MODEL_NAME = "Student Dropout Classifier"
PAGE_ICON = "📊"

st.set_page_config(
    page_title="Student Dropout Risk Assessment",
    page_icon=PAGE_ICON,
    layout="wide",
)

st.markdown(
    """
    <style>
    .dashboard-card {
        background: #ffffff;
        color :#000000;
        border-radius: 16px;
        padding: 20px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.08);
        margin-bottom: 20px;
    }
    .dashboard-highlight {
        color: #0f4c81;
        font-weight: 600;
    }
    .dashboard-small {
        color: #667085;
    }
    .status-card {
        padding: 1.4rem;
        border-radius: 16px;
        background: #f8fafc;
        color :#000000;
        border: 1px solid #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_resources():
    model = None
    feature_columns = DEFAULT_FEATURE_COLUMNS
    model_name = DEFAULT_MODEL_NAME

    if MODEL_PATH.exists() and FEATURES_PATH.exists():
        model = joblib.load(MODEL_PATH)
        feature_columns = joblib.load(FEATURES_PATH)

    if MODEL_INFO_PATH.exists():
        try:
            model_info = json.loads(MODEL_INFO_PATH.read_text())
            model_name = model_info.get("model_name", DEFAULT_MODEL_NAME)
        except Exception:
            model_name = DEFAULT_MODEL_NAME

    return model, feature_columns, model_name


def init_session_state(feature_columns):
    for feature in feature_columns:
        if feature not in st.session_state:
            st.session_state[feature] = 0.0 if feature == "avg_score" else 0

    if "prediction" not in st.session_state:
        st.session_state.prediction = None
    if "probability" not in st.session_state:
        st.session_state.probability = None
    if "probability_available" not in st.session_state:
        st.session_state.probability_available = False
    if "model_ready" not in st.session_state:
        st.session_state.model_ready = False


def get_input_dataframe(feature_columns):
    values = {feature: st.session_state.get(feature, 0.0 if feature == "avg_score" else 0) for feature in feature_columns}
    return pd.DataFrame([values], columns=feature_columns)


def run_prediction(model, input_df):
    prediction = int(model.predict(input_df)[0])
    probability = None
    probability_available = False

    if hasattr(model, "predict_proba"):
        try:
            probability = float(model.predict_proba(input_df)[0][1])
            probability_available = True
        except Exception:
            probability = None
            probability_available = False

    return prediction, probability, probability_available


def get_active_estimator(model):
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        return model.named_steps["classifier"]
    return model


def get_feature_importance(model, feature_columns):
    estimator = get_active_estimator(model)

    signed_df = None
    absolute_df = None

    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_)
        if values.shape[0] != len(feature_columns):
            values = values[: len(feature_columns)]
        absolute_df = pd.DataFrame(
            {"feature": feature_columns, "importance": values}
        ).sort_values("importance", ascending=False)
    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_).ravel()
        if coefficients.shape[0] != len(feature_columns):
            coefficients = coefficients[: len(feature_columns)]
        signed_df = pd.DataFrame(
            {"feature": feature_columns, "coefficient": coefficients}
        ).sort_values("coefficient")
        absolute_df = pd.DataFrame(
            {"feature": feature_columns, "importance": np.abs(coefficients)}
        ).sort_values("importance", ascending=False)
    else:
        return None

    return {
        "signed_df": signed_df,
        "absolute_df": absolute_df,
    }


def plot_feature_importance_charts(importance_result):
    if importance_result is None:
        return

    signed_df = importance_result.get("signed_df")
    absolute_df = importance_result.get("absolute_df")

    if signed_df is not None:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        colors = ["green" if value < 0 else "red" for value in signed_df["coefficient"]]
        ax.barh(signed_df["feature"], signed_df["coefficient"], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Signed Coefficient")
        ax.set_title("Signed Feature Coefficients")
        st.pyplot(fig)
        plt.close(fig)

    if absolute_df is not None:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(absolute_df["feature"], absolute_df["importance"], color="steelblue")
        ax.set_xlabel("Absolute Importance")
        ax.set_title("Absolute Feature Importance")
        st.pyplot(fig)
        plt.close(fig)


def get_feature_direction_messages(importance_result):
    if importance_result is None or importance_result.get("signed_df") is None:
        return []

    messages = []
    signed_df = importance_result["signed_df"].set_index("feature")
    for feature, text in [
        ("total_clicks", "Higher total clicks reduce dropout risk."),
        ("num_assessments", "More assessments reduce dropout risk."),
        ("unique_materials", "More viewed materials reduce dropout risk."),
    ]:
        if feature not in signed_df.index:
            continue
        coef = float(signed_df.at[feature, "coefficient"])
        if coef < 0:
            messages.append(("success", text))
        else:
            messages.append(("warning", f"This feature behaves opposite to the expected educational logic. This may be caused by dataset bias, feature leakage, or correlation with late-course activity."))
    return messages


def make_risk_indicators(values):
    """Generate risk indicators based on feature values."""
    indicators = []
    positive_indicators = []

    if values["days_since_last"] >= 14:
        indicators.append("⚠️ Long inactivity period (14+ days) - Strong dropout risk signal")
    if values["total_clicks"] < 50:
        indicators.append("⚠️ Low platform engagement - Limited interaction with course")
    else:
        positive_indicators.append("✓ Good platform engagement - High interaction level")

    if values["avg_score"] < 50:
        indicators.append("⚠️ Low assessment performance - Academic difficulty detected")
    else:
        positive_indicators.append("✓ Strong assessment performance - Academic success")

    if values["num_assessments"] == 0:
        indicators.append("⚠️ No assessment participation - No commitment shown")
    else:
        positive_indicators.append("✓ Active assessment participation - Student commitment")

    if values["unique_materials"] < 5:
        indicators.append("⚠️ Limited learning material coverage - Narrow engagement")
    else:
        positive_indicators.append("✓ Broad material exploration - Active learning behavior")

    return indicators, positive_indicators


def make_recommendations(prediction, values):
    recommendations = []

    if prediction == 1:
        recommendations.extend(
            [
                "Contact the student with a support message.",
                "Recommend easier or prerequisite learning materials.",
                "Encourage the student to complete at least one assessment.",
                "Send reminder notifications about course activity.",
                "Offer mentor or instructor support.",
            ]
        )
    else:
        recommendations.extend(
            [
                "Encourage the student to continue their progress.",
                "Recommend the next learning milestone.",
                "Suggest advanced materials if the score is strong.",
            ]
        )

    if values["days_since_last"] >= 14:
        recommendations.append("Send re-engagement reminder.")
    if values["avg_score"] < 50:
        recommendations.append("Recommend revision content.")
    if values["total_clicks"] < 50:
        recommendations.append("Encourage more interaction with course materials.")
    if values["num_assessments"] == 0:
        recommendations.append("Ask the student to complete the first assessment.")

    return recommendations


def render_sidebar(model_name, feature_columns, model_present):
    st.sidebar.header("📋 Model Information")
    st.sidebar.write(f"**Model name:** {model_name}")
    st.sidebar.write(f"**Feature count:** {len(feature_columns)}")
    st.sidebar.write("**Input features:**")
    for feature in feature_columns:
        st.sidebar.write(f"- {feature}")
    st.sidebar.markdown(
        "---"
        "\n**Model Logic:**\n"
        "- Students with **high engagement** (clicks, activities, materials) are **significantly less likely to withdraw**\n"
        "- Students with **active assessment participation** show strong commitment and **reduced dropout risk**\n"
        "- Students with **long periods of inactivity** (high days_since_last) are at **severe risk of withdrawal**\n"
        "- **Strong assessment performance** indicates academic success and **lowers dropout probability**"
    )
    if not model_present:
        st.sidebar.warning("Model resources are not available. Please run train_model.py first.")


def render_header():
    st.markdown(
        "<div class='dashboard-card'>"
        "<h1>📊 Student Dropout Risk Assessment</h1>"
        "<p class='dashboard-small'>AI-powered prediction system to identify students at risk of withdrawing using machine learning.</p>"
        "</div>",
        unsafe_allow_html=True,
    )


def main():
    model, feature_columns, model_name = load_resources()
    model_present = model is not None

    init_session_state(feature_columns)

    render_header()
    render_sidebar(model_name, feature_columns, model_present)

    tabs = st.tabs([
        "👤 Student Profile",
        "📊 Risk Assessment",
        "📈 Feature Importance Analysis",
        "💡 Recommendations",
        "👤 Complete Student Profile",
    ])

    with tabs[0]:
        st.markdown("""<div class='dashboard-card'>""" "<h2>Student Profile</h2>" "</div>""", unsafe_allow_html=True)
        engagement_expander = st.expander("Engagement Metrics", expanded=True)
        with engagement_expander:
            left, right = st.columns(2)
            with left:
                st.number_input(
                    "Total clicks",
                    min_value=0,
                    step=1,
                    key="total_clicks",
                    help="Platform clicks across the course. Higher values indicate strong engagement and are associated with lower dropout risk.",
                )
                st.number_input(
                    "Unique materials viewed",
                    min_value=0,
                    step=1,
                    key="unique_materials",
                    help="Different course materials accessed. Indicates active learning behavior. Higher values reduce dropout risk.",
                )
            with right:
                st.number_input(
                    "Number of activities",
                    min_value=0,
                    step=1,
                    key="number_of_activities",
                    help="Activities completed by the student. Higher activity participation indicates engagement and reduces dropout risk.",
                )
                st.number_input(
                    "Days since last activity",
                    min_value=0,
                    step=1,
                    key="days_since_last",
                    help="Days of inactivity. Long periods without activity indicate disengagement and increase dropout risk.",
                )

        performance_expander = st.expander("Assessment Performance", expanded=True)
        with performance_expander:
            left, right = st.columns(2)
            with left:
                st.number_input(
                    "Average score",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(st.session_state.get("avg_score", 0.0)),
                    step=0.1,
                    key="avg_score",
                    help="Average assessment score. Higher scores reflect academic success and reduce dropout risk.",
                )
            with right:
                st.number_input(
                    "Number of assessments",
                    min_value=0,
                    step=1,
                    key="num_assessments",
                    help="Assessments taken by the student. Higher participation shows commitment and reduces dropout risk.",
                )

        st.markdown(
            "<div class='dashboard-card'>"
            "<h3>Feature Guide</h3>"
            "<p class='dashboard-small'><strong>Key Insight:</strong> Students with high engagement (clicks, activities, materials), "
            "active assessment participation, and strong scores are significantly less likely to withdraw. "
            "Long periods of inactivity are the strongest dropout indicators.</p>"
            "</div>",
            unsafe_allow_html=True,
        )

    with tabs[1]:
        st.markdown("""<div class='dashboard-card'>""" "<h2>Risk Assessment</h2>" "</div>""", unsafe_allow_html=True)
        input_df = get_input_dataframe(feature_columns)

        if not model_present:
            st.error("Prediction is unavailable because the trained model is missing.")
        else:
            if st.button("Predict Risk"):
                prediction, probability, probability_available = run_prediction(model, input_df)
                st.session_state.prediction = prediction
                st.session_state.probability = probability
                st.session_state.probability_available = probability_available
                st.session_state.model_ready = True

            if st.session_state.model_ready:
                if st.session_state.prediction == 1:
                    st.markdown(
                        "<div class='status-card'>"
                        "<h2>High Risk ⚠️</h2>"
                        "<p>⚠️ Student is likely to withdraw.</p>"
                        "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        "<div class='status-card'>"
                        "<h2>Low Risk ✅</h2>"
                        "<p>✅ Student is not likely to withdraw.</p>"
                        "</div>",
                        unsafe_allow_html=True,
                    )

                if st.session_state.probability_available:
                    probability_value = st.session_state.probability * 100
                    st.metric("Probability", f"{probability_value:.2f}%")
                    st.progress(int(min(max(probability_value, 0), 100)))
                else:
                    st.info("Probability is not available for this model.")

                st.write("**Decision Threshold:** 50.0%")
                st.write("---")
                st.write("### Input snapshot")
                st.dataframe(input_df)
            else:
                st.info("Enter the student profile values and click Predict Risk to see the outcome.")

    with tabs[2]:
        st.markdown("""<div class='dashboard-card'>""" "<h2>Feature Importance Analysis</h2>" "</div>""", unsafe_allow_html=True)
        if model_present:
            importance_result = get_feature_importance(model, feature_columns)
            if importance_result is not None:
                plot_feature_importance_charts(importance_result)
                direction_messages = get_feature_direction_messages(importance_result)
                for level, message in direction_messages:
                    if level == "success":
                        st.success(message)
                    else:
                        st.warning(message)
            else:
                st.warning("Feature importance is not available for this model.")
        else:
            st.warning("Cannot analyze feature importance because the model is missing.")

        st.markdown("<h3>⚡ Key Risk Indicators</h3>", unsafe_allow_html=True)
        current_values = {feature: st.session_state.get(feature, 0) for feature in feature_columns}
        risk_indicators, positive_indicators = make_risk_indicators(current_values)

        if positive_indicators:
            st.markdown("<h4 style='color: green;'>Positive Signals ✓</h4>", unsafe_allow_html=True)
            for indicator in positive_indicators:
                st.write(f"- {indicator}")

        if risk_indicators:
            st.markdown("<h4 style='color: red;'>Risk Signals ⚠️</h4>", unsafe_allow_html=True)
            for indicator in risk_indicators:
                st.write(f"- {indicator}")

        if not risk_indicators and not positive_indicators:
            st.write("No strong indicators detected for the current input values.")

    with tabs[3]:
        st.markdown("""<div class='dashboard-card'>""" "<h2>Recommendations</h2>" "</div>""", unsafe_allow_html=True)
        if st.session_state.model_ready:
            current_values = {feature: st.session_state.get(feature, 0) for feature in feature_columns}
            recs = make_recommendations(st.session_state.prediction, current_values)
            for item in recs:
                st.write(f"- {item}")
        else:
            st.info("Generate a prediction first to receive personalized recommendations.")

    with tabs[4]:
        st.markdown("""<div class='dashboard-card'>""" "<h2>Complete Student Profile</h2>" "</div>""", unsafe_allow_html=True)
        full_df = get_input_dataframe(feature_columns)
        st.dataframe(full_df)

        summary_cols = st.columns(3)
        summary_cols[0].metric("Total clicks", full_df.at[0, "total_clicks"])
        summary_cols[0].metric("Number of activities", full_df.at[0, "number_of_activities"])
        summary_cols[1].metric("Unique materials", full_df.at[0, "unique_materials"])
        summary_cols[1].metric("Days since last activity", full_df.at[0, "days_since_last"])
        summary_cols[2].metric("Average score", f"{full_df.at[0, 'avg_score']:.1f}")
        summary_cols[2].metric("Number of assessments", full_df.at[0, "num_assessments"])


if __name__ == "__main__":
    main()
