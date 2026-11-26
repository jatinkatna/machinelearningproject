
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MachineGuard AI",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .stApp {
        background-color: #0B1120;
        color: #E5E7EB;
    }

    [data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #263449;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    div[data-testid="stMetric"] {
        background: #151F30;
        border: 1px solid #263449;
        padding: 18px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #9CAFC4;
    }

    div[data-testid="stMetricValue"] {
        color: #38D9A9;
    }

    .hero {
        background: linear-gradient(120deg, #14243A, #102C38);
        padding: 28px;
        border: 1px solid #29445B;
        border-radius: 16px;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: #FFFFFF;
        font-size: 34px;
        margin-bottom: 5px;
    }

    .hero p {
        color: #A8B8CB;
        margin-bottom: 0;
    }

    .section-label {
        color: #38D9A9;
        font-size: 12px;
        letter-spacing: 2px;
        font-weight: bold;
    }

    .info-card {
        background: #151F30;
        border: 1px solid #263449;
        border-radius: 12px;
        padding: 18px;
    }

    div.stButton > button[kind="primary"] {
        background-color: #0D9488;
        border: none;
        color: white;
        border-radius: 8px;
        font-weight: 600;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #0F766E;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_models():
    model = joblib.load("xgboost_model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    return model, preprocessor
try:
    model, preprocessor = load_models()
except Exception as e:
    st.error(f"Unable to load ML model: {e}")
    st.stop()


@st.cache_resource
def load_shap_explainer(_model):
    # Create the explainer only after the trained model is loaded.
    return shap.TreeExplainer(_model)


try:
    explainer = load_shap_explainer(model)
except Exception as e:
    explainer = None
    shap_load_error = str(e)


THRESHOLD = 0.30

# Final untouched test-set results
FINAL_METRICS = {
    "accuracy": 99.13,
    "precision": 86.54,
    "recall": 88.24,
    "f1": 87.38
}

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def predict_machine(input_df):
    processed = preprocessor.transform(input_df)

    probability = model.predict_proba(processed)[0][1]
    prediction = int(probability >= THRESHOLD)

    return probability, prediction, processed


def get_feature_importance():
    try:
        names = preprocessor.get_feature_names_out()
        values = model.feature_importances_

        if len(names) != len(values):
            return None

        importance = pd.DataFrame({
            "Feature": names,
            "Importance": values
        })

        return importance.sort_values(
            "Importance", ascending=False
        )

    except Exception:
        return None


def record_prediction(machine_type, probability, prediction):
    st.session_state.prediction_history.append({
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Machine Type": machine_type,
        "Failure Score (%)": round(probability * 100, 2),
        "Prediction": "Potential Failure" if prediction else "Normal"
    })


def make_input(machine_type, air, process, speed, torque, wear):
    return pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air,
        "Process temperature [K]": process,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
        "Temperature Difference [K]": process - air
    }])


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## ⚙️ MachineGuard AI")
    st.caption("INDUSTRIAL INTELLIGENCE PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Machine Diagnostics",
            "Model Intelligence",
            "Batch Predictions",
            "Maintenance Center"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### MODEL STATUS")
    st.success("XGBoost Model Loaded")

    st.markdown("### CONFIGURATION")
    st.caption("Classification threshold: 0.30")
    st.caption("Dataset: UCI AI4I 2020")
    st.caption("Model: XGBoost Classifier")

    st.divider()
    st.caption("MachineGuard AI | ML Project")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="section-label">PREDICTIVE MAINTENANCE SYSTEM</div>
    <h1>Industrial Intelligence</h1>
    <p>Machine health assessment powered by Machine Learning.</p>
</div>
""", unsafe_allow_html=True)


# ==================================================
# PAGE 1: OVERVIEW
# ==================================================

if page == "Overview":

    st.subheader("System Overview")
    st.caption("Model benchmark results and application activity.")

    history = pd.DataFrame(st.session_state.prediction_history)

    total_predictions = len(history)

    potential_failures = (
        int((history["Prediction"] == "Potential Failure").sum())
        if total_predictions else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Model Accuracy", "99.13%")
    col2.metric("Failure Recall", "88.24%")
    col3.metric("Predictions Run", total_predictions)
    col4.metric("Potential Failure Alerts", potential_failures)

    st.divider()

    left, right = st.columns([1.3, 1])

    with left:
        st.subheader("Model Performance")

        metric_df = pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
            "Score": [
                FINAL_METRICS["accuracy"],
                FINAL_METRICS["precision"],
                FINAL_METRICS["recall"],
                FINAL_METRICS["f1"]
            ]
        })

        fig = px.bar(
            metric_df,
            x="Score",
            y="Metric",
            orientation="h",
            text="Score",
            color="Score",
            color_continuous_scale=["#155E75", "#2DD4BF"]
        )

        fig.update_layout(
            template="plotly_dark",
            height=320,
            xaxis_title="Score (%)",
            yaxis_title="",
            coloraxis_showscale=False,
            paper_bgcolor="#0B1120",
            plot_bgcolor="#0B1120"
        )

        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Final Test Confusion Matrix")

        cm = np.array([
            [1442, 7],
            [6, 45]
        ])

        fig = px.imshow(
            cm,
            text_auto=True,
            x=["Predicted Normal", "Predicted Failure"],
            y=["Actual Normal", "Actual Failure"],
            color_continuous_scale="Teal"
        )

        fig.update_layout(
            template="plotly_dark",
            height=320,
            paper_bgcolor="#0B1120",
            plot_bgcolor="#0B1120",
            coloraxis_showscale=False
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Recent Prediction Activity")

    if not history.empty:
        st.dataframe(
            history.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No predictions have been generated in this session yet.")

    st.caption(
        "Performance metrics come from the final 1,500-record test set. "
        "Prediction activity reflects only this application session."
    )


# ==================================================
# PAGE 2: MACHINE DIAGNOSTICS
# ==================================================

elif page == "Machine Diagnostics":

    st.subheader("Machine Diagnostics")
    st.caption("Enter machine operating parameters for an AI-based assessment.")

    with st.form("diagnostic_form"):

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Machine Information")

            machine_type = st.selectbox(
                "Machine Type",
                ["L", "M", "H"]
            )

            air_temp = st.number_input(
                "Air Temperature (K)",
                min_value=250.0,
                max_value=350.0,
                value=300.0,
                step=0.1
            )

            process_temp = st.number_input(
                "Process Temperature (K)",
                min_value=250.0,
                max_value=400.0,
                value=310.0,
                step=0.1
            )

        with col2:
            st.markdown("### Operating Parameters")

            speed = st.number_input(
                "Rotational Speed (rpm)",
                min_value=500,
                max_value=5000,
                value=1500
            )

            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                max_value=100.0,
                value=40.0,
                step=0.1
            )

            wear = st.number_input(
                "Tool Wear (minutes)",
                min_value=0,
                max_value=300,
                value=100
            )

        submitted = st.form_submit_button(
            "⚡ Analyse Machine Condition",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if process_temp < air_temp:
            st.error("Process temperature cannot be lower than air temperature.")
        else:

            input_df = make_input(
                machine_type,
                air_temp,
                process_temp,
                speed,
                torque,
                wear
            )

            probability, prediction, processed_data = predict_machine(input_df)

            record_prediction(
                machine_type,
                probability,
                prediction
            )

            st.divider()
            st.subheader("AI Diagnostic Report")

            score_col, status_col = st.columns([1, 1])

            with score_col:
                st.metric(
                    "Model-estimated failure score",
                    f"{probability * 100:.2f}%"
                )

                st.progress(float(probability))

                st.caption(
                    f"Classification threshold: {THRESHOLD * 100:.0f}%"
                )

            with status_col:
                if prediction == 1:
                    st.error("⚠️ POTENTIAL FAILURE")
                    st.write(
                        "The model score meets or exceeds the "
                        "selected classification threshold."
                    )
                else:
                    st.success("✓ NORMAL CLASSIFICATION")
                    st.write(
                        "The model score is below the selected "
                        "classification threshold."
                    )

            st.markdown("### Recorded Operating Conditions")

            st.dataframe(
                input_df,
                use_container_width=True,
                hide_index=True
            )

            st.markdown("### Diagnostic Guidance")

            if prediction == 1:
                st.warning(
                    "Prioritise a physical inspection. Review torque, "
                    "rotational speed, tool wear and thermal conditions. "
                    "This is a recommendation for investigation, not "
                    "a confirmed mechanical fault."
                )
            else:
                st.info(
                    "The model did not flag this input as a potential "
                    "failure. Continue routine monitoring and scheduled "
                    "maintenance."
                )
            
            st.divider()
            st.subheader("🧠 Explainable AI — SHAP Analysis")

            st.write(
                "See how each operating parameter influenced "
                "the model's prediction."
            )

            st.markdown("### 🧠 Explainable AI — SHAP Analysis")

            st.write(
                "See how each operating parameter influenced "
                "the model's prediction."
            )

            if explainer is None:
                st.warning(
                    "SHAP explainer could not be initialized: "
                    + shap_load_error
                )
            else:
                try:
                    with st.spinner("Calculating SHAP explanations..."):
                        shap_result = explainer(processed_data)

                        shap_values = np.asarray(shap_result.values)
                        base_values = np.asarray(shap_result.base_values)

                        # Select the failure-class output when SHAP
                        # returns separate outputs for both classes.
                        if shap_values.ndim == 3:
                            values = shap_values[0, :, 1]
                        elif shap_values.ndim == 2:
                            values = shap_values[0]
                        else:
                            raise ValueError(
                                f"Unexpected SHAP values shape: {shap_values.shape}"
                            )

                        if base_values.ndim >= 2:
                            base_value = float(base_values.reshape(1, -1)[0, -1])
                        else:
                            base_value = float(base_values.reshape(-1)[0])

                        # Convert sparse preprocessor output to a dense row
                        # for the SHAP Explanation object.
                        if hasattr(processed_data, "toarray"):
                            explanation_data = processed_data.toarray()[0]
                        else:
                            explanation_data = np.asarray(processed_data)[0]

                        feature_names = preprocessor.get_feature_names_out()

                        if len(values) != len(feature_names):
                            raise ValueError(
                                "SHAP feature count does not match preprocessor output."
                            )

                        explanation = shap.Explanation(
                            values=values,
                            base_values=base_value,
                            data=explanation_data,
                            feature_names=feature_names
                        )

                        st.markdown("#### Individual Feature Contributions")

                        import matplotlib.pyplot as plt

                        plt.close("all")
                        shap.plots.waterfall(
                            explanation,
                            max_display=8,
                            show=False
                        )

                        fig = plt.gcf()
                        fig.set_size_inches(10, 5)
                        st.pyplot(fig, clear_figure=True)
                        plt.close(fig)

                    st.caption(
                        "SHAP values explain the model's raw output "
                        "(log-odds). Positive values push the prediction "
                        "towards failure; negative values push it away."
                    )

                except Exception as e:
                    st.error(f"Could not generate the SHAP explanation: {e}")


            st.caption(
                "The score is a model output, not a calibrated real-world "
                "failure probability or a live sensor measurement."
            )


# ==================================================
# PAGE 3: MODEL INTELLIGENCE
# ==================================================

elif page == "Model Intelligence":

    st.subheader("Model Intelligence")
    st.caption("Understand how the trained XGBoost classifier performs.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", "99.13%")
    col2.metric("Precision", "86.54%")
    col3.metric("Recall", "88.24%")
    col4.metric("F1-score", "87.38%")

    st.divider()

    st.subheader("Feature Importance")

    importance_df = get_feature_importance()

    if importance_df is not None:

        importance_df["Display Feature"] = (
            importance_df["Feature"]
            .str.replace("num__", "", regex=False)
            .str.replace("cat__", "", regex=False)
        )

        fig = px.bar(
            importance_df,
            x="Importance",
            y="Display Feature",
            orientation="h",
            text=importance_df["Importance"].map(
                lambda x: f"{x * 100:.2f}%"
            ),
            color="Importance",
            color_continuous_scale=["#155E75", "#2DD4BF"]
        )

        fig.update_layout(
            template="plotly_dark",
            height=420,
            yaxis={"categoryorder": "total ascending"},
            paper_bgcolor="#0B1120",
            plot_bgcolor="#0B1120",
            coloraxis_showscale=False
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Feature importance represents the model's relative use of "
            "features. It does not establish causation or explain an "
            "individual prediction."
        )

    else:
        st.warning("Feature importance could not be retrieved.")

    st.divider()

    st.subheader("Final Test Confusion Matrix")

    cm_df = pd.DataFrame(
        [[1442, 7], [6, 45]],
        index=["Actual Normal", "Actual Failure"],
        columns=["Predicted Normal", "Predicted Failure"]
    )

    st.dataframe(cm_df, use_container_width=True)

    st.markdown("### Evaluation Summary")

    st.write("""
    - The model was trained using the training partition.
    - Classification threshold was selected using validation data.
    - Final performance was measured on an untouched test partition.
    - The final test set contained 1,500 observations, including 51 failures.
    """)


# ==================================================
# PAGE 4: BATCH PREDICTIONS
# ==================================================

elif page == "Batch Predictions":

    st.subheader("Batch Machine Prediction")
    st.caption("Upload a CSV file to assess multiple machines together.")

    st.info(
        "Required columns: Type, Air temperature [K], "
        "Process temperature [K], Rotational speed [rpm], "
        "Torque [Nm], Tool wear [min]."
    )

    uploaded_file = st.file_uploader(
        "Upload machine data CSV",
        type=["csv"]
    )

    if uploaded_file:

        try:
            batch_df = pd.read_csv(uploaded_file)

            required_columns = [
                "Type",
                "Air temperature [K]",
                "Process temperature [K]",
                "Rotational speed [rpm]",
                "Torque [Nm]",
                "Tool wear [min]"
            ]

            missing = [
                col for col in required_columns
                if col not in batch_df.columns
            ]

            if missing:
                st.error(f"Missing columns: {missing}")

            elif batch_df.empty:
                st.warning("The uploaded CSV is empty.")

            else:
                batch_df = batch_df.copy()

                # Ensure all sensor columns contain numeric values.
                numeric_columns = [
                    "Air temperature [K]",
                    "Process temperature [K]",
                    "Rotational speed [rpm]",
                    "Torque [Nm]",
                    "Tool wear [min]"
                ]
                for column in numeric_columns:
                    batch_df[column] = pd.to_numeric(
                        batch_df[column], errors="coerce"
                    )

                batch_df["Temperature Difference [K]"] = (
                    batch_df["Process temperature [K]"]
                    - batch_df["Air temperature [K]"]
                )

                if (
                    batch_df["Temperature Difference [K]"] < 0
                ).any():
                    st.error(
                        "Some rows have process temperature lower "
                        "than air temperature. Please correct the CSV."
                    )

                elif not batch_df[required_columns].notna().all().all():
                    st.error("The CSV contains missing values.")

                elif not batch_df["Type"].isin(["L", "M", "H"]).all():
                    st.error("Machine Type must be L, M, or H.")

                else:
                    st.subheader("Uploaded Data Preview")
                    st.dataframe(
                        batch_df.head(10),
                        use_container_width=True
                    )

                    if st.button(
                        "Run Batch Predictions",
                        type="primary"
                    ):

                        processed = preprocessor.transform(batch_df[
                            required_columns + [
                                "Temperature Difference [K]"
                            ]
                        ])

                        probabilities = model.predict_proba(
                            processed
                        )[:, 1]

                        predictions = (
                            probabilities >= THRESHOLD
                        ).astype(int)

                        results = batch_df.copy()

                        results["Failure Score (%)"] = (
                            probabilities * 100
                        ).round(2)

                        results["Prediction"] = np.where(
                            predictions == 1,
                            "Potential Failure",
                            "Normal"
                        )

                        st.session_state.batch_results = results

                        st.success("Batch prediction completed!")

            if "batch_results" in st.session_state:
                results = st.session_state.batch_results

                st.divider()
                st.subheader("Batch Prediction Results")

                c1, c2, c3 = st.columns(3)

                c1.metric("Machines Analysed", len(results))
                c2.metric(
                    "Potential Failures",
                    int((results["Prediction"] == "Potential Failure").sum())
                )
                c3.metric(
                    "Normal Predictions",
                    int((results["Prediction"] == "Normal").sum())
                )

                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

                csv_data = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Prediction Report",
                    data=csv_data,
                    file_name="machine_predictions.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error(f"Could not process the uploaded CSV: {e}")


# ==================================================
# PAGE 5: MAINTENANCE CENTER
# ==================================================

elif page == "Maintenance Center":

    st.subheader("Maintenance Center")
    st.caption("Prediction history and maintenance guidance.")

    history = pd.DataFrame(st.session_state.prediction_history)

    if history.empty:

        st.info(
            "No diagnostic records yet. Run a machine assessment "
            "to populate this section."
        )

    else:

        st.metric(
            "Total Assessments",
            len(history)
        )

        st.subheader("Prediction History")

        st.dataframe(
            history.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        csv_history = history.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download History CSV",
            data=csv_history,
            file_name="maintenance_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Session History"):
            st.session_state.prediction_history = []
            st.rerun()

    st.divider()

    st.subheader("Maintenance Guidelines")

    st.markdown("""
    **When a potential failure is flagged:**

    1. Review the machine's torque and rotational speed.
    2. Inspect tool wear and operating conditions.
    3. Review temperature measurements and thermal differences.
    4. Arrange an inspection by qualified maintenance personnel.
    5. Record inspection findings for future analysis.

    These are general inspection suggestions informed by the model's
    input features, not automatically diagnosed faults or validated
    maintenance schedules.
    """)

    st.warning(
        "MachineGuard AI is a decision-support demonstration. "
        "It does not connect to physical machinery or replace "
        "professional maintenance inspections."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "MachineGuard AI | Predictive Maintenance & Machine Failure Prediction "
    "| Powered by XGBoost and Streamlit"
)
