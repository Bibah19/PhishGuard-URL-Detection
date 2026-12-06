
import streamlit as st

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

from prediction_engine import (
    analyse_url,
    load_deployment,
    MAX_URL_LENGTH
)


BASE_DIR = Path(__file__).resolve().parent

ASSETS_DIR = BASE_DIR / "assets"


st.set_page_config(

    page_title="PhishGuard",

    page_icon="🛡️",

    layout="wide",

    initial_sidebar_state="expanded"

)


st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        max-width: 1150px;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #DDE5EF;
        padding: 16px;
        border-radius: 10px;
    }

    .app-subtitle {
        color: #64748B;
        font-size: 17px;
        margin-bottom: 24px;
    }

    </style>
    """,

    unsafe_allow_html=True
)


@st.cache_resource
def initialise_model():

    return load_deployment()


@st.cache_data
def load_performance():

    return pd.read_csv(

        ASSETS_DIR /
        "Deployment_Performance.csv"

    )


try:

    model, specification = initialise_model()

    performance = load_performance()

except Exception:

    st.error(
        "The deployment files could not be verified. "
        "Please contact the application administrator."
    )

    st.stop()


balanced_metrics = performance.loc[

    performance["Strategy"]
    == "Primary Balanced Mode"

].iloc[0]

security_metrics = performance.loc[

    performance["Strategy"]
    == "Security-Focused Mode"

].iloc[0]


with st.sidebar:

    st.title("🛡️ PhishGuard")

    st.caption(
        "Explainable phishing detection"
    )

    page = st.radio(

        "Navigation",

        [

            "URL Scanner",

            "Model Performance",

            "About and Limitations"

        ]

    )

    st.divider()

    st.subheader("Detection engine")

    st.write("Model: Baseline XGBoost")

    st.write(
        "Features:",
        specification["number_of_features"]
    )

    st.write(
        "Feature module:",
        specification[
            "feature_extraction_module_version"
        ]
    )

    st.divider()

    st.caption(
        "Research prototype. "
        "URL-only analysis without website visits."
    )


if page == "URL Scanner":

    st.title("PhishGuard URL Scanner")

    st.markdown(

        '<p class="app-subtitle">'
        'Explainable machine learning for phishing URL detection'
        '</p>',

        unsafe_allow_html=True

    )

    col1, col2, col3 = st.columns(3)

    col1.metric(

        "Held-out test accuracy",

        f"{balanced_metrics['Accuracy']:.2%}"

    )

    col2.metric(

        "ROC-AUC",

        f"{balanced_metrics['ROC_AUC']:.4f}"

    )

    col3.metric(

        "Extracted features",

        specification["number_of_features"]

    )

    st.divider()

    st.subheader("Analyse a website URL")

    with st.form("url_analysis_form"):

        url = st.text_input(

            "Enter the URL",

            placeholder="https://example.com",

            max_chars=MAX_URL_LENGTH

        )

        mode = st.radio(

            "Detection mode",

            ["Balanced", "Security-Focused"],

            horizontal=True

        )

        st.caption(
            "Balanced mode prioritises the validation "
            "F1-score. Security-focused mode uses a "
            "lower threshold to detect more phishing URLs."
        )

        show_explanation = st.checkbox(

            "Include prediction explanation",

            value=True

        )

        submitted = st.form_submit_button(

            "Analyse URL",

            type="primary",

            use_container_width=True

        )

    if submitted:

        # Remove any previous result before processing
        # a new submission.
        st.session_state.pop(
            "analysis_result",
            None
        )

        try:

            result = analyse_url(

                url,

                mode=mode,

                include_explanation=show_explanation

            )

            st.session_state[
                "analysis_result"
            ] = result

        except ValueError as error:

            st.warning(str(error))

        except Exception:

            st.error(
                "This URL could not be analysed. "
                "The system has not classified it as safe."
            )

    result = st.session_state.get(
        "analysis_result"
    )

    if result is not None:

        st.divider()

        st.subheader("Analysis result")

        if result["prediction"] == 1:

            st.error(

                "Potential phishing URL. "
                "Exercise caution and avoid submitting "
                "personal or financial information."

            )

        else:

            st.info(

                "Likely legitimate according to the model. "
                "This does not guarantee that the website "
                "is safe."

            )

        col1, col2, col3 = st.columns(3)

        col1.metric(

            "Phishing risk score",

            f"{result['score']:.2%}"

        )

        col2.metric(

            "Decision threshold",

            f"{result['threshold']:.6f}"

        )

        col3.metric(

            "Detection mode",

            result["mode"]

        )

        st.progress(

            float(result["score"]),

            text="Model-generated phishing score"

        )

        st.caption(

            "This score is generated by a statistical "
            "model. It is not a guaranteed real-world "
            "probability of malicious activity."

        )

        if "explanation" in result:

            st.subheader(
                "Why did the model make this prediction?"
            )

            explanation = result["explanation"]

            plot_data = (

                explanation.head(10)

                .sort_values("SHAP_Contribution")

            )

            colours = [

                "#C2413B"
                if value > 0
                else "#2563EB"

                for value in plot_data[
                    "SHAP_Contribution"
                ]

            ]

            fig, ax = plt.subplots(
                figsize=(10, 6)
            )

            ax.barh(

                plot_data["Feature"].str.replace(
                    "_", " "
                ),

                plot_data["SHAP_Contribution"],

                color=colours

            )

            ax.axvline(

                0,

                color="#334155",

                linewidth=1

            )

            ax.set_xlabel(
                "SHAP contribution (raw log-odds)"
            )

            ax.set_title(
                "Top 10 individual feature contributions"
            )

            fig.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

            st.caption(

                "Red contributions increase the model's "
                "phishing margin; blue contributions "
                "decrease it. These explanations are not "
                "causal evidence."

            )

            st.dataframe(

                explanation.head(10)[[

                    "Feature",

                    "Feature_Value",

                    "SHAP_Contribution",

                    "Direction"

                ]],

                hide_index=True,

                use_container_width=True

            )

        with st.expander(
            "View all extracted numerical features"
        ):

            feature_df = pd.DataFrame(

                result["features"].items(),

                columns=[

                    "Feature",

                    "Value"

                ]

            )

            st.dataframe(

                feature_df,

                hide_index=True,

                use_container_width=True

            )

        # The exported report excludes the submitted
        # raw URL and contains only prediction information.

        export_result = pd.DataFrame([{

            "Model": result["model_name"],

            "Mode": result["mode"],

            "Phishing_Score": result["score"],

            "Threshold": result["threshold"],

            "Classification": result["classification"]

        }])

        st.download_button(

            "Download prediction result",

            data=export_result.to_csv(
                index=False
            ),

            file_name="PhishGuard_Prediction.csv",

            mime="text/csv"

        )

        if st.button("Clear result"):

            st.session_state.pop(
                "analysis_result",
                None
            )

            st.rerun()

    st.divider()

    st.caption(

        "Privacy: the application analyses URL text "
        "without visiting the website. Avoid submitting "
        "URLs containing passwords, access tokens or "
        "other sensitive information."

    )


elif page == "Model Performance":

    st.title("Independent Model Evaluation")

    st.write(

        "The following results were obtained from the "
        "frozen models using 208,873 held-out URLs "
        "across 111,121 registered-domain groups."

    )

    st.subheader("Final deployment modes")

    display_columns = [

        "Strategy",

        "Threshold",

        "Accuracy",

        "Precision",

        "Recall",

        "F1_Score",

        "ROC_AUC",

        "Average_Precision"

    ]

    st.dataframe(

        performance[display_columns].round(6),

        hide_index=True,

        use_container_width=True

    )

    col1, col2 = st.columns(2)

    for column, row, heading in [

        (
            col1,
            balanced_metrics,
            "Balanced detection"
        ),

        (
            col2,
            security_metrics,
            "Security-focused detection"
        )

    ]:

        with column:

            st.subheader(heading)

            matrix = np.array([

                [

                    row["True_Negatives"],

                    row["False_Positives"]

                ],

                [

                    row["False_Negatives"],

                    row["True_Positives"]

                ]

            ], dtype=int)

            fig, ax = plt.subplots(
                figsize=(5, 4)
            )

            ax.imshow(
                matrix,
                cmap="Blues"
            )

            for i in range(2):

                for j in range(2):

                    value = matrix[i, j]

                    ax.text(

                        j,

                        i,

                        f"{value:,}",

                        ha="center",

                        va="center",

                        color=(

                            "white"

                            if value > matrix.max() / 2

                            else "black"

                        )

                    )

            ax.set_xticks([0, 1])

            ax.set_yticks([0, 1])

            ax.set_xticklabels([
                "Legitimate", "Phishing"
            ])

            ax.set_yticklabels([
                "Legitimate", "Phishing"
            ])

            ax.set_xlabel("Predicted class")

            ax.set_ylabel("Actual class")

            fig.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

    st.subheader("Baseline and optimised models")

    comparison = pd.read_csv(

        ASSETS_DIR /
        "Model_Comparison.csv"

    )

    st.dataframe(

        comparison[[

            "Model",

            "Accuracy",

            "Precision",

            "Recall",

            "F1_Score",

            "ROC_AUC",

            "Average_Precision"

        ]].round(6),

        hide_index=True,

        use_container_width=True

    )

    st.subheader(
        "Statistical confidence intervals"
    )

    ci = pd.read_csv(

        ASSETS_DIR /
        "Confidence_Intervals.csv"

    )

    ci_display = ci.loc[

        ci["Configuration"].isin([

            "Baseline XGBoost | Maximum F1",

            "Selected Security-Focused Mode"

        ])

        &

        ci["Metric"].isin([

            "Accuracy",

            "Precision",

            "Recall",

            "F1_Score",

            "ROC_AUC",

            "Average_Precision"

        ])

    ]

    st.dataframe(

        ci_display[[

            "Configuration",

            "Metric",

            "Point_Estimate",

            "CI_Lower_95",

            "CI_Upper_95"

        ]].round(6),

        hide_index=True,

        use_container_width=True

    )

    st.caption(

        "Confidence intervals were estimated using "
        "2,000 registered-domain cluster bootstrap "
        "repetitions."

    )

    st.warning(

        "Held-out testing is not equivalent to "
        "prospective real-world validation. Performance "
        "may deteriorate for unfamiliar data sources."

    )


else:

    st.title("About PhishGuard")

    st.subheader("Research methodology")

    st.write(

        "PhishGuard is an explainable machine learning "
        "research prototype for URL-based phishing "
        "classification."

    )

    st.markdown(

        """
        - Six original URL datasets were consolidated.
        - 1,044,364 observations were retained for modelling.
        - Forty numerical URL features were extracted.
        - Logistic Regression and XGBoost were compared.
        - Domain-grouped data partitioning reduced leakage.
        - Hyperparameter optimisation used Optuna.
        - Final model thresholds were selected on validation data.
        - Independent testing used 208,873 held-out observations.
        - TreeSHAP and permutation importance were investigated.
        - Feature ablation and cross-source robustness were assessed.
        """

    )

    st.subheader("Operating modes")

    st.write(

        "Balanced threshold:",

        specification[
            "primary_deployment"
        ]["threshold"]

    )

    st.write(

        "Security-focused threshold:",

        specification[
            "security_focused_deployment"
        ]["threshold"]

    )

    st.subheader("Important limitations")

    st.markdown(

        """
        - The application uses URL text only.
        - Website content, live reputation and DNS records are not checked.
        - Very short URLs were more difficult to classify.
        - Cross-source testing identified substantial performance variation.
        - Security-focused recall exceeded 90% in the test sample,
          but its confidence interval extended below 90%.
        - Model scores are not guaranteed real-world probabilities.
        - A legitimate classification does not guarantee website safety.
        - The application is not a replacement for professional
          cybersecurity systems.
        """

    )

    st.subheader("Privacy")

    st.write(

        "URL text is processed on the hosting server. The prediction engine does not visit submitted "
        "websites or deliberately write submitted URLs "
        "to persistent storage. URLs may remain in the "
        "current browser session. Users should avoid "
        "submitting sensitive URLs."

    )

    st.info(

        "Developed as an academic machine learning "
        "research prototype."

    )
