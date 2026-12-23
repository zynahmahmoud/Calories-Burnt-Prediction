import gradio as gr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import xgboost as xgb
import os
from pathlib import Path

# =====================================================
# 1. LOAD SAVED MODELS FROM PROJECT FOLDER
# =====================================================

MODELS_DIR = Path(__file__).resolve().parent.parent / "Models"
MODEL_PATH = Path(os.environ.get(
    "FITPULSE_MODEL_PATH",
    str(MODELS_DIR / "fitpulse_models_portable.pkl")
))
XGB_PATH = Path(os.environ.get(
    "FITPULSE_XGB_PATH",
    str(MODELS_DIR / "xgboost_model.json")
))

for required_path in (MODEL_PATH, XGB_PATH):
    if not required_path.is_file():
        raise FileNotFoundError(f"Required model file not found: {required_path}")

# Load trusted project artifacts only.
bundle = joblib.load(MODEL_PATH)
xgb_model = xgb.XGBRegressor()
xgb_model.load_model(str(XGB_PATH))
bundle["models"]["XGBoost"] = xgb_model

models = bundle["models"]
encoder = bundle["encoder"]
scaler = bundle["scaler"]

numeric_features = bundle["numeric_features"]
encoded_columns = bundle["encoded_columns"]
scaled_columns = bundle["scaled_columns"]

print("All saved models loaded successfully!")

# =====================================================
# 2. RECORDED TEST PERFORMANCE
# =====================================================



metrics = {
    "Simple Linear Regression": {
        "Type": "Basic",
        "CV_RMSE": 18.40811,
        "MSE": 345.04099,
        "RMSE": 18.57528,
        "R2": 0.91450
    },
    "Multiple Linear Regression": {
        "Type": "Basic",
        "CV_RMSE": 11.27009,
        "MSE": 131.99575,
        "RMSE": 11.48894,
        "R2": 0.96729
    },
    "Decision Tree": {
        "Type": "Basic",
        "CV_RMSE": 5.45978,
        "MSE": 25.75644,
        "RMSE": 5.07508,
        "R2": 0.99362
    },
    "Random Forest": {
        "Type": "Basic",
        "CV_RMSE": 3.00144,
        "MSE": 7.00575,
        "RMSE": 2.64684,
        "R2": 0.99826
    },
    "XGBoost": {
        "Type": "Bonus",
        "CV_RMSE": 1.75559,
        "MSE": 2.36306,
        "RMSE": 1.53722,
        "R2": 0.99941
    },
    "Extra Trees": {
        "Type": "Bonus",
        "CV_RMSE": 2.47867,
        "MSE": 4.92879,
        "RMSE": 2.22009,
        "R2": 0.99878
    }
}


if not set(metrics).issubset(models):
    raise ValueError("Some trained models are missing.")

# =====================================================
# 3. INPUT VALIDATION
# =====================================================

def validate_inputs(
    age, gender, height, weight,
    duration, heart_rate, body_temp
):

    if gender not in ["Female", "Male"]:
        raise gr.Error("Please select gender.")

    checks = [
        (age, 20, 79, "Age"),
        (height, 123, 222, "Height"),
        (weight, 36, 132, "Weight"),
        (duration, 1, 30, "Duration"),
        (heart_rate, 67, 128, "Heart Rate"),
        (body_temp, 37.1, 41.5, "Body Temperature")
    ]

    for value, minimum, maximum, name in checks:

        if (
            value is None
            or not np.isfinite(value)
            or not minimum <= value <= maximum
        ):
            raise gr.Error(
                f"{name} must be between "
                f"{minimum} and {maximum}."
            )


# =====================================================
# 4. AUTOMATIC DATA PREPROCESSING
# =====================================================

def prepare_input(
    age, gender, height, weight,
    duration, heart_rate, body_temp
):

    raw_data = pd.DataFrame([{
        "Age": age,
        "Gender": gender.lower(),
        "Height": height,
        "Weight": weight,
        "Duration": duration,
        "Heart_Rate": heart_rate,
        "Body_Temp": body_temp
    }])

    # Apply the original trained encoder

    encoded = encoder.transform(raw_data)

    if hasattr(encoded, "toarray"):
        encoded = encoded.toarray()

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoded_columns
    )

    # Apply the original trained scaler

    scaled_df = encoded_df.copy()

    scaled_df[numeric_features] = scaler.transform(
        encoded_df[numeric_features]
    )

    scaled_df = scaled_df[scaled_columns]

    return encoded_df, scaled_df


# =====================================================
# 5. CREATE COMPARISON CHARTS
# =====================================================

def create_chart(df, column, title, xlabel):

    fig, ax = plt.subplots(figsize=(8, 4))

    names = df["Model"].replace({
        "Simple Linear Regression": "Simple Linear",
        "Multiple Linear Regression": "Multiple Linear"
    })

    colors = [
        "#8562D8" if name == "XGBoost"
        else "#299E87" if name == "Random Forest"
        else "#78AEE3"
        for name in df["Model"]
    ]

    bars = ax.barh(
        names,
        df[column],
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=5,
        fontsize=11
    )

    ax.invert_yaxis()

    ax.set_title(
        title,
        fontsize=16,
        fontweight="bold",
        color="#45358B"
    )

    ax.set_xlabel(
        xlabel,
        fontsize=12,
        color="#344563"
    )

    ax.tick_params(
        axis="both",
        labelsize=10,
        colors="#344563"
    )

    ax.grid(
        axis="x",
        alpha=0.15
    )

    ax.set_axisbelow(True)
    ax.margins(x=0.25)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.patch.set_facecolor("#F5F7FF")
    ax.set_facecolor("#F5F7FF")

    plt.tight_layout()
    plt.close(fig)

    return fig


# =====================================================
# 6. RUN ALL SIX REGRESSION MODELS
# =====================================================

def predict_all(
    age, gender, height, weight,
    duration, heart_rate, body_temp
):

    validate_inputs(
        age, gender, height, weight,
        duration, heart_rate, body_temp
    )

    encoded_df, scaled_df = prepare_input(
        age, gender, height, weight,
        duration, heart_rate, body_temp
    )

    results = []

    for name, performance in metrics.items():

        model = models[name]

        if name == "Simple Linear Regression":

            prediction = model.predict(
                scaled_df[["Duration"]]
            )[0]

        elif name == "Multiple Linear Regression":

            prediction = model.predict(
                scaled_df
            )[0]

        else:

            prediction = model.predict(
                encoded_df
            )[0]

        if not np.isfinite(prediction):
            raise gr.Error(
                f"Invalid prediction from {name}."
            )

        results.append({
            "Model": name,
            "Type": performance["Type"],
            "Predicted Calories (kcal)": round(
                float(prediction), 2
            ),
            "CV RMSE": performance["CV_RMSE"],
            "MSE": performance["MSE"],
            "RMSE": performance["RMSE"],
            "R2": performance["R2"]
        
        })

    df = pd.DataFrame(results)

    df = df.sort_values(
    "CV RMSE",
    ascending=True
    ).reset_index(drop=True)

    

    df.insert(
        0,
        "Rank",
        range(1, len(df) + 1)
    )

    basic_models = df[df["Type"] == "Basic"]
    best_basic = basic_models.loc[
    basic_models["CV RMSE"].idxmin()
    ]

    best_overall = df.loc[
    df["CV RMSE"].idxmin()
    ]

    
    # Recommended prediction

    summary = (
        "## 🔥 Estimated Calories Burned\n\n"
        f"# {best_overall['Predicted Calories (kcal)']:.2f} kcal\n\n"
        f"**Recommended Model: {best_overall['Model']}**\n\n"
        "All six models completed successfully."
    )

    # Best basic model

    basic_result = (
        "### 🏆 BEST BASIC MODEL\n\n"
        f"## {best_basic['Model']}\n\n"
        f"### {best_basic['Predicted Calories (kcal)']:.2f} kcal\n\n"
        f"**RMSE:** {best_basic['RMSE']:.5f}  \n"
        f"**R²:** {best_basic['R2']:.5f}"
    )

    # Best overall model

    overall_result = (
        "### 🌟 BEST OVERALL MODEL\n\n"
        f"## {best_overall['Model']}\n\n"
        f"### {best_overall['Predicted Calories (kcal)']:.2f} kcal\n\n"
        f"**RMSE:** {best_overall['RMSE']:.5f}  \n"
        f"**R²:** {best_overall['R2']:.5f}"
    )

    prediction_chart = create_chart(
        df,
        "Predicted Calories (kcal)",
        "Prediction Comparison",
        "Calories (kcal)"
    )

    rmse_chart = create_chart(
        df,
        "RMSE",
        "Model Performance Comparison",
        "RMSE - Lower is Better"
    )

    return (
        summary,
        basic_result,
        overall_result,
        df,
        prediction_chart,
        rmse_chart
    )


# =====================================================
# 7. EMPTY RESULTS AND RESET FUNCTION
# =====================================================

columns = [
    "Rank",
    "Model",
    "Type",
    "Predicted Calories (kcal)",
    "CV RMSE",
    "MSE",
    "RMSE",
    "R2"
]



EMPTY_SUMMARY = (
    "## ⚡ Ready to Analyze\n\n"
    "# — kcal\n\n"
    "Enter your workout information."
)

EMPTY_BASIC = (
    "### 🏆 Best Basic Model\n\n"
    "Awaiting prediction..."
)

EMPTY_OVERALL = (
    "### 🌟 Best Overall Model\n\n"
    "Awaiting prediction..."
)

def reset_all():

    return (
        0, None, 0, 0, 0, 0, 0,
        EMPTY_SUMMARY,
        EMPTY_BASIC,
        EMPTY_OVERALL,
        pd.DataFrame(columns=columns),
        None,
        None
    )


# =====================================================
# 8. PREMIUM LIGHT DESIGN
# =====================================================

theme = gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="blue",
    neutral_hue="slate"
).set(
    body_background_fill="#EEF2FF",
    body_background_fill_dark="#EEF2FF",
    body_text_color="#263451",
    body_text_color_dark="#263451",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#FFFFFF",
    input_background_fill="#F3F6FF",
    input_background_fill_dark="#F3F6FF"
)

css = """
.gradio-container {
    max-width: 1500px !important;
    margin: auto !important;
    background: linear-gradient(
        135deg,
        #EEF0FF,
        #E4F4FF,
        #F4EEFF
    ) !important;
}

#hero {
    background: linear-gradient(
        110deg, #E3E4FF, #DDF3FF
    );
    border: 1px solid #CDD6F4;
    border-radius: 24px;
    padding: 25px;
    text-align: center;
}

#hero h1 {
    color: #49369C !important;
    font-size: 46px !important;
    font-weight: 900 !important;
}

#hero h2, #hero p {
    color: #344A76 !important;
}

.panel {
    background: #FFFFFF !important;
    border: 1px solid #CDD8F1;
    border-radius: 20px;
    padding: 18px;
    box-shadow: 0 4px 15px #586D9915;
}

.panel h2, .panel h3 {
    color: #45358B !important;
}

label, label span {
    color: #45358B !important;
    font-weight: 700 !important;
    font-size: 16px !important;
}

input {
    color: #263451 !important;
    background: #F3F6FF !important;
    font-size: 19px !important;
}

#predict-button {
    background: linear-gradient(
        100deg, #7655D8, #3D91D7
    ) !important;
    color: white !important;
    font-size: 20px !important;
    font-weight: 800 !important;
    min-height: 58px;
    border-radius: 14px;
}

#reset-button {
    background: #E7ECFF !important;
    color: #49369C !important;
    font-weight: bold !important;
    border-radius: 12px;
}

#summary {
    background: #E7EDFF;
    padding: 20px;
    border-radius: 18px;
    text-align: center;
}

#summary h1 {
    color: #5942B5 !important;
    font-size: 48px !important;
}

#summary h2, #summary p {
    color: #40358C !important;
}

#best-basic {
    background: #E2F7EF;
    border: 1px solid #B6E1CE;
    border-radius: 18px;
    padding: 18px;
}

#best-basic * {
    color: #205D48 !important;
}

#best-overall {
    background: #ECE5FF;
    border: 1px solid #D0BFF4;
    border-radius: 18px;
    padding: 18px;
}

#best-overall * {
    color: #49308C !important;
}

footer {
    display: none !important;
}
"""


# =====================================================
# 9. GRAPHICAL USER INTERFACE
# =====================================================

with gr.Blocks(title="FITPULSE AI") as demo:

    gr.Markdown(
        "# ⚡ FITPULSE AI\n\n"
        "## Intelligent Calories Prediction System\n\n"
        "Machine Learning • Smart Fitness • Analytics\n\n"
        "**6 Regression Models | 4 Basic | 2 Bonus**",
        elem_id="hero"
    )

    with gr.Row():

        # INPUT PANEL

        with gr.Column(
            scale=1,
            elem_classes=["panel"]
        ):

            gr.Markdown("## 🏋️ Workout Information")

            gr.Markdown(
                "Enter the workout details once "
                "to analyze all six models."
            )

            with gr.Row():

                age = gr.Number(
                    label="🎂 Age (years)",
                    value=0,
                    precision=0
                )

                gender = gr.Dropdown(
                    choices=["Female", "Male"],
                    label="👤 Gender",
                    value=None
                )

            with gr.Row():

                height = gr.Number(
                    label="📏 Height (cm)",
                    value=0
                )

                weight = gr.Number(
                    label="⚖️ Weight (kg)",
                    value=0
                )

            with gr.Row():

                duration = gr.Number(
                    label="⏱️ Duration (minutes)",
                    value=0,
                    precision=0
                )

                heart_rate = gr.Number(
                    label="❤️ Heart Rate (bpm)",
                    value=0,
                    precision=0
                )

            body_temp = gr.Number(
                label="🌡️ Body Temperature (°C)",
                value=0
            )

            predict_button = gr.Button(
                "⚡ ANALYZE & PREDICT",
                variant="primary",
                elem_id="predict-button"
            )

            reset_button = gr.Button(
                "↻ RESET ALL",
                elem_id="reset-button"
            )

            with gr.Accordion(
                "Supported Input Ranges",
                open=False
            ):

                gr.Markdown(
                    "- Age: 20–79 years\n"
                    "- Height: 123–222 cm\n"
                    "- Weight: 36–132 kg\n"
                    "- Duration: 1–30 minutes\n"
                    "- Heart Rate: 67–128 bpm\n"
                    "- Temperature: 37.1–41.5 °C\n\n"
                    "Project input limits, not medical ranges."
                )

        # INTELLIGENT RESULTS PANEL

        with gr.Column(
            scale=1,
            elem_classes=["panel"]
        ):

            gr.Markdown("## ✨ Intelligent Prediction")

            summary_output = gr.Markdown(
                EMPTY_SUMMARY,
                elem_id="summary"
            )

            basic_output = gr.Markdown(
                EMPTY_BASIC,
                elem_id="best-basic"
            )

            overall_output = gr.Markdown(
                EMPTY_OVERALL,
                elem_id="best-overall"
            )

    # MODEL COMPARISON TABLE

    gr.Markdown("## 📊 All Six Models Comparison")

    table_output = gr.Dataframe(
        value=pd.DataFrame(columns=columns),
        headers=columns,
        interactive=False,
        label="Regression Model Results"
    )

    # PERFORMANCE ANALYTICS

    gr.Markdown("## 📈 Performance Analytics")

    with gr.Row():

        prediction_plot = gr.Plot(
            label="Calories Prediction Comparison"
        )

        rmse_plot = gr.Plot(
            label="RMSE Performance Comparison"
        )

    gr.Markdown(
        "### 🧠 Automatic Model Recommendation\n\n"
        "The best model is selected based on "
        "the lowest training-only CV RMSE.\n\n"
        "Test RMSE is reported separately for final evaluation.\n\n"
        "- Lower MSE and RMSE indicate smaller errors.\n"
        "- R² closer to 1 indicates a better fit.\n"
        "- Higher predicted calories do not mean "
        "higher model accuracy.\n\n"
        "---\n\n"
        "### ⚡ FITPULSE AI\n\n"
        "Developed using Python, Gradio, Pandas, "
        "Scikit-learn, XGBoost and Matplotlib.\n\n"
        "Educational project — calorie predictions "
        "are estimates."
    )

    inputs = [
        age,
        gender,
        height,
        weight,
        duration,
        heart_rate,
        body_temp
    ]

    outputs = [
        summary_output,
        basic_output,
        overall_output,
        table_output,
        prediction_plot,
        rmse_plot
    ]

    predict_button.click(
        fn=predict_all,
        inputs=inputs,
        outputs=outputs
    )

    reset_button.click(
        fn=reset_all,
        inputs=[],
        outputs=inputs + outputs
    )


# =====================================================
# 10. LAUNCH FITPULSE AI
# =====================================================

print("=" * 50)
print("FITPULSE AI - GUI READY!")
print("All six models loaded successfully.")
print("=" * 50)

if __name__ == "__main__":
    demo.launch(
        share=False,
        debug=True,
        inbrowser=True,
        theme=theme,
        css=css,
       
   
    )
