import os
import sys
import gradio as gr
import pandas as pd
from sklearn.model_selection import train_test_split

# Point to src folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, '..', 'src')
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from classification_model import rf, X
from logistic_model import LogisticModel

# Load dataset and train Logistic Regression on the same split as Random Forest
df = pd.read_csv(os.path.join(BASE_DIR, '..', 'data', 'clean_diabetes.csv'))
X_data = df.drop('class', axis=1)
y_data = df['class']
X_train, X_test, y_train, y_test = train_test_split(
    X_data, y_data, test_size=0.2, random_state=42, stratify=y_data
)

lr_model = LogisticModel(X_train, y_train)
lr_model.train()

EMPTY_SUMMARY_HTML = (
    '<div style="border:1px dashed #cbd5e1; border-radius:10px; padding:16px; '
    'color:#64748b; text-align:center; font-size:0.95rem;">'
    'Select your answers and click <strong>Check Risk</strong> to see your results.'
    '</div>'
)


def _yes_no_to_int(value) -> int:
    """Convert Yes/No (or legacy 1/0 / bool) inputs into binary 1/0."""
    if isinstance(value, str):
        return 1 if value.strip().lower() in {'yes', 'male', '1', 'true'} else 0
    return 1 if value else 0


def _build_risk_banner(avg_positive: float, rf_label: str, lr_label: str) -> str:
    """Render a clean, minimalist summary card for overall diabetes risk."""
    pct = avg_positive * 100
    if avg_positive < 0.50:
        bg, border, accent = "#f0fdf4", "#22c55e", "#166534"
        level = "Low Risk"
        guidance = "Low likelihood of diabetes based on your responses. Keep up healthy habits."
    elif avg_positive < 0.75:
        bg, border, accent = "#fffbeb", "#f59e0b", "#92400e"
        level = "Moderate Risk"
        guidance = "Some risk signs are present. Consider a routine check-up with a doctor."
    else:
        bg, border, accent = "#fef2f2", "#ef4444", "#991b1b"
        level = "High Risk"
        guidance = "Elevated risk detected. Please consult a healthcare professional for testing."

    agreement = (
        f"Both models predict <strong>{rf_label}</strong>."
        if rf_label == lr_label
        else f"Random Forest: <strong>{rf_label}</strong> · Logistic Regression: <strong>{lr_label}</strong>"
    )

    return f"""
    <div style="background:{bg}; border-left:4px solid {border}; border-radius:10px; padding:16px; color:#1f2937;">
        <div style="display:flex; justify-content:space-between; align-items:baseline; gap:8px;">
            <span style="font-size:1.15rem; font-weight:700; color:{accent};">{level}</span>
            <span style="font-size:0.9rem; font-weight:600; color:{accent};">{pct:.1f}% avg. risk</span>
        </div>
        <p style="margin:8px 0 6px 0; font-size:0.95rem; line-height:1.45; color:#334155;">{guidance}</p>
        <div style="font-size:0.85rem; color:#475569;">{agreement}</div>
    </div>
    """


def predict(
    Age,
    Gender,
    Polyuria,
    Polydipsia,
    sudden_weight_loss,
    weakness,
    Polyphagia,
    Genital_thrush,
    visual_blurring,
    Itching,
    Irritability,
    delayed_healing,
    partial_paresis,
    muscle_stiffness,
    Alopecia,
    Obesity,
):
    age_val = 40.0 if Age is None else float(max(1, min(120, Age)))

    row = [
        age_val,
        _yes_no_to_int(Gender),
        _yes_no_to_int(Polyuria),
        _yes_no_to_int(Polydipsia),
        _yes_no_to_int(sudden_weight_loss),
        _yes_no_to_int(weakness),
        _yes_no_to_int(Polyphagia),
        _yes_no_to_int(Genital_thrush),
        _yes_no_to_int(visual_blurring),
        _yes_no_to_int(Itching),
        _yes_no_to_int(Irritability),
        _yes_no_to_int(delayed_healing),
        _yes_no_to_int(partial_paresis),
        _yes_no_to_int(muscle_stiffness),
        _yes_no_to_int(Alopecia),
        _yes_no_to_int(Obesity),
    ]
    input_data = pd.DataFrame([row], columns=X.columns)

    rf_pred = rf.predict(input_data)[0]
    rf_prob = rf.predict_proba(input_data)[0]
    rf_label = "Positive" if rf_pred == 1 else "Negative"
    rf_scores = {"Positive": float(rf_prob[1]), "Negative": float(rf_prob[0])}

    lr_pred = lr_model.model.predict(input_data)[0]
    lr_prob = lr_model.model.predict_proba(input_data)[0]
    lr_label = "Positive" if lr_pred == 1 else "Negative"
    lr_scores = {"Positive": float(lr_prob[1]), "Negative": float(lr_prob[0])}

    avg_positive = float((rf_prob[1] + lr_prob[1]) / 2.0)
    summary_html = _build_risk_banner(avg_positive, rf_label, lr_label)

    return summary_html, rf_scores, lr_scores


def reset_form():
    """Reset all inputs and outputs to their default state."""
    return (40, "Female", *["No"] * 14, EMPTY_SUMMARY_HTML, None, None)


APP_THEME = gr.themes.Soft(primary_hue="teal", neutral_hue="slate")
APP_CSS = """
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
}

/* Yes / No semantic colors */
.yesno-radio label[data-testid="Yes-radio-label"]:hover {
    background: #f0fdf4 !important;
    border-color: #86efac !important;
}
.yesno-radio label[data-testid="No-radio-label"]:hover {
    background: #fef2f2 !important;
    border-color: #fca5a5 !important;
}

.yesno-radio label[data-testid="Yes-radio-label"].selected,
.yesno-radio label[data-testid="Yes-radio-label"].selected:hover {
    background: #16a34a !important;
    border-color: #15803d !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}
.yesno-radio label[data-testid="Yes-radio-label"].selected input:checked {
    background-color: #15803d !important;
    border-color: #ffffff !important;
}

.yesno-radio label[data-testid="No-radio-label"].selected,
.yesno-radio label[data-testid="No-radio-label"].selected:hover {
    background: #dc2626 !important;
    border-color: #b91c1c !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}
.yesno-radio label[data-testid="No-radio-label"].selected input:checked {
    background-color: #b91c1c !important;
    border-color: #ffffff !important;
}
"""

YES_NO = ["No", "Yes"]


def _yesno_radio(label: str) -> gr.Radio:
    """Create a minimalist Yes/No radio input with semantic styling."""
    return gr.Radio(YES_NO, value="No", label=label, elem_classes=["yesno-radio"])


with gr.Blocks(title="Diabetes Risk Screening") as demo:
    gr.Markdown(
        "# Diabetes Risk Screening\n"
        "Answer **Yes** or **No** for each symptom to compare Random Forest and Logistic Regression predictions."
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=7):
            gr.Markdown("### About You")
            with gr.Row():
                age_input = gr.Slider(16, 95, step=1, value=40, label="Age (years)")
                gender_input = gr.Radio(["Female", "Male"], value="Female", label="Sex")

            gr.Markdown("### Key Symptoms")
            with gr.Row():
                polyuria_input = _yesno_radio("Frequent Urination (Polyuria)")
                polydipsia_input = _yesno_radio("Excessive Thirst (Polydipsia)")
            with gr.Row():
                weight_loss_input = _yesno_radio("Sudden Weight Loss")
                polyphagia_input = _yesno_radio("Excessive Hunger (Polyphagia)")

            gr.Markdown("### Other Symptoms & Factors")
            with gr.Row():
                weakness_input = _yesno_radio("Fatigue / Weakness")
                visual_blurring_input = _yesno_radio("Blurred Vision")
            with gr.Row():
                delayed_healing_input = _yesno_radio("Slow Wound Healing")
                genital_thrush_input = _yesno_radio("Yeast Infection (Genital Thrush)")
            with gr.Row():
                itching_input = _yesno_radio("Skin Itching")
                irritability_input = _yesno_radio("Irritability")
            with gr.Row():
                partial_paresis_input = _yesno_radio("Muscle Weakness (Partial Paresis)")
                muscle_stiffness_input = _yesno_radio("Muscle Stiffness")
            with gr.Row():
                alopecia_input = _yesno_radio("Hair Loss (Alopecia)")
                obesity_input = _yesno_radio("Obesity (High BMI)")

            with gr.Row():
                submit_btn = gr.Button("Check Risk", variant="primary")
                reset_btn = gr.Button("Clear", variant="secondary")

        with gr.Column(scale=5):
            gr.Markdown("### Results")
            risk_banner_output = gr.HTML(value=EMPTY_SUMMARY_HTML)
            rf_output = gr.Label(num_top_classes=2, label="Random Forest")
            lr_output = gr.Label(num_top_classes=2, label="Logistic Regression")
            gr.Markdown(
                "*For educational screening support only — not a medical diagnosis.*"
            )

    all_inputs = [
        age_input,
        gender_input,
        polyuria_input,
        polydipsia_input,
        weight_loss_input,
        weakness_input,
        polyphagia_input,
        genital_thrush_input,
        visual_blurring_input,
        itching_input,
        irritability_input,
        delayed_healing_input,
        partial_paresis_input,
        muscle_stiffness_input,
        alopecia_input,
        obesity_input,
    ]
    all_outputs = [risk_banner_output, rf_output, lr_output]

    submit_btn.click(fn=predict, inputs=all_inputs, outputs=all_outputs)
    reset_btn.click(fn=reset_form, inputs=None, outputs=[*all_inputs, *all_outputs])


def launch_app(**kwargs):
    """Launch the Gradio app with the recommended Gradio 6 theme and styling."""
    launch_defaults = {"theme": APP_THEME, "css": APP_CSS}
    launch_defaults.update(kwargs)
    return demo.launch(**launch_defaults)


if __name__ == '__main__':
    launch_app(inbrowser=True)
