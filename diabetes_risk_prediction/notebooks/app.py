import gradio as gr
import pandas as pd
import os
import sys

# point to src folder
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

from classification_model import rf, X
from logistic_model import LogisticModel

# load and train logistic model
base_dir = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(base_dir, '..', 'data', 'clean_diabetes.csv'))

from sklearn.model_selection import train_test_split
X_data = df.drop('class', axis=1)
y_data = df['class']
split = train_test_split(X_data, y_data, test_size=0.2, random_state=42, stratify=y_data)
X_train, y_train = split[0], split[2]

lr_model = LogisticModel(X_train, y_train)
lr_model.train()

# ---------------------------------------------------------------------------
# Human-friendly choices -> encoded numbers expected by the models.
# 0 = "No / absent / normal", 1 = "Yes / present / symptom reported".
# ---------------------------------------------------------------------------
YES_NO = {"No": 0, "Yes": 1}

ENCODING = {
    "Gender": {"Female": 0, "Male": 1},
    "Polyuria": YES_NO,
    "Polydipsia": YES_NO,
    "sudden_weight_loss": YES_NO,
    "weakness": YES_NO,
    "Polyphagia": YES_NO,
    "Genital_thrush": YES_NO,
    "visual_blurring": YES_NO,
    "Itching": YES_NO,
    "Irritability": YES_NO,
    "delayed_healing": YES_NO,
    "partial_paresis": YES_NO,
    "muscle_stiffness": YES_NO,
    "Alopecia": YES_NO,
    "Obesity": YES_NO,
}

# Card titles: layperson wording first, clinical term in brackets (as in the design).
LABELS = {
    "Polyuria": "Frequent Urination (Polyuria)",
    "Polydipsia": "Excessive Thirst (Polydipsia)",
    "sudden_weight_loss": "Sudden Weight Loss",
    "weakness": "Fatigue / Weakness",
    "Polyphagia": "Excessive Hunger (Polyphagia)",
    "Genital_thrush": "Yeast Infection (Genital Thrush)",
    "visual_blurring": "Blurred Vision",
    "Itching": "Skin Itching",
    "Irritability": "Irritability",
    "delayed_healing": "Slow Wound Healing",
    "partial_paresis": "Partial Paresis (Muscle Weakness)",
    "muscle_stiffness": "Muscle Stiffness",
    "Alopecia": "Hair Loss (Alopecia)",
    "Obesity": "Obesity",
}

# Values used when a component reports no selection (None). Gradio can return
# None if a pill is cleared in the UI or a request comes through the API with
# that field omitted, so every input must still be a valid 0/1 model value.
DEFAULT_ANSWER = {
    "Gender": "Female",
    **{field: "No" for field in ENCODING if field != "Gender"},
}

# Patient-friendly descriptions, shown under every symptom for all users.
DEFINITIONS = {
    "Polyuria": "Passing unusually large amounts of urine, often needing to urinate frequently, including at night.",
    "Polydipsia": "Excessive or constant thirst that is not relieved by drinking normally.",
    "sudden_weight_loss": "Losing weight without dieting or exercising, often over a short period of time.",
    "weakness": "Feeling unusually tired, weak, or low in energy despite normal rest and activity.",
    "Polyphagia": "Excessive hunger or a noticeably increased appetite, often with strong cravings.",
    "Genital_thrush": "A recurring yeast (Candida) infection of the genital area, which may cause itching, redness, or discharge.",
    "visual_blurring": "Vision that becomes unclear or foggy, making it difficult to focus on nearby or distant objects.",
    "Itching": "Persistent itching of the skin, often around the genital area, without an obvious cause.",
    "Irritability": "Frequent mood changes, frustration, or becoming easily annoyed.",
    "delayed_healing": "Cuts, sores, or wounds that take longer than usual to heal.",
    "partial_paresis": "Weakness or partial loss of movement in muscles, usually on one side of the body.",
    "muscle_stiffness": "Muscles that feel tight, stiff, or less flexible than normal.",
    "Alopecia": "Patchy or sudden hair loss not caused by normal ageing or hairstyling.",
    "Obesity": "Carrying excess body fat, typically a body mass index (BMI) of 30 or above.",
}

# Layout grouping for the symptom grid.
KEY_SYMPTOMS = ["Polyuria", "Polydipsia", "sudden_weight_loss", "Polyphagia"]
OTHER_SYMPTOMS = [
    "weakness", "visual_blurring", "delayed_healing", "Genital_thrush",
    "Itching", "Irritability", "partial_paresis", "muscle_stiffness",
    "Alopecia", "Obesity",
]

# Reflected in the Results panel cards while no prediction has been run.
EMPTY_CARD = '<div class="card model-card"><div class="chip">{}</div><div class="awaiting">Awaiting input</div></div>'
PLACEHOLDER = ('<div class="placeholder">Select your answers and click '
               '<strong>Check Risk</strong> to see your results.</div>')

# Visual counterpart of the age number box. Its value is pushed into the
# gr.Number component (see SYNC_AGE_JS), which is what the model receives.
AGE_SLIDER_HTML = """
<div class="age-range">
  <input type="range" min="16" max="95" step="1" value="40" aria-label="Age slider"
         oninput="(function(r){var n=document.querySelector('.age-number input[type=number]');if(n){n.value=r.value;n.dispatchEvent(new Event('input',{bubbles:true}));n.dispatchEvent(new Event('change',{bubbles:true}));}})(this)">
  <div class="range-labels"><span>16</span><span>95</span></div>
</div>
"""

# Mirrors Gradio's own Settings > Display Theme buttons. Light/Dark set the
# __theme URL parameter; System removes it so the OS preference takes over.
def _theme_js(mode):
    if mode == "system":
        return """
() => {
    const url = new URL(window.location.href);
    url.searchParams.delete('__theme');
    url.searchParams.delete('view');
    window.location.href = url.toString();
}
"""
    return f"""
() => {{
    const url = new URL(window.location.href);
    url.searchParams.set('__theme', '{mode}');
    url.searchParams.delete('view');
    window.location.href = url.toString();
}}
"""


LIGHT_THEME_JS = _theme_js("light")
DARK_THEME_JS = _theme_js("dark")
SYSTEM_THEME_JS = _theme_js("system")

# Key used by our own saved-run list. Gradio's built-in records are also read
# as a fallback, but their input structure varies; storing the form values
# directly when Check Risk runs is reliable and keeps the panel simple.
SAVED_RUNS_KEY = 'diabetes_risk_saved_runs'

# Runs alongside the Check Risk click. Gradio spreads the 16 input values
# into the JS handler as separate arguments, then forwards whatever the
# handler returns to predict(). So all 16 values must be returned as an
# array. Returning [] (or just the first value) breaks the prediction.
CHECK_JS = r"""
(...args) => {
    const values = args.length === 1 && Array.isArray(args[0])
        ? args[0].slice(0, 16)
        : args.slice(0, 16);
    try {
        const runs = JSON.parse(window.localStorage.getItem('__SAVED_RUNS_KEY__') || '[]');
        runs.unshift({ at: new Date().toISOString(), values: values });
        window.localStorage.setItem('__SAVED_RUNS_KEY__', JSON.stringify(runs.slice(0, 50)));
    } catch (e) {}
    const panel = document.getElementById('results-panel');
    if (panel && window.innerWidth < 1024) {
        panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
    return values;
}
""".replace("__SAVED_RUNS_KEY__", SAVED_RUNS_KEY)

# Renders saved runs as plain label / value text inside the app.
LOAD_HISTORY_JS = r"""
() => {
    const panel = document.getElementById('history-panel');
    if (!panel) return [''];
    if (panel.style.display === 'block') {
        panel.style.display = 'none';
        return [''];
    }
    panel.style.display = 'block';

    const labels = [
        'Age (years)', 'Sex',
        'Frequent Urination (Polyuria)', 'Excessive Thirst (Polydipsia)',
        'Sudden Weight Loss', 'Fatigue / Weakness',
        'Excessive Hunger (Polyphagia)', 'Yeast Infection (Genital Thrush)',
        'Blurred Vision', 'Skin Itching', 'Irritability',
        'Slow Wound Healing', 'Partial Paresis (Muscle Weakness)',
        'Muscle Stiffness', 'Hair Loss (Alopecia)', 'Obesity'
    ];
    const esc = v => String(v == null ? '' : v).replace(/[&<>"']/g,
        c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
    const show = v => {
        if (v === null || v === undefined || v === '') return '-';
        if (Array.isArray(v)) return v.map(show).join(', ');
        if (typeof v === 'object') {
            if ('value' in v) return show(v.value);
            if ('label' in v) return show(v.label);
            try { return JSON.stringify(v); } catch (e) { return ''; }
        }
        return String(v);
    };

    let runs = [];
    try {
        runs = JSON.parse(window.localStorage.getItem('__SAVED_RUNS_KEY__') || '[]');
    } catch (e) {}
    if (!Array.isArray(runs)) runs = [];

    // Fallback: older runs that only exist in Gradio's own history storage.
    if (!runs.length) {
        Object.keys(window.localStorage || {})
            .filter(k => k.indexOf('gradio:run-history:v2:') === 0)
            .forEach(k => {
                try {
                    const arr = JSON.parse(window.localStorage.getItem(k) || '[]');
                    if (!Array.isArray(arr)) return;
                    arr.forEach(r => {
                        const raw = r.inputs;
                        let vals = Array.isArray(raw) ? raw.slice()
                            : (raw && typeof raw === 'object' ? Object.values(raw) : []);
                        if (vals.length === 1 && Array.isArray(vals[0])) vals = vals[0];
                        runs.push({ at: r.started_at, values: vals });
                    });
                } catch (e) {}
            });
    }

    if (!runs.length) {
        return ['<div class="hist-empty">No saved runs yet. Answer the questions and click <strong>Check Risk</strong>.</div>'];
    }

    const html = runs.slice(0, 20).map((r, i) => {
        let vals = Array.isArray(r.values) ? r.values : [];
        // Old records saved one nested array; flatten them for display.
        if (vals.length === 1 && Array.isArray(vals[0])) vals = vals[0];
        const when = r.at ? new Date(r.at).toLocaleString() : '';
        const items = labels.map((lab, n) =>
            '<div class="hist-item"><span>' + esc(lab) + '</span><strong>' +
            esc(show(vals[n])) + '</strong></div>'
        ).join('');
        return '<div class="hist-run"><div class="hist-run-head">Run ' +
            (runs.length - i) + (when ? ' &middot; ' + esc(when) : '') +
            '</div><div class="hist-grid">' + items + '</div></div>';
    }).join('');
    return ['<div class="hist-list">' + html + '</div>'];
}
""".replace("__SAVED_RUNS_KEY__", SAVED_RUNS_KEY)


def _is_missing(value):
    """True for values Gradio can send when an input is empty/unset."""
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def encode(field, answer):
    """Convert a friendly answer into the 0/1 value used by the models."""
    mapping = ENCODING[field]
    if _is_missing(answer):
        answer = DEFAULT_ANSWER[field]
    if isinstance(answer, str) and answer in mapping:
        return mapping[answer]
    # Also accept plain 0/1 values if the function is called from code/API.
    try:
        value = int(answer)
    except (TypeError, ValueError):
        value = None
    if value in (0, 1):
        return value
    raise gr.Error(f"Unexpected answer for {field}: {answer!r}")


def normalize_age(age):
    """Return a valid in-range age, defaulting to 40 when the box is empty."""
    if _is_missing(age):
        return 40
    try:
        value = int(float(age))
    except (TypeError, ValueError):
        raise gr.Error(f"Unexpected age: {age!r}")
    return min(95, max(16, value))


def symptom_card(field, default="No"):
    """One bordered card: teal title chip, description, then No/Yes pills."""
    gr.HTML(
        f'<div class="chip">{LABELS[field]}</div>'
        f'<div class="desc">{DEFINITIONS[field]}</div>'
    )
    return gr.Radio(
        ["No", "Yes"],
        value=default,
        label=LABELS[field],  # gives saved runs a readable name in History
        show_label=False,     # hidden in the app, kept for run history
        container=False,
        elem_classes=["pill", "pill-yn"],
    )


def predict(Age, Gender, Polyuria, Polydipsia, sudden_weight_loss, weakness,
            Polyphagia, Genital_thrush, visual_blurring, Itching, Irritability,
            delayed_healing, partial_paresis, muscle_stiffness, Alopecia, Obesity):

    row = [
        normalize_age(Age),
        encode("Gender", Gender),
        encode("Polyuria", Polyuria),
        encode("Polydipsia", Polydipsia),
        encode("sudden_weight_loss", sudden_weight_loss),
        encode("weakness", weakness),
        encode("Polyphagia", Polyphagia),
        encode("Genital_thrush", Genital_thrush),
        encode("visual_blurring", visual_blurring),
        encode("Itching", Itching),
        encode("Irritability", Irritability),
        encode("delayed_healing", delayed_healing),
        encode("partial_paresis", partial_paresis),
        encode("muscle_stiffness", muscle_stiffness),
        encode("Alopecia", Alopecia),
        encode("Obesity", Obesity),
    ]
    input_data = pd.DataFrame([row], columns=X.columns)

    # Random Forest
    rf_result = rf.predict(input_data)[0]
    rf_prob = rf.predict_proba(input_data)[0]
    rf_label = "Positive" if rf_result == 1 else "Negative"

    # Logistic Regression
    lr_result = lr_model.model.predict(input_data)[0]
    lr_prob = lr_model.model.predict_proba(input_data)[0]
    lr_label = "Positive" if lr_result == 1 else "Negative"
    avg_positive = (rf_prob[1] + lr_prob[1]) / 2

    if avg_positive < 0.50:
        level, cls = "Low risk", "low"
        detail = "Keep up your healthy habits and routine check-ups."
    elif avg_positive < 0.75:
        level, cls = "Moderate risk", "mid"
        detail = "Consider booking an appointment with a doctor."
    else:
        level, cls = "High risk", "high"
        detail = "Please consult a healthcare professional for clinical evaluation."

    def card(title, label, prob):
        return f'''
        <div class="card model-card">
          <div class="chip">{title}</div>
          <div class="verdict {'pos' if label == 'Positive' else 'neg'}">{label}</div>
          <div class="bar-row">
            <span class="bar-label">Negative</span>
            <div class="bar"><div class="fill neg-fill" style="width:{prob[0] * 100:.0f}%"></div></div>
            <span class="bar-val">{prob[0]:.2f}</span>
          </div>
          <div class="bar-row">
            <span class="bar-label">Positive</span>
            <div class="bar"><div class="fill pos-fill" style="width:{prob[1] * 100:.0f}%"></div></div>
            <span class="bar-val">{prob[1]:.2f}</span>
          </div>
        </div>
        '''

    alert = f'''
    <div class="alert {cls}">
      <div class="alert-head">{level} &middot; {avg_positive * 100:.0f}% average risk score</div>
      <div class="alert-body">{detail}</div>
    </div>
    '''

    return (card("Random Forest", rf_label, rf_prob),
            card("Logistic Regression", lr_label, lr_prob),
            alert,
            "")


CUSTOM_CSS = """
/* ================= theme tokens =================
   The palette follows Gradio's own theme preference (Settings > Theme:
   Light / Dark / System). Gradio toggles body.dark, so both modes are
   styled instead of forcing dark everywhere. */
body {
    --app-bg: #f8fafc;
    --app-panel: #ffffff;
    --app-border: #e2e8f0;
    --app-heading: #0f172a;
    --app-text: #1e293b;
    --app-muted: #64748b;
    --app-chip-bg: rgba(13, 148, 136, 0.10);
    --app-chip-border: rgba(13, 148, 136, 0.35);
    --app-chip-text: #0f766e;
    --app-pill-bg: #eef2f7;
    --app-pill-border: #cbd5e1;
    --app-pill-text: #1e293b;
    --app-input-bg: #ffffff;
    --app-input-border: #cbd5e1;
    --app-track: #e2e8f0;
    --app-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
    --app-placeholder-bg: rgba(241, 245, 249, 0.85);
    --app-footer: #94a3b8;
    --app-pos: #b91c1c;
    --app-neg: #047857;
    --app-ok: #047857;
    --app-warn: #b45309;
    --app-bad: #b91c1c;
}

body.dark {
    --app-bg: #0f172a;
    --app-panel: #111c33;
    --app-border: #1e293b;
    --app-heading: #f1f5f9;
    --app-text: #e2e8f0;
    --app-muted: #94a3b8;
    --app-chip-bg: rgba(20, 184, 166, 0.16);
    --app-chip-border: rgba(20, 184, 166, 0.45);
    --app-chip-text: #5eead4;
    --app-pill-bg: #334155;
    --app-pill-border: #475569;
    --app-pill-text: #e2e8f0;
    --app-input-bg: #0b1220;
    --app-input-border: #334155;
    --app-track: #1e293b;
    --app-shadow: 0 1px 2px rgba(0, 0, 0, 0.35);
    --app-placeholder-bg: rgba(15, 23, 42, 0.6);
    --app-footer: #64748b;
    --app-pos: #f87171;
    --app-neg: #34d399;
    --app-ok: #6ee7b7;
    --app-warn: #fcd34d;
    --app-bad: #fca5a5;
}

/* ---------- canvas ---------- */
html, body, gradio-app { background: var(--app-bg) !important; }

.gradio-container {
    background: var(--app-bg) !important;
    color: var(--app-text) !important;
    max-width: 1280px !important;
    padding: 24px 28px 36px !important;
}
.gradio-container * { box-sizing: border-box; }

/* Dark mode: keep Gradio's own widgets (settings dialog, footer, inputs)
   on the same palette as the custom cards. */
body.dark .gradio-container {
    --body-background-fill: #0f172a;
    --background-fill-primary: #0f172a;
    --background-fill-secondary: #111c33;
    --block-background-fill: #111c33;
    --block-border-color: #1e293b;
    --block-border-width: 1px;
    --block-label-background-fill: #111c33;
    --block-label-text-color: #e2e8f0;
    --block-title-text-color: #f1f5f9;
    --body-text-color: #e2e8f0;
    --body-text-color-subdued: #94a3b8;
    --border-color-primary: #1e293b;
    --input-background-fill: #0b1220;
    --input-border-color: #334155;
    --checkbox-background-color-selected: #14b8a6;
    --color-accent: #14b8a6;
    --color-accent-soft: rgba(20, 184, 166, 0.16);
    --slider-color: #14b8a6;
}

/* ---------- header ---------- */
.app-header h1 {
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--app-heading);
    margin: 0 0 6px;
}
.app-header p {
    color: var(--app-muted);
    font-size: 0.95rem;
    margin: 0 0 10px;
}

/* ---------- section headings ---------- */
.section-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--app-heading);
    margin: 4px 0 12px;
}

/* ---------- generic panels / cards ---------- */
.card, .gr-group, .panel {
    background: var(--app-panel) !important;
    border: 1px solid var(--app-border) !important;
    border-radius: 12px !important;
    box-shadow: var(--app-shadow) !important;
    padding: 12px 14px !important;
}
.symptom-card { min-height: 132px; }
.symptom-card .html-container { margin: 0 !important; }

/* teal title chip */
.chip {
    display: inline-block;
    background: var(--app-chip-bg);
    border: 1px solid var(--app-chip-border);
    color: var(--app-chip-text);
    font-size: 0.83rem;
    font-weight: 600;
    padding: 4px 11px;
    border-radius: 999px;
    margin-bottom: 8px;
}
/* Choice headers are plain bold text, not pill-shaped chips. */
.symptom-card .chip {
    background: transparent !important;
    border: 0 !important;
    border-radius: 0 !important;
    color: var(--app-heading);
    font-size: 0.88rem;
    font-weight: 700;
    padding: 0 0 4px !important;
    margin-bottom: 6px;
}

/* symptom description under the chip */
.desc {
    color: var(--app-muted);
    font-size: 0.78rem;
    line-height: 1.4;
    margin: 0 0 10px;
    min-height: 42px;
}

/* ---------- options: outlined pill + marker ----------
   Each option is a lightly outlined pill containing a small marker and text. */
.pill .wrap,
.pill .options {
    display: flex !important;
    flex-wrap: nowrap !important;
    justify-content: flex-start !important;
    gap: 8px !important;
}
.pill label {
    flex: 0 0 auto;
    display: inline-flex !important;
    align-items: center;
    justify-content: center;
    gap: 7px !important;
    min-width: 66px;
    padding: 4px 12px !important;
    background: transparent !important;
    border: 1px solid var(--app-pill-border) !important;
    border-radius: 999px !important;
    box-shadow: none !important;
    color: var(--app-pill-text) !important;
    font-size: 0.85rem !important;
    font-weight: 500;
    cursor: pointer;
    transition: border-color 0.15s ease;
}
.pill label:hover {
    border-color: #14b8a6 !important;
}
/* the little pill that marks the selected option */
.pill input[type="radio"] {
    appearance: none !important;
    -webkit-appearance: none !important;
    position: static !important;
    opacity: 1 !important;
    width: 14px !important;
    height: 8px !important;
    min-width: 14px !important;
    margin: 0 !important;
    border: 1.5px solid var(--app-pill-border) !important;
    border-radius: 999px !important;
    background: transparent !important;
    box-shadow: none !important;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease;
}
.pill label:hover input[type="radio"] { border-color: #14b8a6 !important; }
/* Gradio's margin-left on the text span is replaced by the flex gap above. */
.pill label > span {
    margin-left: 0 !important;
    margin-right: 0 !important;
}
/* Selected marker: teal in general, red for "No", green for "Yes". */
.pill input[type="radio"]:checked {
    background: #14b8a6 !important;
    border-color: #14b8a6 !important;
}
.pill-yn label:nth-of-type(1) input[type="radio"]:checked {
    background: #ef4444 !important;
    border-color: #ef4444 !important;
}
.pill-yn label:nth-of-type(2) input[type="radio"]:checked {
    background: #10b981 !important;
    border-color: #10b981 !important;
}
/* Selected option: outline follows the marker, text stays plain. */
.pill label.selected,
.pill label:has(input:checked) {
    background: transparent !important;
    border-color: #14b8a6 !important;
    color: var(--app-pill-text) !important;
    font-weight: 500;
}
.pill-yn label:nth-of-type(1).selected,
.pill-yn label:nth-of-type(1):has(input:checked) {
    border-color: #ef4444 !important;
}
.pill-yn label:nth-of-type(2).selected,
.pill-yn label:nth-of-type(2):has(input:checked) {
    border-color: #10b981 !important;
}

/* ---------- age: number box + range slider ---------- */
.age-number { margin-bottom: 0 !important; }
.age-number input[type="number"] {
    background: var(--app-input-bg) !important;
    border: 1px solid var(--app-input-border) !important;
    border-radius: 8px !important;
    color: var(--app-heading) !important;
    font-size: 0.95rem !important;
    width: 100% !important;
}
.age-range { margin-top: 8px; }
.age-range input[type="range"] {
    width: 100%;
    height: 18px;
    accent-color: #14b8a6;
    cursor: pointer;
}
.range-labels {
    display: flex;
    justify-content: space-between;
    color: var(--app-muted);
    font-size: 0.72rem;
    margin-top: 2px;
}

/* ---------- results column ---------- */
#results-panel {
    position: sticky;
    top: 16px;
}
.placeholder {
    border: 1px dashed var(--app-pill-border);
    border-radius: 10px;
    color: var(--app-muted);
    font-size: 0.85rem;
    line-height: 1.5;
    padding: 18px 16px;
    text-align: center;
    background: var(--app-placeholder-bg);
}
.placeholder strong { color: var(--app-chip-text); }

.model-card .verdict {
    font-size: 1.15rem;
    font-weight: 700;
    margin: 2px 0 12px;
}
.model-card .verdict.pos { color: var(--app-pos); }
.model-card .verdict.neg { color: var(--app-neg); }
.model-card .awaiting { color: var(--app-muted); font-size: 0.85rem; padding: 6px 0; }

.bar-row {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 7px;
    font-size: 0.76rem;
}
.bar-label { color: var(--app-muted); width: 58px; flex: none; }
.bar {
    flex: 1;
    height: 7px;
    background: var(--app-track);
    border-radius: 999px;
    overflow: hidden;
}
.bar .fill { height: 100%; border-radius: 999px; }
.bar .neg-fill { background: #10b981; }
.bar .pos-fill { background: #ef4444; }
.bar-val { color: var(--app-text); width: 34px; text-align: right; flex: none; }

/* ---------- risk alert ---------- */
.alert {
    border-radius: 10px;
    padding: 12px 14px;
    margin-top: 4px;
    border: 1px solid transparent;
}
.alert-head { font-weight: 600; font-size: 0.92rem; }
.alert-body { font-size: 0.8rem; opacity: 0.85; margin-top: 3px; }
.alert.low { background: rgba(16, 185, 129, 0.12); border-color: rgba(16, 185, 129, 0.5); color: var(--app-ok); }
.alert.mid { background: rgba(245, 158, 11, 0.12); border-color: rgba(245, 158, 11, 0.5); color: var(--app-warn); }
.alert.high { background: rgba(239, 68, 68, 0.12); border-color: rgba(239, 68, 68, 0.5); color: var(--app-bad); }

/* ---------- disclaimer ---------- */
.disclaimer {
    color: var(--app-muted);
    font-size: 0.75rem;
    line-height: 1.45;
    margin: 14px 2px 0;
}

/* ---------- header utility buttons ---------- */
.header-actions {
    justify-content: flex-end !important;
    align-items: center !important;
    gap: 12px !important;
    margin: 0 0 14px !important;
}
.header-actions button {
    width: auto !important;
    min-width: 76px !important;
    font-size: 0.8rem !important;
    padding: 6px 12px !important;
    border-radius: 8px !important;
}
/* Light / Dark / System are one labelled group, separate from History. */
.theme-group {
    display: flex !important;
    align-items: center !important;
    gap: 8px !important;
    background: var(--app-panel) !important;
    border: 1px solid var(--app-border) !important;
    border-radius: 10px !important;
    padding: 4px 9px !important;
    box-shadow: none !important;
}
.theme-caption {
    color: var(--app-muted);
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
.theme-buttons { gap: 4px !important; margin: 0 !important; }
.theme-buttons button {
    min-width: 56px !important;
    font-size: 0.78rem !important;
    padding: 5px 9px !important;
    border-radius: 6px !important;
}
#history-btn { min-width: 96px !important; }

/* ---------- in-app saved-run panel ---------- */
#history-panel { display: none; }
#history-panel .hist-list {
    max-height: 420px;
    overflow: auto;
    border: 1px solid var(--app-border) !important;
    border-radius: 12px !important;
    background: var(--app-panel) !important;
    padding: 10px 12px !important;
}
.hist-empty { color: var(--app-muted); font-size: 0.85rem; padding: 8px 2px; }
.hist-run + .hist-run { border-top: 1px solid var(--app-border); margin-top: 12px; padding-top: 12px; }
.hist-run-head { color: var(--app-heading); font-size: 0.85rem; font-weight: 700; margin-bottom: 8px; }
.hist-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 6px 14px; }
.hist-item {
    display: flex; justify-content: space-between; gap: 10px;
    font-size: 0.78rem; padding: 4px 0;
    border-bottom: 1px solid var(--app-border);
}
.hist-item span { color: var(--app-muted); }
.hist-item strong { color: var(--app-heading); font-weight: 600; }

/* ---------- buttons ---------- */
#check-risk {
    background: linear-gradient(135deg, #14b8a6, #0d9488) !important;
    border: none !important;
    color: #04211c !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 12px 18px !important;
    border-radius: 10px !important;
}
#reset-form {
    background: transparent !important;
    border: 1px solid var(--app-pill-border) !important;
    color: var(--app-text) !important;
    font-weight: 500 !important;
    border-radius: 10px !important;
}

/* ---------- Gradio footer: keeps Settings (theme + history) reachable ---------- */
footer {
    background: transparent !important;
    border-top: 1px solid var(--app-border) !important;
    margin-top: 18px !important;
    padding-top: 8px !important;
    color: var(--app-footer) !important;
}
footer button, footer a {
    background: transparent !important;
    color: var(--app-footer) !important;
    font-size: 0.75rem !important;
}
footer button:hover, footer a:hover { color: #14b8a6 !important; }
footer img { opacity: 0.55; }

/* keep group spacing tight inside the symptom grid */
.symptom-card, .card { margin-bottom: 0 !important; }
"""

with gr.Blocks(title="Diabetes Risk Screening") as demo:

    # Injected as a page component rather than via launch(css=...). launch(css=)
    # applies the stylesheet to the run-history page too, which blanks out its
    # input values; this way only the main screening page is styled.
    gr.HTML(f"<style>{CUSTOM_CSS}</style>")

    gr.HTML(
        '<div class="app-header">'
        '<h1>Diabetes Risk Screening</h1>'
        '<p>Answer Yes or No for each symptom to compare Random Forest and '
        'Logistic Regression predictions.</p>'
        '</div>'
    )

    # Theme choices are grouped under one label so they are not mistaken for
    # the separate History control.
    with gr.Row(elem_classes=["header-actions"]):
        with gr.Group(elem_classes=["theme-group"]):
            gr.HTML('<span class="theme-caption">Theme</span>')
            with gr.Row(elem_classes=["theme-buttons"]):
                light_btn = gr.Button("Light", elem_id="light-theme-btn", size="sm")
                dark_btn = gr.Button("Dark", elem_id="dark-theme-btn", size="sm")
                system_btn = gr.Button("System", elem_id="system-theme-btn", size="sm")
        history_btn = gr.Button("History", elem_id="history-btn", size="sm")

    light_btn.click(fn=None, js=LIGHT_THEME_JS, api_name=False, queue=False)
    dark_btn.click(fn=None, js=DARK_THEME_JS, api_name=False, queue=False)
    system_btn.click(fn=None, js=SYSTEM_THEME_JS, api_name=False, queue=False)
    # Shows the saved inputs right in the app (click again to hide).
    history_html = gr.HTML("", elem_id="history-panel")
    history_btn.click(
        fn=None, js=LOAD_HISTORY_JS, outputs=[history_html],
        api_name=False, queue=False,
    )

    with gr.Row(equal_height=False):
        # ------------------------------- left: form -------------------------
        with gr.Column(scale=2, min_width=520):

            gr.HTML('<h2 class="section-title">About You</h2>')
            with gr.Group(elem_classes=["card", "panel"]):
                # gr.Slider crashes in Gradio 6.32 when its value is null
                # (Slider.preprocess -> Number.raise_if_out_of_bounds(None)).
                # A Number + custom range input keeps the slider look without
                # that failure path.
                Age = gr.Number(
                    value=40, minimum=16, maximum=95, precision=0,
                    label="Age (years)",
                    elem_classes=["age-number"],
                )
                gr.HTML(AGE_SLIDER_HTML)
                Gender = gr.Radio(
                    ["Female", "Male"],
                    value="Female",
                    label="Sex",
                    elem_classes=["pill", "pill-sex"],
                )

            gr.HTML('<h2 class="section-title">Key Symptoms</h2>')
            key_components = {}
            for i in range(0, len(KEY_SYMPTOMS), 2):
                with gr.Row():
                    for field in KEY_SYMPTOMS[i:i + 2]:
                        with gr.Column(elem_classes=["card", "symptom-card"]):
                            key_components[field] = symptom_card(field)

            gr.HTML('<h2 class="section-title">Other Symptoms &amp; Factors</h2>')
            other_components = {}
            for i in range(0, len(OTHER_SYMPTOMS), 2):
                with gr.Row():
                    for field in OTHER_SYMPTOMS[i:i + 2]:
                        with gr.Column(elem_classes=["card", "symptom-card"]):
                            other_components[field] = symptom_card(field)
                    if len(OTHER_SYMPTOMS[i:i + 2]) == 1:
                        gr.Column()  # keeps the last odd card half-width

            with gr.Row():
                check_btn = gr.Button("Check Risk", variant="primary", elem_id="check-risk")
                reset_btn = gr.Button("Reset", elem_id="reset-form")

        # ----------------------------- right: results -----------------------
        with gr.Column(scale=1, min_width=300, elem_id="results-panel"):
            gr.HTML('<h2 class="section-title">Results</h2>')
            placeholder = gr.HTML(PLACEHOLDER)
            rf_out = gr.HTML(EMPTY_CARD.format("Random Forest"))
            lr_out = gr.HTML(EMPTY_CARD.format("Logistic Regression"))
            alert_out = gr.HTML("")
            gr.HTML(
                '<p class="disclaimer">For educational screening support only '
                '&mdash; not a medical diagnosis.</p>'
            )

    # Input order must match the predict() signature / dataset column order.
    inputs = [
        Age, Gender,
        key_components["Polyuria"], key_components["Polydipsia"],
        key_components["sudden_weight_loss"],
        other_components["weakness"],
        key_components["Polyphagia"],
        other_components["Genital_thrush"],
        other_components["visual_blurring"],
        other_components["Itching"],
        other_components["Irritability"],
        other_components["delayed_healing"],
        other_components["partial_paresis"],
        other_components["muscle_stiffness"],
        other_components["Alopecia"],
        other_components["Obesity"],
    ]

    outputs = [rf_out, lr_out, alert_out, placeholder]

    # ---------------------------------------------------------------------
    # Keep the decorative range input and the Age number box in sync.
    # ---------------------------------------------------------------------
    SYNC_AGE_JS = """
    () => {
        const range = document.querySelector('.age-range input[type="range"]');
        const num = document.querySelector('.age-number input[type="number"]');
        if (!range || !num) return [];
        range.value = num.value || 40;
        num.addEventListener('input', () => { range.value = num.value; });
        range.addEventListener('input', () => {
            num.value = range.value;
            num.dispatchEvent(new Event('input', { bubbles: true }));
            num.dispatchEvent(new Event('change', { bubbles: true }));
        });
        return [];
    }
    """

    RESET_AGE_JS = """
    () => {
        setTimeout(() => {
            const range = document.querySelector('.age-range input[type="range"]');
            const num = document.querySelector('.age-number input[type="number"]');
            if (range && num) range.value = num.value || 40;
        }, 100);
        return [];
    }
    """

    demo.load(fn=None, js=SYNC_AGE_JS, queue=False, api_name=False)

    check_btn.click(
        fn=predict,
        inputs=inputs,
        outputs=outputs,
        js=CHECK_JS,
        api_name="predict",
        scroll_to_output=False,
    )

    reset_btn.click(
        fn=lambda: (
            gr.update(value=40),
            gr.update(value="Female"),
            *[gr.update(value="No") for _ in range(14)],
            PLACEHOLDER,
            EMPTY_CARD.format("Random Forest"),
            EMPTY_CARD.format("Logistic Regression"),
            "",
        ),
        inputs=None,
        outputs=[Age, Gender, *[c for c in inputs[2:]], placeholder, rf_out, lr_out, alert_out],
        js=RESET_AGE_JS,
        queue=False,
        api_name=False,
    )

if __name__ == '__main__':
    # CSS is injected as a component above, so the run-history page does not
    # inherit these app-only styles (which previously blanked its inputs).
    demo.launch(
        inbrowser=True,
        run_history=True,
        footer_links=["settings", "runs"],
    )
