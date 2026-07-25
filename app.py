"""
app.py
------
Streamlit UI for the Fake News Detector.

Run:
    streamlit run app.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from datetime import datetime

from utils import clean_text, is_url, fetch_article_text

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model", "model.pkl")
VEC_PATH = os.path.join(HERE, "model", "vectorizer.pkl")
METRICS_PATH = os.path.join(HERE, "model", "metrics.json")

st.set_page_config(
    page_title="TruthLens · Fake News Detector",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# THEME / CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"]  {
    font-family: 'Inter', sans-serif;
}
h1, h2, h3, .title-font {
    font-family: 'Space Grotesk', sans-serif !important;
}

/* App background */
.stApp {
    background: radial-gradient(circle at 15% 0%, #1b1f3b 0%, #0d0f1e 45%, #090a14 100%);
    color: #EAEAF4;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #12142a 0%, #0b0c18 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}

/* Hero header */
.hero {
    padding: 1.6rem 2rem;
    border-radius: 20px;
    background: linear-gradient(120deg, rgba(124,92,255,0.18), rgba(0,220,200,0.10));
    border: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 1.4rem;
}
.hero h1 {
    font-size: 2.1rem;
    margin: 0;
    background: linear-gradient(90deg, #9C6BFF, #4FD1C5, #9C6BFF);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shine 6s linear infinite;
}
@keyframes shine { to { background-position: 200% center; } }
.hero p { color: #B5B8D6; margin-top: 0.4rem; font-size: 0.98rem; }

/* Card */
.card {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 18px;
    padding: 1.4rem 1.6rem;
    backdrop-filter: blur(6px);
}

/* Verdict badges */
.badge-fake {
    display:inline-block; padding: 0.55rem 1.3rem; border-radius: 999px;
    background: linear-gradient(90deg,#FF4D6D,#FF7A59);
    color:white; font-weight:700; font-size:1.05rem; letter-spacing:0.02em;
    box-shadow: 0 6px 22px rgba(255,77,109,0.35);
}
.badge-real {
    display:inline-block; padding: 0.55rem 1.3rem; border-radius: 999px;
    background: linear-gradient(90deg,#2FE0A6,#20B6D6);
    color:#06251d; font-weight:700; font-size:1.05rem; letter-spacing:0.02em;
    box-shadow: 0 6px 22px rgba(47,224,166,0.30);
}

/* Metric chips */
.chip {
    display:inline-block; padding:0.3rem 0.8rem; border-radius:10px;
    background: rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.08);
    font-size:0.82rem; color:#C7C9E6; margin-right:0.4rem;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg,#7C5CFF,#4FD1C5);
    color:white; border:none; border-radius:12px; font-weight:600;
    padding:0.6rem 1.4rem; transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton>button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 24px rgba(124,92,255,0.35);
}

textarea, .stTextArea textarea {
    background: rgba(255,255,255,0.04) !important;
    color: #EAEAF4 !important;
    border-radius: 14px !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
}

hr { border-color: rgba(255,255,255,0.08); }

/* Footer */
.footer { text-align:center; color:#7C7FA6; font-size:0.82rem; margin-top:2.5rem; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH)):
        return None, None, None
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VEC_PATH)
    metrics = None
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            metrics = json.load(f)
    return model, vectorizer, metrics


model, vectorizer, metrics = load_artifacts()

if "history" not in st.session_state:
    st.session_state.history = []


def get_confidence(model, X_vec):
    """Return probability of FAKE (0-1) regardless of classifier type."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_vec)[0]
        classes = list(model.classes_)
        return proba[classes.index(1)]
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X_vec)[0]
        # squash decision score to (0,1) with a sigmoid for display purposes
        return 1 / (1 + np.exp(-score))
    else:
        pred = model.predict(X_vec)[0]
        return 1.0 if pred == 1 else 0.0


def top_contributing_terms(model, vectorizer, X_vec, k=10):
    """Best-effort explanation: top TF-IDF terms present in the input,
    ranked by their learned weight toward the FAKE class (if available)."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    nz = X_vec.nonzero()[1]
    if len(nz) == 0:
        return pd.DataFrame(columns=["term", "weight"])

    if hasattr(model, "coef_"):
        coefs = model.coef_[0]
        weights = coefs[nz] * X_vec[0, nz].toarray().flatten()
        terms = feature_names[nz]
        df = pd.DataFrame({"term": terms, "weight": weights})
        df = df.reindex(df.weight.abs().sort_values(ascending=False).index).head(k)
        return df.sort_values("weight")
    else:
        tfidf_vals = X_vec[0, nz].toarray().flatten()
        terms = feature_names[nz]
        df = pd.DataFrame({"term": terms, "weight": tfidf_vals})
        return df.sort_values("weight", ascending=True).tail(k)


def gauge_chart(confidence_fake):
    color = "#FF4D6D" if confidence_fake >= 0.5 else "#2FE0A6"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(confidence_fake * 100, 1),
        number={"suffix": "%", "font": {"size": 40, "color": "#EAEAF4"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#7C7FA6", "tickfont": {"color": "#7C7FA6"}},
            "bar": {"color": color},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 50], "color": "rgba(47,224,166,0.18)"},
                {"range": [50, 100], "color": "rgba(255,77,109,0.18)"},
            ],
            "threshold": {"line": {"color": "white", "width": 3}, "thickness": 0.8, "value": 50},
        },
        title={"text": "Likelihood of FAKE", "font": {"color": "#B5B8D6", "size": 14}},
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=50, b=10),
        height=260,
    )
    return fig


def terms_chart(df):
    colors = ["#FF4D6D" if w > 0 else "#2FE0A6" for w in df["weight"]]
    fig = go.Figure(go.Bar(
        x=df["weight"], y=df["term"], orientation="h",
        marker_color=colors,
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#EAEAF4",
        margin=dict(l=10, r=10, t=10, b=10),
        height=320,
        xaxis_title="Influence (→ FAKE positive / → REAL negative)",
    )
    return fig


# ---------------------------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛰️ TruthLens")
    st.caption("AI-powered fake news detector")
    st.markdown("---")

    page = st.radio("Navigate", ["🔍 Analyze Article", "📦 Batch CSV Check", "📊 Model Insights", "ℹ️ About"])

    st.markdown("---")
    if metrics:
        st.markdown("**Active model**")
        st.markdown(f"<span class='chip'>{metrics['best_model']}</span>", unsafe_allow_html=True)
        best = metrics["results"][metrics["best_model"]]
        st.markdown(f"<span class='chip'>Acc {best['accuracy']*100:.1f}%</span>"
                    f"<span class='chip'>F1 {best['f1']*100:.1f}%</span>", unsafe_allow_html=True)
    else:
        st.warning("Model not found. Run train.py first.")

    st.markdown("---")
    st.caption("History this session")
    if st.session_state.history:
        for h in reversed(st.session_state.history[-5:]):
            badge = "🔴" if h["label"] == "FAKE" else "🟢"
            st.markdown(f"{badge} {h['snippet']}")
    else:
        st.caption("No checks yet.")


# ---------------------------------------------------------------------------
# PAGE: ANALYZE ARTICLE
# ---------------------------------------------------------------------------
if page == "🔍 Analyze Article":
    st.markdown("""
    <div class="hero">
        <h1>🛰️ TruthLens — Fake News Detector</h1>
        <p>Paste a headline or full article below. The model analyzes language patterns,
        wording, and structure to flag likely misinformation — instantly.</p>
    </div>
    """, unsafe_allow_html=True)

    if model is None:
        st.error("No trained model found. Please run:\n\n`python data/create_dataset.py`\n\n`python train.py`\n\nthen restart the app.")
    else:
        col_input, col_examples = st.columns([2.4, 1])

        with col_examples:
            st.markdown("#### 🧪 Try an example")
            example_fake = ("SHOCKING: You won't believe what really happened with the vaccine!!! "
                             "Anonymous insider reveals the vaccine is a complete hoax orchestrated by elites. "
                             "Share this before it gets DELETED! Mainstream media refuses to cover the real story.")
            example_real = ("Officials announced updates on the local elections during a press briefing "
                             "on Tuesday. The report, based on data collected over six months, was reviewed "
                             "by independent analysts before publication. Further studies are planned.")
            if st.button("Load a FAKE-style example", use_container_width=True):
                st.session_state["article_input"] = example_fake
            if st.button("Load a REAL-style example", use_container_width=True):
                st.session_state["article_input"] = example_real

        with col_input:
            article_text = st.text_area(
                "Article headline / body text — or paste a news article URL",
                key="article_input",
                height=220,
                placeholder="Paste a news headline, full article text, or a news article URL (e.g. https://...) here...",
            )
            analyze_clicked = st.button("🔎 Analyze Article", use_container_width=True)

        if analyze_clicked:
            if not article_text or len(article_text.strip()) < 10:
                st.warning("Please paste at least a sentence of text, or a URL, to analyze.")
            else:
                raw_input = article_text.strip()
                display_snippet = raw_input
                content_for_model = raw_input
                fetch_failed = False

                if is_url(raw_input):
                    with st.spinner("Fetching and reading the article from the URL..."):
                        result = fetch_article_text(raw_input)
                    if result["ok"]:
                        content_for_model = f"{result['title']} {result['text']}"
                        display_snippet = result["title"] or raw_input
                        st.success(f"Fetched article: \u201C{result['title']}\u201D ({len(result['text'])} characters of body text)")
                        with st.expander("📄 View the extracted article text used for analysis"):
                            st.write(result["text"])
                    else:
                        fetch_failed = True
                        st.error(result["error"] + "\n\nTry pasting the article's headline/body text directly instead.")

                if fetch_failed:
                    st.stop()

                cleaned = clean_text(content_for_model)
                X_vec = vectorizer.transform([cleaned])
                pred = model.predict(X_vec)[0]
                conf_fake = get_confidence(model, X_vec)
                label = "FAKE" if pred == 1 else "REAL"

                st.session_state.history.append({
                    "label": label,
                    "snippet": display_snippet[:40] + ("…" if len(display_snippet) > 40 else ""),
                    "time": datetime.now().strftime("%H:%M:%S"),
                })

                st.markdown("---")
                r1, r2 = st.columns([1, 1.3])

                with r1:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    if label == "FAKE":
                        st.markdown('<span class="badge-fake">⚠️ LIKELY FAKE NEWS</span>', unsafe_allow_html=True)
                    else:
                        st.markdown('<span class="badge-real">✅ LIKELY REAL NEWS</span>', unsafe_allow_html=True)
                    st.write("")
                    st.plotly_chart(gauge_chart(conf_fake), use_container_width=True)
                    st.caption("This score reflects the model's estimate, not a guarantee of truth. "
                               "Always cross-check with trusted, primary sources.")
                    st.markdown('</div>', unsafe_allow_html=True)

                with r2:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown("##### 🔑 What influenced this prediction")
                    terms_df = top_contributing_terms(model, vectorizer, X_vec, k=12)
                    if len(terms_df):
                        st.plotly_chart(terms_chart(terms_df), use_container_width=True)
                    else:
                        st.caption("Not enough recognizable vocabulary to explain this prediction.")
                    st.markdown('</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# PAGE: BATCH CSV CHECK
# ---------------------------------------------------------------------------
elif page == "📦 Batch CSV Check":
    st.markdown("""
    <div class="hero">
        <h1>📦 Batch Article Checker</h1>
        <p>Upload a CSV with a <code>text</code> column (optionally <code>title</code>) to score many
        articles at once.</p>
    </div>
    """, unsafe_allow_html=True)

    if model is None:
        st.error("No trained model found. Run data/create_dataset.py then train.py first.")
    else:
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            df = pd.read_csv(uploaded)
            if "text" not in df.columns:
                st.error("CSV must contain a 'text' column.")
            else:
                df["title"] = df.get("title", "")
                content = (df["title"].fillna("") + " " + df["text"].fillna("")).apply(clean_text)
                X_vec = vectorizer.transform(content)
                preds = model.predict(X_vec)
                confs = [get_confidence(model, X_vec[i]) for i in range(X_vec.shape[0])]

                df["prediction"] = np.where(preds == 1, "FAKE", "REAL")
                df["fake_confidence"] = [round(c * 100, 1) for c in confs]

                st.success(f"Analyzed {len(df)} articles.")
                fake_count = int((df["prediction"] == "FAKE").sum())
                real_count = len(df) - fake_count

                m1, m2, m3 = st.columns(3)
                m1.metric("Total Articles", len(df))
                m2.metric("Flagged FAKE", fake_count)
                m3.metric("Flagged REAL", real_count)

                st.dataframe(
                    df[["title", "text", "prediction", "fake_confidence"]].rename(
                        columns={"fake_confidence": "Fake Confidence (%)"}),
                    use_container_width=True, height=420,
                )

                csv_out = df.to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Download results as CSV", csv_out,
                                    file_name="fake_news_results.csv", mime="text/csv")


# ---------------------------------------------------------------------------
# PAGE: MODEL INSIGHTS
# ---------------------------------------------------------------------------
elif page == "📊 Model Insights":
    st.markdown("""
    <div class="hero">
        <h1>📊 Model Insights</h1>
        <p>How the underlying models were trained and compared.</p>
    </div>
    """, unsafe_allow_html=True)

    if metrics is None:
        st.error("No metrics found. Run train.py first.")
    else:
        st.markdown(f"**Best model selected:** `{metrics['best_model']}`  |  "
                     f"Train rows: {metrics['n_train']}  |  Test rows: {metrics['n_test']}")

        rows = []
        for name, r in metrics["results"].items():
            rows.append({
                "Model": name, "Accuracy": r["accuracy"], "Precision": r["precision"],
                "Recall": r["recall"], "F1 Score": r["f1"], "Train Time (s)": r["train_time_sec"],
            })
        comp_df = pd.DataFrame(rows).sort_values("F1 Score", ascending=False)

        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("##### Model comparison")
        st.dataframe(comp_df.set_index("Model"), use_container_width=True)

        fig = go.Figure()
        for metric_name in ["Accuracy", "Precision", "Recall", "F1 Score"]:
            fig.add_trace(go.Bar(name=metric_name, x=comp_df["Model"], y=comp_df[metric_name]))
        fig.update_layout(
            barmode="group", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#EAEAF4", legend=dict(orientation="h", y=-0.2), height=420,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("##### Confusion matrix — best model")
        best_cm = np.array(metrics["results"][metrics["best_model"]]["confusion_matrix"])
        cm_fig = go.Figure(data=go.Heatmap(
            z=best_cm, x=["Pred REAL", "Pred FAKE"], y=["Actual REAL", "Actual FAKE"],
            colorscale=[[0, "#12142a"], [1, "#7C5CFF"]], text=best_cm, texttemplate="%{text}",
        ))
        cm_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font_color="#EAEAF4", height=380)
        st.plotly_chart(cm_fig, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE: ABOUT
# ---------------------------------------------------------------------------
else:
    st.markdown("""
    <div class="hero">
        <h1>ℹ️ About TruthLens</h1>
        <p>A machine-learning pipeline for detecting misinformation patterns in news text.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">

**How it works**

1. **Preprocessing** — text is lowercased, cleaned of URLs/HTML/punctuation, and stripped of stopwords.
2. **Vectorization** — cleaned text is converted into TF-IDF features (unigrams + bigrams).
3. **Classification** — several models (Logistic Regression, Passive-Aggressive, Naive Bayes, Linear SVM)
   are trained and compared; the best performer (by F1 score) is used for predictions.
4. **Explainability** — for linear models, term-level coefficients show which words pushed the
   prediction toward FAKE or REAL.

**Limitations**

This is a linguistic pattern classifier, **not** a fact-checker. It flags writing style commonly
associated with misinformation (sensationalism, unverified claims, urgency, lack of attribution) —
it cannot verify facts. Always cross-reference with trusted primary sources and fact-checking
organizations.

**Tech stack:** Python · scikit-learn · TF-IDF · Streamlit · Plotly
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="footer">Built with ❤️ using Streamlit — TruthLens Fake News Detector</div>',
            unsafe_allow_html=True)
