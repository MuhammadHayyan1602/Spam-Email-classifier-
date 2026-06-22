# =========================================================
# SPAM EMAIL / SMS CLASSIFIER  —  STREAMLIT APP
# Model  : TF-IDF  +  Multinomial Naive Bayes (Pipeline)
# Design : Professional Dark Theme
# Author : Muhammad Hayyan  |  BSAI · Dawood University
# =========================================================

import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# =========================================================
# 1. PAGE CONFIG  (must be the very first Streamlit call)
# =========================================================
st.set_page_config(
    page_title="Spam Classifier · AI",
    page_icon="📩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 2. GLOBAL CSS  —  full design system
# =========================================================
st.markdown("""
<style>
/* ── FONTS ── */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;1,400&family=JetBrains+Mono:wght@400;600&display=swap');

/* ── RESET / BASE ── */
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

/* ── APP BACKGROUND  — deep ink with subtle grid ── */
.stApp {
    background-color: #0b0e1a;
    background-image:
        linear-gradient(rgba(255,255,255,.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,.025) 1px, transparent 1px);
    background-size: 40px 40px;
}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: #0f1221;
    border-right: 1px solid rgba(108,92,231,.25);
}
[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

/* ── MAIN CONTAINER ── */
.block-container { padding: 2rem 2.5rem 3rem; max-width: 860px; }

/* ────────────────────────────────────────────
   HERO BANNER
──────────────────────────────────────────── */
.hero {
    background: linear-gradient(130deg, #1a1040 0%, #0f1221 60%, #0b1a2e 100%);
    border: 1px solid rgba(108,92,231,.35);
    border-radius: 20px;
    padding: 2.6rem 3rem 2.2rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::after {
    content: "📩";
    position: absolute;
    right: 2.5rem; top: 50%;
    transform: translateY(-50%);
    font-size: 6rem;
    opacity: .08;
    pointer-events: none;
}
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: .7rem;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: #a29bfe;
    margin-bottom: .6rem;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.15;
    margin: 0 0 .5rem;
}
.hero-title em {
    font-style: normal;
    background: linear-gradient(90deg, #a29bfe, #74b9ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-sub {
    font-size: .95rem;
    color: rgba(200,210,240,.6);
    font-weight: 400;
    margin: 0;
    max-width: 520px;
}

/* ────────────────────────────────────────────
   STAT STRIP  (4 cards in a row)
──────────────────────────────────────────── */
.stat-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: .9rem;
    margin-bottom: 2rem;
}
.stat-card {
    background: rgba(255,255,255,.035);
    border: 1px solid rgba(255,255,255,.07);
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    text-align: center;
    transition: border-color .2s;
}
.stat-card:hover { border-color: rgba(108,92,231,.45); }
.stat-val {
    font-family: 'Syne', sans-serif;
    font-size: 1.75rem;
    font-weight: 700;
    color: #a29bfe;
    display: block;
    line-height: 1;
}
.stat-lbl {
    font-size: .72rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: rgba(180,200,240,.45);
    margin-top: .35rem;
    display: block;
}

/* ────────────────────────────────────────────
   SECTION LABEL
──────────────────────────────────────────── */
.sec-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: .68rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: rgba(162,155,254,.65);
    margin-bottom: .55rem;
}

/* ────────────────────────────────────────────
   SAMPLE PILL BUTTONS  (rendered via HTML)
──────────────────────────────────────────── */
/* actual Streamlit buttons for sample messages */
div[data-testid="stHorizontalBlock"] .stButton > button {
    background: rgba(255,255,255,.04) !important;
    border: 1px solid rgba(255,255,255,.1) !important;
    border-radius: 30px !important;
    color: rgba(200,215,255,.75) !important;
    font-size: .82rem !important;
    padding: .45rem 1.1rem !important;
    transition: all .18s !important;
}
div[data-testid="stHorizontalBlock"] .stButton > button:hover {
    background: rgba(108,92,231,.18) !important;
    border-color: rgba(108,92,231,.5) !important;
    color: #a29bfe !important;
}

/* ── Primary predict button ── */
div[data-testid="column"] > div > div > div > .stButton > button[kind="primary"],
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6c5ce7, #4a90d9) !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    color: #fff !important;
    padding: .75rem 0 !important;
    letter-spacing: .5px !important;
    box-shadow: 0 4px 20px rgba(108,92,231,.4) !important;
    transition: all .2s !important;
}
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 6px 28px rgba(108,92,231,.65) !important;
    transform: translateY(-1px) !important;
}

/* ── Clear button ── */
.stButton > button[kind="secondary"] {
    background: rgba(255,255,255,.04) !important;
    border: 1px solid rgba(255,255,255,.12) !important;
    border-radius: 12px !important;
    color: rgba(200,215,255,.6) !important;
    font-size: .9rem !important;
}

/* ── Text area ── */
.stTextArea textarea {
    background: rgba(255,255,255,.04) !important;
    border: 1px solid rgba(108,92,231,.25) !important;
    border-radius: 14px !important;
    color: #dde6ff !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: .95rem !important;
    resize: vertical !important;
    transition: border-color .2s !important;
}
.stTextArea textarea:focus {
    border-color: rgba(108,92,231,.65) !important;
    box-shadow: 0 0 0 3px rgba(108,92,231,.12) !important;
}
.stTextArea textarea::placeholder { color: rgba(140,160,210,.4) !important; }

/* ────────────────────────────────────────────
   COUNTER CHIPS
──────────────────────────────────────────── */
.chip {
    display: inline-block;
    background: rgba(108,92,231,.1);
    border: 1px solid rgba(108,92,231,.22);
    border-radius: 20px;
    padding: .18rem .75rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: .75rem;
    color: rgba(162,155,254,.85);
    margin-right: .4rem;
}

/* ────────────────────────────────────────────
   RESULT CARDS
──────────────────────────────────────────── */
.result-wrap {
    border-radius: 18px;
    padding: 2rem 2.2rem;
    margin-top: 1.4rem;
    display: flex;
    align-items: center;
    gap: 1.5rem;
}
.result-wrap.safe {
    background: linear-gradient(135deg, rgba(0,210,110,.1), rgba(0,160,80,.05));
    border: 1.5px solid rgba(0,210,110,.35);
}
.result-wrap.danger {
    background: linear-gradient(135deg, rgba(255,70,70,.1), rgba(200,0,0,.05));
    border: 1.5px solid rgba(255,70,70,.35);
}
.result-icon { font-size: 3rem; line-height: 1; flex-shrink: 0; }
.result-body {}
.result-verdict {
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    display: block;
    line-height: 1;
    margin-bottom: .35rem;
}
.result-wrap.safe  .result-verdict { color: #00d26a; }
.result-wrap.danger .result-verdict { color: #ff4646; }
.result-detail {
    font-size: .88rem;
    color: rgba(200,215,255,.55);
    display: block;
}

/* ────────────────────────────────────────────
   CONFIDENCE BAR
──────────────────────────────────────────── */
.conf-row { margin-top: 1.2rem; }
.conf-label {
    font-size: .78rem;
    color: rgba(180,200,240,.5);
    margin-bottom: .3rem;
    font-family: 'JetBrains Mono', monospace;
}
.conf-track {
    height: 8px;
    background: rgba(255,255,255,.07);
    border-radius: 20px;
    overflow: hidden;
    margin-bottom: .15rem;
}
.conf-fill-safe  { height:100%; background: linear-gradient(90deg,#00b359,#00e676); border-radius:20px; }
.conf-fill-spam  { height:100%; background: linear-gradient(90deg,#cc0000,#ff4646); border-radius:20px; }

/* ────────────────────────────────────────────
   SIDEBAR CARDS
──────────────────────────────────────────── */
.sb-card {
    background: rgba(255,255,255,.035);
    border: 1px solid rgba(255,255,255,.07);
    border-radius: 14px;
    padding: 1rem 1.1rem;
    margin-bottom: .8rem;
}
.sb-card-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: .65rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: rgba(162,155,254,.6);
    margin-bottom: .6rem;
    display: block;
}
.sb-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: .3rem 0;
    border-bottom: 1px solid rgba(255,255,255,.05);
    font-size: .82rem;
    color: rgba(200,215,255,.65);
}
.sb-row:last-child { border-bottom: none; }
.sb-row span:last-child {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    color: #a29bfe;
}
.big-acc {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    color: #a29bfe;
    text-align: center;
    display: block;
    line-height: 1;
}
.big-acc-lbl {
    text-align: center;
    font-size: .7rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: rgba(162,155,254,.5);
    display: block;
    margin-top: .3rem;
}

/* ────────────────────────────────────────────
   FOOTER
──────────────────────────────────────────── */
.footer {
    margin-top: 4rem;
    padding-top: 1.5rem;
    border-top: 1px solid rgba(255,255,255,.06);
    text-align: center;
    font-size: .8rem;
    color: rgba(180,200,240,.3);
}
.footer strong { color: rgba(162,155,254,.6); font-weight: 600; }
.badge-row {
    display: flex; flex-wrap: wrap; justify-content: center;
    gap: .5rem; margin-top: .8rem;
}
.badge {
    background: rgba(108,92,231,.09);
    border: 1px solid rgba(108,92,231,.2);
    border-radius: 20px;
    padding: .22rem .85rem;
    font-size: .73rem;
    color: rgba(162,155,254,.7);
}

/* ── hide default Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD DATA + TRAIN MODEL  (cached — only runs once)
# =========================================================
@st.cache_resource(show_spinner="⚙️ Training model…")
def load_and_train():
    df = pd.read_csv("spam.csv", encoding="latin-1")
    df = df[["v1", "v2"]]
    df.columns = ["label", "text"]
    df.dropna(inplace=True)
    df["label"] = df["label"].map({"ham": "Not Spam", "spam": "Spam"})

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42
    )

    pipeline = Pipeline([
        ("tfidf",       TfidfVectorizer(stop_words="english")),
        ("classifier",  MultinomialNB()),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    metrics = {
        "accuracy":  accuracy_score(y_test,  y_pred),
        "precision": precision_score(y_test, y_pred, pos_label="Spam", zero_division=0),
        "recall":    recall_score(y_test,    y_pred, pos_label="Spam", zero_division=0),
        "f1":        f1_score(y_test,        y_pred, pos_label="Spam", zero_division=0),
    }

    info = {
        "total":   len(df),
        "spam":    int((df["label"] == "Spam").sum()),
        "ham":     int((df["label"] == "Not Spam").sum()),
    }

    return pipeline, metrics, info


# =========================================================
# 4. BOOTSTRAP
# =========================================================
try:
    model, metrics, info = load_and_train()
except FileNotFoundError:
    st.error(
        "❌ **spam.csv not found.**  \n"
        "Place `spam.csv` in the same folder as `app.py`, then refresh."
    )
    st.stop()

# Session state for message text
if "msg" not in st.session_state:
    st.session_state.msg = ""


# =========================================================
# 5. SIDEBAR
# =========================================================
with st.sidebar:
    # Logo area
    st.markdown("""
    <div style="text-align:center; padding:1.2rem 0 1.6rem;">
        <div style="font-size:2.6rem; margin-bottom:.4rem;">📩</div>
        <div style="font-family:'Syne',sans-serif; font-size:1.05rem; font-weight:700;
                    color:#fff; letter-spacing:.3px;">SpamGuard</div>
        <div style="font-family:'JetBrains Mono',monospace; font-size:.65rem;
                    color:rgba(162,155,254,.55); letter-spacing:2px; margin-top:.15rem;">
            AI CLASSIFIER
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Accuracy big number
    st.markdown(f"""
    <div class="sb-card" style="margin-bottom:1.2rem;">
        <span class="big-acc">{metrics['accuracy']*100:.1f}%</span>
        <span class="big-acc-lbl">Model Accuracy</span>
    </div>
    """, unsafe_allow_html=True)

    # Metrics table
    st.markdown(f"""
    <div class="sb-card">
        <span class="sb-card-title">Performance</span>
        <div class="sb-row"><span>Precision</span><span>{metrics['precision']*100:.1f}%</span></div>
        <div class="sb-row"><span>Recall</span><span>{metrics['recall']*100:.1f}%</span></div>
        <div class="sb-row"><span>F1-Score</span><span>{metrics['f1']*100:.1f}%</span></div>
    </div>
    """, unsafe_allow_html=True)

    # Dataset info
    spam_pct = round(info['spam'] / info['total'] * 100, 1)
    st.markdown(f"""
    <div class="sb-card">
        <span class="sb-card-title">Dataset</span>
        <div class="sb-row"><span>Total Messages</span><span>{info['total']:,}</span></div>
        <div class="sb-row"><span>Spam</span><span>{info['spam']:,} ({spam_pct}%)</span></div>
        <div class="sb-row"><span>Legitimate</span><span>{info['ham']:,}</span></div>
        <div class="sb-row"><span>Train / Test</span><span>80% / 20%</span></div>
    </div>
    """, unsafe_allow_html=True)

    # Tech stack
    st.markdown("""
    <div class="sb-card">
        <span class="sb-card-title">Stack</span>
        <div class="sb-row"><span>Vectorizer</span><span>TF-IDF</span></div>
        <div class="sb-row"><span>Classifier</span><span>Naive Bayes</span></div>
        <div class="sb-row"><span>Framework</span><span>Streamlit</span></div>
        <div class="sb-row"><span>Language</span><span>Python 3</span></div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 6. HERO BANNER
# =========================================================
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">Machine Learning · NLP · Text Classification</div>
    <div class="hero-title">Spam <em>Email / SMS</em><br>Classifier</div>
    <p class="hero-sub">
        Paste any message below and the model will instantly tell you
        whether it's legitimate or spam — powered by TF-IDF and Naive Bayes.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 7. STAT STRIP
# =========================================================
st.markdown(f"""
<div class="stat-strip">
    <div class="stat-card">
        <span class="stat-val">{metrics['accuracy']*100:.1f}%</span>
        <span class="stat-lbl">Accuracy</span>
    </div>
    <div class="stat-card">
        <span class="stat-val">{info['total']:,}</span>
        <span class="stat-lbl">Messages Trained</span>
    </div>
    <div class="stat-card">
        <span class="stat-val">{metrics['f1']*100:.1f}%</span>
        <span class="stat-lbl">F1-Score</span>
    </div>
    <div class="stat-card">
        <span class="stat-val">{spam_pct}%</span>
        <span class="stat-lbl">Spam in Dataset</span>
    </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 8. SAMPLE MESSAGE BUTTONS
# =========================================================
st.markdown('<div class="sec-label">Try a sample message</div>', unsafe_allow_html=True)

samples_spam = [
    ("🚨 Free prize — click now",    "Congratulations! You've won a FREE prize. Click here to claim now!"),
    ("🚨 Win £500 weekly",           "FREE ENTRY: Win £500 weekly cash. Text WIN to 89456. T&Cs apply."),
]
samples_ham = [
    ("✅ Meeting today?",            "Hey, are we still meeting today at noon?"),
    ("✅ Pick up milk",              "Can you pick up some milk on your way home please?"),
]

c1, c2, c3, c4 = st.columns(4)
for col, (label, msg) in zip([c1, c2, c3, c4], samples_spam + samples_ham):
    with col:
        if st.button(label, use_container_width=True, key=f"samp_{label}"):
            st.session_state.msg = msg
            st.rerun()

st.markdown("<br>", unsafe_allow_html=True)


# =========================================================
# 9. TEXT INPUT  +  COUNTERS
# =========================================================
st.markdown('<div class="sec-label">Your message</div>', unsafe_allow_html=True)

user_msg = st.text_area(
    label="msg_area",
    value=st.session_state.msg,
    height=155,
    placeholder="Type or paste an SMS / email message here…",
    label_visibility="collapsed",
    key="msg",
)

chars = len(user_msg)
words = len(user_msg.split()) if user_msg.strip() else 0
st.markdown(
    f'<span class="chip">📝 {chars} chars</span>'
    f'<span class="chip">💬 {words} words</span>',
    unsafe_allow_html=True,
)
st.markdown("<br>", unsafe_allow_html=True)


# =========================================================
# 10. ACTION BUTTONS
# =========================================================
btn_col1, btn_col2 = st.columns([4, 1], gap="small")

with btn_col1:
    predict_clicked = st.button("🔍  Analyse Message", type="primary", use_container_width=True)

with btn_col2:
    if st.button("Clear", use_container_width=True):
        st.session_state.msg = ""
        st.rerun()


# =========================================================
# 11. PREDICTION + RESULT
# =========================================================
if predict_clicked:
    if not user_msg.strip():
        st.warning("⚠️ Please enter a message before analysing.")
    else:
        prediction = model.predict([user_msg])[0]

        # Confidence proxy via decision_function isn't available for NB;
        # use predict_proba instead (MultinomialNB supports it).
        proba = model.predict_proba([user_msg])[0]
        classes = model.classes_.tolist()
        spam_prob  = round(proba[classes.index("Spam")]    * 100, 1)
        safe_prob  = round(proba[classes.index("Not Spam")] * 100, 1)

        if prediction == "Not Spam":
            st.markdown(f"""
            <div class="result-wrap safe">
                <div class="result-icon">✅</div>
                <div class="result-body">
                    <span class="result-verdict">Legitimate Message</span>
                    <span class="result-detail">
                        This message does not show signs of spam.
                        Confidence: {safe_prob}% safe.
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="conf-row">
                <div class="conf-label">SAFE — {safe_prob}%</div>
                <div class="conf-track"><div class="conf-fill-safe" style="width:{safe_prob}%"></div></div>
                <div class="conf-label" style="margin-top:.6rem;">SPAM — {spam_prob}%</div>
                <div class="conf-track"><div class="conf-fill-spam" style="width:{spam_prob}%"></div></div>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown(f"""
            <div class="result-wrap danger">
                <div class="result-icon">🚨</div>
                <div class="result-body">
                    <span class="result-verdict">Spam Detected</span>
                    <span class="result-detail">
                        This message contains spam-like patterns.
                        Confidence: {spam_prob}% spam.
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="conf-row">
                <div class="conf-label">SPAM — {spam_prob}%</div>
                <div class="conf-track"><div class="conf-fill-spam" style="width:{spam_prob}%"></div></div>
                <div class="conf-label" style="margin-top:.6rem;">SAFE — {safe_prob}%</div>
                <div class="conf-track"><div class="conf-fill-safe" style="width:{safe_prob}%"></div></div>
            </div>
            """, unsafe_allow_html=True)


# =========================================================
# 12. FOOTER
# =========================================================
st.markdown("""
<div class="footer">
    Built with ❤️ by <strong>Muhammad Hayyan</strong> · BSAI · Dawood University · Karachi
    <div class="badge-row">
        <span class="badge">🐍 Python</span>
        <span class="badge">🤖 Scikit-learn</span>
        <span class="badge">📝 TF-IDF</span>
        <span class="badge">📊 Naive Bayes</span>
        <span class="badge">🌐 Streamlit</span>
        <span class="badge">🐼 Pandas</span>
    </div>
</div>
""", unsafe_allow_html=True)
