# frontend/streamlit_app.py
import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

# Vector/RAG
import chromadb
from chromadb.utils import embedding_functions

# -------------------- App config & lightweight styling --------------------
st.set_page_config(page_title="Smart Building RAG + Predictive Maintenance",
                   page_icon="🏙️", layout="wide")

# Subtle, professional dark theme tweaks (no extra deps)
st.markdown("""
<style>
/* tighter radii + softer cards */
section.main > div { padding-top: 0.6rem; }
.block-container { padding-top: 1rem; }
.stMetric { background: rgba(250,250,250,0.02); border-radius: 14px; padding: 0.6rem 0.8rem; }
.card {
  background: rgba(250,250,250,0.035);
  border: 1px solid rgba(250,250,250,0.06);
  border-radius: 16px;
  padding: 1rem 1.1rem;
}
.badge { padding: .12rem .5rem; border-radius: 999px; font-size: .78rem; }
.badge.ok { background:#173d2b; color:#a7f3d0; border:1px solid #065f46; }
.badge.warn { background:#3d3517; color:#fde68a; border:1px solid #b45309; }
.badge.danger { background:#412121; color:#fecaca; border:1px solid #991b1b; }
.small { opacity:.8; font-size:.9rem }
hr{border: none; border-top:1px solid rgba(255,255,255,0.08); margin: .8rem 0;}
</style>
""", unsafe_allow_html=True)

# -------------------- Paths & constants --------------------
BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)
DATA_DIR = os.path.join(ROOT, "data")
DOC_DIRS = [os.path.join(DATA_DIR, "manuals"), os.path.join(DATA_DIR, "specs")]
SENSOR_CSV = os.path.join(DATA_DIR, "sensors", "historical.csv")
MODEL_PATH = os.path.join(ROOT, "models", "pm_model.pkl")

# -------------------- Sidebar --------------------
with st.sidebar:
    st.title("Smart Building Control")
    page = st.radio("Go to", [
        "📊 Dashboard",
        "🔍 Document Q&A (RAG)",
        "🛠️ Predictive Maintenance",
        "🚨 Anomalies & Alerts",
        "⚙️ Admin / Ingest",
    ])
    st.write("---")
    st.caption("Tip: Use the **Admin** tab to upload new manuals/specs and simulate live data ticks.")

# -------------------- Data loaders --------------------
@st.cache_data
def load_sensors():
    return pd.read_csv(SENSOR_CSV, parse_dates=["timestamp"])
sensors = load_sensors()

# -------------------- Model: load or auto-retrain (clean UI) --------------------
@st.cache_resource
def load_or_train_model():
    """
    Loads RandomForest model; if pickle is incompatible with local sklearn,
    silently retrains from pm_training.csv and saves a fresh pickle.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        st.session_state.setdefault("model_ready_banner", True)
        return model
    except Exception:
        # Silent retrain (no scary warning)
        df = pd.read_csv(os.path.join(DATA_DIR, "sensors", "pm_training.csv"))
        X = df[["temp_c", "humidity", "power_kw", "vibration_mms"]]
        y = df["failure_in_24h"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=7, stratify=y
        )
        model = RandomForestClassifier(
            n_estimators=120, max_depth=6, random_state=7, class_weight="balanced"
        )
        model.fit(X_train, y_train)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(model, f)
        st.session_state["model_ready_banner"] = True
        return model

model = load_or_train_model()
if st.session_state.get("model_ready_banner"):
    st.session_state["model_ready_banner"] = False
    st.success("✅ Model ready for predictions.")

# -------------------- RAG (Chroma) --------------------
@st.cache_resource
def init_chroma():
    client = chromadb.Client()
    emb = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    col = client.get_or_create_collection(name="building_docs", embedding_function=emb)
    if col.count() == 0:
        doc_id = 0
        for ddir in DOC_DIRS:
            for fn in os.listdir(ddir):
                if not fn.lower().endswith((".txt", ".md")):
                    continue
                text = open(os.path.join(ddir, fn), "r", encoding="utf-8").read()
                for chunk in simple_chunk(text, 550, 80):
                    col.add(documents=[chunk], ids=[f"doc-{doc_id}"], metadatas=[{"source": fn}])
                    doc_id += 1
    return col
def simple_chunk(text, chunk_size=500, overlap=50):
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i+chunk_size])
    return chunks
collection = init_chroma()

# -------------------- Helpers --------------------
def predict_failure(row):
    feats = np.array([[row["temp_c"], row["humidity"], row["power_kw"], row["vibration_mms"]]])
    proba = model.predict_proba(feats)[0, 1]
    pred = int(proba >= 0.5)
    return pred, float(proba)

def zscore(series):
    return (series - series.mean()) / (series.std() + 1e-6)

def severity_badge(score):
    if score >= 3.5:
        return '<span class="badge danger">High</span>'
    if score >= 2.5:
        return '<span class="badge warn">Medium</span>'
    return '<span class="badge ok">Normal</span>'

def concise_answer(question: str, docs: list[str]) -> str:
    """
    Make a short, human answer by extracting sentences from retrieved chunks.
    """
    text = " ".join(docs)
    # Split to sentences
    sentences = []
    buff = ""
    for ch in text:
        buff += ch
        if ch in ".?!":
            sentences.append(buff.strip())
            buff = ""
    if buff.strip():
        sentences.append(buff.strip())

    # Score sentences by query keyword overlap
    q = question.lower()
    q_terms = [w for w in q.replace("?", " ").replace(",", " ").split() if len(w) > 2]
    def score(s):
        s_low = s.lower()
        hits = sum(t in s_low for t in q_terms)
        return hits + (2 if "should" in s_low or "must" in s_low or "replace" in s_low else 0)

    ranked = sorted(sentences, key=score, reverse=True)
    top = []
    seen = set()
    for s in ranked:
        sig = s.lower()
        if sig not in seen:
            top.append(s)
            seen.add(sig)
        if len(top) >= 3:
            break
    if not top:
        return "I didn’t find a specific instruction. Try rephrasing your question."
    return " ".join(top)

# -------------------- Pages --------------------
if page == "📊 Dashboard":
    st.markdown("## 📊 Building Operations Dashboard")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Avg Temp (°C)", f"{sensors['temp_c'].mean():.2f}")
    with k2:
        st.metric("Avg Humidity (%)", f"{sensors['humidity'].mean():.2f}")
    with k3:
        st.metric("Avg Power (kW)", f"{sensors['power_kw'].mean():.2f}")
    with k4:
        st.metric("Avg Vibration (mm/s)", f"{sensors['vibration_mms'].mean():.2f}")

    st.write("")
    with st.container():
        st.markdown("#### Filters")
        c1, c2 = st.columns([1, 2])
        zone = c1.selectbox("Zone", ["All", "East", "West", "Core"])
        last_hours = c2.slider("Show last N hours", 1, 72, 24)
        df = sensors if zone == "All" else sensors[sensors["zone"] == zone]
        end_time = df["timestamp"].max()
        start_time = end_time - pd.Timedelta(hours=last_hours)
        dfw = df[(df["timestamp"] >= start_time) & (df["timestamp"] <= end_time)]

    st.write("")
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.line_chart(dfw.set_index("timestamp")[["temp_c"]])
    st.line_chart(dfw.set_index("timestamp")[["power_kw"]])
    st.line_chart(dfw.set_index("timestamp")[["vibration_mms"]])
    st.markdown('</div>', unsafe_allow_html=True)

    with st.expander("Operational tips"):
        st.markdown("- Implement **night setback to 25°C** in unoccupied zones.")
        st.markdown("- **Pre-cool 7:30–8:00** to flatten peak demand.")
        st.markdown("- Investigate **vibration RMS > 5.0 mm/s** promptly.")

elif page == "🔍 Document Q&A (RAG)":
    st.markdown("## 🔍 Maintenance Manuals & Specs — RAG Q&A")
    q = st.text_input("Ask a question (e.g., 'When to replace air filters?')", "")
    top_k = st.slider("Top K", 1, 5, 3)
    st.write("")
    if q:
        res = collection.query(query_texts=[q], n_results=top_k)
        docs = res["documents"][0]
        metas = res["metadatas"][0]

        st.markdown("### Answer")
        st.markdown(f"> {concise_answer(q, docs)}")

        st.write("")
        st.markdown("### Relevant Passages")
        for doc, meta in zip(docs, metas):
            with st.expander(f"Source: {meta.get('source', 'unknown')}"):
                st.write(doc)

elif page == "🛠️ Predictive Maintenance":
    st.markdown("## 🛠️ Predictive Maintenance — Failure Risk")
    st.caption("Model uses temperature, humidity, power, and vibration to estimate risk of failure in the next 24h.")

    sample = sensors.iloc[-1].copy()
    c1, c2, c3, c4 = st.columns(4)
    sample["temp_c"] = c1.number_input("Temp (°C)", value=float(sample["temp_c"]), step=0.1, help="Zone air temperature")
    sample["humidity"] = c2.number_input("Humidity (%)", value=float(sample["humidity"]), step=0.1, help="Relative humidity")
    sample["power_kw"] = c3.number_input("Power (kW)", value=float(sample["power_kw"]), step=0.1, help="Chiller power")
    sample["vibration_mms"] = c4.number_input("Vibration (mm/s)", value=float(sample["vibration_mms"]), step=0.1, help="Compressor shaft RMS")

    pred, proba = predict_failure(sample)
    st.markdown("### Result")
    colp, colr = st.columns([1, 2])
    with colp:
        st.metric("Failure Risk (probability)", f"{proba:.2%}")
    with colr:
        if pred == 1:
            st.markdown('<span class="badge danger">High risk</span>', unsafe_allow_html=True)
            with st.expander("Recommended actions", expanded=True):
                st.markdown("- Reduce HVAC load by 10–20% for the next hour.")
                st.markdown("- Inspect condenser fan & clean coils if delta-T > 12°C.")
                st.markdown("- Verify refrigerant pressure (0.9–1.1× nominal).")
        else:
            st.markdown('<span class="badge ok">Low risk</span>', unsafe_allow_html=True)
            with st.expander("Keep in mind"):
                st.markdown("- Continue scheduled maintenance.")
                st.markdown("- Re-evaluate if vibration exceeds **5.0 mm/s**.")

    st.caption("Threshold: 0.5 probability (adjust in code if your asset is more/less critical).")

elif page == "🚨 Anomalies & Alerts":
    st.markdown("## 🚨 Anomalies & Alerts")
    df = sensors.copy()
    df["z_temp"] = zscore(df["temp_c"])
    df["z_vib"] = zscore(df["vibration_mms"])
    df["z_pwr"] = zscore(df["power_kw"])

    df["sev_temp"] = df["z_temp"].apply(lambda v: severity_badge(abs(v)))
    df["sev_vib"] = df["z_vib"].apply(lambda v: severity_badge(abs(v)))
    df["sev_pwr"] = df["z_pwr"].apply(lambda v: severity_badge(abs(v)))

    # Flag any medium/high anomalies
    flags = (abs(df["z_temp"]) > 2.5) | (abs(df["z_vib"]) > 2.5) | (abs(df["z_pwr"]) > 2.5)
    anoms = df.loc[flags, ["timestamp","zone","temp_c","vibration_mms","power_kw","sev_temp","sev_vib","sev_pwr"]].tail(300)

    st.markdown("Latest anomalies (color-coded by severity):")
    st.dataframe(
        anoms.rename(columns={
            "temp_c":"Temp (°C)","vibration_mms":"Vibration (mm/s)","power_kw":"Power (kW)",
            "sev_temp":"Temp sev","sev_vib":"Vibration sev","sev_pwr":"Power sev"
        }).style.format(precision=2).hide_index(),
        use_container_width=True
    )
    st.caption("Severity based on absolute z-score: Normal < 2.5 ≤ Medium < 3.5 ≤ High.")

elif page == "⚙️ Admin / Ingest":
    st.markdown("## ⚙️ Admin — Ingest Documents & Stream Data")

    # Upload docs
    st.markdown("### Upload a new manual/spec (.txt / .md)")
    up = st.file_uploader("Drop a text file", type=["txt","md"])
    if up is not None:
        content = up.read().decode("utf-8")
        out_path = os.path.join(ROOT, "data", "manuals", up.name)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(content)

        # rebuild index
        client = chromadb.Client()
        emb = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="sentence-transformers/all-MiniLM-L6-v2")
        col = client.get_or_create_collection(name="building_docs", embedding_function=emb)
        try:
            col.delete(where={})
        except Exception:
            pass
        doc_id = 0
        for ddir in [os.path.join(ROOT,"data","manuals"), os.path.join(ROOT,"data","specs")]:
            for fn in os.listdir(ddir):
                if fn.lower().endswith((".txt",".md")):
                    text = open(os.path.join(ddir, fn), "r", encoding="utf-8").read()
                    for chunk in simple_chunk(text, 550, 80):
                        col.add(documents=[chunk], ids=[f"doc-{doc_id}"], metadatas=[{"source": fn}])
                        doc_id += 1
        st.success(f"Indexed {doc_id} chunks. ✅")

    # Simulate append tick
    st.markdown("### Simulate live stream tick")
    if st.button("Append randomized reading ➕"):
        last = sensors.iloc[-1]
        new_row = last.copy()
        new_row["timestamp"] = pd.to_datetime(last["timestamp"]) + pd.Timedelta(minutes=1)
        for col in ["temp_c","humidity","power_kw","vibration_mms"]:
            new_row[col] = float(last[col]) + np.random.normal(0, 0.2)
        sensors.loc[len(sensors)] = new_row
        sensors.to_csv(SENSOR_CSV, index=False)
        st.success("Appended one new row to `historical.csv`.")
        st.experimental_rerun()

# -------------------- Footer --------------------
st.write("")
st.caption("© 2025 Smart Buildings RAG • Streamlit + ChromaDB + Sentence Transformers")
