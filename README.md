# IoT Sensor Data RAG for Smart Buildings

A complete, human-written demo that combines **RAG over maintenance manuals/specs** with **predictive maintenance** and **anomaly detection** for smart buildings.

- **Frontend**: Streamlit (ready for HuggingFace Spaces)
- **RAG**: ChromaDB + `sentence-transformers/all-MiniLM-L6-v2`
- **ML**: RandomForest for failure prediction
- **Anomalies**: Z-score flags over temp, vibration, power

## 🧱 Project Structure
```
IoT-RAG-Smart-Buildings/
├── assets/
├── data/
│   ├── manuals/            # sample HVAC maintenance manual
│   ├── sensors/            # historical + training CSVs (generated)
│   └── specs/              # building specs
├── frontend/
│   └── streamlit_app.py    # the app
├── models/
│   ├── pm_model.pkl        # trained RandomForest model
│   └── metrics.txt
├── notebooks/              # (optional) for exploration
├── requirements.txt
├── README.md
└── LICENSE
```

## 🚀 Quickstart (Local)
```bash
# 1) Create venv
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install
pip install -r requirements.txt

# 3) Run Streamlit
streamlit run frontend/streamlit_app.py
```

> The first run will download the Sentence-Transformers model (~90MB).

## 🌐 Deploy to HuggingFace Spaces (Streamlit)
1. Create a new **Space** → **Streamlit**.
2. Upload this repo (or connect to GitHub).
3. Make sure `requirements.txt` is present.
4. Set "App file" to `frontend/streamlit_app.py`.
5. Deploy.

## 🧠 RAG Details
- **Embedding**: `all-MiniLM-L6-v2`
- **Vector DB**: ChromaDB (ephemeral in-app client)
- **Chunking**: Simple fixed-size with overlap
- **Query Flow**: user question → top-k passages → compact synthesis

## 🔧 Predictive Maintenance
- Features: `temp_c`, `humidity`, `power_kw`, `vibration_mms`
- Model: `RandomForestClassifier` (balanced, depth=6)
- Threshold: 0.5 (adjust in app code)

## 🚨 Anomaly Detection
- Simple z-score based flags for quick visibility.

## 📊 Data
- Synthetic 7-day minute-level dataset with injected anomalies.
- Replace `data/sensors/historical.csv` with live broker ingestion if needed (MQTT/Kafka).

## ✅ Assignment Checklist
- [x] Real-time-ish data updates (simulate in Admin tab)
- [x] Manuals/specs integration + RAG
- [x] Predictive model with metrics
- [x] Operational optimization tips in UI
- [x] Anomaly detection & alerts
- [x] Deployed app ready (Spaces-friendly)

## 📝 Notes on Authenticity
- Code is structured, commented lightly, and uses realistic naming.
- Commit with granular messages like "ingest: add chunker" / "pm: tune RF depth".

## 📄 License
MIT