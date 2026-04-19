import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# ─────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────
for key, default in {
    "risk_result": None,
    "ai_analysis": None,
    "chat_history": [],
    "pending_llm": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

st.set_page_config(page_title="Credit Risk Dashboard", layout="wide")

# ─────────────────────────────────────────
# THEME
# ─────────────────────────────────────────

st.markdown("""
<style>
.chat-box {
    height: 500px;                 /* Increased height for better usability */
    max-height: 60vh;
    overflow-y: auto !important;   /* Always scrollable */
    padding: 12px;
    border-radius: 12px;
    background: rgba(255,255,255,0.05);   /* transparent glass */
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.1);
    margin-bottom: 1em;
}
.chat-box::-webkit-scrollbar {
    width: 6px;
}
.chat-box::-webkit-scrollbar-thumb {
    background: #888;
    border-radius: 10px;
}
.stApp {
    background: linear-gradient(135deg, #0a0615, #1a0f3a);
    color: white;
}
h1, h2, h3 {
    color: #ff4d6d !important;
}
.stButton button {
    background: linear-gradient(135deg, #6a0dad, #ff4d6d);
    color: white;
    border-radius: 10px;
}
[data-testid="stMetric"] {
    background: #140a30;
    border-left: 4px solid #ff4d6d;
    border-radius: 10px;
    padding: 10px;
    font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# TABS: Dashboard | Training Data & Model Training
# ─────────────────────────────────────────
tab1, tab2 = st.tabs(["🏠 Dashboard", "🧑‍💻 Training & Data"])

with tab1:
    st.title("💳 Credit Risk Decision System")
    api_url = "http://127.0.0.1:8000/predict-risk"

    # ─────────────────────────────────────────
    # LAYOUT (INVERTED)
    # ─────────────────────────────────────────
    input_col, output_col, chat_col = st.columns([1, 3.2, 1.2])

    # ─────────────────────────────────────────
    # LEFT → INPUT PANEL
    # ─────────────────────────────────────────
    with input_col:
        st.markdown("## 📥 Inputs")

        income = st.number_input("Income", value=50000.0)
        loan_amount = st.number_input("Loan", value=200000.0)
        credit_score = st.slider("Score", 300, 900, 650)

        utilization = st.slider("Util", 0.0, 2.0, 0.65)
        delinquency_count = st.slider("Delinq", 0, 10, 1)

        current_balance = st.number_input("Balance", value=180000.0)
        undrawn_limit = st.number_input("Undrawn", value=40000.0)
        collateral_value = st.number_input("Collateral", value=120000.0)

        ccf = st.slider("CCF", 0.0, 1.0, 0.75)
        recovery_cost_ratio = st.slider("Recovery", 0.0, 0.9, 0.1)

        payload = {
            "income": income,
            "loan_amount": loan_amount,
            "credit_score": credit_score,
            "utilization": utilization,
            "delinquency_count": delinquency_count,
            "current_balance": current_balance,
            "undrawn_limit": undrawn_limit,
            "collateral_value": collateral_value,
            "ccf": ccf,
            "recovery_cost_ratio": recovery_cost_ratio,
        }

        if st.button("⚡ Run", key="run_btn"):
            try:
                res = requests.post(api_url, json=payload, timeout=20)
                res.raise_for_status()
                st.session_state["risk_result"] = res.json()
                st.session_state["ai_analysis"] = None
                st.session_state["chat_history"] = []
                st.rerun()
            except Exception as e:
                st.error(f"API Error: {e}")

    # ...existing code for output_col and chat_col...

with tab2:

    st.title("🧑‍💻 Model Training & Training Data")
    st.markdown("### 📂 Upload Training Data")
    import os
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
    pd_path = os.path.join(data_dir, "pd_training_data.csv")
    lgd_path = os.path.join(data_dir, "lgd_training_data.csv")
    ead_path = os.path.join(data_dir, "ead_training_data.csv")

    # Uploaders for new training data
    st.info("Upload new CSVs to update training data. Leave blank to keep existing.")
    pd_file = st.file_uploader("PD Training Data (CSV)", type=["csv"], key="pd_csv")
    lgd_file = st.file_uploader("LGD Training Data (CSV)", type=["csv"], key="lgd_csv")
    ead_file = st.file_uploader("EAD Training Data (CSV)", type=["csv"], key="ead_csv")

    if st.button("⬆️ Save Uploaded Data"):
        try:
            os.makedirs(data_dir, exist_ok=True)
            if pd_file:
                df_pd = pd.read_csv(pd_file)
                df_pd.to_csv(pd_path, index=False)
                st.success("PD training data updated.")
            if lgd_file:
                df_lgd = pd.read_csv(lgd_file)
                df_lgd.to_csv(lgd_path, index=False)
                st.success("LGD training data updated.")
            if ead_file:
                df_ead = pd.read_csv(ead_file)
                df_ead.to_csv(ead_path, index=False)
                st.success("EAD training data updated.")
        except Exception as e:
            st.error(f"Failed to save: {e}")

    st.markdown("### 📂 Training Data Preview")
    # Show PD training data
    if os.path.exists(pd_path):
        st.subheader("PD Training Data")
        df_pd = pd.read_csv(pd_path)
        st.dataframe(df_pd.head(100))
    if os.path.exists(lgd_path):
        st.subheader("LGD Training Data")
        df_lgd = pd.read_csv(lgd_path)
        st.dataframe(df_lgd.head(100))
    if os.path.exists(ead_path):
        st.subheader("EAD Training Data")
        df_ead = pd.read_csv(ead_path)
        st.dataframe(df_ead.head(100))

    st.markdown("---")
    st.markdown("### 🏋️‍♂️ Train Models")
    st.info("Click the button below to retrain all models using the uploaded data. All three files are required.")
    if st.button("🔄 Retrain All Models"):
        if not pd_file or not lgd_file or not ead_file:
            st.error("Please upload all three training data files (PD, LGD, EAD) before retraining.")
        else:
            try:
                train_url = "http://127.0.0.1:8000/train-all"
                files = {
                    "pd_file": (pd_file.name, pd_file, "text/csv"),
                    "lgd_file": (lgd_file.name, lgd_file, "text/csv"),
                    "ead_file": (ead_file.name, ead_file, "text/csv"),
                }
                resp = requests.post(train_url, files=files, timeout=120)
                resp.raise_for_status()
                st.success("Models retrained successfully!")
            except Exception as e:
                st.error(f"Training failed: {e}")


# ─────────────────────────────────────────
# MIDDLE → OUTPUT PANEL
# ─────────────────────────────────────────
with output_col:

        result = st.session_state.get("risk_result")
        if result:
            st.markdown("## 📊 Risk Output")
            st.markdown(f"### Decision: <span style='color:#ff4d6d'>{result.get('decision','N/A')}</span>", unsafe_allow_html=True)
            st.markdown(f"**Risk Grade:** <span style='color:#ffb347'>{result.get('risk_grade','N/A')}</span>", unsafe_allow_html=True)

                        # Square box summary card
            # Metric summary and graphs side by side
            left_col, right_col = st.columns([2, 2])
            with left_col:
                st.markdown(
                    """
<style>
.summary-grid {{
    display: grid;
    grid-template-columns: repeat(4, 90px);
    gap: 16px;
    margin-bottom: 18px;
}}
.summary-square {{
    background: #1a0f3a;
    border: 2px solid #ff4d6d44;
    border-radius: 10px;
    width: 90px;
    height: 90px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    color: #fff;
    font-size: 1.1em;
    box-shadow: 0 2px 8px #0002;
}}
.summary-label {{
    font-size: 0.85em;
    color: #ffb347;
    margin-bottom: 2px;
}}
.summary-value {{
    font-size: 1.2em;
    font-weight: bold;
}}
</style>
<div style='background:rgba(255,255,255,0.04);border-radius:12px;padding:18px 18px 10px 18px;margin-bottom:1em;border:1px solid #ff4d6d22;'>
    <div class='summary-grid'>
        <div class='summary-square'><div class='summary-label'>PD</div><div class='summary-value'>{pd:.2%}</div></div>
        <div class='summary-square'><div class='summary-label'>LGD</div><div class='summary-value'>{lgd:.2%}</div></div>
        <div class='summary-square'><div class='summary-label'>EAD</div><div class='summary-value'>{ead:,.0f}</div></div>
        <div class='summary-square'><div class='summary-label'>ECL</div><div class='summary-value'>{ecl:,.0f}</div></div>
        <div class='summary-square'><div class='summary-label'>ECL Ratio</div><div class='summary-value'>{ecl_ratio:.2%}</div></div>
        <div class='summary-square'><div class='summary-label'>Stressed PD</div><div class='summary-value'>{stressed_pd:.2%}</div></div>
        <div class='summary-square'><div class='summary-label'>Stressed LGD</div><div class='summary-value'>{stressed_lgd:.2%}</div></div>
        <div class='summary-square'><div class='summary-label'>Stressed ECL</div><div class='summary-value'>{stressed_ecl:,.0f}</div></div>
        <div class='summary-square'><div class='summary-label'>Suggested Rate</div><div class='summary-value'>{suggested_rate:.2%}</div></div>
    </div>
    <div style='margin-bottom:8px;'>
        <b>🚩 Risk Drivers:</b> {risk_drivers}
    </div>
    <div style='margin-bottom:8px;'>
        <b>Justification:</b>
        <ul style='margin:0 0 0 18px;padding:0;font-size:0.97em;'>
            {justification}
        </ul>
    </div>
</div>
                    """.format(
                        pd=result.get('pd',0),
                        lgd=result.get('lgd',0),
                        ead=result.get('ead',0),
                        ecl=result.get('ecl',0),
                        ecl_ratio=result.get('ecl_ratio',0),
                        stressed_pd=result.get('stressed_pd',0),
                        stressed_lgd=result.get('stressed_lgd',0),
                        stressed_ecl=result.get('stressed_ecl',0),
                        suggested_rate=result.get('suggested_rate',0),
                        risk_drivers=" ".join([f"<span class='risk-badge'>{driver}</span>" for driver in result.get('risk_drivers',[])]),
                        justification="".join([f"<li>{j}</li>" for j in result.get('justification',[])]),
                    ),
                    unsafe_allow_html=True
                )
            with right_col:
                # Bar chart
                df = pd.DataFrame({
                    "Metric": ["PD", "LGD"],
                    "Value": [result["pd"], result["lgd"]]
                })
                fig_bar = px.bar(
                    df, x="Metric", y="Value",
                    color="Metric",
                    color_discrete_sequence=["#a259ff", "#f246ff"]
                )
                fig_bar.update_layout(
                    plot_bgcolor="#1a0f3a",
                    paper_bgcolor="#1a0f3a",
                    font_color="#fff",
                    margin=dict(l=10, r=10, t=30, b=10),
                    height=110,
                    showlegend=False
                )
                fig_bar.update_traces(marker_line_width=0)
                st.plotly_chart(fig_bar, use_container_width=True)
                # Line chart
                df2 = pd.DataFrame({
                    "Scenario": ["Base", "Stress"],
                    "ECL": [
                        result["ecl"],
                        result.get("stressed_ecl", result["ecl"])
                    ]
                })
                fig_line = px.line(
                    df2, x="Scenario", y="ECL",
                    markers=True,
                    line_shape="linear",
                    color_discrete_sequence=["#a259ff"]
                )
                fig_line.update_traces(
                    line=dict(width=4, color="#a259ff"),
                    marker=dict(size=10, color="#f246ff", line=dict(width=2, color="#fff"))
                )
                fig_line.update_layout(
                    plot_bgcolor="#1a0f3a",
                    paper_bgcolor="#1a0f3a",
                    font_color="#fff",
                    margin=dict(l=10, r=10, t=30, b=10),
                    height=110,
                    showlegend=False
                )
                st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("Run scoring to see results")

# ─────────────────────────────────────────
# RIGHT → CHAT PANEL
# ─────────────────────────────────────────
with chat_col:
    st.markdown("## 🤖 AI Assistant")

    result = st.session_state.get("risk_result")

    # Generate analysis once
    if result and st.session_state["ai_analysis"] is None:
        with st.spinner("Generating analysis..."):
            try:
                resp = requests.post(
                    api_url.replace("/predict-risk", "/analyze"),
                    json=result,
                    timeout=60
                )
                resp.raise_for_status()
                data = resp.json()
                st.session_state["ai_analysis"] = data.get("analysis") or str(data)
            except Exception as e:
                st.session_state["ai_analysis"] = f"❌ Error: {e}"

    # 🔥 Collapsible block (main improvement)
        with st.expander("💬 AI Explanation & Chat", expanded=False):

            # Risk memo
            if st.session_state["ai_analysis"]:
                st.markdown("### 📄 Risk Memo")
                st.markdown(st.session_state["ai_analysis"])

            st.markdown("---")


            # 🔥 SCROLLABLE CHAT BOX
            chat_html = '<div class="chat-box">'
            for turn in st.session_state["chat_history"]:
                chat_html += f"""
                <div style='margin-bottom:10px;'>
                    <b>You:</b> {turn['question']}<br>
                    <b>AI:</b> {turn['answer']}
                </div>
                """
            chat_html += "</div>"
            st.markdown(chat_html, unsafe_allow_html=True)

            # Input (outside scroll area)
            q = st.text_input("Ask follow-up", key="chat_q")

            if st.button("Send", key="send_btn") and q.strip():
                st.session_state["chat_history"].append(
                    {"question": q, "answer": "⏳ Thinking..."}
                )
                st.session_state["pending_llm"] = True
                st.rerun()

    # LLM response
    if st.session_state.get("pending_llm"):
        last_q = st.session_state["chat_history"][-1]["question"]

        try:
            resp = requests.post(
                api_url.replace("/predict-risk", "/ask"),
                json={
                    "question": last_q,
                    "scoring_result": result,
                    "previous_analysis": st.session_state["ai_analysis"],
                    "chat_history": st.session_state["chat_history"][:-1],
                },
                timeout=60
            )
            resp.raise_for_status()

            st.session_state["chat_history"][-1]["answer"] = resp.json().get("answer")

        except Exception as e:
            st.session_state["chat_history"][-1]["answer"] = f"Error: {e}"

        st.session_state["pending_llm"] = False
        st.rerun()