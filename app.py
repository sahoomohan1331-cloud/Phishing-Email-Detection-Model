import os
import io
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, roc_auc_score
from data.dataset_generator import generate_phishing_dataset
from src.feature_extractor import extract_structural_features_from_dict, URGENCY_KEYWORDS, SUSPICIOUS_TLDS, URL_SHORTENERS
from src.model_trainer import train_and_evaluate_all, save_model, load_model, generate_confusion_matrix_plot

# Page Configuration
st.set_page_config(
    page_title="Phishing Email Detector | Scikit-learn",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Modern Aesthetics
st.markdown("""
<style>
    /* Main Theme Overrides */
    .main {
        background-color: #0e1117;
        font-family: 'Inter', system-ui, -apple-system, sans-serif;
    }
    
    .stAppHeader {
        background-color: transparent;
    }
    
    /* Header Styling */
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #ff4b4b, #ff8c00);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .hero-subtitle {
        color: #9ea4b0;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }

    /* Result Card Badges */
    .phishing-card {
        background: rgba(255, 75, 75, 0.12);
        border: 2px solid #ff4b4b;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    .phishing-title {
        color: #ff4b4b;
        font-size: 1.8rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }

    .safe-card {
        background: rgba(0, 204, 136, 0.12);
        border: 2px solid #00cc88;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    .safe-title {
        color: #00cc88;
        font-size: 1.8rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }

    /* Metric Cards */
    .metric-card {
        background: #1e222d;
        border-radius: 10px;
        padding: 1rem;
        border: 1px solid #2e3440;
        text-align: center;
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #58a6ff;
    }
    .metric-lbl {
        font-size: 0.85rem;
        color: #8b949e;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

# Helper Function to Load or Train Models
@st.cache_resource
def get_trained_models():
    dataset_path = "data/phishing_emails.csv"
    if not os.path.exists(dataset_path):
        df = generate_phishing_dataset(num_samples=1600, output_path=dataset_path)
    else:
        df = pd.read_csv(dataset_path)

    results, best_model_name, X_tr, X_te, y_tr, y_te = train_and_evaluate_all(df)
    return df, results, best_model_name

# Load Data and Models
df, results, best_model_name = get_trained_models()

# Sidebar Setup
st.sidebar.title("🛡️ Model Control")
st.sidebar.markdown("Configure Scikit-learn Classifier settings and benchmark options.")

selected_model_name = st.sidebar.selectbox(
    "Select Classifier Algorithm",
    list(results.keys()),
    index=list(results.keys()).index(best_model_name)
)

active_res = results[selected_model_name]
active_pipeline = active_res["pipeline"]

st.sidebar.divider()
st.sidebar.subheader("📊 Dataset Summary")
st.sidebar.markdown(f"**Total Samples:** {len(df)}")
st.sidebar.markdown(f"**Phishing Emails:** {(df['label']==1).sum()}")
st.sidebar.markdown(f"**Safe Emails:** {(df['label']==0).sum()}")

if st.sidebar.button("🔄 Retrain Models"):
    st.cache_resource.clear()
    st.rerun()

# Header
st.markdown('<div class="hero-title">Phishing Email Detection Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">Scikit-Learn Machine Learning Classifier with Natural Language Processing & Structural URL Feature Analysis</div>', unsafe_allow_html=True)

# Main Navigation Tabs
tab_test, tab_perf, tab_features, tab_data = st.tabs([
    "🔍 Live Email Classifier", 
    "📊 Accuracy & Confusion Matrix", 
    "🔑 Feature Importance", 
    "📁 Dataset Explorer"
])

# ==============================================================================
# TAB 1: LIVE EMAIL CLASSIFIER
# ==============================================================================
with tab_test:
    st.subheader("Analyze New Email Message")
    st.write("Input email details or click a sample to evaluate with the selected Scikit-learn model.")

    col_btn1, col_btn2, col_btn3 = st.columns([1.5, 1.5, 4])
    
    # Pre-fill session state samples
    if "input_subject" not in st.session_state:
        st.session_state.input_subject = ""
    if "input_body" not in st.session_state:
        st.session_state.input_body = ""
    if "input_urls" not in st.session_state:
        st.session_state.input_urls = ""

    if col_btn1.button("⚠️ Load Phishing Sample"):
        st.session_state.input_subject = "URGENT: Your account access has been restricted"
        st.session_state.input_body = "Security Alert: We detected an unauthorized login attempt from an unknown IP address. Please verify your credentials immediately within 24 hours to prevent permanent account locking: http://192.168.1.105/auth/reset-pass.php?id=9928"
        st.session_state.input_urls = "http://192.168.1.105/auth/reset-pass.php?id=9928"

    if col_btn2.button("✅ Load Safe Sample"):
        st.session_state.input_subject = "Quarterly Team Meeting Agenda & Notes"
        st.session_state.input_body = "Hi team, attached is the agenda for our upcoming quarterly planning session next Tuesday at 10 AM PST. Please review the key documents on Confluence before the meeting: https://confluence.company.com/display/PROJ/Q3+Planning."
        st.session_state.input_urls = "https://confluence.company.com/display/PROJ/Q3+Planning"

    with st.form(key="classifier_form"):
        subject_input = st.text_input("Email Subject Line", value=st.session_state.input_subject, placeholder="e.g. URGENT: Action Required on Your Account")
        body_input = st.text_area("Email Body Content", value=st.session_state.input_body, height=140, placeholder="Paste email content here...")
        urls_input = st.text_input("Embedded Links / URLs", value=st.session_state.input_urls, placeholder="e.g. http://login-verify-account.xyz/index.php")
        
        submit_btn = st.form_submit_button("🛡️ Classify Email", use_container_width=True)

    if submit_btn or (subject_input and body_input):
        if not subject_input.strip() and not body_input.strip():
            st.warning("Please enter an email subject line or body text.")
        else:
            input_df = pd.DataFrame([{
                'subject': subject_input,
                'body': body_input,
                'urls': urls_input
            }])

            # Prediction
            pred = active_pipeline.predict(input_df)[0]
            if hasattr(active_pipeline, "predict_proba"):
                probs = active_pipeline.predict_proba(input_df)[0]
                phish_prob = probs[1]
                safe_prob = probs[0]
            else:
                phish_prob = 1.0 if pred == 1 else 0.0
                safe_prob = 1.0 - phish_prob

            # Extract features for explanation
            struct_feats = extract_structural_features_from_dict(input_df.iloc[0])
            url_cnt, has_ip, has_short, has_tld, urgency_cnt, caps_ratio, excl_cnt, has_https = struct_feats

            st.divider()
            col_res, col_gauge = st.columns([1.5, 1])

            with col_res:
                if pred == 1:
                    st.markdown(f"""
                    <div class="phishing-card">
                        <div class="phishing-title">⚠️ PHISHING EMAIL DETECTED</div>
                        <div>Confidence Level: <strong>{phish_prob*100:.1f}%</strong></div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="safe-card">
                        <div class="safe-title">✅ SAFE / LEGITIMATE EMAIL</div>
                        <div>Safety Confidence: <strong>{safe_prob*100:.1f}%</strong></div>
                    </div>
                    """, unsafe_allow_html=True)

                st.subheader("🔍 Feature Analysis Breakdown")
                
                # Risk Highlights
                flags = []
                if has_ip:
                    flags.append("🚨 **IP Address Link**: URL uses a raw IP address instead of a domain name.")
                if has_short:
                    flags.append("⚠️ **URL Shortener**: Detected link masking shortener service.")
                if has_tld:
                    flags.append("⚠️ **Suspicious TLD**: Domain uses high-risk top-level domain extension.")
                if urgency_cnt > 0:
                    flags.append(f"⚠️ **Urgency Signals**: Found {int(urgency_cnt)} urgency/phishing triggers.")
                if caps_ratio > 0.15:
                    flags.append("⚠️ **Excessive Capitalization**: High ratio of ALL CAPS words.")

                if flags:
                    st.error("Detected Potential Phishing Indicators:")
                    for flag in flags:
                        st.markdown(f"- {flag}")
                else:
                    st.success("No suspicious URL or structural anomaly flags triggered.")

            with col_gauge:
                st.subheader("Probability Score")
                fig, ax = plt.subplots(figsize=(4, 4))
                ax.pie([phish_prob, safe_prob], labels=['Phishing', 'Safe'], 
                       colors=['#ff4b4b', '#00cc88'], autopct='%1.1f%%', startangle=90,
                       wedgeprops={'edgecolor': '#0e1117', 'linewidth': 2})
                ax.axis('equal')
                st.pyplot(fig)

            # Feature Table
            st.subheader("Extracted Feature Vector")
            feat_df = pd.DataFrame([{
                "URL Count": url_cnt,
                "Raw IP Link": "Yes" if has_ip else "No",
                "URL Shortener": "Yes" if has_short else "No",
                "Suspicious TLD": "Yes" if has_tld else "No",
                "Urgency Keyword Hits": int(urgency_cnt),
                "CAPS Words Ratio": f"{caps_ratio*100:.1f}%",
                "Exclamation Marks": int(excl_cnt),
                "Uses HTTPS": "Yes" if has_https else "No"
            }])
            st.dataframe(feat_df, use_container_width=True)

# ==============================================================================
# TAB 2: MODEL PERFORMANCE & CONFUSION MATRIX
# ==============================================================================
with tab_perf:
    st.subheader(f"Evaluation Metrics: {selected_model_name}")

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.markdown(f'<div class="metric-card"><div class="metric-val">{active_res["accuracy"]*100:.2f}%</div><div class="metric-lbl">Accuracy</div></div>', unsafe_allow_html=True)
    m_col2.markdown(f'<div class="metric-card"><div class="metric-val">{active_res["precision"]*100:.2f}%</div><div class="metric-lbl">Precision</div></div>', unsafe_allow_html=True)
    m_col3.markdown(f'<div class="metric-card"><div class="metric-val">{active_res["recall"]*100:.2f}%</div><div class="metric-lbl">Recall</div></div>', unsafe_allow_html=True)
    m_col4.markdown(f'<div class="metric-card"><div class="metric-val">{active_res["f1_score"]*100:.2f}%</div><div class="metric-lbl">F1-Score</div></div>', unsafe_allow_html=True)

    st.divider()

    c_col1, c_col2 = st.columns([1, 1])

    with c_col1:
        st.subheader("Confusion Matrix Heatmap")
        cm_fig = generate_confusion_matrix_plot(active_res["confusion_matrix"], selected_model_name)
        st.pyplot(cm_fig)

        tn, fp, fn, tp = active_res["confusion_matrix"].ravel()
        st.markdown(f"""
        - **True Negatives (Correctly Identified Safe)**: `{tn}`
        - **False Positives (Safe misclassified as Phishing)**: `{fp}`
        - **False Negatives (Phishing missed as Safe)**: `{fn}`
        - **True Positives (Correctly Caught Phishing)**: `{tp}`
        """)

    with c_col2:
        st.subheader("ROC Curve & Area Under Curve (AUC)")
        fpr, tpr, _ = roc_curve(active_res["y_test"], active_res["y_prob"])
        fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
        ax_roc.plot(fpr, tpr, color='#ff8c00', lw=2.5, label=f'ROC Curve (AUC = {active_res["roc_auc"]:.4f})')
        ax_roc.plot([0, 1], [0, 1], color='#8b949e', lw=1.5, linestyle='--')
        ax_roc.set_xlabel('False Positive Rate')
        ax_roc.set_ylabel('True Positive Rate')
        ax_roc.set_title(f'ROC Curve: {selected_model_name}', fontweight='bold')
        ax_roc.legend(loc="lower right")
        plt.tight_layout()
        st.pyplot(fig_roc)

    st.divider()
    st.subheader("Scikit-learn Model Algorithm Comparison")
    
    comp_rows = []
    for name, res in results.items():
        comp_rows.append({
            "Algorithm": name,
            "Accuracy": f"{res['accuracy']*100:.2f}%",
            "Precision": f"{res['precision']*100:.2f}%",
            "Recall": f"{res['recall']*100:.2f}%",
            "F1-Score": f"{res['f1_score']*100:.2f}%",
            "ROC-AUC": f"{res['roc_auc']:.4f}"
        })
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True)

# ==============================================================================
# TAB 3: FEATURE IMPORTANCE
# ==============================================================================
with tab_features:
    st.subheader("Scikit-learn Model Feature Analysis")
    st.write("Inspect how natural language terms and engineered URL metrics contribute to Phishing classification.")

    clf = active_pipeline.named_steps['classifier']
    preproc = active_pipeline.named_steps['preprocessor']

    if hasattr(clf, "feature_importances_"):
        tfidf_vec = preproc.named_transformers_['text'].named_steps['tfidf']
        text_feature_names = tfidf_vec.get_feature_names_out()
        struct_names = ["URL_Count", "Has_IP_Link", "Has_Shortener", "Has_Suspicious_TLD", 
                        "Urgency_Keywords", "CAPS_Ratio", "Exclamation_Count", "Has_HTTPS"]
        all_feature_names = list(text_feature_names) + struct_names

        importances = clf.feature_importances_
        if len(importances) == len(all_feature_names):
            top_indices = np.argsort(importances)[-20:][::-1]
            top_names = [all_feature_names[i] for i in top_indices]
            top_vals = importances[top_indices]

            fig_imp, ax_imp = plt.subplots(figsize=(10, 6))
            sns.barplot(x=top_vals, y=top_names, palette="Oranges_r", ax=ax_imp)
            ax_imp.set_title(f"Top 20 Feature Importances ({selected_model_name})", fontweight='bold')
            ax_imp.set_xlabel("Relative Importance Score")
            plt.tight_layout()
            st.pyplot(fig_imp)
        else:
            st.info("Feature importance dimension alignment visualization available for tree models.")
    else:
        st.info("Select 'Random Forest Classifier' or 'Extra Trees Classifier' in sidebar to view Gini feature importance plots.")

    col_kw1, col_kw2 = st.columns(2)
    with col_kw1:
        st.markdown("### ⚠️ Key Phishing Trigger Keywords")
        st.write(", ".join([f"`{kw}`" for kw in URGENCY_KEYWORDS]))

    with col_kw2:
        st.markdown("### 🌐 High-Risk TLDs & Shorteners")
        st.write("**TLDs:** " + ", ".join([f"`{tld}`" for tld in SUSPICIOUS_TLDS]))
        st.write("**Shorteners:** " + ", ".join([f"`{s}`" for s in URL_SHORTENERS]))

# ==============================================================================
# TAB 4: DATASET EXPLORER
# ==============================================================================
with tab_data:
    st.subheader("Training & Evaluation Dataset")
    st.write("Browse and filter the email dataset used to train the Scikit-learn models.")

    search_query = st.text_input("Filter by Keyword / Subject", "")
    class_filter = st.radio("Filter by Class Label", ["All", "Phishing Only", "Safe Only"], horizontal=True)

    filtered_df = df.copy()

    if class_filter == "Phishing Only":
        filtered_df = filtered_df[filtered_df['label'] == 1]
    elif class_filter == "Safe Only":
        filtered_df = filtered_df[filtered_df['label'] == 0]

    if search_query:
        filtered_df = filtered_df[
            filtered_df['subject'].str.contains(search_query, case=False, na=False) |
            filtered_df['body'].str.contains(search_query, case=False, na=False)
        ]

    st.markdown(f"Showing **{len(filtered_df)}** of **{len(df)}** emails.")
    st.dataframe(filtered_df, use_container_width=True)

    csv_data = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        "📥 Download Filtered Dataset CSV",
        csv_data,
        "phishing_emails_subset.csv",
        "text/csv"
    )
