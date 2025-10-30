import streamlit as st
import cv2, os, tempfile
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
from utils import analyze_and_annotate, generate_pdf_report
from solar_scoring import Detection, score_image
from roi_classifier import load_severity_model

# -------------------------------
# Load YOLO model
# -------------------------------
MODEL_PATH = "models/best.pt"
model = YOLO(MODEL_PATH)

# -------------------------------
# Load ROI severity classifier
# -------------------------------
severity_clf, severity_labelmap = None, None
try:
    severity_clf, severity_labelmap = load_severity_model(
        "models/best_solar_mobilenetv2.h5", "models/labelmap.json"
    )
except Exception as e:
    st.warning(f"Severity classifier not loaded: {e}")

# -------------------------------
# Streamlit Page Config
# -------------------------------
st.set_page_config(page_title="Solar Panel Defect Detection", layout="wide")
st.title("🔆 Solar Panel Defect Detection System")
st.markdown("""
Upload solar panel images to detect **defects**, compute **health score**,  
get **maintenance suggestions**, and generate professional **PDF reports**.
""")

# -------------------------------
# Sidebar Options
# -------------------------------
mode = st.sidebar.radio("Choose Mode", ["Single Image", "Batch Upload"])
conf_thresh = st.sidebar.slider("Detection Confidence Threshold", 0.1, 0.9, 0.25, 0.05)

# ======================
# SINGLE IMAGE MODE
# ======================
if mode == "Single Image":
    uploaded = st.file_uploader("Upload one solar panel image", type=["jpg", "jpeg", "png"])

    if uploaded is not None and uploaded.size > 0:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
            tmp_file.write(uploaded.getbuffer())
            temp_path = tmp_file.name

        # Run YOLO + annotate + classify severity + scoring
        res = analyze_and_annotate(
            temp_path,
            model=model,
            severity_clf=severity_clf,
            severity_labelmap=severity_labelmap,
            save_annotated_path="outputs/annotated_single.jpg",
            conf=conf_thresh
        )

        # Show annotated image
        st.image(cv2.cvtColor(res["annotated"], cv2.COLOR_BGR2RGB),
                 caption="Annotated Result", use_container_width=True)

        # Show health + alert
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Health Score", f"{res['score']}%")
        with col2:
            if res["condition"] == "Good":
                st.success("✅ Good Condition")
            elif res["condition"] == "Degraded":
                st.warning("⚠ Degraded Condition")
            else:
                st.error("❌ Critical Condition")

        # Maintenance Suggestions
        st.subheader("🛠 Maintenance Suggestions")
        for s in res["suggestions"]:
            st.write(f"- {s}")

        # Download PDF Report
        pdf_path = generate_pdf_report([res])
        with open(pdf_path, "rb") as f:
            st.download_button("📄 Download PDF Report", f, file_name="single_report.pdf")
    else:
        st.warning("Please upload an image to proceed.")

# ======================
# BATCH MODE
# ======================
elif mode == "Batch Upload":
    uploaded_files = st.file_uploader("Upload multiple solar panel images",
                                      type=["jpg", "jpeg", "png"],
                                      accept_multiple_files=True)
    if uploaded_files:
        results = []
        for uf in uploaded_files:
            temp_path = "temp_" + uf.name
            with open(temp_path, "wb") as f:
                f.write(uf.getbuffer())

            res = analyze_and_annotate(
                temp_path,
                model=model,
                severity_clf=severity_clf,
                severity_labelmap=severity_labelmap,
                save_annotated_path=f"outputs/{uf.name}",
                conf=conf_thresh
            )
            results.append(res)

        # Preview Grid
        cols = st.columns(3)
        for idx, res in enumerate(results):
            with cols[idx % 3]:
                st.image(cv2.cvtColor(res["annotated"], cv2.COLOR_BGR2RGB),
                         caption=f"{res['image']} ({res['score']}%)", use_container_width=True)

        # Summary Table
        df = pd.DataFrame([{
            "Image": r["image"],
            "Health Score": r["score"],
            "Condition": r["condition"]
        } for r in results])
        st.subheader("📊 Summary Table")
        st.dataframe(df)

        # Batch Stats
        healthy = (df["Health Score"] >= 90).sum()
        warning = ((df["Health Score"] >= 75) & (df["Health Score"] < 90)).sum()
        critical = (df["Health Score"] < 75).sum()

        st.subheader("📌 Batch Summary")
        col1, col2, col3 = st.columns(3)
        col1.success(f"✅ Healthy: {healthy}")
        col2.warning(f"⚠ Degraded: {warning}")
        col3.error(f"❌ Critical: {critical}")

        # Pie Chart
        fig, ax = plt.subplots()
        ax.pie([healthy, warning, critical],
               labels=["Healthy", "Degraded", "Critical"],
               autopct="%1.1f%%", colors=["green", "yellow", "red"])
        st.pyplot(fig)

        # Distribution
        fig2, ax2 = plt.subplots()
        df["Health Score"].hist(ax=ax2, bins=5)
        ax2.set_title("Health Score Distribution")
        st.pyplot(fig2)

        # Downloads
        os.makedirs("reports", exist_ok=True)
        pdf_path = generate_pdf_report(results)
        df.to_excel("reports/batch_summary.xlsx", index=False)

        with open(pdf_path, "rb") as f:
            st.download_button("📄 Download Batch PDF", f, file_name="batch_report.pdf")
        with open("reports/batch_summary.xlsx", "rb") as f:
            st.download_button("📊 Download Excel Summary", f, file_name="batch_summary.xlsx")
