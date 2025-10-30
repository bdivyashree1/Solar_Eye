# app.py
import streamlit as st
import os, tempfile
import pandas as pd
from ultralytics import YOLO
from utils import analyze_and_annotate, generate_pdf_report
from solar_scoring import Detection

# -------------------------------
# Load YOLO Model
# -------------------------------
MODEL_PATH = "models/best.pt"
model = YOLO(MODEL_PATH)

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🌞 Solar Panel Defect Detection & Health Scoring")

mode = st.radio("Choose Mode:", ["Single Image", "Batch"])

conf_thresh = st.slider("Confidence Threshold", 0.1, 1.0, 0.5)

# -------------------------------
# Single Mode
# -------------------------------
if mode == "Single Image":
    file = st.file_uploader("Upload Image", type=["jpg","png","jpeg"])
    if file:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(file.read())
        image_path = tfile.name

        results = model.predict(image_path, conf=conf_thresh, imgsz=1280, verbose=False)

        detections = []
        for r in results:
            for box in r.boxes:
                x1,y1,x2,y2 = box.xyxy[0].tolist()
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = model.names[cls_id]
                detections.append(Detection(cls_name, conf, (int(x1),int(y1),int(x2),int(y2))))

        ann_path, score, condition, defect_summary = analyze_and_annotate(image_path, detections)

        st.image(ann_path, caption="Annotated Image", use_column_width=True)
        st.metric("Health Score", score)
        st.write(f"Condition: **{condition}**")

        st.subheader("Defect Summary")
        st.json(defect_summary)

        if st.button("Generate PDF Report"):
            pdf_path = generate_pdf_report(file.name, ann_path,
                                           score, condition, defect_summary)
            with open(pdf_path, "rb") as f:
                st.download_button("Download Report", f, file_name=os.path.basename(pdf_path))

# -------------------------------
# Batch Mode (Optimized)
# -------------------------------
else:
    files = st.file_uploader("Upload Multiple Images", type=["jpg","png","jpeg"], accept_multiple_files=True)
    if files:
        # Save all to temp files
        temp_paths = []
        for file in files:
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(file.read())
            temp_paths.append((file.name, tfile.name))

        # Run YOLO on all images in one batch
        results = model.predict([p[1] for p in temp_paths], conf=conf_thresh, imgsz=1280, verbose=False)

        summary = []
        all_reports = []

        for (orig_name, path), r in zip(temp_paths, results):
            detections = []
            for box in r.boxes:
                x1,y1,x2,y2 = box.xyxy[0].tolist()
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = model.names[cls_id]
                detections.append(Detection(cls_name, conf, (int(x1),int(y1),int(x2),int(y2))))

            ann_path, score, condition, defect_summary = analyze_and_annotate(path, detections)
            summary.append({"Image": orig_name, "Score": score, "Condition": condition})
            all_reports.append((orig_name, ann_path, score, condition, defect_summary))

        # Show summary table first
        df = pd.DataFrame(summary)
        st.dataframe(df)

        if st.button("Generate All Reports"):
            for name, ann_path, score, condition, defect_summary in all_reports:
                generate_pdf_report(name, ann_path, score, condition, defect_summary)
            st.success("PDF Reports generated in 'reports' folder ✅")
