import os, cv2
from solar_scoring import Detection, score_image
from roi_classifier import classify_roi
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

# -------------------------------
# Color map for annotation
# -------------------------------
COLOR_MAP = {
    "dusty": (150, 75, 0),         # brown
    "bird": (0, 0, 255),           # blue
    "physical": (255, 165, 0),     # orange
    "electrical": (255, 0, 0),     # red
    "non_defective": (0, 200, 0)   # green
}

def analyze_and_annotate(image_path, model,
                         severity_clf=None, severity_labelmap=None,
                         conf=0.25, save_annotated_path=None,
                         output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    img = cv2.imread(image_path)
    H, W = img.shape[:2]

    results = model.predict(image_path, conf=conf)[0]
    detections = []

    for r in results.boxes:
        x1, y1, x2, y2 = map(int, r.xyxy[0])
        conf_score = float(r.conf[0])
        cls_id = int(r.cls[0])
        cls_name = model.names[cls_id].lower()

        # 🔎 Optional severity classification
        roi_severity = None
        # Dusty & Non-defective should NOT get severity
        if severity_clf is not None and not ("dusty" in cls_name or "non_defective" in cls_name):
            roi = img[y1:y2, x1:x2]
            roi_severity = classify_roi(roi, severity_clf, severity_labelmap)
            if roi_severity:
                cls_name = f"{cls_name}_{roi_severity}"

        detections.append(Detection(cls_name, conf_score, (x1, y1, x2, y2), roi_severity))

        # Pick color based on defect type
        color = (0, 255, 0)
        for k, v in COLOR_MAP.items():
            if k in cls_name:
                color = v
                break

        # Draw bounding box + label
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {conf_score:.2f}"
        cv2.putText(img, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # Save annotated image
    if save_annotated_path:
        cv2.imwrite(save_annotated_path, img)

    # Compute scoring
    score, condition, details = score_image(detections, (H, W))

    return {
        "image": os.path.basename(image_path),
        "annotated": img,
        "detection_objs": detections,
        "annotated_path": save_annotated_path,
        "score": score,
        "condition": condition,
        "details": details,
        "suggestions": suggest_maintenance(detections)
    }

# -------------------------------
# Smarter Maintenance Suggestions
# -------------------------------
def suggest_maintenance(detections):
    suggestions = []
    for d in detections:
        name = d.cls_name.lower()

        # Dusty (YOLO only, no severity)
        if "dusty" in name:
            suggestions.append("Routine cleaning recommended.")

        # Bird droppings
        elif "bird" in name:
            if "severe" in name:
                suggestions.append("Excessive droppings – immediate cleaning required.")
            else:  # default or mild
                suggestions.append("Remove bird droppings to prevent hotspots.")

        # Physical damage
        elif "physical" in name:
            if "severe" in name:
                suggestions.append("Severe cracks – efficiency loss. Replace soon.")
            else:  # mild
                suggestions.append("Minor cracks – monitor panel; plan maintenance.")

        # Electrical issues
        elif "electrical" in name:
            if "severe" in name:
                suggestions.append("Critical electrical issue – immediate replacement required.")
            else:  # mild
                suggestions.append("Check wiring and connections. Risk of performance drop.")

        # Non-defective (healthy panels)
        elif "non_defective" in name:
            suggestions.append("Panel healthy – no action needed.")

    return list(set(suggestions))  # remove duplicates

# -------------------------------
# PDF Report Generator
# -------------------------------
def generate_pdf_report(results, output_pdf="solar_report.pdf"):
    doc = SimpleDocTemplate(output_pdf, pagesize=letter)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("☀ Solar Panel Defect Detection Report", styles['Title']))
    elements.append(Spacer(1, 12))

    for res in results:
        elements.append(Paragraph(f"<b>Image:</b> {res['image']}", styles['Heading2']))
        elements.append(Spacer(1, 6))

        if res["annotated_path"] and os.path.exists(res["annotated_path"]):
            elements.append(Image(res["annotated_path"], width=400, height=300))
            elements.append(Spacer(1, 12))

        # Defect table
        table_data = [["Defect (with Severity)", "Confidence", "Box (x1,y1,x2,y2)"]]
        for d in res["detection_objs"]:
            table_data.append([d.cls_name, f"{d.conf:.2f}", str(d.box)])

        t = Table(table_data, colWidths=[200, 100, 200])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ]))
        elements.append(t)
        elements.append(Spacer(1, 12))

        elements.append(Paragraph(f"<b>Health Score:</b> {res['score']}%", styles['Normal']))
        elements.append(Paragraph(f"<b>Condition:</b> {res['condition']}", styles['Normal']))
        elements.append(Spacer(1, 6))

        elements.append(Paragraph("<b>Maintenance Suggestions:</b>", styles['Heading3']))
        for sug in res["suggestions"]:
            elements.append(Paragraph(f"- {sug}", styles['Normal']))
        elements.append(Spacer(1, 24))

    doc.build(elements)
    return output_pdf
