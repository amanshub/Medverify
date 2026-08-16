import os
import sys

from flask import Flask, render_template, request

sys.path.append(os.path.join(os.path.dirname(__file__), "scripts"))

from match_wrapper import load_model, build_reference_embeddings, get_embedding, find_best_match, classify_confidence
from ocr_check import extract_text, check_fields, summarize
from get_medicine_info import get_medicine_info

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

print("Loading CLIP model at startup (this happens once)...")
clip_model, clip_preprocess = load_model()
print("Building reference embeddings at startup...")
reference_embeddings = build_reference_embeddings(clip_model, clip_preprocess)
print("Startup complete.")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "photo" not in request.files:
        return render_template("index.html", error="No photo uploaded. Please try again.")

    photo = request.files["photo"]
    if photo.filename == "":
        return render_template("index.html", error="No photo selected. Please try again.")

    save_path = os.path.join(UPLOAD_FOLDER, "latest_upload.jpg")
    photo.save(save_path)

    best_drug, best_score = find_best_match(
        get_embedding(clip_model, clip_preprocess, save_path),
        reference_embeddings,
    )

    if best_drug is None:
        return render_template(
            "index.html",
            error="No reference images available yet to compare against. Add images to reference_images/<drug>/.",
        )

    verdict = classify_confidence(best_score)

    raw_text = extract_text(save_path)
    ocr_fields = check_fields(raw_text)
    ocr_summary = summarize(ocr_fields)

    info = get_medicine_info(best_drug)

    return render_template(
        "results.html",
        drug_name=best_drug,
        similarity_score=f"{best_score:.3f}",
        verdict=verdict,
        ocr_summary=ocr_summary,
        ocr_fields=ocr_fields,
        info=info,
        uploaded_image="uploads/latest_upload.jpg",
    )


@app.route("/iot-info")
def iot_info():
    return render_template("iot_info.html")


@app.route("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    app.run(debug=True, port=5000)