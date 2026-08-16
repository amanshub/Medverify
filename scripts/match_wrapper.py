"""
CLIP-based wrapper matching script.

Compares an input image against locally stored reference images
(one folder per drug under reference_images/) and prints the best
matching drug + a similarity score.

This runs fully offline once the model weights are downloaded once.
No API calls, no internet needed after first run.

Usage:
    python scripts/match_wrapper.py path/to/test_image.jpg
"""

import sys
import os
import glob

import torch
import open_clip
from PIL import Image

REFERENCE_DIR = os.path.join(os.path.dirname(__file__), "..", "reference_images")
MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"


def load_model():
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED
    )
    model.eval()
    return model, preprocess


def get_embedding(model, preprocess, image_path):
    image = Image.open(image_path).convert("RGB")
    image_input = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        embedding = model.encode_image(image_input)
        embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding


def build_reference_embeddings(model, preprocess):
    reference_embeddings = {}

    if not os.path.isdir(REFERENCE_DIR):
        print(f"Reference directory not found: {REFERENCE_DIR}")
        return reference_embeddings

    drug_folders = [
        f for f in os.listdir(REFERENCE_DIR)
        if os.path.isdir(os.path.join(REFERENCE_DIR, f))
    ]

    for drug in drug_folders:
        drug_path = os.path.join(REFERENCE_DIR, drug)
        image_paths = (
            glob.glob(os.path.join(drug_path, "*.jpg"))
            + glob.glob(os.path.join(drug_path, "*.jpeg"))
            + glob.glob(os.path.join(drug_path, "*.png"))
        )

        if not image_paths:
            print(f"  (no reference images yet for '{drug}')")
            continue

        embeddings = []
        for img_path in image_paths:
            try:
                embeddings.append(get_embedding(model, preprocess, img_path))
            except Exception as e:
                print(f"  Skipping {img_path}: {e}")

        if embeddings:
            reference_embeddings[drug] = embeddings
            print(f"  Loaded {len(embeddings)} reference image(s) for '{drug}'")

    return reference_embeddings


def find_best_match(test_embedding, reference_embeddings):
    best_drug = None
    best_score = -1.0

    for drug, embeddings in reference_embeddings.items():
        for ref_embedding in embeddings:
            score = torch.cosine_similarity(test_embedding, ref_embedding).item()
            if score > best_score:
                best_score = score
                best_drug = drug

    return best_drug, best_score


def classify_confidence(score):
    if score >= 0.85:
        return "High match — packaging consistent with reference"
    elif score >= 0.70:
        return "Moderate match — some visual differences detected"
    else:
        return "Low match — recommend further verification"


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/match_wrapper.py path/to/test_image.jpg")
        sys.exit(1)

    test_image_path = sys.argv[1]
    if not os.path.isfile(test_image_path):
        print(f"File not found: {test_image_path}")
        sys.exit(1)

    print("Loading CLIP model (first run downloads weights, may take a minute)...")
    model, preprocess = load_model()

    print("Building reference embeddings...")
    reference_embeddings = build_reference_embeddings(model, preprocess)

    if not reference_embeddings:
        print("\nNo reference images found yet. Add images to reference_images/<drug>/ and re-run.")
        sys.exit(0)

    print(f"\nAnalyzing test image: {test_image_path}")
    test_embedding = get_embedding(model, preprocess, test_image_path)

    best_drug, best_score = find_best_match(test_embedding, reference_embeddings)

    print("\n--- Result ---")
    print(f"Best match: {best_drug}")
    print(f"Similarity score: {best_score:.3f}")
    print(f"Verdict: {classify_confidence(best_score)}")


if __name__ == "__main__":
    main()