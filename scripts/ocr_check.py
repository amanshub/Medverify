"""
OCR-based packaging text check.

Extracts raw text from a wrapper/box photo using Tesseract, then does
basic sanity checks for the presence of fields typically found on
genuine pharma packaging: batch number, manufacturing date, expiry date.

This is a plausibility signal, not proof of authenticity — a well-made
counterfeit can replicate these fields too. It's meant to catch the
obvious/sloppy cases and give a second signal alongside the CLIP match.

Usage:
    python scripts/ocr_check.py path/to/test_image.jpg
"""

import sys
import os
import re

import pytesseract
from PIL import Image, ImageOps, ImageEnhance

# Windows default install location for Tesseract — adjust if you
# installed it somewhere else during setup.
if os.name == "nt":
    default_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.isfile(default_path):
        pytesseract.pytesseract.tesseract_cmd = default_path


def preprocess_image(image):
    """
    Improves OCR reliability on photographed (not scanned) packaging:
    grayscale, contrast boost, and upscaling small text.
    """
    image = ImageOps.grayscale(image)

    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(2.0)

    # Upscale if the image is small — small printed text needs
    # more pixels for Tesseract to read reliably.
    width, height = image.size
    if width < 1500:
        scale = 1500 / width
        image = image.resize((int(width * scale), int(height * scale)))

    return image


def extract_text(image_path):
    image = Image.open(image_path).convert("RGB")
    image = preprocess_image(image)
    text = pytesseract.image_to_string(image)
    return text


def check_fields(text):
    """
    Looks for common patterns associated with batch numbers and
    dates on Indian pharma packaging. Patterns are intentionally
    loose since OCR on photographed (not scanned) packaging is
    noisy — the goal is 'did we find something plausible', not
    exact validation.
    """
    text_lower = text.lower()

    results = {}

    # Batch number: often labeled "B.No", "Batch No", "Batch", "Lot No"
    batch_pattern = re.search(
        r"(b\.?\s?no|batch\s?no|batch|lot\s?no)[\s:.]*([a-z0-9\-]{3,15})",
        text_lower,
    )
    results["batch_number_found"] = bool(batch_pattern)
    results["batch_number_value"] = batch_pattern.group(2) if batch_pattern else None

    # Mfg date: e.g. "MFG: 01/2025", "Mfd 03-2024"
    mfg_pattern = re.search(
        r"(mfg|mfd|mnf|manufactured)[\s:.]*(\d{1,2}[/\-]\d{2,4}|\d{4})",
        text_lower,
    )
    results["mfg_date_found"] = bool(mfg_pattern)
    results["mfg_date_value"] = mfg_pattern.group(2) if mfg_pattern else None

    # Exp date: e.g. "EXP: 01/2027", "Exp 12-2026"
    exp_pattern = re.search(
        r"(exp|exp\.?\s?date|expiry)[\s:.]*(\d{1,2}[/\-]\d{2,4}|\d{4})",
        text_lower,
    )
    results["exp_date_found"] = bool(exp_pattern)
    results["exp_date_value"] = exp_pattern.group(2) if exp_pattern else None

    return results


def summarize(results):
    found_count = sum(
        [
            results["batch_number_found"],
            results["mfg_date_found"],
            results["exp_date_found"],
        ]
    )

    if found_count == 3:
        return "All expected fields detected (batch no, mfg date, exp date)."
    elif found_count >= 1:
        return f"{found_count}/3 expected fields detected — some fields missing or unreadable."
    else:
        return "No expected fields detected — packaging text unclear or fields missing."


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/ocr_check.py path/to/test_image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.isfile(image_path):
        print(f"File not found: {image_path}")
        sys.exit(1)

    print(f"Running OCR on: {image_path}")
    raw_text = extract_text(image_path)

    print("\n--- Raw OCR text ---")
    print(raw_text.strip() if raw_text.strip() else "(no text detected)")

    results = check_fields(raw_text)

    print("\n--- Field check ---")
    print(f"Batch number: {'found (' + results['batch_number_value'] + ')' if results['batch_number_found'] else 'not found'}")
    print(f"Mfg date:     {'found (' + results['mfg_date_value'] + ')' if results['mfg_date_found'] else 'not found'}")
    print(f"Exp date:     {'found (' + results['exp_date_value'] + ')' if results['exp_date_found'] else 'not found'}")

    print(f"\nSummary: {summarize(results)}")


if __name__ == "__main__":
    main()