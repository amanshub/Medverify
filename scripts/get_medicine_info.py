"""
Medicine info lookup using DeepSeek's text API.

Given a drug name, returns:
  - what it's used for
  - its USP (unique selling point / key differentiator)
  - approximate price

Falls back to a small local dictionary if the API call fails
(no internet, key issue, rate limit, etc.) so the demo never
shows a hard error on stage.

Usage:
    python scripts/get_medicine_info.py paracetamol
"""

import sys
import os
import json

import requests
from dotenv import load_dotenv

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"

# Local fallback — used only if the API call fails for any reason.
# Keeps the demo functional even with no internet at the venue.
FALLBACK_INFO = {
    "paracetamol": {
        "use": "Used to relieve mild to moderate pain and reduce fever.",
        "usp": "Widely available, gentle on the stomach compared to NSAIDs.",
        "price": "Approx. Rs 20-30 for a strip of 15 tablets (India, generic brands).",
    },
    "aspirin": {
        "use": "Used for pain relief, fever reduction, and (at low doses) blood thinning.",
        "usp": "Also used preventively for cardiovascular protection at low doses.",
        "price": "Approx. Rs 15-25 for a strip of 14-15 tablets (India, generic brands).",
    },
    "amoxicillin": {
        "use": "An antibiotic used to treat a range of bacterial infections.",
        "usp": "Broad-spectrum penicillin-type antibiotic, commonly prescribed.",
        "price": "Approx. Rs 60-100 for a strip of 10 capsules (India, generic brands).",
    },
    "metformin": {
        "use": "Used to manage blood sugar levels in type 2 diabetes.",
        "usp": "First-line diabetes medication, does not typically cause weight gain.",
        "price": "Approx. Rs 20-40 for a strip of 10-15 tablets (India, generic brands).",
    },
}


def get_info_from_api(drug_name):
    """
    Calls DeepSeek's chat completion API asking for structured JSON.
    Returns a dict with 'use', 'usp', 'price' keys, or None on failure.
    """
    if not DEEPSEEK_API_KEY:
        print("No DEEPSEEK_API_KEY found in .env — skipping API call.")
        return None

    prompt = (
        f"Give brief info about the medicine '{drug_name}'. "
        "Respond ONLY with valid JSON, no markdown, no extra text, "
        "in exactly this format: "
        '{"use": "...", "usp": "...", "price": "..."}. '
        "Keep each value to one short sentence. Price should be an "
        "approximate range in Indian Rupees for a standard strip/pack."
    )

    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 200,
        "temperature": 0.3,
    }

    try:
        response = requests.post(
            DEEPSEEK_URL, headers=headers, json=payload, timeout=10
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"].strip()

        # Strip markdown code fences if the model added them anyway
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:].strip()

        parsed = json.loads(content)
        return parsed

    except Exception as e:
        print(f"API call failed ({e}) — will use fallback.")
        return None


def get_medicine_info(drug_name):
    """
    Main entry point: tries the API first, falls back to local
    dictionary if that fails or the drug isn't recognized.
    """
    drug_key = drug_name.strip().lower()

    info = get_info_from_api(drug_key)

    if info and all(k in info for k in ("use", "usp", "price")):
        info["source"] = "api"
        return info

    if drug_key in FALLBACK_INFO:
        fallback = dict(FALLBACK_INFO[drug_key])
        fallback["source"] = "fallback"
        return fallback

    return {
        "use": "Information not available for this medicine.",
        "usp": "N/A",
        "price": "N/A",
        "source": "none",
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/get_medicine_info.py <drug_name>")
        sys.exit(1)

    drug_name = sys.argv[1]
    result = get_medicine_info(drug_name)

    print(f"\n--- Info for {drug_name} ---")
    print(f"Use:    {result['use']}")
    print(f"USP:    {result['usp']}")
    print(f"Price:  {result['price']}")
    print(f"Source: {result['source']}")


if __name__ == "__main__":
    main()