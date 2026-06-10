import ast
import json
import re
from typing import Any


def normalize_text_cell(value: Any) -> str:
    """Convert Kaggle text cells into plain text robustly.

    Some competition rows store prompt/response fields as plain strings, while
    some notebooks encounter list-like strings. This function handles both.
    """
    if value is None:
        return ""
    try:
        if value != value:  # NaN
            return ""
    except Exception:
        pass

    if isinstance(value, list):
        return "\n".join(str(x) for x in value if x is not None)

    text = str(value)
    stripped = text.strip()
    if not stripped:
        return ""

    # Try JSON first, then Python literal parsing.
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(stripped)
            if isinstance(parsed, list):
                return "\n".join(str(x) for x in parsed if x is not None)
            if isinstance(parsed, dict):
                return json.dumps(parsed, ensure_ascii=False)
            if isinstance(parsed, str):
                return parsed
        except Exception:
            pass

    return text


def clean_text(text: str) -> str:
    text = normalize_text_cell(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_pair_text(prompt: str, response_a: str, response_b: str) -> str:
    prompt = clean_text(prompt)
    response_a = clean_text(response_a)
    response_b = clean_text(response_b)
    return (
        "<PROMPT>\n"
        f"{prompt}\n\n"
        "<RESPONSE_A>\n"
        f"{response_a}\n\n"
        "<RESPONSE_B>\n"
        f"{response_b}\n\n"
        "<TASK>\n"
        "Predict which response a human judge would prefer: A, B, or Tie."
    )
