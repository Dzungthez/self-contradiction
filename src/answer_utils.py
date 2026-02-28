"""Answer extraction and comparison utilities.

Adapted from Topology_of_Reasoning/src/load_data/utils.py with additions for
multiple-choice and free-text answer types.
"""

import math
import re


# ── Extraction ──────────────────────────────────────────────────────────────

def extract_boxed_answer(text: str) -> str | None:
    """Extract content from ``\\boxed{...}`` with nested-brace handling."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return None


def extract_answer_from_rollout(text: str) -> str | None:
    """Try ``\\boxed{}``, then ``The answer is`` pattern, then last line."""
    ans = extract_boxed_answer(text)
    if ans is not None:
        return ans

    # "The answer is X" / "the answer is: X"
    m = re.search(r"[Tt]he\s+answer\s+is[:\s]*(.+?)(?:\.|$)", text, re.DOTALL)
    if m:
        return m.group(1).strip().rstrip(".")

    return None


# ── Normalisation (from Topology_of_Reasoning) ─────────────────────────────

def _fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        for substr in substrs[1:]:
            new_str += "\\frac"
            if substr and substr[0] == "{":
                new_str += substr
            else:
                if len(substr) < 2:
                    return string
                a, b = substr[0], substr[1]
                rest = substr[2:] if len(substr) > 2 else ""
                if b != "{":
                    new_str += "{" + a + "}{" + b + "}" + rest
                else:
                    new_str += "{" + a + "}" + b + rest
    return new_str


def _fix_a_slash_b(string: str) -> str:
    parts = string.split("/")
    if len(parts) != 2:
        return string
    try:
        a, b = int(parts[0]), int(parts[1])
        if string == f"{a}/{b}":
            return f"\\frac{{{a}}}{{{b}}}"
    except ValueError:
        pass
    return string


def _remove_right_units(string: str) -> str:
    if "\\text{ " in string:
        return string.split("\\text{ ")[0]
    return string


def _fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split and split[0] != "{":
            new_string += "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_string += "\\sqrt" + split
    return new_string


def _strip_string(string: str) -> str:
    """Normalise a LaTeX/math answer string for comparison."""
    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "")
    string = string.replace("%", "")
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    if not string:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _fix_a_slash_b(string)
    return string


# ── Numeric helpers ─────────────────────────────────────────────────────────

def _floatify(num: str):
    try:
        num = float(num)
        return round(num) if num.is_integer() else num
    except (ValueError, TypeError):
        return None


def _number_it(num: str):
    v = _floatify(num)
    if v is not None:
        return v
    try:
        v = eval(num)  # noqa: S307 – used only on model outputs
        if isinstance(v, (list, tuple)):
            v = v[0]
        return _floatify(v)
    except Exception:
        return None


def _within_eps(pred: float, gt: float) -> bool:
    eps = abs(gt) * 0.04
    return gt - eps <= pred <= gt + eps


def _compare_two_numbers(p, gt) -> bool:
    try:
        if math.isnan(p):
            return False
        if isinstance(gt, int):
            return round(p) == gt
        return _within_eps(p, gt)
    except Exception:
        return False


# ── Public comparison ───────────────────────────────────────────────────────

def compare_answers(pred: str | None, gt: str | None) -> bool:
    """Compare predicted answer against ground truth.

    Handles three types:
    - MATH: LaTeX numbers (normalised + numeric fallback)
    - MultiHopQA: free-text (case-insensitive strip comparison)
    - Science: multiple-choice letters (A/B/C/D)
    """
    if pred is None or gt is None:
        return False

    pred_s = pred.strip()
    gt_s = gt.strip()

    # Exact match (covers multiple-choice and simple text)
    if pred_s.lower() == gt_s.lower():
        return True

    # Normalised LaTeX comparison
    pred_norm = _strip_string(pred_s)
    gt_norm = _strip_string(gt_s)
    if pred_norm == gt_norm:
        return True

    # Numeric comparison
    pred_n = _number_it(pred_s)
    gt_n = _number_it(gt_s)
    if gt_n is not None and pred_n is not None:
        return _compare_two_numbers(pred_n, gt_n)

    return False
