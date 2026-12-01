"""Terminal exact numeric answer reward, plus text-derived diagnostics."""
import json
import re
from decimal import Decimal, InvalidOperation

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
FINAL = re.compile(r"(?:^|\n)\s*####\s*(" + NUMBER + r")\s*\Z")
CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)


def normalize(value):
    text = str(value).strip()
    if not re.fullmatch(NUMBER, text):
        return None
    try:
        result = Decimal(text.replace(",", ""))
        return result if result.is_finite() else None
    except InvalidOperation:
        return None


def extract_answer(text):
    # Earlier assistant answers and tool results cannot be final answers.
    tail = text.rsplit("</tool_response>", 1)[-1]
    if "<tool_call>" in tail or "<tool_response>" in tail:
        return None
    match = FINAL.search(tail)
    return normalize(match.group(1)) if match else None


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    answer, target = extract_answer(solution_str), normalize(ground_truth)
    valid_calls = 0
    for raw in CALL.findall(solution_str):
        try:
            call = json.loads(raw)
            args = call.get("arguments")
            valid_calls += int(
                call.get("name") == "calculator" and isinstance(args, dict)
                and set(args) == {"expression"} and isinstance(args["expression"], str)
            )
        except (ValueError, TypeError, AttributeError):
            pass
    return {
        "score": float(answer is not None and target is not None and answer == target),
        "answer_valid": float(answer is not None),
        "tool_call_attempts": solution_str.count("<tool_call>"),
        "tool_calls_parseable": valid_calls,
        "tool_errors_text": solution_str.count("ERROR:"),
        "response_chars": len(solution_str),
    }
