"""Judge prompt template for self-contradiction detection."""


SYSTEM_PROMPT = (
    "You are a precise logical reasoning evaluator. "
    "Given two reasoning steps from the same chain-of-thought, "
    "classify their relationship as exactly one of:\n"
    "- contradict: The two steps make logically incompatible claims.\n"
    "- support: The two steps are logically consistent and reinforce each other.\n"
    "- irrelevant: The two steps address unrelated aspects.\n\n"
    "Respond with a SINGLE word: contradict, support, or irrelevant."
)


def build_judge_prompt(
    question: str,
    steps: list[str],
    step_i: int,
    step_j: int,
    window_size: int = 2,
) -> str:
    """Build the user prompt for the judge model.

    Parameters
    ----------
    question : str
        The original question.
    steps : list[str]
        All reasoning steps for the rollout.
    step_i, step_j : int
        Indices of the two steps to compare (``step_j > step_i``).
    window_size : int
        Number of surrounding steps to include around *step_i* for context.

    Returns
    -------
    str
        Formatted prompt string.
    """
    n = len(steps)

    # Build local window around step_i
    lo = max(0, step_i - window_size)
    hi = min(n, step_i + window_size + 1)

    window_lines = []
    for k in range(lo, hi):
        marker = " <<<STEP A>>>" if k == step_i else ""
        window_lines.append(f"[Step {k}]{marker}: {steps[k]}")
    window_text = "\n".join(window_lines)

    step_j_text = f"[Step {step_j}]: {steps[step_j]}"

    prompt = (
        f"Question: {question}\n\n"
        f"--- Context around Step A ---\n{window_text}\n\n"
        f"--- Step B ---\n{step_j_text}\n\n"
        "What is the relationship between Step A (marked <<<STEP A>>>) and Step B? "
        "Answer with a single word: contradict, support, or irrelevant."
    )
    return prompt
