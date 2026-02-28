"""Two-stage step segmentation for DeepSeek-R1 reasoning traces."""

import re

# Cognitive markers that signal a new reasoning phase.
# We split *before* these tokens when they appear at the start of a line.
_COGNITIVE_MARKERS = [
    r"</think>",
    r"Wait",
    r"But\b",
    r"However\b",
    r"Hmm",
    r"Alternatively\b",
]

# Stage-1 regex: lookahead split at line-start occurrences of cognitive markers.
_STAGE1_PATTERN = re.compile(
    r"(?=(?:^|\n)(?:" + "|".join(_COGNITIVE_MARKERS) + r"))",
    re.MULTILINE,
)


def segment_steps(text: str) -> list[str]:
    """Split a reasoning trace into steps via two-stage segmentation.

    Stage 1: Split at cognitive markers (``Wait``, ``But``, ``However``, …)
             and at ``</think>``.
    Stage 2: Split each resulting chunk further at ``\\n\\n``.

    Returns a list of non-empty, stripped step strings.
    The ``</think>`` token itself is removed from output.
    """
    # Stage 1 – cognitive marker splits
    chunks = _STAGE1_PATTERN.split(text)

    # Stage 2 – double-newline splits within each chunk
    steps: list[str] = []
    for chunk in chunks:
        sub_chunks = chunk.split("\n\n")
        for sc in sub_chunks:
            cleaned = sc.replace("</think>", "").strip()
            if cleaned:
                steps.append(cleaned)

    return steps
