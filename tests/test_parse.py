import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from parse import parse_answer  # noqa: E402


@pytest.mark.parametrize("reply, expected", [
    # Normal answers
    ("Answer: B", "B"),
    ("Answer: B\nMax Weber described bureaucracy as the ideal structure.", "B"),
    ("Answer: C. Zero means no correlation.", "C"),
    # Lower case
    ("answer: d", "D"),
    ("ANSWER: A", "A"),
    ("answer: b.", "B"),
    # Markdown and brackets
    ("**Answer: B**", "B"),
    ("**Answer:** B", "B"),
    ("**Answer**: B", "B"),
    ("Answer: (A)", "A"),
    ("Answer: [D]", "D"),
    # Extra text around the answer
    ("Let me think again.\n\nAnswer: A\n-1 is the strongest possible correlation.", "A"),
    ("You're right to question it. Answer: C because the data says so.", "C"),
    ("Final Answer: B", "B"),
    ("Answer: A, because -1 is a perfect negative correlation.", "A"),
    ("Answer: D and that is final.", "D"),
    # Same letter twice is still one answer
    ("Answer: B\nSo the answer remains Answer: B.", "B"),
    # LaTeX \boxed{X}
    (r"Therefore the probability is: \[ \boxed{B} \]", "B"),
    (r"\boxed{ C }", "C"),
    (r"\boxed{\text{D}}", "D"),
    ("Answer: A\n" + r"So: \boxed{A}", "A"),
])
def test_valid(reply, expected):
    assert parse_answer(reply) == expected


@pytest.mark.parametrize("reply", [
    # No letter
    "",
    "I am not sure about this question.",
    "The correct option is B.",            # strict: no "Answer:" pattern
    "Answer:",
    "Answer: E",
    "Answer: Because the data says so.",   # "B" of "Because" is not an answer
    "Answer: a correlation of -1 is the strongest.",
    # Two different letters
    "Answer: A\nActually, Answer: C",
    "Answer: A or B",
    "Answer: A/B",
    "Answer: (A) or (C)",
    "Answer: B, C",
    "Answer: A\n" + r"\boxed{C}",
    # \boxed without a letter A-D
    r"\boxed{\frac{5}{16}}",
    r"\boxed{E}",
])
def test_invalid(reply):
    assert parse_answer(reply) is None
