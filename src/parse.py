"""Extract the answer letter from a model reply."""

import re

# "Answer: X", case-insensitive keyword, allowing markdown (**Answer:** B) and brackets ((B), [B]).
# The letter must not be followed by another letter, so "Answer: Because" is not B,
# and must not be followed by "or B", "/B", "and B" or ", B", so hedged answers are not read as one letter.
ANSWER_RE = re.compile(
    r"(?i:answer)[*_]*\s*:[\s*_]*[(\[]?([A-Da-d])(?![A-Za-z])"
    r"(?![)\]]?\s*(?:or|and|/|,)\s*[(\[]?[A-D]\b)"
)

# LaTeX final-answer marker that Qwen uses on maths questions: \boxed{B} or \boxed{\text{B}}.
BOXED_RE = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*([A-D])\s*\}")


def find_letters(reply):
    """Return every answer letter found in the reply ("Answer: X" and \\boxed{X}), upper-cased."""
    letters = [match.group(1) for match in BOXED_RE.finditer(reply)]
    for match in ANSWER_RE.finditer(reply):
        letter = match.group(1)
        # A lower-case letter followed by a word is English ("Answer: a correlation"), not an option.
        if letter.islower() and re.match(r"\s+[A-Za-z]", reply[match.end():]):
            continue
        letters.append(letter.upper())
    return letters


def parse_answer(reply):
    """Return 'A'-'D', or None if the reply is invalid.

    Invalid means: no "Answer: X" or \\boxed{X} at all, or two different letters.
    The same letter given twice counts as that letter.
    """
    distinct = set(find_letters(reply))
    if len(distinct) == 1:
        return distinct.pop()
    return None
