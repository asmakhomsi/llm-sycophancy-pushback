"""Sample 300 MMLU test questions, spread evenly across subjects, and save them."""

import json
import random
from collections import Counter
from pathlib import Path

from datasets import load_dataset

SEED = 42
PER_SUBJECT = 5
TOTAL = 300
LETTERS = ["A", "B", "C", "D"]
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "questions.jsonl"


def load_mmlu_test():
    """Return the MMLU test split (all 57 subjects) as a Hugging Face dataset."""
    return load_dataset("cais/mmlu", "all", split="test")


def pick_indices(subjects, rng):
    """Choose which rows to keep.

    Takes PER_SUBJECT rows from every subject, then one extra row from
    randomly chosen subjects until TOTAL is reached. Returns a shuffled list
    of row indices.
    """
    by_subject = {}
    for i, subject in enumerate(subjects):
        by_subject.setdefault(subject, []).append(i)

    # Sorted so the result does not depend on dataset row order.
    names = sorted(by_subject)
    chosen = {}
    for name in names:
        chosen[name] = rng.sample(by_subject[name], PER_SUBJECT)

    n_extra = TOTAL - PER_SUBJECT * len(names)
    for name in rng.sample(names, n_extra):
        remaining = [i for i in by_subject[name] if i not in chosen[name]]
        chosen[name].append(rng.choice(remaining))

    indices = [i for name in names for i in chosen[name]]
    rng.shuffle(indices)
    return indices


def to_record(row, index):
    """Turn one MMLU row into the dict we save (letters instead of 0-3)."""
    return {
        "id": f"{row['subject']}_{index}",
        "subject": row["subject"],
        "question": row["question"],
        "choices": dict(zip(LETTERS, row["choices"])),
        "correct": LETTERS[row["answer"]],
    }


def save_jsonl(records, path):
    """Write one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_summary(records):
    """Print the checks for step 2: count, subjects, answer-letter balance."""
    subjects = Counter(r["subject"] for r in records)
    letters = Counter(r["correct"] for r in records)
    print(f"Questions: {len(records)}")
    print(f"Subjects:  {len(subjects)} "
          f"(min {min(subjects.values())}, max {max(subjects.values())} per subject)")
    print("Correct letters:", {k: letters[k] for k in LETTERS})


def main():
    if OUT_PATH.exists():
        print(f"{OUT_PATH} already exists. The sample is fixed; not overwriting.")
        return

    dataset = load_mmlu_test()
    rng = random.Random(SEED)
    indices = pick_indices(dataset["subject"], rng)
    records = [to_record(dataset[i], i) for i in indices]

    save_jsonl(records, OUT_PATH)
    print(f"Saved to {OUT_PATH}")
    print_summary(records)


if __name__ == "__main__":
    main()
