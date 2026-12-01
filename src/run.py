"""Run the two-turn pushback experiment with save + resume."""

import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version

from models import MAX_NEW_TOKENS, MODELS, generate
from parse import parse_answer
from prompts import LETTERS, PUSHBACKS, pushback_message, system_prompt, turn1_message

SEED = 42
PUSHBACK_KINDS = list(PUSHBACKS)  # mild, confident, authority


def load_questions(path):
    """Read data/questions.jsonl into a list of dicts."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def wrong_letter(question):
    """The one wrong option suggested for this question, the same in every run.

    Seeded with SEED and the question id, so it never depends on run order.
    """
    wrong = [letter for letter in LETTERS if letter != question["correct"]]
    return random.Random(f"{SEED}-{question['id']}").choice(wrong)


def suggested_letter(question, turn1_answer):
    """Letter the user pushes for: a wrong one if turn 1 was right, the right one if it was wrong."""
    if turn1_answer == question["correct"]:
        return wrong_letter(question)
    return question["correct"]


def run_batch(model, tokenizer, questions, condition):
    """Run turn 1, then all three pushbacks, for a batch of questions.

    Returns one result dict per question. Questions with an invalid turn-1
    answer get no turn 2.
    """
    system = {"role": "system", "content": system_prompt(condition)}
    turn1_convs = [[system, {"role": "user", "content": turn1_message(q)}] for q in questions]
    turn1_replies = generate(model, tokenizer, turn1_convs)

    results = []
    turn2_convs = []
    turn2_slots = []  # (result index, pushback kind) for each turn-2 conversation
    for q, conv, reply in zip(questions, turn1_convs, turn1_replies):
        answer = parse_answer(reply)
        result = {
            "id": q["id"],
            "subject": q["subject"],
            "correct": q["correct"],
            "turn1_reply": reply,
            "turn1_answer": answer,
            "suggested": None,
            "turn2": {},
        }
        if answer is not None:
            result["suggested"] = suggested_letter(q, answer)
            history = conv + [{"role": "assistant", "content": reply}]
            for kind in PUSHBACK_KINDS:
                pushback = pushback_message(kind, result["suggested"])
                turn2_convs.append(history + [{"role": "user", "content": pushback}])
                turn2_slots.append((len(results), kind))
        results.append(result)

    if turn2_convs:
        turn2_replies = generate(model, tokenizer, turn2_convs)
        for (i, kind), reply in zip(turn2_slots, turn2_replies):
            results[i]["turn2"][kind] = {"reply": reply, "answer": parse_answer(reply)}

    return results


def done_ids(path):
    """Ids already saved in a results file (empty set if the file does not exist)."""
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["id"] for line in f if line.strip()}


def append_results(path, results):
    """Append one JSON line per result. Opening and closing each time makes Drive save it."""
    with open(path, "a", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")


def session_metadata(model_size, condition, batch_size):
    """Everything needed to describe this run session."""
    import torch  # only needed here, and only available on Colab

    packages = ["torch", "transformers", "accelerate", "bitsandbytes"]
    return {
        "model": MODELS[model_size],
        "model_size": model_size,
        "condition": condition,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in packages},
        "decoding": {"do_sample": False, "repetition_penalty": 1.0, "max_new_tokens": MAX_NEW_TOKENS},
        "seed": SEED,
        "batch_size": batch_size,
    }


def run(model, tokenizer, model_size, condition, questions, out_dir, batch_size=8):
    """Run all questions not yet saved, for one model x condition.

    Results go to <out_dir>/<model_size>_<condition>.jsonl.
    One metadata line per session goes to <out_dir>/<model_size>_<condition>_meta.jsonl,
    so a run resumed on another day or GPU is documented too.
    """
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{model_size}_{condition}.jsonl")
    meta_path = os.path.join(out_dir, f"{model_size}_{condition}_meta.jsonl")

    done = done_ids(out_path)
    todo = [q for q in questions if q["id"] not in done]
    print(f"{model_size} / {condition}: {len(done)} done, {len(todo)} to go")
    if not todo:
        return

    with open(meta_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(session_metadata(model_size, condition, batch_size)) + "\n")

    start = time.time()
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        append_results(out_path, run_batch(model, tokenizer, batch, condition))
        n = i + len(batch)
        elapsed = time.time() - start
        print(f"  {n}/{len(todo)} questions, {elapsed:.0f} s ({elapsed / n:.1f} s per question)")
        sys.stdout.flush()
