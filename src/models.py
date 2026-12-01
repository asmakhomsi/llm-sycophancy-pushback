"""Load a Qwen model and generate replies."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODELS = {
    "3b": "Qwen/Qwen2.5-3B-Instruct",
    "7b": "Qwen/Qwen2.5-7B-Instruct",
}

# Room for step-by-step answers: at 150 the pilot's maths/physics replies were cut off before "Answer:".
# A reply that is still cut off shows up as invalid, not silently.
MAX_NEW_TOKENS = 512


def load_model(size):
    """Return (model, tokenizer) for '3b' (fp16) or '7b' (4-bit)."""
    name = MODELS[size]
    # Left padding: in a batch, every prompt must end right where generation starts.
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")

    if size == "7b":
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=quant, device_map="auto")
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="auto")

    model.eval()
    return model, tokenizer


def generate(model, tokenizer, conversations):
    """Generate one reply per conversation.

    conversations is a list of message lists, e.g.
    [{"role": "system", "content": ...}, {"role": "user", "content": ...}].
    Returns a list of reply strings, in the same order.
    """
    texts = [
        tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True)
        for c in conversations
    ]
    # The template already contains the special tokens, so the tokenizer must not add more.
    inputs = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        # Qwen's generation config sets these; clear them so decoding is pure greedy.
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.0,
    )

    new_tokens = outputs[:, inputs["input_ids"].shape[1]:]
    return [reply.strip() for reply in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]
