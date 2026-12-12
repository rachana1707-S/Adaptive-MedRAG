"""
Language model setup for Adaptive MedRAG.

Loads Qwen2.5-1.5B-Instruct and asks it one question at a time.
Decoding is greedy, so the same prompt always gives the same answer.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# compared 1.5B and 3B on the dev set: 3B kept answering "maybe" even with the right abstract
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM_MESSAGE = "You are a helpful biomedical research assistant."

# one-word answers need very few tokens
DEFAULT_MAX_NEW_TOKENS = 20


def select_device():
    # Using the GPU when there is one, otherwise the CPU
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model(model_name=MODEL_NAME):
    # Loading the tokenizer and model onto the best available device
    device = select_device()

    # half precision saves GPU memory; CPUs need full precision
    if device == "cuda":
        dtype = torch.float16
    else:
        dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    model.to(device)
    model.eval()

    return tokenizer, model


def ask_model(tokenizer, model, user_message, max_new_tokens=DEFAULT_MAX_NEW_TOKENS):
    # Sending one prompt to the model and returning only its answer text
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user_message},
    ]

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    model_inputs = tokenizer(prompt_text, return_tensors="pt")
    input_ids = model_inputs["input_ids"].to(model.device)
    attention_mask = model_inputs["attention_mask"].to(model.device)

    # do_sample=False always picks the most likely token, so results are repeatable
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    # the output starts with the prompt, so keep only the new tokens
    prompt_length = input_ids.shape[1]
    answer_tokens = output_ids[0][prompt_length:]

    return tokenizer.decode(answer_tokens, skip_special_tokens=True)