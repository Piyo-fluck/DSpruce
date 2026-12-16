"""The chat prompt of a conversation, as used for the regenerated training data and for evaluation."""


def chat_ids(tok, msgs, thinking=False):
    """Token ids of the chat prompt as a plain list (transformers 5 returns a dict otherwise).
    thinking=False: non-thinking mode (Qwen3); True: thinking mode (the response starts with the model's reasoning, as
    for Qwen3.5-4B)."""
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=thinking, tokenize=False)
    return tok(text, add_special_tokens=False)["input_ids"]
