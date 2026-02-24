import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "hishab/titulm-llama-3.2-3b-v2.0-Instruct-v0.1"
tokenizer = AutoTokenizer.from_pretrained(model_id)

# The magic happens here:
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",              # Automatically finds your GPU/MPS and puts the model there
    dtype=torch.float16       # Cuts memory usage in half (~6GB) without losing quality
)

messages = [
    {"role": "user", "content": "tomar naam ki?"},
]

inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    do_sample=True,
    temperature=0.6,
    top_p=0.9,
    repetition_penalty=1.15,
    pad_token_id=tokenizer.eos_token_id
)

print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))