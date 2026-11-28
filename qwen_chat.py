import modal

app = modal.App("qwen-chat-test")
model_id = "Qwen/Qwen3-4B-Instruct-2507"
model_volume = modal.Volume.from_name("qwen-models", create_if_missing=True)

base_image = modal.Image.debian_slim(python_version="3.12")
download_image = base_image.pip_install("huggingface-hub")
chat_image = base_image.pip_install("torch", "transformers", "accelerate")


@app.function(image=download_image, volumes={"/models": model_volume}, timeout=1200)
def download_model() -> str:
    from huggingface_hub import snapshot_download

    model_path = snapshot_download(repo_id=model_id, cache_dir="/models")
    model_volume.commit()
    return model_path


@app.function(
    image=chat_image,
    gpu="L4",
    volumes={"/models": model_volume},
    timeout=600,
)
def chat(model_path: str, prompt: str) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": 0}
    ).eval()

    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=96)

    answer_ids = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(answer_ids, skip_special_tokens=True).strip()


@app.local_entrypoint()
def main(prompt: str):
    model_path = download_model.remote()
    print(f"모델 리비전: {model_path.rsplit('/', 1)[-1]}")
    print(f"Qwen: {chat.remote(model_path, prompt)}")
