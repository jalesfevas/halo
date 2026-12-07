import modal

app = modal.App("gsm8k-score")
image = (modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
         .add_local_dir("/root/halo-ft-qwen", "/workspace", ignore=[".git", "**/__pycache__", "**/*.pyc"]))
vol = modal.Volume.from_name("halo-cli-out", create_if_missing=True)
HF = modal.Secret.from_name("huggingface")


@app.function(image=image, timeout=1800, secrets=[modal.Secret.from_name("whitecircle"), HF], volumes={"/out": vol})
def score(input_name: str = "train_base_rows.jsonl", output_name: str = "train_scored.jsonl", config: str = "competition/ft_qwen/rewards_gsm8k.yaml") -> dict:
    import subprocess
    p = subprocess.run(
        ["halo", "run", "score-offline-grpo", config,
         "--input", f"/out/gsm8k/{input_name}", "--output", f"/out/gsm8k/{output_name}",
         "--answer_field", "answer"],
        cwd="/workspace", capture_output=True, text=True, timeout=1700,
    )
    vol.commit()
    return {"rc": p.returncode, "stdout": p.stdout[-1200:], "stderr": p.stderr[-2500:]}


@app.local_entrypoint()
def main(input_name: str = "train_base_rows.jsonl", output_name: str = "train_scored.jsonl"):
    import json
    print(json.dumps(score.remote(input_name, output_name), indent=1))
