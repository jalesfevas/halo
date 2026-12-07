"""Generate GSM8K completions for offline GRPO (train) and evaluation (test).

One B200, HF transformers (the Halo training image has no vLLM). Output rows keep the
`answer` field so `halo run score-offline-grpo --answer_field answer` can price accuracy.
"""
import json

import modal

app = modal.App("gsm8k-gen")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
vol = modal.Volume.from_name("halo-cli-out", create_if_missing=True)
HF = modal.Secret.from_name("huggingface")


@app.function(image=image, gpu="B200", timeout=3600, volumes={"/out": vol}, secrets=[HF])
def generate(split: str, samples: int, max_new: int, batch: int, adapter: str = "", out_name: str = "") -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(line) for line in open(f"/out/gsm8k/{split}.jsonl")]
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-4B-Instruct-2507", torch_dtype=torch.bfloat16, device_map={"": 0}
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    out_rows = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to("cuda")
        with torch.no_grad():
            gen = model.generate(
                **enc, do_sample=samples > 1, temperature=1.0, top_p=0.95,
                num_return_sequences=samples, max_new_tokens=max_new, use_cache=True,
            )
        gen = gen.reshape(len(chunk), samples, -1)
        for r, seqs in zip(chunk, gen):
            comps = [[{"role": "assistant", "content": tok.decode(s[enc["input_ids"].shape[1]:], skip_special_tokens=True)}] for s in seqs]
            out_rows.append({"prompt": r["prompt"], "answer": r["answer"], "completions": comps})
        print(f"{split}: {min(i + batch, len(rows))}/{len(rows)}", flush=True)

    tag = "adapter" if adapter else "base"
    out = f"/out/gsm8k/{out_name or f'{split}_{tag}_rows'}.jsonl"
    with open(out, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    vol.commit()
    return {"split": split, "rows": len(out_rows), "samples": samples, "out": out}


@app.local_entrypoint()
def main(split: str = "train", samples: int = 4, max_new: int = 512, batch: int = 4, adapter: str = "", out_name: str = ""):
    print(json.dumps(generate.remote(split, samples, max_new, batch, adapter, out_name), indent=1))
