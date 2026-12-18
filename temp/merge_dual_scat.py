#!/usr/bin/env python3
"""把 dual_scat LoRA 在 CPU 上折进 fp16 基座，供之后 4bit + TransformerLens 归因。"""
from __future__ import annotations

import gc
from pathlib import Path

OUT = Path("/data0/hushengchun/qwen3-32b-lora-dual_scat-merged-fp16")
MODEL = "/data0/modelscope/qwen3/models/Qwen/Qwen3-32B"
ADAPTER = "/data0/hushengchun/qwen3-32b-lora-dual_scat/adapter"


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if (OUT / "config.json").exists() and any(OUT.glob("*.safetensors")):
        print(f"reuse {OUT}", flush=True)
        return
    print("load tokenizer", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=True, use_fast=False)
    print("load base fp16 cpu", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL,
        torch_dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    print("load adapter", flush=True)
    peft_model = PeftModel.from_pretrained(base, ADAPTER)
    print("merge", flush=True)
    merged = peft_model.merge_and_unload()
    del base, peft_model
    gc.collect()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"save {OUT}", flush=True)
    merged.save_pretrained(str(OUT), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(OUT))
    print("MERGE DONE", flush=True)


if __name__ == "__main__":
    main()
