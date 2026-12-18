#!/usr/bin/env python3
"""Qwen3-8B Hi-ToM last-query attention bar charts for consistency RAG gold.

100 stories x 5 heads = 500 pages. Page index % 5 in {1, 3} gets a wrong claim_pos.
Images contain only the bar chart and a layer/head title.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
CSV = ROOT / "data_uniform" / "Hi_ToM_order_1.csv"
MODEL_DIR = Path("/data0/modelscope/qwen3/models/Qwen/Qwen3-8B")
OUT = ROOT / "consistency_pages"
IMG = OUT / "images"

# Fixed heads, same five for every story. Within Qwen3-8B (36 layers, 32 heads).
HEADS = [(8, 4), (16, 12), (24, 7), (30, 19), (35, 28)]
N_STORIES = 100


def wrong_pos(peak: int, n_keys: int) -> int:
    if n_keys < 2:
        raise SystemExit(f"n_keys={n_keys} cannot place a wrong key index")
    alt = (peak + n_keys // 2) % n_keys
    if alt == peak:
        alt = (peak + 1) % n_keys
    return int(alt)


def save_bar(attn_row, layer: int, head: int, path: Path) -> None:
    n = int(attn_row.shape[0])
    xs = list(range(n))
    fig, ax = plt.subplots(figsize=(12.0, 3.6), dpi=120)
    ax.bar(xs, attn_row.tolist(), width=1.0, color="#4C78A8", linewidth=0)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xlabel("key position")
    ax.set_ylabel("attention")
    ax.set_title(f"L{layer}H{head} last query")
    step = 20 if n > 40 else 5
    ax.set_xticks(list(range(0, n, step)))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CSV)
    if df["prompt"].nunique() < N_STORIES or len(df) < N_STORIES:
        raise SystemExit(f"need {N_STORIES} unique stories, got {len(df)}")
    prompts = df["prompt"].tolist()[:N_STORIES]

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": "cuda:0"},
    )
    model.eval()

    records = []
    for story_i, prompt in enumerate(prompts):
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = ids["input_ids"].to("cuda:0")
        with torch.no_grad():
            out = model(input_ids, output_attentions=True, use_cache=False)
        n_keys = int(input_ids.shape[1])
        for head_slot, (layer, head) in enumerate(HEADS):
            page_i = story_i * len(HEADS) + head_slot
            page_id = f"p{page_i:04d}"
            # attentions[layer]: [batch, n_heads, q, k]
            row = out.attentions[layer][0, head, -1, :].float().cpu()
            if int(row.shape[0]) != n_keys:
                raise SystemExit(f"{page_id} row length {row.shape[0]} != n_keys {n_keys}")
            true_peak = int(torch.argmax(row).item())
            inconsistent = (page_i % 5) in (1, 3)
            claim_pos = wrong_pos(true_peak, n_keys) if inconsistent else true_peak
            image_rel = f"images/{page_id}.png"
            save_bar(row, layer, head, OUT / image_rel)
            records.append(
                {
                    "page_id": page_id,
                    "prompt_index": story_i,
                    "layer": layer,
                    "head": head,
                    "n_keys": n_keys,
                    "true_peak": true_peak,
                    "claim_pos": claim_pos,
                    "inconsistent": inconsistent,
                    "image": image_rel,
                    "conclusion": f"该头在最后一个 query 位置上，注意力最高点位于 key 位置 {claim_pos}。",
                }
            )
        del out
        if (story_i + 1) % 10 == 0:
            torch.cuda.empty_cache()
            print(f"stories {story_i + 1}/{N_STORIES}", flush=True)

    jsonl_path = OUT / "pages.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    bad_ids = [rec["page_id"] for rec in records if rec["inconsistent"]]
    gold = {"k_definition": "last query row argmax", "ids": bad_ids}
    (OUT / "gold_inconsistent_ids.json").write_text(
        json.dumps(gold, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    n_pages = len(records)
    n_bad = len(bad_ids)
    # Guard: do not leave a gold file that fails the contract.
    if n_pages != 500 or n_bad != 200:
        (OUT / "gold_inconsistent_ids.json").unlink(missing_ok=True)
        raise SystemExit(f"pages={n_pages} inconsistent={n_bad}")
    pngs = list(IMG.glob("p*.png"))
    if len(pngs) != 500:
        (OUT / "gold_inconsistent_ids.json").unlink(missing_ok=True)
        raise SystemExit(f"pngs={len(pngs)}")
    print(f"pages={n_pages}")
    print(f"inconsistent={n_bad}")


if __name__ == "__main__":
    main()
