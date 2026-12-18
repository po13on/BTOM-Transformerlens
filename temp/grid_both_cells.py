#!/usr/bin/env python3
"""方格数据：示例 1 的 output 第一格，同色第一格和正确对应格两边都排。

只看这两格不是同一格的例子。正确对应格是抽出那块方格的左上角。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["QLAST_GPU"] = os.environ.get("QLAST_GPU", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["QLAST_GPU"]
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))

from why_first_output import KNOWN, locate, prompt_of


def pick(rows, n=8):
    groups = {}
    for row in rows:
        groups.setdefault((row["split"], row["winner"]), []).append(row)
    chosen = []
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda item: item["task_id"])
        if len(items) <= n:
            chosen.extend(items)
        else:
            chosen.extend(items[int(i * (len(items) - 1) / (n - 1))] for i in range(n))
    return chosen


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import gpu_mem, log
    from run_scat_targeted_attr import load_model

    log("grid_both_cells start")
    filt = json.loads((ROOT / "temp/src_not_first.json").read_text())
    chosen = pick(filt["rows"], n=8)
    files = {
        split: json.loads((ROOT / f"data/scat_targeted/{split}_challenges.json").read_text())
        for split in ("train", "test")
    }
    log(f"counter {filt['n']} sample {len(chosen)}")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

    early_sum = np.zeros((n_layers, n_heads))
    src_sum = np.zeros((n_layers, n_heads))
    early_wins = np.zeros((n_layers, n_heads))
    src_wins = np.zeros((n_layers, n_heads))
    n = 0

    for item in chosen:
        ex = files[item["split"]][item["task_id"]]["train"][0]
        sample = locate(tokenizer, prompt_of(tokenizer, ck, ex), ex)
        if sample is None or sample["src_is_first"] or "ABC"[sample["win_k"]] != item["winner"]:
            log(f"skip {item['task_id']}")
            continue
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
        bos = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        q = sample["ans"] + bos
        groups = [[t + bos for t in g] for g in sample["groups"]]
        win = sample["win_k"]
        early_tok = groups[win][sample["first_win"]]
        src_tok = groups[win][sample["src"]]
        if early_tok == src_tok:
            log(f"skip {item['task_id']} same token")
            del tokens
            continue
        bucket = {}

        def keep(layer, bucket=bucket, q=q, early_tok=early_tok, src_tok=src_tok):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                row = pat[:, q]
                bucket[layer] = torch.stack([row[:, early_tok], row[:, src_tok]]).detach().float().cpu().numpy()
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
        del tokens
        torch.cuda.empty_cache()
        for layer in range(n_layers):
            early, src = bucket[layer]
            early_sum[layer] += early
            src_sum[layer] += src
            early_wins[layer] += early > src
            src_wins[layer] += src > early
        n += 1
        if n % 8 == 0:
            log(f"done {n}")

    early_mean = early_sum / max(n, 1)
    src_mean = src_sum / max(n, 1)
    early_rate = early_wins / max(n, 1)
    src_rate = src_wins / max(n, 1)
    prefer_early = (early_mean >= 0.15) & (early_mean > src_mean) & (early_rate >= 0.50)
    prefer_src = (src_mean >= 0.15) & (src_mean > early_mean) & (src_rate >= 0.50)

    def tops(mask, left, right, rate, limit=12):
        score = np.where(mask, left - right, 0)
        order = np.argsort(score.reshape(-1))[::-1]
        out = []
        for idx in order:
            if score.reshape(-1)[int(idx)] <= 0:
                break
            layer, head = divmod(int(idx), n_heads)
            out.append((layer, head, float(left[layer, head]), float(right[layer, head]), float(rate[layer, head])))
            if len(out) >= limit:
                break
        return out

    early_set = {(layer, head) for layer in range(n_layers) for head in range(n_heads) if prefer_early[layer, head]}
    src_set = {(layer, head) for layer in range(n_layers) for head in range(n_heads) if prefer_src[layer, head]}
    lines = [
        f"样本 {n} 条。同色第一格和正确对应格不是同一格。",
        f"更看同色第一格的头：{len(early_set)} 个。更看正确对应格的头：{len(src_set)} 个。",
        "",
        "更看同色第一格（同色第一格 / 正确对应格，同色更高的比例）：",
    ]
    for layer, head, a, b, rate in tops(prefer_early, early_mean, src_mean, early_rate):
        lines.append(f"  ({layer},{head}) {a:.3f} / {b:.3f}，同色更高 {rate:.2f}")
    lines.append("")
    lines.append("更看正确对应格（正确对应格 / 同色第一格，对应格更高的比例）：")
    for layer, head, a, b, rate in tops(prefer_src, src_mean, early_mean, src_rate):
        lines.append(f"  ({layer},{head}) {a:.3f} / {b:.3f}，对应格更高 {rate:.2f}")
    lines.append("")
    lines.append("move-to-match 上原来那 12 个头：")
    for layer, head in KNOWN:
        if (layer, head) in early_set:
            side = "同色第一格"
        elif (layer, head) in src_set:
            side = "正确对应格"
        else:
            side = "两边都没过线"
        lines.append(
            f"  ({layer},{head}) 同色 {early_mean[layer, head]:.3f} / 对应 {src_mean[layer, head]:.3f}，"
            f"同色更高 {early_rate[layer, head]:.2f}，对应更高 {src_rate[layer, head]:.2f}，{side}"
        )
    text = "\n".join(lines)
    print(text, flush=True)
    (ROOT / "temp/grid_both_cells_report.md").write_text(text + "\n", encoding="utf-8")
    log("DONE")


if __name__ == "__main__":
    main()
