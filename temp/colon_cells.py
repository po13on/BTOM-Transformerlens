#!/usr/bin/env python3
"""冒号这个 token：query 的注意力落在哪一格，正确候选的 9 格里又落在哪一格。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("QLAST_GPU", "1")
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))

from gap_query_read import pick
from why_first_output import locate, prompt_of


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import gpu_mem, log
    from run_scat_targeted_attr import load_model

    log("colon_cells start")
    filt = json.loads((ROOT / "temp/src_not_first.json").read_text())
    chosen = pick(filt["rows"], n=8)
    files = {
        "train": json.loads((ROOT / "data/scat_targeted/train_challenges.json").read_text()),
        "test": json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text()),
    }
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()} sample {len(chosen)}")

    shape = (n_layers, n_heads)
    q_first = np.zeros(shape)
    q_last = np.zeros(shape)
    q_mid = np.zeros(shape)
    q_total = np.zeros(shape)
    q_hit = np.zeros(shape)
    q_arg_first = np.zeros(shape)
    q_arg_last = np.zeros(shape)
    q_arg_mid = np.zeros(shape)
    q_spread = np.zeros(shape)
    w_src = np.zeros(shape)
    w_early = np.zeros(shape)
    w_rest = np.zeros(shape)
    w_nine = np.zeros(shape)
    w_other = np.zeros(shape)
    w_hit = np.zeros(shape)
    w_arg_src = np.zeros(shape)
    w_arg_early = np.zeros(shape)
    w_arg_rest = np.zeros(shape)
    w_pos = np.zeros((n_layers, n_heads, 9))
    n = 0

    for row in chosen:
        ex = files[row["split"]][row["task_id"]]["train"][0]
        sample = locate(tokenizer, prompt_of(tokenizer, ck, ex), ex)
        if sample is None or sample["src_is_first"] or "ABC"[sample["win_k"]] != row["winner"]:
            log(f"skip {row['task_id']}")
            continue
        if sample["src"] == sample["first_win"]:
            log(f"skip {row['task_id']} same cell")
            continue
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
        bos = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        ids = tokenizer.encode(sample["prompt"], add_special_tokens=False)
        colon = sample["ans"] - 1
        if tokenizer.decode([ids[colon]]) != ":\n":
            log(f"skip {row['task_id']} colon={tokenizer.decode([ids[colon]])!r}")
            del tokens
            continue
        qpos = colon + bos
        qtoks = [t + bos for t in sample["qtoks"]]
        groups = [[t + bos for t in g] for g in sample["groups"]]
        win = sample["win_k"]
        src = sample["src"]
        early = sample["first_win"]
        bucket = {}

        def keep(layer, bucket=bucket, qpos=qpos, qtoks=qtoks, groups=groups):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                device = pat.device
                row_attn = pat[:, qpos]
                q = row_attn.index_select(-1, torch.tensor(qtoks, device=device))
                cells = row_attn.index_select(-1, torch.tensor(groups[win], device=device))
                others = []
                for k in range(3):
                    if k == win:
                        continue
                    others.append(row_attn.index_select(-1, torch.tensor(groups[k], device=device)).sum(-1))
                bucket[layer] = {
                    "q": q.detach().float().cpu().numpy(),
                    "cells": cells.detach().float().cpu().numpy(),
                    "other": torch.stack(others).max(dim=0).values.detach().float().cpu().numpy(),
                }
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
        del tokens
        torch.cuda.empty_cache()
        for layer in range(n_layers):
            q = bucket[layer]["q"]
            cells = bucket[layer]["cells"]
            qsum = q.sum(axis=1)
            q_first[layer] += q[:, 0]
            q_last[layer] += q[:, -1]
            if q.shape[1] > 2:
                q_mid[layer] += q[:, 1:-1].sum(axis=1)
            q_total[layer] += qsum
            strong = qsum >= 0.15
            arg = q.argmax(axis=1)
            q_hit[layer] += strong
            q_arg_first[layer] += strong & (arg == 0)
            q_arg_last[layer] += strong & (arg == q.shape[1] - 1)
            q_arg_mid[layer] += strong & (arg != 0) & (arg != q.shape[1] - 1)
            share = np.divide(q.max(axis=1), np.maximum(qsum, 1e-8))
            q_spread[layer] += strong & (share < 0.60)
            nine = cells.sum(axis=1)
            w_src[layer] += cells[:, src]
            w_early[layer] += cells[:, early]
            w_rest[layer] += nine - cells[:, src] - cells[:, early]
            w_nine[layer] += nine
            w_other[layer] += bucket[layer]["other"]
            w_pos[layer] += cells
            picked = (nine >= 0.15) & (nine > bucket[layer]["other"])
            carg = cells.argmax(axis=1)
            w_hit[layer] += picked
            w_arg_src[layer] += picked & (carg == src)
            w_arg_early[layer] += picked & (carg == early)
            w_arg_rest[layer] += picked & (carg != src) & (carg != early)
        n += 1
        if n % 10 == 0:
            log(f"done {n}")

    def tops(score, limit=8):
        order = np.argsort(score.reshape(-1))[::-1][:limit]
        out = []
        for idx in order:
            layer, head = divmod(int(idx), n_heads)
            out.append((layer, head))
        return out

    lines = [f"n={n}", ""]
    lines.append("看 query 最多的头。三列是第一格、最后一格、中间格，斜线后是总注意力。")
    lines.append("达标次数里，最高的一格是首格 / 末格 / 中间格，以及最高格不到六成（算摊开）的次数。")
    for layer, head in tops(q_total, 10):
        total = q_total[layer, head] / n
        if total < 0.15:
            continue
        hit = max(q_hit[layer, head], 1)
        lines.append(
            f"  ({layer},{head}) 首 {q_first[layer, head]/n:.3f} 末 {q_last[layer, head]/n:.3f} "
            f"中 {q_mid[layer, head]/n:.3f} / 总 {total:.3f}；"
            f"达标 {int(q_hit[layer, head])}/{n}，最高格在首/末/中 "
            f"{int(q_arg_first[layer, head])}/{int(q_arg_last[layer, head])}/{int(q_arg_mid[layer, head])}，"
            f"摊开 {int(q_spread[layer, head])}"
        )
    # 达标头合在一起
    mask = (q_total / n >= 0.25)
    if mask.any():
        lines.append(
            f"query 总注意力 ≥ 0.25 的头有 {int(mask.sum())} 个。"
            f"它们平均：首 {q_first[mask].mean()/n:.3f}，末 {q_last[mask].mean()/n:.3f}，"
            f"中 {q_mid[mask].mean()/n:.3f}，总 {(q_total[mask]/n).mean():.3f}。"
        )
        lines.append("")
    lines.append("看正确候选 9 格最多、并且高于另一张候选的头。")
    lines.append("来源格、更早的同色格、其余 7 格之和。达标时最高的那一格是来源 / 更早同色 / 其他。")
    prefer = np.where(w_nine > w_other, w_nine, 0)
    for layer, head in tops(prefer, 10):
        nine = w_nine[layer, head] / n
        if nine < 0.15:
            continue
        lines.append(
            f"  ({layer},{head}) 来源 {w_src[layer, head]/n:.3f} 更早 {w_early[layer, head]/n:.3f} "
            f"其余 {w_rest[layer, head]/n:.3f} / 九格 {nine:.3f}，另一张 {w_other[layer, head]/n:.3f}；"
            f"达标 {int(w_hit[layer, head])}/{n}，最高格是来源/更早/其他 "
            f"{int(w_arg_src[layer, head])}/{int(w_arg_early[layer, head])}/{int(w_arg_rest[layer, head])}"
        )
        pos = w_pos[layer, head] / n
        shown = " ".join(f"{v:.2f}" for v in pos)
        lines.append(f"    九格平均（从左上到右下）{shown}")
    mask = (w_nine / n >= 0.30) & (w_nine > w_other)
    if mask.any():
        lines.append(
            f"九格注意力 ≥ 0.30 且高于另一张的头有 {int(mask.sum())} 个。"
            f"平均来源 {(w_src[mask]/n).mean():.3f}，更早 {(w_early[mask]/n).mean():.3f}，"
            f"其余 {(w_rest[mask]/n).mean():.3f}。"
        )
    text = "\n".join(lines)
    print(text, flush=True)
    (ROOT / "temp/colon_cells_report.md").write_text(text + "\n", encoding="utf-8")
    log("DONE")


if __name__ == "__main__":
    main()
