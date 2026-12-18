#!/usr/bin/env python3
"""方格数据示例 1：output 每一格看同色第一格，还是看自己的正确对应格。

只比这两格不是同一格的情况。output 固定为 2×2，四格按从左到右、从上到下。
提示保留整块 output，不再截在第一格。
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


def flat(grid):
    return [int(v) for row in grid for v in row]


def geometry(ex):
    from export_mtm_csv import find_output_subgrid, split_canvas

    cands, query = split_canvas(ex["input"])
    if not cands or not query or not ex.get("output"):
        return None
    if len(ex["output"]) != 2 or len(ex["output"][0]) != 2:
        return None
    hits = []
    for name, grid in zip("ABC", cands):
        for origin in find_output_subgrid(grid, ex["output"]):
            hits.append((name, origin, grid))
    if len(hits) != 1:
        return None
    name, origin, grid = hits[0]
    values = flat(grid)
    out = flat(ex["output"])
    cells = []
    r0, c0 = origin
    for k, digit in enumerate(out):
        orow, ocol = divmod(k, 2)
        src = (r0 + orow) * 3 + (c0 + ocol)
        if values[src] != digit:
            return None
        early = next(i for i, value in enumerate(values) if value == digit)
        cells.append({"src": src, "early": early, "digit": digit, "same": early == src})
    return {"winner": name, "cells": cells}


def pick(pool, n=8):
    groups = {}
    for item in pool:
        groups.setdefault((item["split"], item["winner"]), []).append(item)
    chosen = []
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda item: item["task_id"])
        if len(items) <= n:
            chosen.extend(items)
        else:
            chosen.extend(items[int(i * (len(items) - 1) / (n - 1))] for i in range(n))
    return chosen


def locate_full(tokenizer, prompt, ex, info):
    from export_mtm_csv import _DIGIT_RE, _cand_cell_tok, _char_to_tok, _query_output_char_spans, _section_starts

    starts = _section_starts(prompt)
    a = starts.get(1, -1)
    if a < 0:
        return None
    section = prompt[a:]
    _qspan, ospan = _query_output_char_spans(section, a)
    if not ospan:
        return None
    groups = []
    for name in "ABC":
        toks = []
        for index in range(9):
            tok = _cand_cell_tok(tokenizer, prompt, a, section, name, index // 3, index % 3)
            if tok is None:
                return None
            toks.append(int(tok))
        groups.append(toks)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    digits = list(_DIGIT_RE.finditer(prompt[ospan[0]:ospan[1]]))
    if len(digits) != 4:
        return None
    ans = []
    for k, match in enumerate(digits):
        tok = int(_char_to_tok(tokenizer, prompt, ospan[0] + match.start()))
        if tokenizer.decode([ids[tok]]).strip() != str(info["cells"][k]["digit"]):
            return None
        ans.append(tok)
    return {"prompt": prompt, "groups": groups, "ans": ans, "win": "ABC".index(info["winner"])}


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import gpu_mem, log
    from run_scat_targeted_attr import load_model
    from why_first_output import prompt_of

    log("grid_each_cell start")
    files = {
        split: json.loads((ROOT / f"data/scat_targeted/{split}_challenges.json").read_text())
        for split in ("train", "test")
    }
    pool = []
    for split, data in files.items():
        for tid, task in data.items():
            info = geometry(task["train"][0])
            if info is None:
                continue
            pool.append({"split": split, "task_id": tid, **info})
    chosen = pick(pool, n=8)
    log(f"2x2 {len(pool)} sample {len(chosen)}")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

    n_pos = 4
    early_sum = np.zeros((n_pos, n_layers, n_heads))
    src_sum = np.zeros((n_pos, n_layers, n_heads))
    early_wins = np.zeros((n_pos, n_layers, n_heads))
    src_wins = np.zeros((n_pos, n_layers, n_heads))
    n_diff = np.zeros(n_pos, dtype=int)
    n_same = np.zeros(n_pos, dtype=int)
    n = 0

    for item in chosen:
        ex = files[item["split"]][item["task_id"]]["train"][0]
        sample = locate_full(tokenizer, prompt_of(tokenizer, ck, ex), ex, item)
        if sample is None:
            log(f"skip {item['task_id']}")
            continue
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
        bos = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        groups = [[t + bos for t in g] for g in sample["groups"]]
        win = sample["win"]
        queries = [tok + bos for tok in sample["ans"]]
        targets = []
        for cell in item["cells"]:
            targets.append((groups[win][cell["early"]], groups[win][cell["src"]], cell["same"]))
        bucket = {}

        def keep(layer, bucket=bucket, queries=queries, targets=targets):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                device = pat.device
                rows = pat.index_select(1, torch.tensor(queries, device=device))
                early_idx = torch.tensor([item[0] for item in targets], device=device)
                src_idx = torch.tensor([item[1] for item in targets], device=device)
                early = rows.gather(-1, early_idx.view(1, -1, 1).expand(rows.shape[0], -1, 1)).squeeze(-1)
                src = rows.gather(-1, src_idx.view(1, -1, 1).expand(rows.shape[0], -1, 1)).squeeze(-1)
                bucket[layer] = torch.stack([early, src]).detach().float().cpu().numpy()
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
        del tokens
        torch.cuda.empty_cache()
        for k, (_early_tok, _src_tok, same) in enumerate(targets):
            if same:
                n_same[k] += 1
                continue
            n_diff[k] += 1
            for layer in range(n_layers):
                early = bucket[layer][0, :, k]
                src = bucket[layer][1, :, k]
                early_sum[k, layer] += early
                src_sum[k, layer] += src
                early_wins[k, layer] += early > src
                src_wins[k, layer] += src > early
        n += 1
        if n % 8 == 0:
            log(f"done {n}")

    def tops(mask, left, right, rate, limit=8):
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

    lines = [f"样本 {n} 条 2×2。下面每个 output 格只统计同色第一格和正确对应格不是同一格的例子。", ""]
    watch = ((45, 11), (45, 8), (45, 14), (41, 44), (52, 51))
    for k in range(n_pos):
        denom = max(int(n_diff[k]), 1)
        early_mean = early_sum[k] / denom
        src_mean = src_sum[k] / denom
        early_rate = early_wins[k] / denom
        src_rate = src_wins[k] / denom
        prefer_early = (early_mean >= 0.15) & (early_mean > src_mean) & (early_rate >= 0.50)
        prefer_src = (src_mean >= 0.15) & (src_mean > early_mean) & (src_rate >= 0.50)
        n_early = int(prefer_early.sum())
        n_src = int(prefer_src.sum())
        lines.append(
            f"output 第 {k+1} 格：同色第一格就是对应格 {int(n_same[k])}/{n}，"
            f"不是同一格 {int(n_diff[k])}/{n}。更看同色 {n_early} 个头，更看对应格 {n_src} 个头。"
        )
        lines.append("  更看同色第一格：")
        for layer, head, a, b, rate in tops(prefer_early, early_mean, src_mean, early_rate):
            lines.append(f"    ({layer},{head}) {a:.3f} / {b:.3f}，同色更高 {rate:.2f}")
        if n_early == 0:
            lines.append("    没有")
        lines.append("  更看正确对应格：")
        for layer, head, a, b, rate in tops(prefer_src, src_mean, early_mean, src_rate):
            lines.append(f"    ({layer},{head}) {a:.3f} / {b:.3f}，对应格更高 {rate:.2f}")
        if n_src == 0:
            lines.append("    没有")
        bits = []
        for layer, head in watch:
            side = "同色" if prefer_early[layer, head] else ("对应" if prefer_src[layer, head] else "未过线")
            bits.append(
                f"({layer},{head}) 同色 {early_mean[layer, head]:.3f} / 对应 {src_mean[layer, head]:.3f} {side}"
            )
        lines.append("  " + "；".join(bits))
        lines.append("")
    text = "\n".join(lines)
    print(text, flush=True)
    (ROOT / "temp/grid_each_cell_report.md").write_text(text + "\n", encoding="utf-8")
    log("DONE")


if __name__ == "__main__":
    main()
