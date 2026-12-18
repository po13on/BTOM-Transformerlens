#!/usr/bin/env python3
"""找专门看正确候选对应格的头，并比较示例 1、2、3 和测试 query。

对应格：query 首格数字在四个赢家里的共同下标是 F，末格是 K。
选头只用示例 2、示例 3 和测试的平均：对应格 ≥ 0.15，且高于赢家里其余同色格之和，
也高于另外两张候选在同一下标上的注意力之和。示例 1 不参与选头。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("QLAST_GPU", "4")
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))
TEMP = ROOT / "temp"
CORE = [
    "move_to_match_0000", "move_to_match_0001", "move_to_match_0009", "move_to_match_0011",
    "move_to_match_0014", "move_to_match_0018", "move_to_match_0022", "move_to_match_0024",
    "move_to_match_0027", "move_to_match_0028", "move_to_match_0050", "move_to_match_0051",
    "move_to_match_0053", "move_to_match_0055", "move_to_match_0058",
]


def flat(grid):
    return [int(v) for row in grid for v in row]


def unique_winner(cands, gold):
    from export_mtm_csv import find_output_subgrid

    names = [name for name, grid in zip("ABC", cands) if len(find_output_subgrid(grid, gold)) == 1]
    return names[0] if len(names) == 1 else None


def nines(tokenizer, prompt, abs0, section):
    from export_mtm_csv import _cand_cell_tok

    out = []
    for name in "ABC":
        cells = []
        for index in range(9):
            tok = _cand_cell_tok(tokenizer, prompt, abs0, section, name, index // 3, index % 3)
            if tok is None:
                return None
            cells.append(int(tok))
        out.append(cells)
    return out


def locate_one(tokenizer, prompt, ex, which, ids):
    from export_mtm_csv import _first_last_digit_tok, _query_output_char_spans, _section_starts, split_canvas

    starts = _section_starts(prompt)
    if which == "Test":
        a = starts.get("Test", -1)
        b = prompt.find("\nOutput:", a) if a >= 0 else -1
    else:
        a = starts.get(which, -1)
        nxt = {1: 2, 2: 3, 3: "Test"}[which]
        b = starts.get(nxt, -1)
    if a < 0 or b <= a:
        return None
    section = prompt[a:b]
    cands, query = split_canvas(ex["input"])
    winner = unique_winner(cands, ex["output"]) if cands is not None else None
    if winner is None or not query:
        return None
    qspan, _ospan = _query_output_char_spans(section, a)
    cells = nines(tokenizer, prompt, a, section)
    if not qspan or cells is None:
        return None
    qfirst, qlast = _first_last_digit_tok(tokenizer, prompt, qspan[0], qspan[1])
    if qfirst is None or any(tok >= qfirst for group in cells for tok in group):
        return None
    query_flat = flat(query)
    grids = [flat(grid) for grid in cands]
    win_i = "ABC".index(winner)
    if tokenizer.decode([ids[qfirst]]).strip() != str(query_flat[0]):
        return None
    if tokenizer.decode([ids[qlast]]).strip() != str(query_flat[-1]):
        return None
    for group, grid in zip(cells, grids):
        for tok, digit in zip(group, grid):
            if tokenizer.decode([ids[tok]]).strip() != str(digit):
                return None
    return {
        "q": (int(qfirst), int(qlast)),
        "cells": cells,
        "grids": grids,
        "win": win_i,
        "digits": (query_flat[0], query_flat[-1]),
    }


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import build_prompt, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    log("query_cell_heads start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    n_total = n_layers * n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    prepared = []
    for tid in CORE:
        task = json.loads(json.dumps(challenges[tid]))
        gold = solutions[tid][0]
        prompt = build_prompt(task, tokenizer, ck)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        pieces = [
            (task["train"][0], 1),
            (task["train"][1], 2),
            (task["train"][2], 3),
            ({"input": task["test"][0]["input"], "output": gold}, "Test"),
        ]
        locs = []
        ok = True
        for ex, which in pieces:
            loc = locate_one(tokenizer, prompt, ex, which, ids)
            if loc is None:
                ok = False
                break
            locs.append(loc)
        if not ok:
            log(f"skip {tid}")
            continue
        shared = []
        for pos in (0, 1):
            sets = []
            for loc in locs:
                digit = loc["digits"][pos]
                sets.append({i for i, val in enumerate(loc["grids"][loc["win"]]) if val == digit})
            inter = set.intersection(*sets)
            if len(inter) != 1:
                ok = False
                break
            shared.append(inter.pop())
        if not ok:
            log(f"skip shared {tid}")
            continue
        prepared.append({"task_id": tid, "prompt": prompt, "locs": locs, "fk": shared})
        log(f"keep {len(prepared)} {tid} F={shared[0]} K={shared[1]}")
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    # ex, pos(0首 1末), metric
    metrics = ("hit", "other", "loser", "color", "argmax")
    acc = {key: np.zeros((4, 2, n_total)) for key in metrics}
    cnt = np.zeros((4, 2))

    for si, sample in enumerate(prepared):
        prompt = sample["prompt"]
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        sites = []
        for ex_i, loc in enumerate(sample["locs"]):
            cells = [[tok + shift for tok in group] for group in loc["cells"]]
            for pos, index in enumerate(sample["fk"]):
                digit = loc["digits"][pos]
                hit = cells[loc["win"]][index]
                other = [
                    cells[loc["win"]][j]
                    for j, val in enumerate(loc["grids"][loc["win"]])
                    if val == digit and j != index
                ]
                loser = [cells[name][index] for name in range(3) if name != loc["win"]]
                color = [tok for name in range(3) for tok, val in zip(cells[name], loc["grids"][name]) if val == digit]
                twenty = [tok for group in cells for tok in group]
                sites.append((ex_i, pos, loc["q"][pos] + shift, hit, other, loser, color, twenty))
                cnt[ex_i, pos] += 1

        def hook_fn(pattern, hook, sites=sites):
            layer = int(hook.name.split(".")[1])
            pat = pattern[0] if pattern.dim() == 4 else pattern
            sl = slice(layer * n_heads, (layer + 1) * n_heads)
            for ex_i, pos, q, hit, other, loser, color, twenty in sites:
                row = pat[:, q, :].detach().float().cpu().numpy()
                acc["hit"][ex_i, pos, sl] += row[:, hit]
                acc["other"][ex_i, pos, sl] += row[:, other].sum(axis=1) if other else 0
                acc["loser"][ex_i, pos, sl] += row[:, loser].sum(axis=1)
                acc["color"][ex_i, pos, sl] += row[:, color].sum(axis=1)
                acc["argmax"][ex_i, pos, sl] += (row[:, twenty].argmax(axis=1) == twenty.index(hit)).astype(np.float64)
            return pattern

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(name, hook_fn) for name in names])
        del tokens
        log(f"scan {si + 1}/{len(prepared)} {sample['task_id']}")

    def mean(ex_i, pos, key):
        return acc[key][ex_i, pos] / cnt[ex_i, pos]

    def select(pos):
        hit = np.mean([mean(ex_i, pos, "hit") for ex_i in (1, 2, 3)], axis=0)
        other = np.mean([mean(ex_i, pos, "other") for ex_i in (1, 2, 3)], axis=0)
        loser = np.mean([mean(ex_i, pos, "loser") for ex_i in (1, 2, 3)], axis=0)
        keep = np.flatnonzero((hit >= 0.15) & (hit > other) & (hit > loser))
        return keep[np.argsort(-hit[keep])] if len(keep) else keep

    def fmt(value, digits=3):
        return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"

    def group(ids, ex_i, pos, key):
        if len(ids) == 0:
            return None
        return float(mean(ex_i, pos, key)[list(ids)].mean())

    lines = [
        "# 专门看正确候选对应格的头",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{len(prepared)} 题。F、K 在四个赢家里都唯一。",
        "- 选头：示例 2、示例 3、测试三者平均，对应格 ≥ 0.15，并且高于赢家其余同色格之和，也高于另外两张候选的同一下标之和。",
        "- 示例 1 不参与选头。最高点 = 27 格里最高的一格正好是对应格的比例。",
        "",
    ]
    ex_names = ("示例1", "示例2", "示例3", "测试")
    for pos, title in ((0, "首格，对应下标 F"), (1, "末格，对应下标 K")):
        ids = select(pos)
        lines += [
            f"## {title}",
            "",
            f"选出 {len(ids)} 颗。",
            "",
            "| 示例 | 对应格 | 赢家其余同色 | 其他候选同一下标 | 同色总和 | 对应格占同色 | 最高点是对应格 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for ex_i, name in enumerate(ex_names):
            hit = group(ids, ex_i, pos, "hit")
            color = group(ids, ex_i, pos, "color")
            share = None if hit is None or color is None or color < 1e-6 else hit / color
            lines.append(
                f"| {name} | {fmt(hit)} | {fmt(group(ids, ex_i, pos, 'other'))} | "
                f"{fmt(group(ids, ex_i, pos, 'loser'))} | {fmt(color)} | {fmt(share)} | "
                f"{fmt(group(ids, ex_i, pos, 'argmax'), 2)} |"
            )
        lines += [
            "",
            "| 头 | 示例1 | 示例2 | 示例3 | 测试 | 测试其余同色 | 测试其他候选同一下标 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for i in ids[:12]:
            layer, head = divmod(int(i), n_heads)
            lines.append(
                f"| ({layer},{head}) | {fmt(mean(0, pos, 'hit')[i])} | {fmt(mean(1, pos, 'hit')[i])} | "
                f"{fmt(mean(2, pos, 'hit')[i])} | {fmt(mean(3, pos, 'hit')[i])} | "
                f"{fmt(mean(3, pos, 'other')[i])} | {fmt(mean(3, pos, 'loser')[i])} |"
            )
        lines.append("")
    text = "\n".join(lines) + "\n"
    (TEMP / "query_cell_heads_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
