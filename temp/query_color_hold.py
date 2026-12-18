#!/usr/bin/env python3
"""把示例 1 上均匀看同色格的头固定住，再看示例 2、示例 3 和测试 query。

选头与 query_color_norm 相同：示例 1 全部 query 格上，同色总和 ≥ 0.15 且高于异色总和。
正确候选不参与选头。份额 = 该格注意力 / 三张候选里同色格注意力之和。
均匀基线 = 正确候选里的同色格数 / 同色格总数。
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
STRONG = 0.15
CORE = [
    "move_to_match_0000", "move_to_match_0001", "move_to_match_0009", "move_to_match_0011",
    "move_to_match_0014", "move_to_match_0018", "move_to_match_0022", "move_to_match_0024",
    "move_to_match_0027", "move_to_match_0028", "move_to_match_0050", "move_to_match_0051",
    "move_to_match_0053", "move_to_match_0055", "move_to_match_0058",
]


def pick_winner(cands, gold):
    from export_mtm_csv import find_output_subgrid

    for name, cand in zip("ABC", cands):
        if len(find_output_subgrid(cand, gold)) == 1:
            return name
    for name, cand in zip("ABC", cands):
        if find_output_subgrid(cand, gold):
            return name
    return None


def nine(tokenizer, prompt, abs0, section, name):
    from export_mtm_csv import _cand_cell_tok

    out = []
    for index in range(9):
        tok = _cand_cell_tok(tokenizer, prompt, abs0, section, name, index // 3, index % 3)
        if tok is None:
            return None
        out.append(int(tok))
    return out


def locate_query(tokenizer, prompt, ex, which):
    from export_mtm_csv import (
        _DIGIT_RE,
        _char_to_tok,
        _query_output_char_spans,
        _section_starts,
        split_canvas,
    )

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
    name = pick_winner(cands, ex["output"]) if cands is not None else None
    if name is None or not query:
        return None
    qspan, _ospan = _query_output_char_spans(section, a)
    if not qspan:
        return None
    flat = [int(v) for row in query for v in row]
    digits = list(_DIGIT_RE.finditer(prompt[qspan[0]:qspan[1]]))
    if len(digits) != len(flat):
        return None
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    slots = []
    for cand_name, grid in zip("ABC", cands):
        toks = nine(tokenizer, prompt, a, section, cand_name)
        if toks is None:
            return None
        for index, tok in enumerate(toks):
            digit = int(grid[index // 3][index % 3])
            if tokenizer.decode([ids[tok]]).strip() != str(digit):
                return None
            slots.append((int(tok), digit, cand_name == name, index))
    cells = []
    for i, match in enumerate(digits):
        tok = int(_char_to_tok(tokenizer, prompt, qspan[0] + match.start()))
        if tokenizer.decode([ids[tok]]).strip() != str(flat[i]):
            return None
        if any(slot[0] >= tok for slot in slots):
            return None
        same = [j for j, slot in enumerate(slots) if slot[1] == flat[i]]
        if len(same) < 2:
            return None
        win = [k for k, j in enumerate(same) if slots[j][2]]
        if len(win) < 1 or len(win) == len(same):
            return None
        cells.append({
            "q": tok,
            "same": same,
            "win": win,
            "n_same": len(same),
            "n_win": len(win),
            "at": [slots[j][3] for j in same],
        })
    if not cells:
        return None
    return {"slots": [slot[0] for slot in slots], "cells": cells}


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import build_prompt, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    log("query_color_hold start")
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
        prompt = build_prompt(task, tokenizer, ck)
        pieces = [
            (1, task["train"][0]),
            (2, task["train"][1]),
            (3, task["train"][2]),
            ("Test", {"input": task["test"][0]["input"], "output": solutions[tid][0]}),
        ]
        locs = []
        for which, ex in pieces:
            locs.append(locate_query(tokenizer, prompt, ex, which))
        if locs[0] is None or locs[1] is None:
            log(f"skip {tid}")
            continue
        prepared.append({"task_id": tid, "prompt": prompt, "locs": locs})
        brief = "/".join("—" if loc is None else str(len(loc["cells"])) for loc in locs)
        log(f"keep {len(prepared)} {tid} q={brief}")
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    bins = 4
    keys = ("color", "diff", "p_win", "b_win", "h_win", "mx", "one")
    n_ex = 4
    acc = {key: np.zeros((n_ex, bins, n_total)) for key in keys}
    cnt = {key: np.zeros((n_ex, bins, n_total)) for key in keys}

    for si, sample in enumerate(prepared):
        prompt = sample["prompt"]
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        metas = []
        for ex_i, loc in enumerate(sample["locs"]):
            if loc is None:
                continue
            cand = [tok + shift for tok in loc["slots"]]
            n_q = len(loc["cells"])
            for i, cell in enumerate(loc["cells"]):
                which = [3, 0] if i == 0 else [3, 1] if i == n_q - 1 else [3]
                if n_q == 3 and i == 1:
                    which.append(2)
                metas.append((ex_i, cell["q"] + shift, cell, which, cand))

        def hook_fn(pattern, hook, metas=metas):
            layer = int(hook.name.split(".")[1])
            pat = pattern[0] if pattern.dim() == 4 else pattern
            sl = slice(layer * n_heads, (layer + 1) * n_heads)
            for ex_i, q, cell, which, cand in metas:
                scores = pat[:, q, cand]
                picked = scores[:, cell["same"]]
                color = picked.sum(dim=-1)
                others = [j for j in range(27) if j not in set(cell["same"])]
                diff = scores[:, others].sum(dim=-1) if others else torch.zeros_like(color)
                share = (picked / color.clamp_min(1e-8)[:, None]).detach().float().cpu().numpy()
                use = (color > 1e-5).detach().float().cpu().numpy()
                color_np = color.detach().float().cpu().numpy()
                diff_np = diff.detach().float().cpu().numpy()
                p_win = share[:, cell["win"]].sum(axis=1)
                h_win = np.isin(share.argmax(axis=1), cell["win"]).astype(np.float64)
                mx = share.max(axis=1)
                one = np.full(n_heads, 1.0 / cell["n_same"])
                base = cell["n_win"] / cell["n_same"]
                for bin_id in which:
                    acc["color"][ex_i, bin_id, sl] += color_np
                    acc["diff"][ex_i, bin_id, sl] += diff_np
                    acc["p_win"][ex_i, bin_id, sl] += p_win * use
                    acc["b_win"][ex_i, bin_id, sl] += base * use
                    acc["h_win"][ex_i, bin_id, sl] += h_win * use
                    acc["mx"][ex_i, bin_id, sl] += mx * use
                    acc["one"][ex_i, bin_id, sl] += one * use
                    for key in keys:
                        cnt[key][ex_i, bin_id, sl] += use if key not in ("color", "diff") else 1.0
            return pattern

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(name, hook_fn) for name in names])
        del tokens
        log(f"scan {si + 1}/{len(prepared)} {sample['task_id']}")

    def mean(ex_i, bin_id, key):
        out = np.full(n_total, np.nan)
        used = cnt[key][ex_i, bin_id] > 0
        out[used] = acc[key][ex_i, bin_id, used] / cnt[key][ex_i, bin_id, used]
        return out

    color = mean(0, 3, "color")
    diff = mean(0, 3, "diff")
    specialists = np.flatnonzero(np.isfinite(color) & (color >= STRONG) & (color > diff))
    order = specialists[np.argsort(-(mean(1, 3, "p_win") - mean(1, 3, "b_win"))[specialists])]

    def fmt(value, digits=3):
        return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"

    def group(ids, ex_i, bin_id, key):
        values = mean(ex_i, bin_id, key)[list(ids)]
        values = values[np.isfinite(values)]
        return None if len(values) == 0 else float(values.mean())

    labels = ("首格", "末格", "中间格", "全部 query 格")
    lines = [
        "# 示例 1 的同色头在示例 3 和测试 query 上",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：示例1和示例2都定位到的 {len(prepared)} 题。头只在示例 1 上选出。",
        f"- 示例3定位到 {sum(s['locs'][2] is not None for s in prepared)} 题，测试 query 定位到 {sum(s['locs'][3] is not None for s in prepared)} 题。",
        "- 正确候选份额的基线 = 正确候选里的同色格数 / 同色格总数。",
        "- 最热一格 = 同色格里注意力最高的那一格占同色注意力的比例。均匀时它接近 1/同色格数。",
        f"- 示例 1 同色头 {len(order)} 颗。",
        "",
        "| 位置 | 示例 | 同色总和 | 正确候选份额 | 基线 | 差额 | 最高点在正确候选 | 最热一格 | 1/同色格数 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bin_id, label in enumerate(labels):
        for ex_i, ex_name in ((0, "示例1"), (1, "示例2"), (2, "示例3"), (3, "测试")):
            p = group(order, ex_i, bin_id, "p_win")
            b = group(order, ex_i, bin_id, "b_win")
            gap = None if p is None or b is None else p - b
            lines.append(
                f"| {label} | {ex_name} | {fmt(group(order, ex_i, bin_id, 'color'))} | {fmt(p)} | {fmt(b)} | {fmt(gap)} | "
                f"{fmt(group(order, ex_i, bin_id, 'h_win'), 2)} | {fmt(group(order, ex_i, bin_id, 'mx'))} | "
                f"{fmt(group(order, ex_i, bin_id, 'one'))} |"
            )
    gaps = [mean(ex_i, 3, "p_win") - mean(ex_i, 3, "b_win") for ex_i in range(4)]
    lines += [
        "",
        f"- 示例1差额不到 0.05、示例3差额达到 0.05 的有 {int(((gaps[2][order] >= 0.05) & (gaps[0][order] < 0.05)).sum())} 颗。",
        f"- 示例1差额不到 0.05、测试差额达到 0.05 的有 {int(((gaps[3][order] >= 0.05) & (gaps[0][order] < 0.05)).sum())} 颗。",
        "",
        "## 测试 query 上离开基线最多的头",
        "",
        "这些头都属于示例 1 的同色头。差额 = 正确候选份额 − 基线。",
        "",
        "| 头 | 示例1差额 | 示例2差额 | 示例3差额 | 测试差额 | 测试份额/基线 | 测试同色 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    by_test = order[np.argsort(-gaps[3][order])]
    for i in by_test[:15]:
        layer, head = divmod(int(i), n_heads)
        lines.append(
            f"| ({layer},{head}) | {fmt(gaps[0][i])} | {fmt(gaps[1][i])} | {fmt(gaps[2][i])} | {fmt(gaps[3][i])} | "
            f"{fmt(mean(3, 3, 'p_win')[i])}/{fmt(mean(3, 3, 'b_win')[i])} | {fmt(mean(3, 3, 'color')[i])} |"
        )
    text = "\n".join(lines) + "\n"
    (TEMP / "query_color_hold_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    log(f"specialists {len(order)}")
    log("DONE")


if __name__ == "__main__":
    main()
