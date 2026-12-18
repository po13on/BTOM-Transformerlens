#!/usr/bin/env python3
"""散点题 0000：示例 1、示例 2 上四处注意力，对照方格的早期行为。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("DUAL_GPU", "2")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["DUAL_GPU"]
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))


def locate_all(tokenizer, prompt):
    from export_mtm_csv import (
        _DIGIT_RE,
        _cand_cell_tok,
        _char_to_tok,
        _query_output_char_spans,
        _section_starts,
    )

    starts = _section_starts(prompt)
    test_at = starts["Test"]
    bounds = {1: (starts[1], starts[2]), 2: (starts[2], starts[3]), 3: (starts[3], test_at)}
    out = {}
    for ex, (a, b) in bounds.items():
        section = prompt[a:b]
        cells = {}
        for name in "ABC":
            toks = []
            for index in range(9):
                tok = _cand_cell_tok(tokenizer, prompt, a, section, name, index // 3, index % 3)
                if tok is None:
                    raise SystemExit(f"missing cell ex{ex} {name} {index}")
                toks.append(int(tok))
            cells[name] = toks
        qspan, ospan = _query_output_char_spans(section, a)
        q_digits = [
            _char_to_tok(tokenizer, prompt, qspan[0] + m.start())
            for m in _DIGIT_RE.finditer(prompt[qspan[0]:qspan[1]])
        ]
        o_digits = [
            _char_to_tok(tokenizer, prompt, ospan[0] + m.start())
            for m in _DIGIT_RE.finditer(prompt[ospan[0]:ospan[1]])
        ]
        out[ex] = {"cells": cells, "qlast": int(q_digits[-1]), "out": [int(t) for t in o_digits]}
    return out


def shift_of(model, tokenizer, prompt):
    n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
    tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
    seq_len = int(tokens.shape[1])
    shift = 1 if seq_len == n_encode + 1 else 0
    return tokens, shift, seq_len


def main():
    import numpy as np
    import torch

    from dual_scat_attr import load_dual
    from run_followup import gpu_mem, log

    log(f"dual_ex1_check gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} {gpu_mem()}")
    model, tokenizer = load_dual()
    row = json.loads((ROOT / "temp/dual_scat_adapted.jsonl").read_text().splitlines()[0])
    assert row["task_id"] == "move_to_match_0000"
    loc = locate_all(tokenizer, row["prompt"])
    tokens, shift, seq_len = shift_of(model, tokenizer, row["prompt"])
    ids = tokens[0].tolist()

    def dec(tok):
        return tokenizer.convert_ids_to_tokens(int(ids[tok + shift])).replace("Ġ", " ").replace("Ċ", "\\n")

    def at(tok):
        return tok + shift

    # 格子上的数字，用来找同色格。
    challenges = json.loads((ROOT / "data/dual_scat/test_challenges.json").read_text())
    task = challenges["move_to_match_0000"]
    from export_mtm_csv import split_canvas

    values = {}
    for ex_i, ex in enumerate(task["train"][:2], start=1):
        cands, _query = split_canvas(ex["input"])
        values[ex_i] = {name: [int(v) for rowv in grid for v in rowv] for name, grid in zip("ABC", cands)}

    log("token check")
    for ex in (1, 2):
        log(f"  ex{ex} qlast {dec(loc[ex]['qlast'])} out0 {dec(loc[ex]['out'][0])} colon {dec(loc[ex]['out'][0] - 1)}")
        for name in "ABC":
            shown = " ".join(dec(t) for t in loc[ex]["cells"][name])
            log(f"    {name} {shown}")

    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(model.cfg.n_layers)]
    with torch.no_grad():
        cache = model.run_with_cache(tokens, names_filter=names)[1]

    n_heads = model.cfg.n_heads
    flat = {}

    def row_at(q_tok):
        parts = []
        for layer in range(model.cfg.n_layers):
            pat = cache[names[layer]]
            if pat.dim() == 4:
                pat = pat[0]
            parts.append(pat[:, at(q_tok), :].detach().float().cpu().numpy())
        return np.concatenate(parts, axis=0)

    def pack(scores):
        order = np.argsort(-scores)
        rows = []
        for j in order[:8]:
            layer, head = divmod(int(j), n_heads)
            rows.append({"layer": layer, "head": head, "score": float(scores[j])})
        return rows

    # 1. 示例 1 query 末格 → 三张候选里的同色格
    color = values[1]["C"][int(row["k"]) - 1]
    # k 是 1-based 的 query 末下标。同色按 query 末格的数字，不假定它等于 K 上的数字。
    q_last_digit = int(dec(loc[1]["qlast"]).strip())
    same = []
    for name in "ABC":
        for index, value in enumerate(values[1][name]):
            if value == q_last_digit:
                same.append({"name": name, "index": index, "tok": loc[1]["cells"][name][index], "winner": name == row["winners"][0]})
    q1 = row_at(loc[1]["qlast"])
    same_toks = [at(item["tok"]) for item in same]
    same_mat = q1[:, same_toks]
    same_sum = same_mat.sum(axis=1)
    n_same = len(same)
    equal = 1.0 / n_same
    shares = same_mat / np.clip(same_sum[:, None], 1e-8, None)
    peak = shares.max(axis=1)
    # 1 = 完全均匀，0 = 全部压在一格
    flatness = 1.0 - (peak - equal) / (1.0 - equal)
    by_name = {}
    for name in "ABC":
        cols = [i for i, item in enumerate(same) if item["name"] == name]
        by_name[name] = same_mat[:, cols].sum(axis=1)
    uniform = (same_sum >= 0.30) & (peak <= 0.20)
    log(f"ex1 qlast digit {q_last_digit} same-color cells {n_same}")
    for item in same:
        log(f"  {item['name']}[{item['index']}] winner={item['winner']}")

    # 2. 示例 1 冒号、Output 第一格 → 三张候选各 9 格
    groups = {name: [at(t) for t in loc[1]["cells"][name]] for name in "ABC"}
    winner = row["winners"][0]

    def grid_pref(q_tok):
        vec = row_at(q_tok)
        mass = {name: vec[:, toks].sum(axis=1) for name, toks in groups.items()}
        others = [mass[name] for name in "ABC" if name != winner]
        margin = mass[winner] - np.maximum.reduce(others)
        return mass, margin

    colon_tok = loc[1]["out"][0] - 1
    colon_mass, colon_margin = grid_pref(colon_tok)
    out_mass, out_margin = grid_pref(loc[1]["out"][0])

    # 3. 示例 2 query 末格 → 赢家 A 的第 K 格
    k_index = int(row["k"]) - 1
    ex2_winner = row["winners"][1]
    k_tok = loc[2]["cells"][ex2_winner][k_index]
    q2 = row_at(loc[2]["qlast"])
    k_score = q2[:, at(k_tok)]
    other_a = [at(t) for i, t in enumerate(loc[2]["cells"][ex2_winner]) if i != k_index]
    other_a_max = q2[:, other_a].max(axis=1)
    other_k = [at(loc[2]["cells"][name][k_index]) for name in "ABC" if name != ex2_winner]
    other_k_max = q2[:, other_k].max(axis=1)
    q2_digit = int(dec(loc[2]["qlast"]).strip())
    same2 = []
    for name in "ABC":
        for index, value in enumerate(values[2][name]):
            if value == q2_digit and not (name == ex2_winner and index == k_index):
                same2.append(at(loc[2]["cells"][name][index]))
    same2_max = q2[:, same2].max(axis=1) if same2 else np.zeros_like(k_score)

    # 4. 示例 2 的第 K 格 → 示例 1 Output 第一格
    krow = row_at(k_tok)
    out1 = krow[:, at(loc[1]["out"][0])]
    out_rest = [at(t) for t in loc[1]["out"][1:]]
    out_rest_max = krow[:, out_rest].max(axis=1) if out_rest else np.zeros_like(out1)
    cells27 = [at(t) for name in "ABC" for t in loc[1]["cells"][name]]
    cell_max = krow[:, cells27].max(axis=1)

    def named(vec, pairs):
        out = []
        for layer, head in pairs:
            j = layer * n_heads + head
            out.append({"layer": layer, "head": head, "score": float(vec[j])})
        return out

    # 均匀头里分数最高的一颗，把 9 个同色格拆开
    def cell_rows(j):
        return [
            {
                "name": item["name"],
                "index": item["index"],
                "winner": item["winner"],
                "score": float(same_mat[j, i]),
            }
            for i, item in enumerate(same)
        ]

    strict_ids = np.argsort(np.where(uniform, -same_sum, 1))[:5]
    strict_heads = []
    for j in strict_ids:
        if not uniform[j]:
            continue
        layer, head = divmod(int(j), n_heads)
        strict_heads.append({
            "layer": layer,
            "head": head,
            "same_sum": float(same_sum[j]),
            "peak_share": float(peak[j]),
            "grids": {name: float(by_name[name][j]) for name in "ABC"},
            "cells": cell_rows(int(j)),
        })
    # 同色总和最高的头，用来对照它是不是均匀。
    j = int(np.argmax(same_sum))
    layer, head = divmod(j, n_heads)
    per_cell = cell_rows(j)

    result = {
        "task_id": row["task_id"],
        "winners": row["winners"][:2],
        "k_index": k_index,
        "ex1_qlast_digit": q_last_digit,
        "ex1_same_color_n": n_same,
        "ex1_same_by_grid": {name: int(sum(item["name"] == name for item in same)) for name in "ABC"},
        "ex1_uniform_top": strict_heads,
        "ex1_same_top": pack(same_sum),
        "ex1_focus_head": {
            "layer": layer,
            "head": head,
            "same_sum": float(same_sum[j]),
            "peak_share": float(peak[j]),
            "grids": {name: float(by_name[name][j]) for name in "ABC"},
        },
        "ex1_per_cell": per_cell,
        "ex1_grid_mass_of_focus": {name: float(by_name[name][j]) for name in "ABC"},
        "colon_token": dec(colon_tok),
        "colon_top": pack(colon_margin),
        "colon_named_mass": {},
        "out_top": pack(out_margin),
        "ex2_qlast_digit": q2_digit,
        "ex2_k_value": int(values[2][ex2_winner][k_index]),
        "ex2_k_top": pack(k_score),
        "k_to_out_top": pack(out1),
    }
    # 冒号、Output 第一格：最强头在三张候选上的 9 格和
    for label, mass, margin in (("colon", colon_mass, colon_margin), ("out", out_mass, out_margin)):
        j = int(np.argmax(margin))
        layer, head = divmod(j, n_heads)
        result[label + "_best"] = {
            "layer": layer,
            "head": head,
            "margin": float(margin[j]),
            "grids": {name: float(mass[name][j]) for name in "ABC"},
        }
    j = int(np.argmax(k_score))
    layer, head = divmod(j, n_heads)
    result["ex2_k_best"] = {
        "layer": layer,
        "head": head,
        "k": float(k_score[j]),
        "other_winner_max": float(other_a_max[j]),
        "other_k_max": float(other_k_max[j]),
        "other_same_max": float(same2_max[j]),
    }
    j = int(np.argmax(out1))
    layer, head = divmod(j, n_heads)
    result["k_to_out_best"] = {
        "layer": layer,
        "head": head,
        "out1": float(out1[j]),
        "other_out_max": float(out_rest_max[j]),
        "cell_max": float(cell_max[j]),
    }
    watch = [(48, 3), (45, 11), (45, 8), (45, 13), (45, 14), (44, 38), (39, 47), (27, 20), (58, 60), (52, 51), (49, 57)]
    result["watch"] = {
        "ex1_same_sum": named(same_sum, watch),
        "ex1_flatness": named(flatness, watch),
        "colon_margin": named(colon_margin, watch),
        "colon_winner": named(colon_mass[winner], watch),
        "out_margin": named(out_margin, watch),
        "out_winner": named(out_mass[winner], watch),
        "ex2_k": named(k_score, watch),
        "ex2_k_other_max": named(other_a_max, watch),
        "k_to_out1": named(out1, watch),
        "k_to_cell_max": named(cell_max, watch),
    }
    path = ROOT / "temp/dual_ex1_check.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"wrote {path}")
    log("ex1 uniform top " + json.dumps(result["ex1_uniform_top"][:5], ensure_ascii=False))
    log("ex1 focus " + json.dumps(result["ex1_focus_head"], ensure_ascii=False))
    log("ex1 per cell " + json.dumps(per_cell, ensure_ascii=False))
    log("colon best " + json.dumps(result["colon_best"], ensure_ascii=False))
    log("out best " + json.dumps(result["out_best"], ensure_ascii=False))
    log("ex2 k best " + json.dumps(result["ex2_k_best"], ensure_ascii=False))
    log("k to out best " + json.dumps(result["k_to_out_best"], ensure_ascii=False))


if __name__ == "__main__":
    main()
