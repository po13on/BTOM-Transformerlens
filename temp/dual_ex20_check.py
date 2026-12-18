#!/usr/bin/env python3
"""20 条散点上核对两件事：

1. 示例 1 的 query 末格，看三张候选里的同色格，是铺开还是收在少数格。
2. 示例 2 赢家的第 K 格，看示例 1 的 Output 数字之和。强：和 ≥ 0.15，且高于 27 个候选格里的最高一格。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("DUAL_GPU", "0")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["DUAL_GPU"]
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))
OUT = ROOT / "temp/dual_ex20_check.json"
WATCH = [(33, 2), (40, 58), (45, 11), (45, 8), (48, 3), (44, 38), (27, 20), (39, 47), (16, 35), (17, 7)]


def locate_all(tokenizer, prompt):
    from export_mtm_csv import (
        _DIGIT_RE,
        _cand_cell_tok,
        _char_to_tok,
        _query_output_char_spans,
        _section_starts,
    )

    starts = _section_starts(prompt)
    bounds = {1: (starts[1], starts[2]), 2: (starts[2], starts[3])}
    out = {}
    for ex, (a, b) in bounds.items():
        section = prompt[a:b]
        cells = {}
        for name in "ABC":
            toks = []
            for index in range(9):
                tok = _cand_cell_tok(tokenizer, prompt, a, section, name, index // 3, index % 3)
                if tok is None:
                    return None
                toks.append(int(tok))
            cells[name] = toks
        qspan, ospan = _query_output_char_spans(section, a)
        if not qspan or not ospan:
            return None
        q_digits = [
            int(_char_to_tok(tokenizer, prompt, qspan[0] + m.start()))
            for m in _DIGIT_RE.finditer(prompt[qspan[0]:qspan[1]])
        ]
        o_digits = [
            int(_char_to_tok(tokenizer, prompt, ospan[0] + m.start()))
            for m in _DIGIT_RE.finditer(prompt[ospan[0]:ospan[1]])
        ]
        if not q_digits or not o_digits:
            return None
        out[ex] = {"cells": cells, "qlast": q_digits[-1], "out": o_digits}
    return out


def digit_of(tokenizer, ids, tok):
    piece = tokenizer.convert_ids_to_tokens(int(ids[tok])).replace("Ġ", "").replace("Ċ", "")
    return int(piece) if piece.isdigit() else None


def head_of(vec, n_heads, layer, head):
    return float(vec[layer * n_heads + head])


def top_rows(vec, n_heads, k=8):
    import numpy as np

    order = np.argsort(-vec)[:k]
    rows = []
    for j in order:
        layer, head = divmod(int(j), n_heads)
        rows.append({"layer": layer, "head": head, "score": float(vec[j])})
    return rows


def main():
    import numpy as np
    import torch

    from dual_scat_attr import load_dual
    from export_mtm_csv import split_canvas
    from run_followup import gpu_mem, log

    log(f"dual_ex20 start gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} {gpu_mem()}")
    model, tokenizer = load_dual()
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    n_total = n_layers * n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    challenges = json.loads((ROOT / "data/dual_scat/test_challenges.json").read_text())
    rows = [json.loads(line) for line in (ROOT / "temp/dual_scat_adapted.jsonl").read_text().splitlines() if line.strip()]
    log(f"loaded L={n_layers} H={n_heads} samples={len(rows)} {gpu_mem()}")

    sum_same = np.zeros(n_total)
    sum_peak = np.zeros(n_total)
    n_scored = np.zeros(n_total, dtype=np.int32)
    n_flat = np.zeros(n_total, dtype=np.int32)
    n_peaked = np.zeros(n_total, dtype=np.int32)
    sum_out = np.zeros(n_total)
    sum_out1 = np.zeros(n_total)
    sum_cell = np.zeros(n_total)
    n_strong = np.zeros(n_total, dtype=np.int32)
    per_sample = []

    for row in rows:
        loc = locate_all(tokenizer, row["prompt"])
        if loc is None:
            log(f"skip {row['task_id']}: locate")
            continue
        n_encode = len(tokenizer.encode(row["prompt"], add_special_tokens=False))
        tokens = model.to_tokens(row["prompt"], prepend_bos=False, padding_side="left")
        seq_len = int(tokens.shape[1])
        shift = 1 if seq_len == n_encode + 1 else 0
        ids = tokens[0].tolist()
        q_digit = digit_of(tokenizer, ids, loc[1]["qlast"] + shift)
        if q_digit is None:
            log(f"skip {row['task_id']}: q digit")
            del tokens
            continue
        cands, _query = split_canvas(challenges[row["task_id"]]["train"][0]["input"])
        values = {name: [int(v) for line in grid for v in line] for name, grid in zip("ABC", cands)}
        same = []
        for name in "ABC":
            for index, value in enumerate(values[name]):
                if value == q_digit:
                    same.append((name, index, loc[1]["cells"][name][index]))
        if len(same) < 2:
            log(f"skip {row['task_id']}: same-color {len(same)}")
            del tokens
            continue
        k_index = int(row["k"]) - 1
        winner2 = row["winners"][1]
        k_tok = loc[2]["cells"][winner2][k_index]
        out_toks = loc[1]["out"]
        cells27 = [t for name in "ABC" for t in loc[1]["cells"][name]]

        with torch.no_grad():
            cache = model.run_with_cache(tokens, names_filter=names)[1]

        def rows_at(q_tok):
            parts = []
            q = q_tok + shift
            for layer in range(n_layers):
                pat = cache[names[layer]]
                if pat.dim() == 4:
                    pat = pat[0]
                parts.append(pat[:, q, :].detach().float().cpu().numpy())
            return np.concatenate(parts, axis=0)

        q1 = rows_at(loc[1]["qlast"])
        same_toks = [t + shift for _name, _index, t in same]
        same_mat = q1[:, same_toks]
        same_sum = same_mat.sum(axis=1)
        peak = same_mat.max(axis=1)
        peak_share = peak / np.clip(same_sum, 1e-8, None)
        eligible = (len(same) >= 4) & (same_sum >= 0.30)
        flat = eligible & (peak_share <= 0.25)
        peaked = (same_sum >= 0.50) & (peak_share >= 0.40)
        sum_same += same_sum
        sum_peak += np.where(eligible, peak_share, 0.0)
        n_scored += eligible.astype(np.int32)
        n_flat += flat.astype(np.int32)
        n_peaked += peaked.astype(np.int32)

        krow = rows_at(k_tok)
        out_sum = krow[:, [t + shift for t in out_toks]].sum(axis=1)
        out1 = krow[:, out_toks[0] + shift]
        cell_max = krow[:, [t + shift for t in cells27]].max(axis=1)
        strong = (out_sum >= 0.15) & (out_sum > cell_max)
        sum_out += out_sum
        sum_out1 += out1
        sum_cell += cell_max
        n_strong += strong.astype(np.int32)

        def snap(vec):
            return {f"{layer},{head}": head_of(vec, n_heads, layer, head) for layer, head in WATCH}

        j_same = int(np.argmax(same_sum))
        j_flat = int(np.argmax(np.where(flat, same_sum, -1))) if flat.any() else None
        j_out = int(np.argmax(out_sum))
        rec = {
            "task_id": row["task_id"],
            "n_same": len(same),
            "same_by_grid": {name: int(sum(item[0] == name for item in same)) for name in "ABC"},
            "watch_same": snap(same_sum),
            "watch_peak_share": snap(peak_share),
            "top_same": {"layer": j_same // n_heads, "head": j_same % n_heads, "same": float(same_sum[j_same]), "peak_share": float(peak_share[j_same])},
            "flattest": None if j_flat is None else {
                "layer": j_flat // n_heads,
                "head": j_flat % n_heads,
                "same": float(same_sum[j_flat]),
                "peak_share": float(peak_share[j_flat]),
            },
            "watch_out": snap(out_sum),
            "watch_out1": snap(out1),
            "watch_cell_max": snap(cell_max),
            "top_out": {
                "layer": j_out // n_heads,
                "head": j_out % n_heads,
                "out": float(out_sum[j_out]),
                "out1": float(out1[j_out]),
                "cell_max": float(cell_max[j_out]),
                "strong": bool(strong[j_out]),
            },
        }
        per_sample.append(rec)
        del cache, tokens
        payload = {"n": len(per_sample), "samples": per_sample}
        OUT.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        h33 = rec["watch_same"]["33,2"]
        h40 = rec["watch_same"]["40,58"]
        h44 = rec["watch_out"]["44,38"]
        h27 = rec["watch_out"]["27,20"]
        log(
            f"keep {len(per_sample)} {row['task_id']} same_n={len(same)} "
            f"(33,2)={h33:.3f}/{rec['watch_peak_share']['33,2']:.2f} "
            f"(40,58)={h40:.3f}/{rec['watch_peak_share']['40,58']:.2f} "
            f"out (44,38)={h44:.3f} (27,20)={h27:.3f} top={rec['top_out']['layer'],rec['top_out']['head']} {rec['top_out']['out']:.3f}"
        )

    n = len(per_sample)
    if n < 8:
        raise SystemExit(f"too few {n}")
    mean_same = sum_same / n
    mean_out = sum_out / n
    mean_out1 = sum_out1 / n
    mean_cell = sum_cell / n

    def summarize(mask_count, score):
        rows = []
        for j in np.argsort(-score):
            if score[j] < 0.15 and mask_count[j] == 0:
                continue
            layer, head = divmod(int(j), n_heads)
            rows.append({
                "layer": layer,
                "head": head,
                "mean": float(score[j]),
                "n_hit": int(mask_count[j]),
            })
            if len(rows) >= 12:
                break
        return rows

    summary = {
        "n": n,
        "flat_rule": "同色格不少于 4，同色总和 ≥ 0.30，单格占同色总和 ≤ 0.25",
        "peaked_rule": "同色总和 ≥ 0.50，单格占同色总和 ≥ 0.40",
        "out_rule": "示例2第K格对示例1全部 Output 数字的和 ≥ 0.15，且高于 27 个候选格的最高一格",
        "same_top": top_rows(mean_same, n_heads),
        "flat_top": summarize(n_flat, n_flat.astype(float)),
        "peaked_top": summarize(n_peaked, n_peaked.astype(float)),
        "out_top": [
            {
                "layer": layer,
                "head": head,
                "mean_out": float(mean_out[layer * n_heads + head]),
                "mean_out1": float(mean_out1[layer * n_heads + head]),
                "mean_cell_max": float(mean_cell[layer * n_heads + head]),
                "n_strong": int(n_strong[layer * n_heads + head]),
            }
            for layer, head in ((r["layer"], r["head"]) for r in top_rows(mean_out, n_heads))
        ],
        "strong_top": summarize(n_strong, mean_out),
        "watch": [],
    }
    for layer, head in WATCH:
        j = layer * n_heads + head
        summary["watch"].append({
            "layer": layer,
            "head": head,
            "mean_same": float(mean_same[j]),
            "mean_peak_share_when_scored": float(sum_peak[j] / n_scored[j]) if n_scored[j] else None,
            "n_scored": int(n_scored[j]),
            "n_flat": int(n_flat[j]),
            "n_peaked": int(n_peaked[j]),
            "mean_out": float(mean_out[j]),
            "mean_out1": float(mean_out1[j]),
            "mean_cell_max": float(mean_cell[j]),
            "n_strong": int(n_strong[j]),
        })
    payload = {"n": n, "summary": summary, "samples": per_sample}
    OUT.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    log(f"DONE n={n} -> {OUT}")
    log("same top " + json.dumps(summary["same_top"][:5], ensure_ascii=False))
    log("flat top " + json.dumps(summary["flat_top"][:5], ensure_ascii=False))
    log("peaked top " + json.dumps(summary["peaked_top"][:5], ensure_ascii=False))
    log("out top " + json.dumps(summary["out_top"][:5], ensure_ascii=False))
    log("watch " + json.dumps(summary["watch"], ensure_ascii=False))


if __name__ == "__main__":
    main()
