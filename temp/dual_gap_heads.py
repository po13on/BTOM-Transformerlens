#!/usr/bin/env python3
"""散点上补测方格报告里还没扫过的三类头。

4. 末格前看上一例末格：Test 答案只留最后一格不写，FinalN-→DemoOutN。
   强：分数 ≥ 0.15，且高于 DemoOut1、Demo2Out1、Demo1Out1、已写末格和自身。
9. 同一下标：示例 2 三张候选的第 i 格看示例 1 赢家的第 i 格。
   强：九个下标的对角平均 ≥ 0.15，且高于这些格子看其他下标的平均。
10. 读上一例 Output：示例 2 赢家的第 K 格，对示例 1 全部 Output 数字的注意力和。
    强：和 ≥ 0.15，且高于示例 1 的 27 个候选格里的最高一格。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("DUAL_GPU", "5")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["DUAL_GPU"]
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))
TEMP = ROOT / "temp"
STRONG = 0.15

GRID23 = [
    (41, 9), (41, 11), (41, 15), (42, 35), (42, 36), (42, 48), (42, 53), (42, 55),
    (43, 11), (45, 32), (47, 20), (47, 23), (48, 16), (48, 19), (48, 20), (49, 9),
    (52, 17), (52, 26), (52, 29), (52, 30), (52, 52), (52, 54), (63, 30),
]
INDEX_NAMED = [(42, 48), (41, 32), (45, 33)]
OUT_NAMED = [(27, 20)]


def partial_body(grid):
    from export_mtm_csv import grid_to_text

    rows = [list(map(int, r)) for r in grid]
    if sum(len(r) for r in rows) < 2:
        return None, None
    last = int(rows[-1][-1])
    if len(rows[-1]) == 1:
        return grid_to_text(rows[:-1]) + "\n", last
    rows[-1] = rows[-1][:-1]
    return grid_to_text(rows) + " ", last


def output_digit_toks(tokenizer, prompt, abs0, abs1):
    from export_mtm_csv import _DIGIT_RE, _char_to_tok, _query_output_char_spans

    block = prompt[abs0:abs1]
    _, ospan = _query_output_char_spans(block, abs0)
    if ospan is None:
        return []
    body = prompt[ospan[0]:ospan[1]]
    return [_char_to_tok(tokenizer, prompt, ospan[0] + m.start()) for m in _DIGIT_RE.finditer(body)]


def candidate_cells(tokenizer, prompt, abs0, section):
    from export_mtm_csv import _cand_cell_tok

    cells = {}
    for name in "ABC":
        toks = []
        for index in range(9):
            tok = _cand_cell_tok(tokenizer, prompt, abs0, section, name, index // 3, index % 3)
            if tok is None:
                return None
            toks.append(int(tok))
        cells[name] = toks
    return cells


def locate(tokenizer, prompt):
    from export_mtm_csv import _section_starts

    starts = _section_starts(prompt)
    test_at = starts["Test"]
    bounds = {
        1: (starts[1], starts[2]),
        2: (starts[2], starts[3]),
        3: (starts[3], test_at),
    }
    out = {}
    cells = {}
    for ex, (a, b) in bounds.items():
        digits = output_digit_toks(tokenizer, prompt, a, b)
        if len(digits) < 1:
            return None
        out[ex] = digits
        section = prompt[a:b]
        got = candidate_cells(tokenizer, prompt, a, section)
        if got is None:
            return None
        cells[ex] = got
    return {"out": out, "cells": cells, "starts": starts}


def shift_of(model, tokenizer, prompt):
    n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
    tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
    seq_len = int(tokens.shape[1])
    shift = 1 if seq_len == n_encode + 1 else 0
    return tokens, shift, seq_len


def add_shift(loc, shift):
    out = {ex: [t + shift for t in toks] for ex, toks in loc["out"].items()}
    cells = {
        ex: {name: [t + shift for t in toks] for name, toks in cand.items()}
        for ex, cand in loc["cells"].items()
    }
    return out, cells


def head_name(layer, head):
    return f"({layer},{head})"


def pack_rows(score, n_layers, n_heads, limit=12):
    rows = []
    for layer in range(n_layers):
        for head in range(n_heads):
            rows.append({"layer": layer, "head": head, "score": float(score[layer, head])})
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows[:limit]


def main():
    import numpy as np
    import torch

    from dual_scat_attr import load_dual
    from run_followup import gpu_mem, log

    log(f"dual_gap_heads start gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} {gpu_mem()}")
    model, tokenizer = load_dual()
    model.tokenizer = tokenizer
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    log(f"loaded L={n_layers} H={n_heads} {gpu_mem()}")

    rows = [json.loads(line) for line in (TEMP / "dual_scat_adapted.jsonl").read_text().splitlines() if line.strip()]
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]

    # 第 9 类：示例2 的接收格 × 示例1 赢家的来源下标
    acc9 = np.zeros((9, 9, n_layers, n_heads), dtype=np.float64)
    cnt9 = np.zeros(9, dtype=np.int32)
    # 第 10 类：示例2 赢家第 K 格
    acc_out = np.zeros((n_layers, n_heads), dtype=np.float64)
    acc_cell_max = np.zeros((n_layers, n_heads), dtype=np.float64)
    acc_cell_mean = np.zeros((n_layers, n_heads), dtype=np.float64)
    cnt10 = 0
    # 示例内部：写示例3末格之前看示例2末格
    acc_demo = {k: np.zeros((n_layers, n_heads), dtype=np.float64) for k in ("Demo2OutN", "Demo1OutN", "Demo3Out1", "Self")}
    cnt_demo = 0
    # 第 4 类
    fn_keys = ("DemoOutN", "DemoOut1", "Demo2Out1", "Demo1Out1", "Demo2OutN", "Demo1OutN", "AnsPrev", "Self")
    acc_fn = {k: np.zeros((n_layers, n_heads), dtype=np.float64) for k in fn_keys}
    hit_fn = np.zeros((n_layers, n_heads), dtype=np.float64)
    cnt_fn = 0
    n_correct = 0
    used = []

    for row in rows:
        log(f"locate {row['task_id']}")
        loc = locate(tokenizer, row["prompt"])
        if loc is None:
            log(f"skip {row['task_id']}: locate")
            continue
        tokens, shift, seq_len = shift_of(model, tokenizer, row["prompt"])
        out, cells = add_shift(loc, shift)
        k = int(row["k"]) - 1
        w1, w2 = row["winners"][0], row["winners"][1]
        qk = cells[2][w2][k]
        if not (0 <= qk < seq_len):
            log(f"skip {row['task_id']}: K range")
            del tokens
            continue
        src = cells[1][w1]
        out1 = out[1]
        demo_q = out[3][-1] - 1
        if demo_q < 0:
            log(f"skip {row['task_id']}: demo query")
            del tokens
            continue

        receivers = []
        for i in range(9):
            for name in "ABC":
                q = cells[2][name][i]
                if q < seq_len:
                    receivers.append((i, q))
                    cnt9[i] += 1
        with torch.no_grad():
            cache = model.run_with_cache(tokens, names_filter=names)[1]
        for layer in range(n_layers):
            pat = cache[names[layer]]
            if pat.dim() == 4:
                pat = pat[0]
            for i, q in receivers:
                rowp = pat[:, q, :]
                for j in range(9):
                    acc9[i, j, layer] += rowp[:, src[j]].detach().float().cpu().numpy()
            rowk = pat[:, qk, :]
            acc_out[layer] += rowk[:, out1].sum(-1).detach().float().cpu().numpy()
            grid27 = [t for name in "ABC" for t in cells[1][name]]
            vals = rowk[:, grid27]
            acc_cell_max[layer] += vals.max(-1).values.detach().float().cpu().numpy()
            acc_cell_mean[layer] += vals.mean(-1).detach().float().cpu().numpy()
            if 0 <= demo_q < seq_len:
                rowd = pat[:, demo_q, :]
                acc_demo["Demo2OutN"][layer] += rowd[:, out[2][-1]].detach().float().cpu().numpy()
                acc_demo["Demo1OutN"][layer] += rowd[:, out[1][-1]].detach().float().cpu().numpy()
                acc_demo["Demo3Out1"][layer] += rowd[:, out[3][0]].detach().float().cpu().numpy()
                acc_demo["Self"][layer] += rowd[:, demo_q].detach().float().cpu().numpy()
        cnt10 += 1
        cnt_demo += 1
        del cache, tokens

        body, last = partial_body(row["answer"])
        if body is None:
            log(f"skip {row['task_id']}: short answer")
            continue
        prompt2 = row["prompt"] + body
        loc2 = locate(tokenizer, prompt2)
        if loc2 is None:
            log(f"skip {row['task_id']}: locate partial")
            continue
        tokens2, shift2, seq2 = shift_of(model, tokenizer, prompt2)
        out2, _cells2 = add_shift(loc2, shift2)
        gold_ids = tokenizer.encode(str(last), add_special_tokens=False)
        with torch.no_grad():
            logits, cache2 = model.run_with_cache(tokens2, names_filter=names)
        pred = int(logits[0, -1].argmax().item())
        ok = len(gold_ids) == 1 and pred == gold_ids[0]
        n_correct += int(ok)
        qf = seq2 - 1
        ids = tokens2[0].tolist()
        ans_prev = qf
        for j in range(seq2 - 2, max(seq2 - 8, 0), -1):
            piece = tokenizer.convert_ids_to_tokens(int(ids[j])).replace("Ġ", "").replace("Ċ", "")
            if piece.isdigit():
                ans_prev = j
                break
        targets = {
            "DemoOutN": out2[3][-1],
            "DemoOut1": out2[3][0],
            "Demo2Out1": out2[2][0],
            "Demo1Out1": out2[1][0],
            "Demo2OutN": out2[2][-1],
            "Demo1OutN": out2[1][-1],
            "AnsPrev": ans_prev,
            "Self": qf,
        }
        for layer in range(n_layers):
            pat = cache2[names[layer]]
            if pat.dim() == 4:
                pat = pat[0]
            rowp = pat[:, qf, :]
            arg = rowp.argmax(-1)
            for key, src_tok in targets.items():
                acc_fn[key][layer] += rowp[:, src_tok].detach().float().cpu().numpy()
            hit_fn[layer] += (arg == targets["DemoOutN"]).detach().float().cpu().numpy()
        cnt_fn += 1
        used.append({"task_id": row["task_id"], "last_ok": ok, "last": last})
        log(f"keep {len(used)} {row['task_id']} last_ok={ok} {gpu_mem()}")
        del logits, cache2, tokens2

    if cnt_fn < 8 or cnt10 < 8:
        raise SystemExit(f"too few samples fn={cnt_fn} k={cnt10}")

    mean9 = acc9 / cnt9[:, None, None, None]
    diag = np.stack([mean9[i, i] for i in range(9)])
    off = np.stack([np.mean([mean9[i, j] for j in range(9) if j != i], axis=0) for i in range(9)])
    diag_mean = diag.mean(0)
    off_mean = off.mean(0)
    strong9 = []
    for layer in range(n_layers):
        for head in range(n_heads):
            d = float(diag_mean[layer, head])
            o = float(off_mean[layer, head])
            if d >= STRONG and d > o:
                strong9.append({"layer": layer, "head": head, "diag": d, "off": o})
    strong9.sort(key=lambda r: r["diag"], reverse=True)
    per_index = []
    for i in range(9):
        flat = diag[i].reshape(-1)
        j = int(flat.argmax())
        layer, head = divmod(j, n_heads)
        d = float(diag[i, layer, head])
        o = float(off[i, layer, head])
        per_index.append(
            {
                "index": i,
                "layer": layer,
                "head": head,
                "diag": d,
                "off": o,
                "stands_out": bool(d >= STRONG and d > o),
            }
        )

    out_mean = acc_out / cnt10
    cell_max = acc_cell_max / cnt10
    cell_mean = acc_cell_mean / cnt10
    strong10 = []
    for layer in range(n_layers):
        for head in range(n_heads):
            s = float(out_mean[layer, head])
            rival = float(cell_max[layer, head])
            if s >= STRONG and s > rival:
                strong10.append(
                    {
                        "layer": layer,
                        "head": head,
                        "output": s,
                        "cell_max": rival,
                        "cell_mean": float(cell_mean[layer, head]),
                    }
                )
    strong10.sort(key=lambda r: r["output"], reverse=True)

    fn = {k: acc_fn[k] / cnt_fn for k in fn_keys}
    hit = hit_fn / cnt_fn
    strong4 = []
    for layer in range(n_layers):
        for head in range(n_heads):
            s = float(fn["DemoOutN"][layer, head])
            controls = [float(fn[k][layer, head]) for k in ("DemoOut1", "Demo2Out1", "Demo1Out1", "AnsPrev", "Self")]
            if s >= STRONG and s > max(controls):
                strong4.append(
                    {
                        "layer": layer,
                        "head": head,
                        "score": s,
                        "argmax_rate": float(hit[layer, head]),
                        "DemoOut1": float(fn["DemoOut1"][layer, head]),
                        "AnsPrev": float(fn["AnsPrev"][layer, head]),
                        "Demo2OutN": float(fn["Demo2OutN"][layer, head]),
                    }
                )
    strong4.sort(key=lambda r: r["score"], reverse=True)

    def at(table, layer, head):
        return float(table[layer, head])

    named4 = []
    strong4_ids = {(r["layer"], r["head"]) for r in strong4}
    for layer, head in GRID23:
        named4.append(
            {
                "layer": layer,
                "head": head,
                "score": at(fn["DemoOutN"], layer, head),
                "argmax_rate": at(hit, layer, head),
                "DemoOut1": at(fn["DemoOut1"], layer, head),
                "AnsPrev": at(fn["AnsPrev"], layer, head),
                "Demo2OutN": at(fn["Demo2OutN"], layer, head),
                "demo_prev_last": at(acc_demo["Demo2OutN"] / cnt_demo, layer, head),
                "strong": (layer, head) in strong4_ids,
            }
        )
    named9 = []
    for layer, head in INDEX_NAMED:
        named9.append(
            {
                "layer": layer,
                "head": head,
                "diag": at(diag_mean, layer, head),
                "off": at(off_mean, layer, head),
                "per_index": [float(diag[i, layer, head]) for i in range(9)],
                "strong": at(diag_mean, layer, head) >= STRONG and at(diag_mean, layer, head) > at(off_mean, layer, head),
            }
        )
    named10 = []
    strong10_ids = {(r["layer"], r["head"]) for r in strong10}
    for layer, head in OUT_NAMED:
        named10.append(
            {
                "layer": layer,
                "head": head,
                "output": at(out_mean, layer, head),
                "cell_max": at(cell_max, layer, head),
                "cell_mean": at(cell_mean, layer, head),
                "strong": (layer, head) in strong10_ids,
                "rank": 1 + int((out_mean > out_mean[layer, head]).sum()),
            }
        )

    result = {
        "n": len(used),
        "n_last_correct": n_correct,
        "cnt9": cnt9.tolist(),
        "type4_strong": strong4,
        "type4_named": named4,
        "type4_top": [
            {
                "layer": r["layer"],
                "head": r["head"],
                "score": r["score"],
            }
            for r in strong4[:12]
        ],
        "type9_per_index": per_index,
        "type9_strong": strong9[:30],
        "type9_named": named9,
        "type10_strong": strong10[:30],
        "type10_named": named10,
        "type10_top": strong10[:12],
        "tasks": used,
    }
    out_path = TEMP / "dual_gap_heads_results.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(
        f"DONE n={len(used)} last_ok={n_correct} "
        f"strong4={len(strong4)} strong9={len(strong9)} strong10={len(strong10)} -> {out_path}"
    )
    overlap4 = [head_name(r["layer"], r["head"]) for r in named4 if r["strong"]]
    log("type4 named still strong: " + (", ".join(overlap4) if overlap4 else "none"))
    log("type9 per index: " + ", ".join(
        f"{r['index']}:{head_name(r['layer'], r['head'])} {r['diag']:.3f}" for r in per_index
    ))
    log("type9 named: " + ", ".join(
        f"{head_name(r['layer'], r['head'])} diag={r['diag']:.3f} off={r['off']:.3f}" for r in named9
    ))
    log("type10 named: " + ", ".join(
        f"{head_name(r['layer'], r['head'])} out={r['output']:.3f} cell_max={r['cell_max']:.3f} rank={r['rank']}"
        for r in named10
    ))
    if strong10:
        top = strong10[0]
        log(f"type10 top {head_name(top['layer'], top['head'])} {top['output']:.3f}")
    if strong4:
        top = strong4[0]
        log(f"type4 top {head_name(top['layer'], top['head'])} {top['score']:.3f}")


if __name__ == "__main__":
    main()
