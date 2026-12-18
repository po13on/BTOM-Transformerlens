#!/usr/bin/env python3
"""20 条散点：示例 1 的 query 第一格，是否均匀看三张候选里的同色格。

铺开：同色格不少于 4，同色总和 ≥ 0.30，单格占同色总和 ≤ 0.25。
收拢：同色总和 ≥ 0.50，单格占同色总和 ≥ 0.40。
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
OUT = ROOT / "temp/dual_qfirst_same.json"


def locate_ex1(tokenizer, prompt):
    from export_mtm_csv import (
        _DIGIT_RE,
        _cand_cell_tok,
        _char_to_tok,
        _query_output_char_spans,
        _section_starts,
    )

    starts = _section_starts(prompt)
    a, b = starts[1], starts[2]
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
    qspan, _ospan = _query_output_char_spans(section, a)
    if not qspan:
        return None
    q_digits = [
        int(_char_to_tok(tokenizer, prompt, qspan[0] + m.start()))
        for m in _DIGIT_RE.finditer(prompt[qspan[0]:qspan[1]])
    ]
    if not q_digits:
        return None
    return {"cells": cells, "qfirst": q_digits[0]}


def digit_of(tokenizer, ids, tok):
    piece = tokenizer.convert_ids_to_tokens(int(ids[tok])).replace("Ġ", "").replace("Ċ", "")
    return int(piece) if piece.isdigit() else None


def main():
    import numpy as np

    from dual_scat_attr import load_dual
    from export_mtm_csv import split_canvas
    from run_followup import gpu_mem, log

    log(f"dual_qfirst_same gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} {gpu_mem()}")
    model, tokenizer = load_dual()
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    n_total = n_layers * n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    challenges = json.loads((ROOT / "data/dual_scat/test_challenges.json").read_text())
    rows = [json.loads(line) for line in (ROOT / "temp/dual_scat_adapted.jsonl").read_text().splitlines() if line.strip()]
    log(f"loaded samples={len(rows)} {gpu_mem()}")

    sum_same = np.zeros(n_total)
    sum_peak = np.zeros(n_total)
    n_scored = np.zeros(n_total, dtype=np.int32)
    n_flat = np.zeros(n_total, dtype=np.int32)
    n_peaked = np.zeros(n_total, dtype=np.int32)
    samples = []

    for row in rows:
        loc = locate_ex1(tokenizer, row["prompt"])
        if loc is None:
            log(f"skip {row['task_id']}: locate")
            continue
        n_encode = len(tokenizer.encode(row["prompt"], add_special_tokens=False))
        tokens = model.to_tokens(row["prompt"], prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        ids = tokens[0].tolist()
        q_digit = digit_of(tokenizer, ids, loc["qfirst"] + shift)
        if q_digit is None:
            log(f"skip {row['task_id']}: digit")
            del tokens
            continue
        cands, _query = split_canvas(challenges[row["task_id"]]["train"][0]["input"])
        values = {name: [int(v) for line in grid for v in line] for name, grid in zip("ABC", cands)}
        same = []
        for name in "ABC":
            for index, value in enumerate(values[name]):
                if value == q_digit:
                    same.append(loc["cells"][name][index])
        if len(same) < 2:
            log(f"skip {row['task_id']}: same {len(same)}")
            del tokens
            continue
        with torch_no_grad(model, names, tokens) as cache:
            parts = []
            q = loc["qfirst"] + shift
            for layer in range(n_layers):
                pat = cache[names[layer]]
                if pat.dim() == 4:
                    pat = pat[0]
                parts.append(pat[:, q, :].detach().float().cpu().numpy())
        mat = np.concatenate(parts, axis=0)[:, [t + shift for t in same]]
        same_sum = mat.sum(axis=1)
        peak_share = mat.max(axis=1) / np.clip(same_sum, 1e-8, None)
        eligible = (len(same) >= 4) & (same_sum >= 0.30)
        flat = eligible & (peak_share <= 0.25)
        peaked = (same_sum >= 0.50) & (peak_share >= 0.40)
        sum_same += same_sum
        sum_peak += np.where(eligible, peak_share, 0.0)
        n_scored += eligible.astype(np.int32)
        n_flat += flat.astype(np.int32)
        n_peaked += peaked.astype(np.int32)
        j = int(np.argmax(same_sum))
        j_flat = int(np.argmax(np.where(flat, same_sum, -1))) if flat.any() else None
        samples.append({
            "task_id": row["task_id"],
            "digit": q_digit,
            "n_same": len(same),
            "top": {"layer": j // n_heads, "head": j % n_heads, "same": float(same_sum[j]), "peak_share": float(peak_share[j])},
            "flattest": None if j_flat is None else {
                "layer": j_flat // n_heads,
                "head": j_flat % n_heads,
                "same": float(same_sum[j_flat]),
                "peak_share": float(peak_share[j_flat]),
            },
        })
        del tokens
        log(
            f"keep {len(samples)} {row['task_id']} digit={q_digit} n={len(same)} "
            f"top=({j // n_heads},{j % n_heads}) {same_sum[j]:.3f}/{peak_share[j]:.2f}"
        )

    n = len(samples)
    mean_same = sum_same / n

    def rows_of(score, count, k=8):
        out = []
        for j in np.argsort(-score)[:k]:
            layer, head = divmod(int(j), n_heads)
            out.append({
                "layer": layer,
                "head": head,
                "mean_same": float(mean_same[j]),
                "mean_peak": float(sum_peak[j] / n_scored[j]) if n_scored[j] else None,
                "n_scored": int(n_scored[j]),
                "n_flat": int(n_flat[j]),
                "n_peaked": int(n_peaked[j]),
                "rank_key": float(count[j]) if count is not None else float(score[j]),
            })
        return out

    summary = {
        "n": n,
        "n_eligible": int(sum(1 for s in samples if s["n_same"] >= 4)),
        "n_with_flat_head": int(sum(1 for s in samples if s["flattest"])),
        "same_top": rows_of(mean_same, None),
        "flat_top": rows_of(n_flat.astype(float), n_flat),
        "peaked_top": rows_of(n_peaked.astype(float), n_peaked),
    }
    OUT.write_text(json.dumps({"summary": summary, "samples": samples}, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"DONE n={n} eligible={summary['n_eligible']} with_flat={summary['n_with_flat_head']}")
    log("same " + json.dumps(summary["same_top"][:5], ensure_ascii=False))
    log("flat " + json.dumps(summary["flat_top"][:5], ensure_ascii=False))
    log("peaked " + json.dumps(summary["peaked_top"][:5], ensure_ascii=False))


def torch_no_grad(model, names, tokens):
    import torch
    return _Cache(model, names, tokens, torch)


class _Cache:
    def __init__(self, model, names, tokens, torch):
        self.model = model
        self.names = names
        self.tokens = tokens
        self.torch = torch
        self.cache = None

    def __enter__(self):
        with self.torch.no_grad():
            self.cache = self.model.run_with_cache(self.tokens, names_filter=self.names)[1]
        return self.cache

    def __exit__(self, *args):
        del self.cache
        return False


if __name__ == "__main__":
    main()
