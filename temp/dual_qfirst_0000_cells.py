#!/usr/bin/env python3
"""题 0000：示例 1 query 第一格，(40,58) 在 27 个候选格上的注意力。"""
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


def main():
    import numpy as np

    from dual_qfirst_same import digit_of, locate_ex1
    from dual_scat_attr import load_dual
    from export_mtm_csv import split_canvas
    from run_followup import log

    model, tokenizer = load_dual()
    row = json.loads((ROOT / "temp/dual_scat_adapted.jsonl").read_text().splitlines()[0])
    loc = locate_ex1(tokenizer, row["prompt"])
    n_encode = len(tokenizer.encode(row["prompt"], add_special_tokens=False))
    tokens = model.to_tokens(row["prompt"], prepend_bos=False, padding_side="left")
    shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
    q_digit = digit_of(tokenizer, tokens[0].tolist(), loc["qfirst"] + shift)
    cands, query = split_canvas(json.loads((ROOT / "data/dual_scat/test_challenges.json").read_text())[row["task_id"]]["train"][0]["input"])
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(model.cfg.n_layers)]
    with torch_nograd():
        import torch
        with torch.no_grad():
            cache = model.run_with_cache(tokens, names_filter=names)[1]
    layer, head = 40, 58
    pat = cache[names[layer]]
    if pat.dim() == 4:
        pat = pat[0]
    rowp = pat[head, loc["qfirst"] + shift].detach().float().cpu().numpy()
    print("query_first_digit", q_digit)
    print("query", query)
    total_same = 0.0
    cells = []
    for name, grid in zip("ABC", cands):
        flat = [int(v) for line in grid for v in line]
        print("GRID", name)
        for r in range(3):
            print(flat[r * 3:(r + 1) * 3])
        for index, value in enumerate(flat):
            score = float(rowp[loc["cells"][name][index] + shift])
            same = value == q_digit
            if same:
                total_same += score
            cells.append((name, index, value, score, same))
            print(f"  {name}[{index}] value={value} attn={score:.4f} same={same}")
    print("same_sum", round(total_same, 4))
    same_cells = [c for c in cells if c[4]]
    peak = max(same_cells, key=lambda c: c[3])
    print("peak", peak[0], peak[1], round(peak[3], 4), "share", round(peak[3] / total_same, 4))
    print("equal_share", round(1 / len(same_cells), 4), "n_same", len(same_cells))


def torch_nograd():
    class _N:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
    return _N()


if __name__ == "__main__":
    main()
