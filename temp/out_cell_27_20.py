#!/usr/bin/env python3
"""(27,20) 在示例2的格子上，对示例1 output 每一格分别有多少注意力。"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

os.environ["QLAST_GPU"] = os.environ.get("QLAST_GPU", "1")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["QLAST_GPU"]
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))

from chain_qkv import prepare, shift_of  # noqa: E402

LOG = ROOT / "temp/out_cell_27_20.log"
REPORT = ROOT / "temp/out_cell_27_20_report.md"
LAYER, HEAD = 27, 20


def log(msg: str):
    from datetime import datetime, timedelta, timezone

    line = f"[{datetime.now(timezone(timedelta(hours=8))).strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main():
    import atexit

    import torch

    from run_followup import gpu_mem
    from run_scat_targeted_attr import STATUS_PATH, load_model

    LOG.write_text("", encoding="utf-8")
    status_backup = STATUS_PATH.read_text(encoding="utf-8") if STATUS_PATH.exists() else None

    def restore_status():
        if status_backup is not None:
            STATUS_PATH.write_text(status_backup, encoding="utf-8")

    atexit.register(restore_status)
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    log("out_cell start")
    model, tokenizer = load_model()
    prepared = prepare(tokenizer)
    rows = []
    log(f"loaded {gpu_mem()} tasks {len(prepared)}")

    for si, sample in enumerate(prepared):
        ids = sample["ids"]
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        shift = shift_of(tokens, len(ids))
        prev, cur = sample["locs"][0], sample["locs"][1]
        k = sample["fk"][1]
        output = challenges[sample["task_id"]]["train"][0]["output"]
        height, width = len(output), len(output[0])
        digits = [int(output[r][c]) for r in range(height) for c in range(width)]
        if len(digits) != len(prev["out_digits"]):
            raise RuntimeError(f"{sample['task_id']} digits {len(digits)} toks {len(prev['out_digits'])}")
        keys = [t + shift for t in prev["out_digits"]]
        k_cells = [group[k] + shift for group in cur["cells"]]
        all_cells = [tok + shift for group in cur["cells"] for tok in group]
        q = k_cells[cur["win"]]
        got = {}

        def on_pattern(pattern, hook, q=q, k_cells=k_cells, all_cells=all_cells, keys=keys):
            if int(hook.name.split(".")[1]) != LAYER:
                return pattern
            pat = pattern[0, HEAD]
            got["k"] = pat[q, keys].detach().float().cpu().tolist()
            got["three"] = pat[k_cells][:, keys].mean(0).detach().float().cpu().tolist()
            got["all"] = pat[all_cells][:, keys].mean(0).detach().float().cpu().tolist()
            return pattern

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(f"blocks.{LAYER}.attn.hook_pattern", on_pattern)])
        cells = []
        for i, digit in enumerate(digits):
            r, c = divmod(i, width)
            cells.append({"r": r, "c": c, "digit": digit, "k": got["k"][i], "three": got["three"][i], "all": got["all"][i]})
        rows.append({
            "task": sample["task_id"].replace("move_to_match_", ""),
            "h": height, "w": width, "k": k, "cells": cells,
        })
        del tokens
        log(f"task {si + 1}/{len(prepared)} {sample['task_id']} {height}x{width} sum {sum(got['k']):.3f}")

    write(rows)
    log(f"wrote {REPORT}")


def write(rows):
    lines = [
        "# (27,20) 看示例1 output 的哪一格",
        "",
        "接收位置是示例2正确候选的第 K 格。数字是这一格对 output 里那一个数字的注意力，没有把多格加总。",
        "2×2 的四格按阅读顺序是左上、右上、左下、右下。",
        "",
    ]
    square = [row for row in rows if row["h"] == 2 and row["w"] == 2]
    acc = [[0.0, 0.0], [0.0, 0.0]]
    wins = [0, 0, 0, 0]
    for row in square:
        lines.append(f"## {row['task']}  K={row['k']}")
        lines.append("")
        lines.append("|  | 左 | 右 |")
        lines.append("| --- | --- | --- |")
        for r in range(2):
            bits = []
            for c in range(2):
                cell = row["cells"][r * 2 + c]
                acc[r][c] += cell["k"]
                bits.append(f"{cell['digit']} / {cell['k']:.3f}")
            lines.append("| " + ("上" if r == 0 else "下") + " | " + " | ".join(bits) + " |")
        order = sorted(range(4), key=lambda i: -row["cells"][i]["k"])
        wins[order[0]] += 1
        top = row["cells"][order[0]]
        lines.append("")
        lines.append(f"最高是第 {top['r'] * 2 + top['c']} 格，数字 {top['digit']}，注意力 {top['k']:.3f}。四格合计 {sum(c['k'] for c in row['cells']):.3f}。")
        lines.append("")
    n = len(square)
    lines.append("## 12 道 2×2 的平均")
    lines.append("")
    lines.append("|  | 左 | 右 |")
    lines.append("| --- | --- | --- |")
    names = ["左上", "右上", "左下", "右下"]
    for r, side in enumerate(("上", "下")):
        lines.append("| " + side + " | " + " | ".join(f"{acc[r][c] / n:.3f}" for c in range(2)) + " |")
    lines.append("")
    lines.append("最高格落在： " + "，".join(f"{names[i]} {wins[i]} 次" for i in range(4)) + "。")
    lines.append("")
    odd = [row for row in rows if not (row["h"] == 2 and row["w"] == 2)]
    for row in odd:
        shown = "，".join(
            f"({cell['r']},{cell['c']})={cell['digit']} {cell['k']:.3f}" for cell in row["cells"]
        )
        lines.append(f"{row['task']} 是 {row['h']}×{row['w']}，K={row['k']}：{shown}。")
        lines.append("")
    # 三张候选的第 K 格、以及全部 27 格，2×2 平均，用来看接收位置换了以后落点变不变。
    lines.append("## 换接收位置后，12 道 2×2 的平均")
    lines.append("")
    lines.append("| 接收位置 | 左上 | 右上 | 左下 | 右下 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for key, title in (("k", "正确候选第K格"), ("three", "三张候选的第K格"), ("all", "全部27格")):
        total = [0.0, 0.0, 0.0, 0.0]
        for row in square:
            for i, cell in enumerate(row["cells"]):
                total[i] += cell[key]
        lines.append("| " + title + " | " + " | ".join(f"{v / n:.3f}" for v in total) + " |")
    lines.append("")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
