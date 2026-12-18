#!/usr/bin/env python3
"""(27,20) 看 output 的注意力，按题、按下标拆开，看第6格高是不是因为 K 经常是 6。"""
from __future__ import annotations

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

LOG = ROOT / "temp/why_index6.log"
REPORT = ROOT / "temp/why_index6_report.md"


def log(msg: str):
    from datetime import datetime, timedelta, timezone

    line = f"[{datetime.now(timezone(timedelta(hours=8))).strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main():
    import atexit

    import numpy as np
    import torch

    from run_followup import gpu_mem
    from run_scat_targeted_attr import STATUS_PATH, load_model

    LOG.write_text("", encoding="utf-8")
    status_backup = STATUS_PATH.read_text(encoding="utf-8") if STATUS_PATH.exists() else None

    def restore_status():
        if status_backup is not None:
            STATUS_PATH.write_text(status_backup, encoding="utf-8")

    atexit.register(restore_status)
    log("why_index6 start")
    model, tokenizer = load_model()
    prepared = prepare(tokenizer)
    n_heads = model.cfg.n_heads
    head = 20
    rows = []
    log(f"loaded {gpu_mem()} tasks {len(prepared)}")

    for si, sample in enumerate(prepared):
        ids = sample["ids"]
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        shift = shift_of(tokens, len(ids))
        prev, cur = sample["locs"][0], sample["locs"][1]
        output = [t + shift for t in prev["out_digits"]]
        recv = [[cur["cells"][ci][i] + shift for ci in range(3)] for i in range(9)]
        got = {}

        def on_pattern(pattern, hook, recv=recv, output=output):
            if int(hook.name.split(".")[1]) != 27:
                return pattern
            pat = pattern[0, head]
            for i in range(9):
                # 三张候选各自对 output 数字的注意力和，再取均值
                cell = pat[recv[i]][:, output].sum(-1)
                got[i] = cell.detach().float().cpu().numpy()
            return pattern

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[("blocks.27.attn.hook_pattern", on_pattern)])
        per = np.stack([got[i] for i in range(9)])  # [9, 3]
        rows.append(
            {
                "task": sample["task_id"],
                "f": sample["fk"][0],
                "k": sample["fk"][1],
                "mean": per.mean(1),
                "cells": per,
            }
        )
        del tokens
        log(f"task {si + 1}/{len(prepared)} {sample['task_id']} F={sample['fk'][0]} K={sample['fk'][1]}")

    write(np, rows)
    log(f"wrote {REPORT}")


def write(np, rows):
    lines = [
        "# 第6格为什么更高",
        "",
        "每一格是头 (27,20) 对示例1全部 output 数字的注意力和，三张候选再取平均。",
        "",
        "| 题 | F | K | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        cells = " | ".join(f"{v:.3f}" for v in row["mean"])
        lines.append(f"| {row['task'].replace('move_to_match_', '')} | {row['f']} | {row['k']} | {cells} |")
    mean = np.stack([row["mean"] for row in rows]).mean(0)
    lines.append("| 平均 |  |  | " + " | ".join(f"{v:.3f}" for v in mean) + " |")
    lines.append("")

    def pool(pred):
        vals = [row["mean"][i] for row in rows for i in range(9) if pred(row, i)]
        return float(np.mean(vals)), len(vals)

    for title, pred in (
        ("这一格就是本题的 K", lambda row, i: i == row["k"]),
        ("这一格就是本题的 F", lambda row, i: i == row["f"]),
        ("既不是 K 也不是 F", lambda row, i: i != row["k"] and i != row["f"]),
    ):
        value, n = pool(pred)
        lines.append(f"- {title}：{value:.3f}（{n} 格）")
    lines.append("")
    lines.append("第6格在它是 K 的题、以及不是 K 的题里：")
    lines.append("")
    for title, pred in (
        ("第6格是 K", lambda row: row["k"] == 6),
        ("第6格不是 K", lambda row: row["k"] != 6),
    ):
        picked = [row["mean"][6] for row in rows if pred(row)]
        lines.append(f"- {title}：{float(np.mean(picked)):.3f}（{len(picked)} 题）")
    lines.append("")
    hit = [row for row in rows if row["task"].endswith("0000")][0]
    lines.append("0000 三张候选分开，F=3，K=7：")
    lines.append("")
    lines.append("| 候选 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for ci, name in enumerate("ABC"):
        cells = " | ".join(f"{hit['cells'][i, ci]:.3f}" for i in range(9))
        lines.append(f"| {name} | {cells} |")
    lines.append("")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
