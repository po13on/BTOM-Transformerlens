#!/usr/bin/env python3
"""示例2的第 i 格是否都去看示例1的第 i 格，而不只是 K。

接收方是示例2三张候选的第 i 格。来源是示例1正确候选的第 j 格。
"""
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

LOG = ROOT / "temp/index_copy.log"
REPORT = ROOT / "temp/index_copy_report.md"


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
    log("index_copy start")
    model, tokenizer = load_model()
    prepared = prepare(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    flat_n = n_layers * n_heads
    # [接收下标 i, 来源下标 j, 头]
    acc = np.zeros((9, 9, flat_n))
    # 来源改成示例1三张候选的同一下标，三格相加
    acc_all = np.zeros((9, 9, flat_n))
    count = 0
    log(f"loaded {gpu_mem()} tasks {len(prepared)}")

    for si, sample in enumerate(prepared):
        ids = sample["ids"]
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        shift = shift_of(tokens, len(ids))
        prev, cur = sample["locs"][0], sample["locs"][1]
        recv = [[cur["cells"][ci][i] + shift for ci in range(3)] for i in range(9)]
        src_win = [prev["cells"][prev["win"]][j] + shift for j in range(9)]
        src_all = [[prev["cells"][ci][j] + shift for ci in range(3)] for j in range(9)]

        def on_pattern(pattern, hook, recv=recv, src_win=src_win, src_all=src_all):
            layer = int(hook.name.split(".")[1])
            pat = pattern[0]
            sl = slice(layer * n_heads, (layer + 1) * n_heads)
            for i in range(9):
                rows = pat[:, recv[i], :].sum(1)
                for j in range(9):
                    acc[i, j, sl] += rows[:, src_win[j]].detach().float().cpu().numpy()
                    acc_all[i, j, sl] += rows[:, src_all[j]].sum(-1).detach().float().cpu().numpy()
            return pattern

        hooks = [(f"blocks.{layer}.attn.hook_pattern", on_pattern) for layer in range(n_layers)]
        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=hooks)
        count += 3
        del tokens
        log(f"task {si + 1}/{len(prepared)} {sample['task_id']} {gpu_mem()}")

    acc /= count
    acc_all /= count
    write(np, acc, acc_all, n_heads)
    log(f"wrote {REPORT}")


def write(np, acc, acc_all, n_heads):
    best = acc.max(-1)
    head = acc.argmax(-1)
    best_all = acc_all.max(-1)
    lines = [
        "# 第 i 格是否都看上一例的第 i 格",
        "",
        "数字是最强那个头的注意力，13 道题、示例2三张候选的平均。",
        "行是示例2的格子下标，列是示例1正确候选的格子下标。",
        "",
        "## 看示例1正确候选",
        "",
    ]
    header = "| 示例2 \\ 示例1 | " + " | ".join(str(j) for j in range(9)) + " |"
    lines.append(header)
    lines.append("| --- | " + " | ".join("---" for _ in range(9)) + " |")
    for i in range(9):
        cells = " | ".join(f"{best[i, j]:.3f}" for j in range(9))
        lines.append(f"| {i} | {cells} |")
    lines.append("")
    lines.append("对角线上的头：")
    lines.append("")
    for i in range(9):
        layer, h = divmod(int(head[i, i]), n_heads)
        off = float(np.concatenate([best[i, :i], best[i, i + 1 :]]).mean())
        lines.append(f"- 第{i}格 → 上一例第{i}格：({layer},{h}) {best[i, i]:.3f}，看其他下标的平均最强值 {off:.3f}")
    lines.append("")
    lines.append("## 看示例1三张候选的同一下标（三格相加）")
    lines.append("")
    lines.append(header)
    lines.append("| --- | " + " | ".join("---" for _ in range(9)) + " |")
    for i in range(9):
        cells = " | ".join(f"{best_all[i, j]:.3f}" for j in range(9))
        lines.append(f"| {i} | {cells} |")
    lines.append("")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
