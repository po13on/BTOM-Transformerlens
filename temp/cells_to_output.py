#!/usr/bin/env python3
"""示例2每个下标的格子，看不看示例1的 output。不从 K 出发。"""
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

LOG = ROOT / "temp/cells_to_output.log"
REPORT = ROOT / "temp/cells_to_output_report.md"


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
    log("cells_to_output start")
    model, tokenizer = load_model()
    prepared = prepare(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    flat_n = n_layers * n_heads
    # 每个下标、每个头，对示例1全部 output 数字的注意力和
    acc = np.zeros((9, flat_n))
    count = np.zeros(9)
    log(f"loaded {gpu_mem()} tasks {len(prepared)}")

    for si, sample in enumerate(prepared):
        ids = sample["ids"]
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        shift = shift_of(tokens, len(ids))
        prev, cur = sample["locs"][0], sample["locs"][1]
        output = [t + shift for t in prev["out_digits"]]
        recv = [[cur["cells"][ci][i] + shift for ci in range(3)] for i in range(9)]

        def on_pattern(pattern, hook, recv=recv, output=output):
            layer = int(hook.name.split(".")[1])
            pat = pattern[0]
            sl = slice(layer * n_heads, (layer + 1) * n_heads)
            for i in range(9):
                rows = pat[:, recv[i], :][:, :, output].sum(-1).sum(1)
                acc[i, sl] += rows.detach().float().cpu().numpy()
            return pattern

        hooks = [(f"blocks.{layer}.attn.hook_pattern", on_pattern) for layer in range(n_layers)]
        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=hooks)
        count += 3
        del tokens
        log(f"task {si + 1}/{len(prepared)} {sample['task_id']} {gpu_mem()}")

    acc /= count[:, None]
    write(np, acc, n_heads)
    log(f"wrote {REPORT}")


def write(np, acc, n_heads):
    focus = 27 * n_heads + 20
    lines = [
        "# 示例2每个下标看示例1的 output",
        "",
        "接收方是示例2三张候选的第 i 格，13 道题平均。数字是这些格子对示例1全部 output 数字的注意力和。",
        "",
        "| 下标 | (27,20) | 最强的头 |",
        "| --- | --- | --- |",
    ]
    for i in range(9):
        j = int(acc[i].argmax())
        layer, head = divmod(j, n_heads)
        lines.append(f"| {i} | {acc[i, focus]:.3f} | ({layer},{head}) {acc[i, j]:.3f} |")
    lines.append("")
    lines.append(f"九个下标的 (27,20) 平均 {acc[:, focus].mean():.3f}，最小 {acc[:, focus].min():.3f}，最大 {acc[:, focus].max():.3f}。")
    lines.append("")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
