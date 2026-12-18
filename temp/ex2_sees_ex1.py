#!/usr/bin/env python3
"""示例2从哪些位置看示例1的哪里，从而碰到「答案在某一候选」。

只记注意力，不做梯度。接收位置是示例2的三张候选，以及它的 query 末格。
来源位置是示例1的 output、冒号、正确候选、错误候选、K 格和 query。
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

os.environ["QLAST_GPU"] = os.environ.get("QLAST_GPU", "3")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["QLAST_GPU"]
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))

from chain_qkv import prepare, shift_of  # noqa: E402

LOG = ROOT / "temp/ex2_sees_ex1.log"
REPORT = ROOT / "temp/ex2_sees_ex1_report.md"
SOURCES = ("output", "colon", "win", "sub", "lose", "kcell", "qlast")
RECEIVERS = ("k_win", "k_lose", "other", "query")


def log(msg: str):
    from datetime import datetime, timedelta, timezone

    line = f"[{datetime.now(timezone(timedelta(hours=8))).strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def subgrid_tokens(prev, output):
    from export_mtm_csv import find_output_subgrid

    win = prev["win"]
    flat = prev["grids"][win]
    grid = [flat[0:3], flat[3:6], flat[6:9]]
    hits = find_output_subgrid(grid, output)
    if len(hits) != 1:
        return []
    r, c = hits[0]
    gh, gw = len(output), len(output[0])
    return [prev["cells"][win][(r + i) * 3 + (c + j)] for i in range(gh) for j in range(gw)]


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
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    log("ex2_sees_ex1 start")
    model, tokenizer = load_model()
    prepared = prepare(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    flat_n = n_layers * n_heads
    acc = {recv: {src: np.zeros(flat_n) for src in SOURCES} for recv in RECEIVERS}
    counts = {recv: 0 for recv in RECEIVERS}
    snap = None
    log(f"loaded {gpu_mem()} tasks {len(prepared)}")

    for si, sample in enumerate(prepared):
        ids = sample["ids"]
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        shift = shift_of(tokens, len(ids))
        prev, cur = sample["locs"][0], sample["locs"][1]
        k = sample["fk"][1]
        output = challenges[sample["task_id"]]["train"][0]["output"]

        def shifted(toks):
            return [int(t) + shift for t in toks]

        win_cells = shifted(prev["cells"][prev["win"]])
        lose_cells = shifted(tok for group_i, group in enumerate(prev["cells"]) if group_i != prev["win"] for tok in group)
        sources = {
            "output": shifted(prev["out_digits"]),
            "colon": shifted([prev["colon"]]) if prev["colon"] is not None else [],
            "win": win_cells,
            "sub": shifted(subgrid_tokens(prev, output)),
            "lose": lose_cells,
            "kcell": shifted([prev["cells"][prev["win"]][k]]),
            "qlast": shifted([prev["q"][1]]),
        }
        receivers = {"k_win": [], "k_lose": [], "other": [], "query": [cur["q"][1] + shift]}
        named = []
        for ci, group in enumerate(cur["cells"]):
            cell = group[k] + shift
            receivers["k_win" if ci == cur["win"] else "k_lose"].append(cell)
            named.append((f"{'ABC'[ci]}[{k}]", cell, ci == cur["win"]))
            for idx, tok in enumerate(group):
                if idx != k:
                    receivers["other"].append(tok + shift)
        keep = sample["task_id"].endswith("0000")
        detail = {label: {src: np.zeros(flat_n) for src in SOURCES} for label, _, _ in named} if keep else None

        def on_pattern(pattern, hook, receivers=receivers, sources=sources, detail=detail, named=named):
            layer = int(hook.name.split(".")[1])
            pat = pattern[0]
            sl = slice(layer * n_heads, (layer + 1) * n_heads)

            def mass(qpos, keys):
                if not keys:
                    return None
                return pat[:, qpos, keys].sum(-1).detach().float().cpu().numpy()

            for recv, positions in receivers.items():
                for qpos in positions:
                    for src, keys in sources.items():
                        got = mass(qpos, keys)
                        if got is not None:
                            acc[recv][src][sl] += got
            if detail is not None:
                for label, qpos, _ in named:
                    for src, keys in sources.items():
                        got = mass(qpos, keys)
                        if got is not None:
                            detail[label][src][sl] += got
            return pattern

        hooks = [(f"blocks.{layer}.attn.hook_pattern", on_pattern) for layer in range(n_layers)]
        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=hooks)
        for recv, positions in receivers.items():
            counts[recv] += len(positions)
        if detail is not None:
            snap = detail
        del tokens
        log(f"task {si + 1}/{len(prepared)} {sample['task_id']} {gpu_mem()}")

    for recv in RECEIVERS:
        for src in SOURCES:
            acc[recv][src] /= max(counts[recv], 1)
    write(np, acc, snap, n_heads)
    log(f"wrote {REPORT}")


def write(np, acc, snap, n_heads):
    def tops(arr, n=8):
        order = np.argsort(-arr)
        return [(int(i) // n_heads, int(i) % n_heads, float(arr[i])) for i in order[:n]]

    lines = [
        "# 示例2看示例1的哪里",
        "",
        "数字是 13 道题的平均注意力。k_win 是示例2正确候选的第 K 格，k_lose 是另外两张候选的第 K 格，other 是其余 24 格，query 是示例2的 query 末格。",
        "output 是示例1的输出数字，colon 是示例1的冒号，win 是示例1正确候选的 9 格，sub 是其中和 output 重合的那一块，lose 是另外 18 格，kcell 是示例1正确候选的第 K 格，qlast 是示例1的 query 末格。",
        "",
    ]
    labels = {
        "k_win": "示例2正确候选的第K格",
        "k_lose": "示例2另外两张候选的第K格",
        "other": "示例2其余24格",
        "query": "示例2的query末格",
    }
    src_name = {
        "output": "示例1 output",
        "colon": "示例1冒号",
        "win": "示例1正确候选9格",
        "sub": "示例1被output盖住的那一块",
        "lose": "示例1另外18格",
        "kcell": "示例1正确候选的第K格",
        "qlast": "示例1 query末格",
    }
    for recv in RECEIVERS:
        lines.append(f"## {labels[recv]}")
        lines.append("")
        lines.append("| 来源 | 最强的头 | 注意力 |")
        lines.append("| --- | --- | --- |")
        for src in SOURCES:
            best = tops(acc[recv][src], 3)
            text = "，".join(f"({layer},{head}) {value:.3f}" for layer, head, value in best)
            lines.append(f"| {src_name[src]} | {text} | |")
        lines.append("")
        for src in ("output", "sub", "win", "kcell", "qlast"):
            lines.append(f"### {labels[recv]} → {src_name[src]}")
            lines.append("")
            for layer, head, value in tops(acc[recv][src], 6):
                lines.append(f"- ({layer},{head}) {value:.3f}")
            lines.append("")
    if snap is not None:
        lines.append("## move_to_match_0000 的三张第7格")
        lines.append("")
        for label, buckets in snap.items():
            lines.append(f"### {label}")
            lines.append("")
            for src in SOURCES:
                best = tops(buckets[src], 3)
                text = "，".join(f"({layer},{head}) {value:.3f}" for layer, head, value in best)
                lines.append(f"- {src_name[src]}：{text}")
            lines.append("")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
