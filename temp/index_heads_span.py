#!/usr/bin/env python3
"""同一下标那几个头，在示例2的格子上，看不看示例1的冒号、output、以及 output 到示例2之前的空隙。"""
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

LOG = ROOT / "temp/index_heads_span.log"
REPORT = ROOT / "temp/index_heads_span_report.md"
HEADS = ((42, 48), (41, 32), (45, 33))
REGIONS = ("colon", "output", "gap", "block", "same")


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

    from export_mtm_csv import _char_to_tok, _section_starts
    from run_followup import gpu_mem
    from run_scat_targeted_attr import STATUS_PATH, load_model

    LOG.write_text("", encoding="utf-8")
    status_backup = STATUS_PATH.read_text(encoding="utf-8") if STATUS_PATH.exists() else None

    def restore_status():
        if status_backup is not None:
            STATUS_PATH.write_text(status_backup, encoding="utf-8")

    atexit.register(restore_status)
    log("index_heads_span start")
    model, tokenizer = load_model()
    prepared = prepare(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    flat_n = n_layers * n_heads
    acc = {name: np.zeros(flat_n) for name in REGIONS}
    # 三个头对空隙、output 里每个相对位置的注意力。长度按题变化，按解码后的文本汇总。
    by_text = {h: {} for h in HEADS}
    by_count = {h: {} for h in HEADS}
    gap_example = None
    block_snap = None
    count = 0
    log(f"loaded {gpu_mem()} tasks {len(prepared)}")

    for si, sample in enumerate(prepared):
        ids = sample["ids"]
        prompt = sample["prompt"]
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        shift = shift_of(tokens, len(ids))
        prev, cur = sample["locs"][0], sample["locs"][1]
        ex2_char = _section_starts(prompt).get(2, -1)
        ex2_tok = _char_to_tok(tokenizer, prompt, ex2_char) if ex2_char >= 0 else cur["cells"][0][0]
        colon = [prev["colon"] + shift]
        output = [t + shift for t in prev["out_digits"]]
        gap = list(range(prev["olast"] + 1, ex2_tok))
        gap_pos = [t + shift for t in gap]
        block_start = prev["output_word"] if prev["output_word"] is not None else prev["colon"]
        block = list(range(block_start, ex2_tok))
        block_pos = [t + shift for t in block]
        recv = [tok + shift for group in cur["cells"] for tok in group]
        same = [
            [prev["cells"][ci][i] + shift for ci in range(3)]
            for i in range(9)
            for _ in range(1)
        ]
        # recv 的顺序是候选0的9格、候选1的9格、候选2的9格，和 same 的下标一一对应
        same = [[prev["cells"][ci][i] + shift for ci in range(3)] for _c in range(3) for i in range(9)]
        texts = {
            "colon": [tokenizer.decode([ids[prev["colon"]]])],
            "output": [tokenizer.decode([ids[t]]) for t in prev["out_digits"]],
            "gap": [tokenizer.decode([ids[t]]) for t in gap],
        }
        block_labels = [tokenizer.decode([ids[t]]) for t in block]
        if sample["task_id"].endswith("0000"):
            gap_example = list(zip(gap, texts["gap"]))
            block_snap = {"labels": block_labels, "mass": {h: [] for h in HEADS}}
            log(f"0000 gap {gap_example} output {texts['output']} colon {texts['colon']}")

        def on_pattern(
            pattern,
            hook,
            recv=recv,
            colon=colon,
            output=output,
            gap_pos=gap_pos,
            block_pos=block_pos,
            record=sample["task_id"].endswith("0000"),
            same=same,
        ):
            layer = int(hook.name.split(".")[1])
            pat = pattern[0]
            sl = slice(layer * n_heads, (layer + 1) * n_heads)
            rows = pat[:, recv, :]
            acc["colon"][sl] += rows[:, :, colon].sum(-1).sum(1).detach().float().cpu().numpy()
            acc["output"][sl] += rows[:, :, output].sum(-1).sum(1).detach().float().cpu().numpy()
            if gap_pos:
                acc["gap"][sl] += rows[:, :, gap_pos].sum(-1).sum(1).detach().float().cpu().numpy()
            acc["block"][sl] += rows[:, :, block_pos].sum(-1).sum(1).detach().float().cpu().numpy()
            same_mass = np.zeros(n_heads)
            for qi, keys in enumerate(same):
                same_mass += rows[:, qi, keys].sum(-1).detach().float().cpu().numpy()
            acc["same"][sl] += same_mass
            for layer_h, head_h in HEADS:
                if layer_h != layer:
                    continue
                bucket = by_text[(layer_h, head_h)]
                one = rows[head_h].detach().float().cpu()
                for name, keys, labels in (
                    ("colon", colon, texts["colon"]),
                    ("output", output, texts["output"]),
                    ("gap", gap_pos, texts["gap"]),
                ):
                    if not keys:
                        continue
                    mass = one[:, keys].mean(0).numpy()
                    for pos, (label, value) in enumerate(zip(labels, mass)):
                        key = (name, pos, label)
                        bucket[key] = bucket.get(key, 0.0) + float(value)
                        by_count[(layer_h, head_h)][key] = by_count[(layer_h, head_h)].get(key, 0) + 1
                if record:
                    block_snap["mass"][(layer_h, head_h)].append(
                        one[:, block_pos].mean(0).numpy().copy()
                    )
            return pattern

        hooks = [(f"blocks.{layer}.attn.hook_pattern", on_pattern) for layer in range(n_layers)]
        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=hooks)
        count += len(recv)
        del tokens
        log(f"task {si + 1}/{len(prepared)} {sample['task_id']} gap {len(gap)} out {len(output)} {gpu_mem()}")

    for name in REGIONS:
        acc[name] /= count
    n_tasks = len(prepared)
    for head, bucket in by_text.items():
        for key in bucket:
            bucket[key] /= by_count[head][key]
    write(np, acc, by_text, gap_example, block_snap, n_heads)
    log(f"wrote {REPORT}")


def write(np, acc, by_text, gap_example, block_snap, n_heads):
    def tops(arr, n=5):
        order = np.argsort(-arr)
        return [(int(i) // n_heads, int(i) % n_heads, float(arr[i])) for i in order[:n]]

    lines = [
        "# 同一下标的头看不看示例1的 output 一带",
        "",
        "接收位置是示例2的 27 个候选格，13 道题平均。",
        "colon 是示例1的冒号，output 是输出数字加总，gap 是最后一个输出数字之后、Example 2 之前，block 是从 Output 这个词到 Example 2 之前的全部 token（含冒号、空格、换行和数字），same 是示例1三张候选里下标相同的三格加总。",
        "",
        "| 头 | 冒号 | output数字 | output后到示例2前 | 从Output词到示例2前整段 | 同一下标三格 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for layer, head in HEADS:
        i = layer * n_heads + head
        lines.append(
            f"| ({layer},{head}) | {acc['colon'][i]:.4f} | {acc['output'][i]:.4f} | {acc['gap'][i]:.4f} | {acc['block'][i]:.4f} | {acc['same'][i]:.4f} |"
        )
    lines.append("")
    lines.append("这三个头在冒号、每个 output 数字、空隙里每个 token 上的注意力：")
    lines.append("")
    for head in HEADS:
        lines.append(f"## {head}")
        lines.append("")
        ordered = sorted(by_text[head].items(), key=lambda kv: (kv[0][0], kv[0][1]))
        for (name, pos, text), value in ordered:
            shown = text.replace("\n", "\\n")
            lines.append(f"- {name}[{pos}] `{shown}` {value:.4f}")
        lines.append("")
    if block_snap is not None:
        lines.append("0000 从 Output 到 Example 2 之前，每个 token：")
        lines.append("")
        labels = block_snap["labels"]
        for pos, text in enumerate(labels):
            shown = text.replace("\n", "\\n")
            bits = []
            for head in HEADS:
                pieces = block_snap["mass"][head]
                value = float(pieces[0][pos]) if pieces else 0.0
                bits.append(f"({head[0]},{head[1]}) {value:.4f}")
            lines.append(f"- [{pos}] `{shown}` " + "，".join(bits))
        lines.append("")
    if gap_example is not None:
        lines.append("0000 的空隙 token：")
        lines.append("")
        nl = "\\n"
        for tok, text in gap_example:
            lines.append(f"- {tok} `{text.replace(chr(10), nl)}`")
        lines.append("")
    lines.append("27 格上，这三段里最强的头（不限于上面三个）：")
    lines.append("")
    for name, title in (
        ("colon", "冒号"),
        ("output", "output数字"),
        ("gap", "output后到示例2前"),
        ("block", "从Output词到示例2前整段"),
    ):
        shown = "，".join(f"({layer},{head}) {value:.3f}" for layer, head, value in tops(acc[name]))
        lines.append(f"- {title}：{shown}")
    lines.append("")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
