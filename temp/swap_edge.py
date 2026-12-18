#!/usr/bin/env python3
"""只对换一个头在 Final 上的两条注意力边，看第一格预测是否跟着数字走。

对换后注意力行的和不变。其他头、其他位置不动。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
TEMP = ROOT / "temp"

# (名字, 层, 头, 定义格的 span 名)
EDGES = [
    ("copy_(53,19)", 53, 19, "Copy"),
    ("copy_(58,59)", 58, 59, "Copy"),
    ("write1_(41,11)", 41, 11, "DemoOut1"),
    ("control_(42,54)", 42, 54, "DemoOutN"),
]
ALT_KEYS = (
    "DemoOutN",
    "DemoOut1",
    "Demo1Out1",
    "Demo2Out1",
    "Demo1OutN",
    "Demo2OutN",
    "QLast",
    "WinDigit",
    "Copy",
    "DemoQLast",
)
TARGET_N = 20


def swap_edge_hook(layer: int, head: int, query: int, src: int, alt: int):
    """在 hook_pattern 上对换这个头、这个 query 的 src 与 alt 两列。"""

    def hook_fn(pattern, hook):
        pattern = pattern.clone()
        src_w = pattern[:, head, query, src].clone()
        alt_w = pattern[:, head, query, alt].clone()
        pattern[:, head, query, src] = alt_w
        pattern[:, head, query, alt] = src_w
        return pattern

    return [(f"blocks.{layer}.attn.hook_pattern", hook_fn)]


def final_row(logits, gold_id: int) -> dict:
    row = logits[0, -1]
    pred = int(row.argmax().item())
    return {"pred": pred, "correct": pred == gold_id, "gold_logit": float(row[gold_id].item())}


def pick_alt(token_row, loc: dict, src_pos: int, seq_len: int):
    src_id = int(token_row[src_pos].item())
    for key in ALT_KEYS:
        if key not in loc:
            continue
        pos = int(loc[key])
        if pos == src_pos or not (0 <= pos < seq_len):
            continue
        if int(token_row[pos].item()) != src_id:
            return pos, key
    return None


def main():
    import torch
    from export_mtm_csv import chat_kwargs
    from run_followup import (
        apply_bos_shift,
        build_prompt,
        gold_first_token_id,
        locate_and_alias,
        log,
        now_str,
    )
    from run_scat_targeted_attr import load_model

    log("swap_edge start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())

    samples = []
    for tid, task in challenges.items():
        if tid not in solutions or len(samples) >= TARGET_N:
            break
        gold = solutions[tid][0]
        task = dict(task)
        task["test"] = [dict(task["test"][0])]
        task["test"][0]["output"] = [[int(v) for v in row] for row in gold]
        prompt = build_prompt(task, tokenizer, ck)
        spans = locate_and_alias(prompt, task, tokenizer, two_shot=False)
        if "Copy" not in spans or "DemoOut1" not in spans or "DemoOutN" not in spans:
            continue
        gold_id = gold_first_token_id(tokenizer, gold)
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        seq_len = int(tokens.shape[1])
        loc = apply_bos_shift(spans, n_encode, seq_len)
        with torch.no_grad():
            base_logits = model(tokens)
        base = final_row(base_logits, gold_id)
        del base_logits
        if not base["correct"]:
            del tokens
            continue
        samples.append(
            {
                "task_id": tid,
                "tokens": tokens,
                "loc": loc,
                "gold_id": gold_id,
                "baseline": base,
            }
        )
        log(f"keep {len(samples)}/{TARGET_N} {tid}")

    if len(samples) < 8:
        raise SystemExit(f"only kept {len(samples)}")

    def dec(tid_int: int) -> str:
        return tokenizer.decode([tid_int]).replace("\n", "\\n")

    rows = []
    for name, layer, head, src_key in EDGES:
        followed = 0
        changed = 0
        was_src = 0
        used = 0
        logit_deltas = []
        examples = []
        for sample in samples:
            loc = sample["loc"]
            if src_key not in loc:
                continue
            src = int(loc[src_key])
            seq_len = int(sample["tokens"].shape[1])
            if not (0 <= src < seq_len):
                continue
            alt = pick_alt(sample["tokens"][0], loc, src, seq_len)
            if alt is None:
                continue
            alt_pos, alt_key = alt
            src_id = int(sample["tokens"][0, src].item())
            alt_id = int(sample["tokens"][0, alt_pos].item())
            query = seq_len - 1
            hooks = swap_edge_hook(layer, head, query, src, alt_pos)
            with torch.no_grad():
                logits = model.run_with_hooks(sample["tokens"], fwd_hooks=hooks)
            after = final_row(logits, sample["gold_id"])
            del logits
            before_id = sample["baseline"]["pred"]
            used += 1
            changed += int(after["pred"] != before_id)
            was_src += int(before_id == src_id)
            did_follow = after["pred"] == alt_id and before_id != alt_id
            followed += int(did_follow)
            logit_deltas.append(after["gold_logit"] - sample["baseline"]["gold_logit"])
            if len(examples) < 3:
                examples.append(
                    {
                        "task_id": sample["task_id"],
                        "alt_key": alt_key,
                        "before": dec(before_id),
                        "after": dec(after["pred"]),
                        "src_digit": dec(src_id),
                        "alt_digit": dec(alt_id),
                        "follow": did_follow,
                    }
                )
        mean_delta = sum(logit_deltas) / len(logit_deltas) if logit_deltas else float("nan")
        rec = {
            "name": name,
            "src": src_key,
            "n": used,
            "pred_was_src_digit": was_src,
            "pred_changed": changed,
            "pred_followed_alt": followed,
            "mean_gold_logit_delta": mean_delta,
            "examples": examples,
        }
        rows.append(rec)
        log(
            f"{name} n={used} was_src={was_src} changed={changed} "
            f"followed={followed} dlogit={mean_delta:+.3f}"
        )

    for sample in samples:
        del sample["tokens"]

    payload = {"time": now_str(), "n_samples": len(samples), "rows": rows}
    (TEMP / "swap_edge_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 注意力边对换",
        "",
        f"- 时间：{payload['time']}",
        f"- 样本：3 条示例、基线第一格预测正确，n={len(samples)}。",
        "- 只对换该头在 Final 上「定义格」和「另一个不同数字格」的注意力，其他头不动。",
        "- 跟着走：对换后预测的 token 等于新格子上的数字，且对换前还不是这个数字。",
        "",
        "| 头 | 定义格 | n | 对换前预测已是定义格数字 | 预测改变 | 跟着新格子走 | 金标 logit 变化 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for rec in rows:
        lines.append(
            f"| {rec['name']} | {rec['src']} | {rec['n']} | "
            f"{rec['pred_was_src_digit']} | {rec['pred_changed']} | "
            f"{rec['pred_followed_alt']} | {rec['mean_gold_logit_delta']:+.3f} |"
        )
    lines.append("")
    lines.append("前几条例子：")
    for rec in rows:
        for ex in rec["examples"]:
            lines.append(
                f"- {rec['name']} {ex['task_id']}：定义格「{ex['src_digit']}」对换成"
                f" {ex['alt_key']}「{ex['alt_digit']}」，预测 {ex['before']} → {ex['after']}"
                f"（跟着走={ex['follow']}）"
            )
    text = "\n".join(lines) + "\n"
    (TEMP / "swap_edge_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
