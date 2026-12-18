#!/usr/bin/env python3
"""只保留已核对通过的注意力头，其余头的注意力置零。

看模型是否还能预测测试答案的第一格。同时跑「全部注意力置零」作为下限。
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

# 10 条矩阵核对里结论为「符合」的头。每个头只留一次。
CIRCUIT = [
    (53, 19),  # Final→Copy
    (58, 59),  # Final→Copy
    (41, 11),  # Final→DemoOut1
    (41, 10),  # Final→Demo1Out1
    (28, 17),  # Final→Demo1Out1
    (52, 26),  # Final→Demo2Out1
    (38, 38),  # Final→Demo1Out1-
    (36, 42),  # Final→Demo2Out1-
    (45, 33),  # 归纳，两条对角线
    (41, 14),  # 归纳，两条对角线
    (42, 51),  # DemoOutN→Demo2OutN
    (41, 9),   # DemoOutN-→Demo2OutN
    (42, 36),  # DemoOutN-→Demo2OutN
    (43, 11),  # DemoOutN-→Demo2OutN
]
TARGET_N = 20


def keep_attention_hooks(keep: list[tuple[int, int]], n_layers: int, kind: str):
    """保留 keep 里的头，其余头置零。每一层都挂钩。

    kind='pattern' 改注意力权重 hook_pattern，形状 [batch, 头, query, key]。
    kind='z' 改注意力输出 hook_z，形状 [batch, 位置, 头, d_head]。
    """
    by_layer: dict[int, tuple[int, ...]] = {}
    for layer, head in keep:
        by_layer.setdefault(int(layer), ())
        by_layer[layer] = tuple(sorted(set(by_layer[layer] + (int(head),))))

    hooks = []
    for layer in range(n_layers):
        head_idx = by_layer.get(layer, ())
        if kind == "pattern":
            name = f"blocks.{layer}.attn.hook_pattern"

            def hook_fn(pattern, hook, idxs=head_idx):
                pattern = pattern.clone()
                if not idxs:
                    pattern.zero_()
                    return pattern
                kept = pattern[:, list(idxs), :, :].clone()
                pattern.zero_()
                pattern[:, list(idxs), :, :] = kept
                return pattern
        elif kind == "z":
            name = f"blocks.{layer}.attn.hook_z"

            def hook_fn(z, hook, idxs=head_idx):
                z = z.clone()
                if not idxs:
                    z.zero_()
                    return z
                kept = z[:, :, list(idxs), :].clone()
                z.zero_()
                z[:, :, list(idxs), :] = kept
                return z
        else:
            raise ValueError(kind)
        hooks.append((name, hook_fn))
    return hooks


def forward_logits(model, tokens, keep: list[tuple[int, int]] | None, kind: str):
    """keep 为 None 时不挂钩，走完整模型。keep 为空列表时全部注意力置零。"""
    import torch

    with torch.no_grad():
        if keep is None:
            return model(tokens)
        hooks = keep_attention_hooks(keep, model.cfg.n_layers, kind)
        return model.run_with_hooks(tokens, fwd_hooks=hooks)


def final_stats(logits, gold_id: int) -> dict:
    row = logits[0, -1]
    pred = int(row.argmax().item())
    return {
        "pred": pred,
        "correct": pred == gold_id,
        "gold_logit": float(row[gold_id].item()),
    }


def main():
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

    log("keep_circuit start")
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
        if "DemoOutN" not in spans or "DemoOut1" not in spans:
            continue
        gold_id = gold_first_token_id(tokenizer, gold)
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        base = final_stats(forward_logits(model, tokens, None, "pattern"), gold_id)
        if not base["correct"]:
            del tokens
            continue
        samples.append({"task_id": tid, "tokens": tokens, "gold_id": gold_id, "baseline": base})
        log(f"keep {len(samples)}/{TARGET_N} {tid}")

    if len(samples) < TARGET_N:
        raise SystemExit(f"only kept {len(samples)}")

    # 先确认「注意力置零」真的进了前向。pattern 钩子若无效，改走 hook_z。
    probe = samples[0]
    zero_pattern = final_stats(
        forward_logits(model, probe["tokens"], [], "pattern"), probe["gold_id"]
    )
    kind = "pattern"
    if abs(zero_pattern["gold_logit"] - probe["baseline"]["gold_logit"]) < 0.5:
        log(
            f"hook_pattern 未改变 logit "
            f"({probe['baseline']['gold_logit']:.3f} -> {zero_pattern['gold_logit']:.3f})，改用 hook_z"
        )
        kind = "z"
    else:
        log(
            f"hook_pattern 有效 "
            f"({probe['baseline']['gold_logit']:.3f} -> {zero_pattern['gold_logit']:.3f})"
        )

    conditions = [
        ("baseline", None),
        ("circuit_only", CIRCUIT),
        ("no_attention", []),
    ]
    bucket = {name: [] for name, _ in conditions}
    per_sample = []
    for sample in samples:
        rec = {"task_id": sample["task_id"]}
        for name, keep in conditions:
            if name == "baseline":
                stats = sample["baseline"]
            else:
                logits = forward_logits(model, sample["tokens"], keep, kind)
                stats = final_stats(logits, sample["gold_id"])
                del logits
            bucket[name].append(stats)
            rec[name] = {
                "correct": stats["correct"],
                "gold_logit": stats["gold_logit"],
                "pred": tokenizer.decode([stats["pred"]]),
            }
        per_sample.append(rec)
        log(
            f"{sample['task_id']} base={rec['baseline']['correct']} "
            f"circuit={rec['circuit_only']['correct']} "
            f"none={rec['no_attention']['correct']} "
            f"logit {rec['baseline']['gold_logit']:.2f} -> "
            f"{rec['circuit_only']['gold_logit']:.2f} / {rec['no_attention']['gold_logit']:.2f}"
        )
        del sample["tokens"]

    def pack(name):
        rows = bucket[name]
        n = len(rows)
        n_ok = sum(int(r["correct"]) for r in rows)
        return {
            "correct": n_ok,
            "n": n,
            "acc": n_ok / n,
            "mean_gold_logit": sum(r["gold_logit"] for r in rows) / n,
        }

    summary = {name: pack(name) for name, _ in conditions}
    summary["hook"] = kind
    summary["circuit"] = CIRCUIT
    summary["time"] = now_str()
    summary["task_ids"] = [s["task_id"] for s in per_sample]
    (TEMP / "keep_circuit_results.json").write_text(
        json.dumps({"summary": summary, "samples": per_sample}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    b, c, n = summary["baseline"], summary["circuit_only"], summary["no_attention"]
    lines = [
        "# 只保留电路头的注意力",
        "",
        f"- 时间：{summary['time']}",
        f"- 钩子：`hook_{kind}`。保留的头共 {len(CIRCUIT)} 个，其余头在全部层置零。MLP 不动。",
        f"- 样本：3 条示例、基线首 token 正确，n={b['n']}。正确答案指测试答案的第一格。",
        "",
        "| 条件 | 首 token 正确 | 金标 logit |",
        "|---|---:|---:|",
        f"| 全部头 | {b['correct']}/{b['n']} | {b['mean_gold_logit']:.3f} |",
        f"| 只留电路 | {c['correct']}/{c['n']} | {c['mean_gold_logit']:.3f} |",
        f"| 注意力全关 | {n['correct']}/{n['n']} | {n['mean_gold_logit']:.3f} |",
        "",
        "电路头：" + ", ".join(f"({L},{H})" for L, H in CIRCUIT),
        "",
    ]
    text = "\n".join(lines)
    (TEMP / "keep_circuit_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
