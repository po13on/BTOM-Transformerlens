#!/usr/bin/env python3
"""按头的定义位置做 hook_z 消融，看金标 logit 是否掉在该位置上。

每个头在整段序列上置零。同一条前向里读三个位置的金标 logit：
- Final：预测测试答案第一格
- DemoOutN-：预测末例 Output 最后一格（该格的前一个 token）
- DemoOut1：预测末例 Output 第一格的下一个 token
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

# (名字, 头列表, 该定位声称起作用的位置)
HEADS = [
    ("baseline", [], None),
    ("control_(0,0)", [(0, 0)], None),
    ("copy_(53,19)", [(53, 19)], "Final"),
    ("copy_(58,59)", [(58, 59)], "Final"),
    ("write1_(41,11)", [(41, 11)], "Final"),
    ("prewrite_(38,38)", [(38, 38)], "Final"),
    ("weak_outn_(42,54)", [(42, 54)], "Final"),
    ("weak_qlast_(54,59)", [(54, 59)], "Final"),
    ("nminus_(42,36)", [(42, 36)], "DemoOutN-"),
    ("nminus_(41,9)", [(41, 9)], "DemoOutN-"),
    ("induct_(45,33)", [(45, 33)], "DemoOut"),
    ("induct_(41,14)", [(41, 14)], "DemoOut"),
]
SITES = ("Final", "DemoOutN-", "DemoOut1")
TARGET_N = 20


def ablate_heads_hooks(heads: list[tuple[int, int]]):
    """把指定 (层, 头) 的 hook_z 在所有位置置零。

    返回 run_with_hooks 用的 fwd_hooks。同一层的多个头合成一个钩子。
    z 的形状是 [batch, 位置, 头, d_head]。
    """
    by_layer: dict[int, list[int]] = {}
    for layer, head in heads:
        by_layer.setdefault(int(layer), []).append(int(head))

    hooks = []
    for layer, idxs in by_layer.items():
        keep = tuple(idxs)

        def hook_fn(z, hook, head_idx=keep):
            z = z.clone()
            z[:, :, list(head_idx), :] = 0
            return z

        hooks.append((f"blocks.{layer}.attn.hook_z", hook_fn))
    return hooks


def forward_logits(model, tokens, heads: list[tuple[int, int]]):
    """消融指定头后返回 logits。heads 为空则是基线。"""
    import torch

    hooks = ablate_heads_hooks(heads)
    with torch.no_grad():
        if hooks:
            return model.run_with_hooks(tokens, fwd_hooks=hooks)
        return model(tokens)


def site_positions(loc: dict, seq_len: int) -> dict[str, int] | None:
    """三个计分位置。DemoOutN- 不在标注表里，取已对齐的 DemoOutN 前一格。"""
    final = int(loc["Final"])
    out_n = int(loc["DemoOutN"])
    out_1 = int(loc["DemoOut1"])
    nminus = out_n - 1
    if not (0 <= nminus < seq_len and 0 <= out_1 < seq_len - 1 and final == seq_len - 1):
        return None
    if out_n <= 0 or out_n >= seq_len:
        return None
    return {"Final": final, "DemoOutN-": nminus, "DemoOut1": out_1}


def gold_ids(tokens, loc: dict, positions: dict[str, int], first_id: int) -> dict[str, int]:
    """各位置要预测的 token。Final 是测试答案第一格，其余是提示里的下一个 token。"""
    ids = tokens[0]
    return {
        "Final": int(first_id),
        "DemoOutN-": int(ids[int(loc["DemoOutN"])].item()),
        "DemoOut1": int(ids[positions["DemoOut1"] + 1].item()),
    }


def read_site_logits(logits, positions: dict[str, int], gold: dict[str, int]) -> dict[str, dict]:
    out = {}
    for site, pos in positions.items():
        row = logits[0, pos]
        gid = gold[site]
        pred = int(row.argmax().item())
        out[site] = {
            "gold_logit": float(row[gid].item()),
            "correct": pred == gid,
        }
    return out


def judge(delta_claim: float, delta_other: float, delta_control: float) -> str:
    """负的 delta 表示拿掉这个头后金标 logit 下降。"""
    if delta_claim > -0.05 and delta_other > -0.05:
        return "无分辨"
    if delta_claim < delta_control - 0.05 and delta_claim < delta_other - 0.05:
        return "符合"
    if delta_claim < -0.05 and delta_claim <= delta_other:
        return "部分符合"
    return "不符合"


def main():
    from run_followup import (
        apply_bos_shift,
        build_prompt,
        gold_first_token_id,
        locate_and_alias,
        log,
        now_str,
    )
    from export_mtm_csv import chat_kwargs
    from run_scat_targeted_attr import load_model
    import json as _json

    log("ablate_role start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    challenges = _json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = _json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())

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
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        seq_len = int(tokens.shape[1])
        loc = apply_bos_shift(spans, n_encode, seq_len)
        positions = site_positions(loc, seq_len)
        if positions is None:
            continue
        gids = gold_ids(tokens, loc, positions, gold_id)
        base = forward_logits(model, tokens, [])
        base_stats = read_site_logits(base, positions, gids)
        del base
        if not base_stats["Final"]["correct"]:
            del tokens
            continue
        samples.append(
            {
                "task_id": tid,
                "tokens": tokens,
                "positions": positions,
                "gold": gids,
                "baseline": base_stats,
            }
        )
        log(f"keep {len(samples)}/{TARGET_N} {tid} seq={seq_len}")

    if len(samples) < TARGET_N:
        raise SystemExit(f"only kept {len(samples)}")

    acc = {name: {site: [] for site in SITES} for name, _, _ in HEADS}
    for sample in samples:
        for name, heads, _claim in HEADS:
            if name == "baseline":
                stats = sample["baseline"]
            else:
                logits = forward_logits(model, sample["tokens"], heads)
                stats = read_site_logits(logits, sample["positions"], sample["gold"])
                del logits
            for site in SITES:
                acc[name][site].append(stats[site]["gold_logit"])
        log(f"ablated {sample['task_id']}")
        del sample["tokens"]

    def mean(xs):
        return sum(xs) / len(xs)

    base_mean = {site: mean(acc["baseline"][site]) for site in SITES}
    control_delta = {
        site: mean(acc["control_(0,0)"][site]) - base_mean[site] for site in SITES
    }
    rows = []
    for name, heads, claim in HEADS:
        if claim is None:
            continue
        deltas = {site: mean(acc[name][site]) - base_mean[site] for site in SITES}
        if claim == "Final":
            delta_claim = deltas["Final"]
            delta_other = min(deltas["DemoOutN-"], deltas["DemoOut1"])
            delta_ctrl = control_delta["Final"]
        elif claim == "DemoOutN-":
            delta_claim = deltas["DemoOutN-"]
            delta_other = deltas["Final"]
            delta_ctrl = control_delta["DemoOutN-"]
        else:
            delta_claim = min(deltas["DemoOut1"], deltas["DemoOutN-"])
            delta_other = deltas["Final"]
            delta_ctrl = min(control_delta["DemoOut1"], control_delta["DemoOutN-"])
        rows.append(
            {
                "name": name,
                "heads": heads,
                "claim": claim,
                "delta": deltas,
                "verdict": judge(delta_claim, delta_other, delta_ctrl),
            }
        )

    payload = {
        "n": len(samples),
        "task_ids": [s["task_id"] for s in samples],
        "baseline_logit": base_mean,
        "control_delta": control_delta,
        "rows": rows,
        "time": now_str(),
    }
    (TEMP / "ablate_role_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 按定位位置的 hook_z 消融",
        "",
        f"- 时间：{payload['time']}",
        f"- 样本：3 条示例、首 token 正确，n={payload['n']}",
        "- 数字是消融后金标 logit 减去基线。负值表示拿掉这个头后，该位置更不像金标。",
        "- 符合：声称位置的下降超过对照头 (0,0)，并且超过该头在其他位置上的下降。",
        "- 无分辨：声称位置和其他位置的下降都不到 0.05。",
        "",
        "| 头 | 声称位置 | ΔFinal | ΔDemoOutN- | ΔDemoOut1 | 结论 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        d = row["delta"]
        lines.append(
            f"| {row['name']} | {row['claim']} | {d['Final']:+.4f} | "
            f"{d['DemoOutN-']:+.4f} | {d['DemoOut1']:+.4f} | {row['verdict']} |"
        )
    lines += [
        "",
        f"基线金标 logit：Final {base_mean['Final']:.3f}，"
        f"DemoOutN- {base_mean['DemoOutN-']:.3f}，"
        f"DemoOut1 {base_mean['DemoOut1']:.3f}。",
        f"对照头 (0,0)：Final {control_delta['Final']:+.4f}，"
        f"DemoOutN- {control_delta['DemoOutN-']:+.4f}，"
        f"DemoOut1 {control_delta['DemoOut1']:+.4f}。",
        "",
    ]
    text = "\n".join(lines)
    (TEMP / "ablate_role_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
