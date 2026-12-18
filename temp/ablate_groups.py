#!/usr/bin/env python3
"""按功能把找到的头一起消融，记录该功能位置和 Final 的金标 logit。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))
TEMP = ROOT / "temp"
TARGET_N = 20


def heads_from_ckpt() -> list[tuple[int, int]]:
    payload = json.loads((TEMP / "nout_minus_ckpt.json").read_text())
    return [(int(r["layer"]), int(r["head"])) for r in payload["found_demo2"]]


def groups() -> list[tuple[str, list[tuple[int, int]], str]]:
    return [
        ("Final→Copy", [(53, 19), (58, 59)], "Final"),
        ("Final→DemoOut1", [(41, 11)], "Final"),
        (
            "Final→Demo1Out1",
            [(41, 10), (28, 17), (42, 48), (47, 23), (42, 35), (35, 63), (41, 13), (52, 17)],
            "Final",
        ),
        (
            "Final→Demo2Out1",
            [(52, 26), (48, 19), (42, 36), (52, 30), (48, 7), (49, 9)],
            "Final",
        ),
        ("Final→Demo1Out1-", [(38, 38)], "Final"),
        ("Final→Demo2Out1-", [(36, 42)], "Final"),
        ("Final→DemoOut1-", [(36, 23)], "Final"),
        (
            "对应格归纳",
            [(42, 51), (42, 48), (45, 33), (41, 14), (49, 9)],
            "DemoOutN",
        ),
        ("DemoOutN-→Demo2OutN", heads_from_ckpt(), "DemoOutN-"),
        (
            "DemoOutN-→Demo1OutN",
            [(47, 23), (49, 9), (48, 7), (52, 17), (60, 29), (48, 10)],
            "DemoOutN-",
        ),
    ]


def main():
    from ablate_role import forward_logits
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

    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    log("ablate_groups start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    spec = groups()
    log("groups " + ", ".join(f"{name}:{len(heads)}" for name, heads, _ in spec))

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
        needed = ("DemoOut1", "DemoOutN", "Demo1Out1", "Demo2Out1")
        if any(k not in spans for k in needed):
            continue
        gold_id = gold_first_token_id(tokenizer, gold)
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        seq_len = int(tokens.shape[1])
        loc = apply_bos_shift(spans, n_encode, seq_len)
        out1 = int(loc["DemoOut1"])
        outn = int(loc["DemoOutN"])
        if not (0 <= out1 < seq_len - 1 and 0 < outn < seq_len - 1):
            del tokens
            continue
        positions = {
            "Final": seq_len - 1,
            "DemoOut1": out1,
            "DemoOutN": outn,
            "DemoOutN-": outn - 1,
        }
        golds = {
            "Final": gold_id,
            "DemoOut1": int(tokens[0, out1 + 1].item()),
            "DemoOutN": int(tokens[0, outn + 1].item()),
            "DemoOutN-": int(tokens[0, outn].item()),
        }
        base_logits = forward_logits(model, tokens, [])
        if int(base_logits[0, -1].argmax().item()) != gold_id:
            del tokens, base_logits
            continue
        base = {
            site: float(base_logits[0, positions[site], golds[site]].item())
            for site in positions
        }
        del base_logits
        samples.append(
            {"task_id": tid, "tokens": tokens, "positions": positions, "golds": golds, "base": base}
        )
        log(f"keep {len(samples)}/{TARGET_N} {tid}")

    if len(samples) < TARGET_N:
        raise SystemExit(f"only kept {len(samples)}")

    summary = []
    for name, heads, site in spec:
        deltas = []
        final_deltas = []
        still = 0
        for sample in samples:
            logits = forward_logits(model, sample["tokens"], heads)
            pos = sample["positions"][site]
            gid = sample["golds"][site]
            got = float(logits[0, pos, gid].item())
            deltas.append(got - sample["base"][site])
            fpos = sample["positions"]["Final"]
            fgid = sample["golds"]["Final"]
            final_deltas.append(float(logits[0, fpos, fgid].item()) - sample["base"]["Final"])
            still += int(int(logits[0, fpos].argmax().item()) == fgid)
            del logits
        n = len(samples)
        rec = {
            "name": name,
            "n_heads": len(heads),
            "heads": heads,
            "site": site,
            "mean_base": sum(s["base"][site] for s in samples) / n,
            "mean_delta": sum(deltas) / n,
            "mean_final_delta": sum(final_deltas) / n,
            "final_still_correct": still,
        }
        summary.append(rec)
        log(
            f"{name} heads={len(heads)} site={site} "
            f"d={rec['mean_delta']:+.3f} dFinal={rec['mean_final_delta']:+.3f} "
            f"still={still}/{n}"
        )

    for sample in samples:
        del sample["tokens"]

    payload = {"time": now_str(), "n": len(samples), "groups": summary}
    (TEMP / "ablate_groups_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 按功能一起消融",
        "",
        f"- 时间：{payload['time']}",
        f"- 样本：3 条示例、基线第一格正确，n={len(samples)}。",
        "- 每一行是该功能下找到的头同时把 hook_z 置零。",
        "- Δ 是计分位置的金标 logit 变化。ΔFinal 是测试答案第一格的金标 logit 变化。",
        "",
        "| 功能 | 头数 | 计分位置 | 基线 logit | Δ | ΔFinal | 第一格仍正确 |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for rec in summary:
        lines.append(
            f"| {rec['name']} | {rec['n_heads']} | {rec['site']} | {rec['mean_base']:.2f} | "
            f"{rec['mean_delta']:+.3f} | {rec['mean_final_delta']:+.3f} | "
            f"{rec['final_still_correct']}/{len(samples)} |"
        )
    text = "\n".join(lines) + "\n"
    (TEMP / "ablate_groups_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
