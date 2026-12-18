#!/usr/bin/env python3
"""同时消融全部 Final→正确答案（Copy）头，看第一格金标 logit。"""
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
sys.path.insert(0, str(ROOT / "temp"))
TEMP = ROOT / "temp"

# 矩阵核对里 Final→Copy 判为符合的全部头。正确答案第一格就是 Copy。
COPY_HEADS = [(53, 19), (58, 59)]
TARGET_N = 20


def main():
    from ablate_role import forward_logits
    from export_mtm_csv import chat_kwargs
    from run_followup import (
        build_prompt,
        gold_first_token_id,
        locate_and_alias,
        log,
        now_str,
    )
    from run_scat_targeted_attr import load_model

    log("ablate_copy_group start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())

    rows = []
    for tid, task in challenges.items():
        if tid not in solutions or len(rows) >= TARGET_N:
            break
        gold = solutions[tid][0]
        task = dict(task)
        task["test"] = [dict(task["test"][0])]
        task["test"][0]["output"] = [[int(v) for v in row] for row in gold]
        prompt = build_prompt(task, tokenizer, ck)
        spans = locate_and_alias(prompt, task, tokenizer, two_shot=False)
        if "Copy" not in spans:
            continue
        gold_id = gold_first_token_id(tokenizer, gold)
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        base = forward_logits(model, tokens, [])
        ablated = forward_logits(model, tokens, COPY_HEADS)
        b_row = base[0, -1]
        a_row = ablated[0, -1]
        b_pred = int(b_row.argmax().item())
        a_pred = int(a_row.argmax().item())
        if b_pred != gold_id:
            del tokens, base, ablated
            continue
        rec = {
            "task_id": tid,
            "base_logit": float(b_row[gold_id].item()),
            "ablated_logit": float(a_row[gold_id].item()),
            "delta": float(a_row[gold_id].item() - b_row[gold_id].item()),
            "still_correct": a_pred == gold_id,
            "base_tok": tokenizer.decode([b_pred]),
            "ablated_tok": tokenizer.decode([a_pred]),
        }
        rows.append(rec)
        del tokens, base, ablated
        log(
            f"{len(rows)}/{TARGET_N} {tid} {rec['base_logit']:.2f} -> "
            f"{rec['ablated_logit']:.2f} ({rec['delta']:+.3f}) "
            f"{rec['base_tok']!r}->{rec['ablated_tok']!r}"
        )

    n = len(rows)
    if n < TARGET_N:
        raise SystemExit(f"only kept {n}")
    mean_base = sum(r["base_logit"] for r in rows) / n
    mean_ab = sum(r["ablated_logit"] for r in rows) / n
    mean_d = sum(r["delta"] for r in rows) / n
    n_ok = sum(int(r["still_correct"]) for r in rows)
    payload = {
        "time": now_str(),
        "heads": COPY_HEADS,
        "n": n,
        "still_correct": n_ok,
        "mean_base_logit": mean_base,
        "mean_ablated_logit": mean_ab,
        "mean_delta": mean_d,
        "rows": rows,
    }
    (TEMP / "ablate_copy_group_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 同时消融全部 Final→正确答案头",
        "",
        f"- 时间：{payload['time']}",
        "- 头：(53,19)、(58,59)。二者都是 Final→Copy，且 10 条矩阵核对为符合。",
        f"- 样本：3 条示例、基线第一格正确，n={n}。",
        "- 两个头的 hook_z 在全部位置一起置零。",
        "",
        f"金标 logit：{mean_base:.3f} → {mean_ab:.3f}（Δ {mean_d:+.3f}）。",
        f"消融后第一格仍正确：{n_ok}/{n}。",
        "",
        "| 题 | 基线 logit | 消融后 | Δ | 预测 |",
        "|---|---:|---:|---:|---|",
    ]
    for rec in rows:
        lines.append(
            f"| {rec['task_id']} | {rec['base_logit']:.2f} | {rec['ablated_logit']:.2f} | "
            f"{rec['delta']:+.3f} | {rec['base_tok']}→{rec['ablated_tok']} |"
        )
    text = "\n".join(lines) + "\n"
    (TEMP / "ablate_copy_group_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
