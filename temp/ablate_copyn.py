#!/usr/bin/env python3
"""预测最后一格的 100 条上，消融 FinalN-→CopyN 的头。"""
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


def summarize(name, heads, per):
    n = len(per)
    base = [p["base"] for p in per]
    ab = [p["ablated"] for p in per]
    deltas = [p["delta"] for p in per]
    return {
        "name": name,
        "n_heads": len(heads),
        "heads": heads,
        "mean_base": sum(base) / n,
        "mean_ablated": sum(ab) / n,
        "mean_delta": sum(deltas) / n,
        "min_delta": min(deltas),
        "max_delta": max(deltas),
        "base_correct": sum(1 for p in per if p["base_ok"]),
        "ablated_correct": sum(1 for p in per if p["ab_ok"]),
        "per": per,
    }


def main():
    from ablate_role import forward_logits
    from run_followup import free_cuda, gpu_mem, log, now_str

    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    from run_scat_targeted_attr import load_model
    log("ablate_copyn start")
    rows_head = json.loads((TEMP / "copyn_at_finaln_results.json").read_text())["rows"]
    strong = [(int(r["layer"]), int(r["head"])) for r in rows_head if r["beats"]]
    all58 = [(int(r["layer"]), int(r["head"])) for r in rows_head]
    prompts = [json.loads(line) for line in (TEMP / "finaln_minus_data.jsonl").read_text().splitlines() if line.strip()]
    log(f"strong={len(strong)} all={len(all58)} prompts={len(prompts)}")

    model, tokenizer = load_model()
    model.tokenizer = tokenizer

    buckets = {
        "strong": [],
        "all58": [],
    }
    for i, row in enumerate(prompts):
        gold_id = tokenizer.encode(str(int(row["last_digit"])), add_special_tokens=False)[0]
        tokens = model.to_tokens(row["prompt"], prepend_bos=False, padding_side="left")
        base = forward_logits(model, tokens, [])
        ab_s = forward_logits(model, tokens, strong)
        ab_a = forward_logits(model, tokens, all58)
        b = float(base[0, -1, gold_id].item())
        b_pred = int(base[0, -1].argmax().item())
        for key, ab in (("strong", ab_s), ("all58", ab_a)):
            a = float(ab[0, -1, gold_id].item())
            a_pred = int(ab[0, -1].argmax().item())
            buckets[key].append(
                {
                    "task_id": row["task_id"],
                    "last_digit": int(row["last_digit"]),
                    "base": b,
                    "ablated": a,
                    "delta": a - b,
                    "base_ok": b_pred == gold_id,
                    "ab_ok": a_pred == gold_id,
                }
            )
        del base, ab_s, ab_a, tokens
        if (i + 1) % 10 == 0:
            free_cuda()
            log(f"fwd {i + 1}/{len(prompts)} {gpu_mem()}")

    groups = [
        summarize("FinalN-→CopyN 47", strong, buckets["strong"]),
        summarize("Final→Copy 全部 58", all58, buckets["all58"]),
    ]
    out = {"time": now_str(), "n": len(prompts), "groups": groups}
    (TEMP / "ablate_copyn_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 消融 FinalN-→CopyN",
        "",
        f"- 时间：{out['time']}",
        f"- 数据：答案写到最后一格之前、末格原本预测正确的 {out['n']} 条。",
        "- 做法：同一层的头在整段序列上把 hook_z 置零，读最后一个位置的末格金标 logit。",
        "",
        "| 组 | 头数 | 金标 logit | Δ | 末格仍正确 |",
        "|---|---:|---|---:|---|",
    ]
    for g in groups:
        lines.append(
            f"| {g['name']} | {g['n_heads']} | {g['mean_base']:.3f} → {g['mean_ablated']:.3f} | "
            f"{g['mean_delta']:+.3f} | {g['base_correct']}/{out['n']} → {g['ablated_correct']}/{out['n']} |"
        )
        log(
            f"{g['name']} {g['mean_base']:.3f} → {g['mean_ablated']:.3f} "
            f"Δ {g['mean_delta']:+.3f} correct {g['base_correct']} → {g['ablated_correct']}"
        )
    lines += ["", "47 颗里掉得最多的 8 条：", "", "| 题 | 末格 | 基线 | 消融后 | Δ | 预测 |", "|---|---:|---:|---:|---:|---|"]
    worst = sorted(groups[0]["per"], key=lambda p: p["delta"])[:8]
    for p in worst:
        lines.append(
            f"| {p['task_id']} | {p['last_digit']} | {p['base']:.2f} | {p['ablated']:.2f} | "
            f"{p['delta']:+.3f} | {'对' if p['base_ok'] else '错'}→{'对' if p['ab_ok'] else '错'} |"
        )
    text = "\n".join(lines) + "\n"
    (TEMP / "ablate_copyn_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
