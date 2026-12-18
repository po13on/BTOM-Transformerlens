#!/usr/bin/env python3
"""预测最后一格的 100 条上，消融 FinalN-→DemoOutN 的 23 颗头。"""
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


def main():
    import torch

    from ablate_role import forward_logits
    from run_followup import free_cuda, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    log("ablate_finaln start")
    found = json.loads((TEMP / "finaln_minus_results.json").read_text())["found"]
    heads = [(int(r["layer"]), int(r["head"])) for r in found]
    rows = [json.loads(line) for line in (TEMP / "finaln_minus_data.jsonl").read_text().splitlines() if line.strip()]
    log(f"heads={len(heads)} prompts={len(rows)}")

    model, tokenizer = load_model()
    model.tokenizer = tokenizer

    base_logits = []
    ab_logits = []
    base_ok = 0
    ab_ok = 0
    per = []
    for i, row in enumerate(rows):
        gold_id = tokenizer.encode(str(int(row["last_digit"])), add_special_tokens=False)[0]
        tokens = model.to_tokens(row["prompt"], prepend_bos=False, padding_side="left")
        base = forward_logits(model, tokens, [])
        ab = forward_logits(model, tokens, heads)
        b = float(base[0, -1, gold_id].item())
        a = float(ab[0, -1, gold_id].item())
        b_pred = int(base[0, -1].argmax().item())
        a_pred = int(ab[0, -1].argmax().item())
        base_ok += int(b_pred == gold_id)
        ab_ok += int(a_pred == gold_id)
        base_logits.append(b)
        ab_logits.append(a)
        per.append(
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
        del base, ab, tokens
        if (i + 1) % 10 == 0:
            free_cuda()
            log(f"fwd {i+1}/{len(rows)} {gpu_mem()}")

    n = len(per)
    mean_base = sum(base_logits) / n
    mean_ab = sum(ab_logits) / n
    deltas = [p["delta"] for p in per]
    out = {
        "time": now_str(),
        "n": n,
        "n_heads": len(heads),
        "heads": heads,
        "mean_base": mean_base,
        "mean_ablated": mean_ab,
        "mean_delta": mean_ab - mean_base,
        "min_delta": min(deltas),
        "max_delta": max(deltas),
        "base_correct": base_ok,
        "ablated_correct": ab_ok,
        "per": per,
    }
    (TEMP / "ablate_finaln_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    worst = sorted(per, key=lambda p: p["delta"])[:8]
    lines = [
        "# 消融 FinalN-→DemoOutN",
        "",
        f"- 时间：{out['time']}",
        f"- 数据：答案写到最后一格之前、末格原本预测正确的 {n} 条。",
        f"- 头：FinalN-→DemoOutN 压过对照的 {len(heads)} 颗，一起把 hook_z 置零。",
        f"- 金标 logit：{mean_base:.3f} → {mean_ab:.3f}（Δ {out['mean_delta']:+.3f}）。",
        f"- 单条 Δ 最小 {out['min_delta']:+.3f}，最大 {out['max_delta']:+.3f}。",
        f"- 末格仍正确：{base_ok}/{n} → {ab_ok}/{n}。",
        "",
        "掉得最多的 8 条：",
        "",
        "| 题 | 末格 | 基线 | 消融后 | Δ | 预测 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for p in worst:
        lines.append(
            f"| {p['task_id']} | {p['last_digit']} | {p['base']:.2f} | {p['ablated']:.2f} | "
            f"{p['delta']:+.3f} | {'对' if p['base_ok'] else '错'}→{'对' if p['ab_ok'] else '错'} |"
        )
    text = "\n".join(lines) + "\n"
    (TEMP / "ablate_finaln_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
