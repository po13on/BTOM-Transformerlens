#!/usr/bin/env python3
"""全头重扫 Final→Copy，再把超过对照格的头按强度一起消融。"""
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
# 旧门槛 0.15 只留下 (53,19)、(58,59)。这次从 0.02 起收。
FLOOR = 0.02
CONTROLS = (
    "DemoOut1",
    "DemoOutN",
    "Demo1Out1",
    "Demo2Out1",
    "QLast",
    "WinDigit",
    "DemoCopy",
    "Final",
)
REQUIRED = ("Copy", "DemoOut1", "DemoOutN", "Demo1Out1", "Demo2Out1", "QLast", "Final")


def main():
    import numpy as np
    import torch

    from ablate_role import forward_logits
    from export_mtm_csv import chat_kwargs
    from run_followup import (
        apply_bos_shift,
        build_prompt,
        free_cuda,
        gold_first_token_id,
        gpu_mem,
        locate_and_alias,
        log,
        now_str,
    )
    from run_scat_targeted_attr import load_model

    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    log("find_copy_heads start")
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
        if any(k not in spans for k in REQUIRED):
            continue
        gold_id = gold_first_token_id(tokenizer, gold)
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        seq_len = int(tokens.shape[1])
        loc = apply_bos_shift(spans, n_encode, seq_len)
        positions = {}
        ok = True
        for key in ("Copy",) + CONTROLS:
            if key not in loc or not isinstance(loc[key], int):
                if key in REQUIRED or key == "Copy":
                    ok = False
                    break
                continue
            pos = int(loc[key])
            if not (0 <= pos < seq_len):
                if key in REQUIRED or key == "Copy":
                    ok = False
                    break
                continue
            positions[key] = pos
        if not ok or "Copy" not in positions:
            del tokens
            continue
        if int(loc["Final"]) != seq_len - 1:
            del tokens
            continue
        base_logits = forward_logits(model, tokens, [])
        pred = int(base_logits[0, -1].argmax().item())
        if pred != gold_id:
            del tokens, base_logits
            continue
        samples.append(
            {
                "task_id": tid,
                "tokens": tokens,
                "positions": positions,
                "gold_id": gold_id,
                "base_logit": float(base_logits[0, -1, gold_id].item()),
            }
        )
        del base_logits
        log(f"keep {len(samples)}/{TARGET_N} {tid} {gpu_mem()}")

    if len(samples) < TARGET_N:
        raise SystemExit(f"only kept {len(samples)}")

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    keys = ("Copy",) + CONTROLS
    acc = {k: np.zeros((n_layers, n_heads), dtype=np.float64) for k in keys}
    cnt = {k: np.zeros((n_layers, n_heads), dtype=np.int32) for k in keys}
    hits = np.zeros((n_layers, n_heads), dtype=np.int32)
    hit_n = np.zeros((n_layers, n_heads), dtype=np.int32)

    for i, sample in enumerate(samples):
        log(f"scan {i+1}/{len(samples)} {sample['task_id']} {gpu_mem()}")
        tokens = sample["tokens"]
        dst = sample["positions"]["Final"]
        copy_at = sample["positions"]["Copy"]
        for layer in range(n_layers):
            name = f"blocks.{layer}.attn.hook_pattern"
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens, names_filter=[name])
            pat = cache[name]
            if pat.dim() == 4:
                pat = pat[0]
            row = pat[:, dst, :]
            argmax = row.argmax(dim=-1)
            hits[layer] += (argmax == copy_at).detach().cpu().numpy().astype(np.int32)
            hit_n[layer] += 1
            for key, src in sample["positions"].items():
                if key not in acc:
                    continue
                acc[key][layer] += row[:, src].detach().float().cpu().numpy()
                cnt[key][layer] += 1
            del cache, pat, row, argmax
            if layer % 16 == 15:
                free_cuda()
        free_cuda()

    rows = []
    with np.errstate(invalid="ignore", divide="ignore"):
        means = {
            k: np.divide(acc[k], cnt[k], out=np.full_like(acc[k], np.nan), where=cnt[k] > 0)
            for k in keys
        }
        rate = np.divide(hits, hit_n, out=np.full_like(acc["Copy"], np.nan), where=hit_n > 0)
    for layer in range(n_layers):
        for head in range(n_heads):
            if cnt["Copy"][layer, head] == 0:
                continue
            score = float(means["Copy"][layer, head])
            controls = {}
            for key in CONTROLS:
                if cnt[key][layer, head] == 0:
                    continue
                controls[key] = float(means[key][layer, head])
            rival = max(controls.values()) if controls else 1.0
            rival_name = max(controls, key=controls.get) if controls else ""
            rows.append(
                {
                    "layer": layer,
                    "head": head,
                    "score": score,
                    "argmax_rate": float(rate[layer, head]),
                    "n": int(cnt["Copy"][layer, head]),
                    "rival": rival,
                    "rival_name": rival_name,
                    "beats": score > rival,
                    "controls": controls,
                }
            )
    rows.sort(key=lambda d: d["score"], reverse=True)
    found = [r for r in rows if r["beats"] and r["score"] >= FLOOR]
    log(f"found {len(found)} heads with Final→Copy >= {FLOOR} and above controls")
    for rec in found[:30]:
        log(
            f"  ({rec['layer']},{rec['head']}) {rec['score']:.4f} "
            f"argmax={rec['argmax_rate']:.2f} rival {rec['rival_name']}={rec['rival']:.4f}"
        )

    # 按分数从高到低，成倍扩大消融集合，看 logit 从哪一档开始动。
    sizes = []
    n_found = len(found)
    size = 2
    while size < n_found:
        sizes.append(size)
        size *= 2
    if n_found:
        sizes.append(n_found)
    if not sizes:
        sizes = [0]

    summary = []
    base_mean = sum(s["base_logit"] for s in samples) / len(samples)
    for k in sizes:
        heads = [(r["layer"], r["head"]) for r in found[:k]]
        deltas = []
        still = 0
        for sample in samples:
            logits = forward_logits(model, sample["tokens"], heads)
            row = logits[0, -1]
            got = float(row[sample["gold_id"]].item())
            deltas.append(got - sample["base_logit"])
            still += int(int(row.argmax().item()) == sample["gold_id"])
            del logits
        rec = {
            "k": k,
            "heads": heads,
            "mean_delta": sum(deltas) / len(deltas),
            "min_delta": min(deltas),
            "max_delta": max(deltas),
            "still_correct": still,
        }
        summary.append(rec)
        log(
            f"ablate top {k}: d={rec['mean_delta']:+.3f} "
            f"min={rec['min_delta']:+.3f} still={still}/{len(samples)}"
        )
        free_cuda()

    for sample in samples:
        del sample["tokens"]

    payload = {
        "time": now_str(),
        "n": len(samples),
        "floor": FLOOR,
        "n_found": len(found),
        "top40": [
            {kk: vv for kk, vv in r.items() if kk != "controls"}
            | {"controls": r["controls"]}
            for r in rows[:40]
        ],
        "found": found,
        "ablation": summary,
        "mean_base": base_mean,
    }
    (TEMP / "find_copy_heads_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 全头重扫 Final→Copy 并消融",
        "",
        f"- 时间：{payload['time']}",
        f"- 样本：3 条示例、有 Copy 格、基线第一格正确，n={len(samples)}。",
        f"- 基线金标 logit：{base_mean:.2f}。",
        "- 分数是 Final 这个 query 对 Copy 这一格的注意力质量，64 层 × 64 头全部量过。",
        f"- 收录：分数 ≥ {FLOOR}，并且高于 DemoOut1、DemoOutN、Demo1Out1、Demo2Out1、QLast、WinDigit、DemoCopy、Final 自身里实际量到的每一格。",
        f"- 收录头数：{len(found)}。",
        "",
        "## 分数最高的 20 个头",
        "",
        "| 头 | Final→Copy | 最高点落在 Copy | 最强对照 | 对照分数 | 收录 |",
        "|---|---:|---:|---|---:|---|",
    ]
    for rec in rows[:20]:
        mark = "是" if rec in found or (rec["beats"] and rec["score"] >= FLOOR) else "否"
        lines.append(
            f"| ({rec['layer']},{rec['head']}) | {rec['score']:.4f} | {rec['argmax_rate']:.2f} | "
            f"{rec['rival_name']} | {rec['rival']:.4f} | {mark} |"
        )
    lines += [
        "",
        "## 一起消融",
        "",
        "每一行把分数最高的前 k 个收录头同时把 hook_z 置零。Δ 是测试答案第一格的金标 logit 变化。",
        "",
        "| 消融头数 | 基线 logit | Δ | 单条最小 Δ | 第一格仍正确 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for rec in summary:
        lines.append(
            f"| {rec['k']} | {base_mean:.2f} | {rec['mean_delta']:+.3f} | "
            f"{rec['min_delta']:+.3f} | {rec['still_correct']}/{len(samples)} |"
        )
    if found:
        listed = ", ".join(f"({r['layer']},{r['head']})" for r in found)
        lines += ["", f"收录头（按分数）：{listed}", ""]
    text = "\n".join(lines) + "\n"
    (TEMP / "find_copy_heads_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
