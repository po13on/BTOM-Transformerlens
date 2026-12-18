#!/usr/bin/env python3
"""预测第一格：只保留关系扫描里找到的头，其余注意力头置零。"""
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


def found_heads() -> list[tuple[int, int]]:
    rels = json.loads((TEMP / "scan_relations_results.json").read_text())["relations"]
    heads = sorted({(int(h["layer"]), int(h["head"])) for r in rels for h in r["heads"]})
    return heads


def keep_hooks(keep: list[tuple[int, int]], n_layers: int, kind: str):
    by_layer: dict[int, tuple[int, ...]] = {}
    for layer, head in keep:
        by_layer.setdefault(int(layer), ())
        by_layer[layer] = tuple(sorted(set(by_layer[layer] + (int(head),))))
    hooks = []
    for layer in range(n_layers):
        idxs = by_layer.get(layer, ())
        if kind == "z":
            name = f"blocks.{layer}.attn.hook_z"

            def hook_fn(z, hook, head_idx=idxs):
                z = z.clone()
                if not head_idx:
                    z.zero_()
                    return z
                kept = z[:, :, list(head_idx), :].clone()
                z.zero_()
                z[:, :, list(head_idx), :] = kept
                return z
        elif kind == "pattern":
            name = f"blocks.{layer}.attn.hook_pattern"

            def hook_fn(pattern, hook, head_idx=idxs):
                pattern = pattern.clone()
                if not head_idx:
                    pattern.zero_()
                    return pattern
                kept = pattern[:, list(head_idx), :, :].clone()
                pattern.zero_()
                pattern[:, list(head_idx), :, :] = kept
                return pattern
        else:
            raise ValueError(kind)
        hooks.append((name, hook_fn))
    return hooks


def forward_logits(model, tokens, keep, kind: str):
    import torch

    with torch.no_grad():
        if keep is None:
            return model(tokens)
        return model.run_with_hooks(tokens, fwd_hooks=keep_hooks(keep, model.cfg.n_layers, kind))


def final_stats(logits, gold_id: int) -> dict:
    row = logits[0, -1]
    pred = int(row.argmax().item())
    return {"pred": pred, "correct": pred == gold_id, "gold_logit": float(row[gold_id].item())}


def main():
    from export_mtm_csv import chat_kwargs
    from run_followup import build_prompt, free_cuda, gold_first_token_id, gpu_mem, log, now_str

    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    from run_scat_targeted_attr import load_model

    log("keep_found start")
    keep = found_heads()
    meta = json.loads((TEMP / "scan_relations_results.json").read_text())
    task_ids = meta["task_ids"]
    log(f"keep {len(keep)} heads, samples {len(task_ids)}")

    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())

    samples = []
    for tid in task_ids:
        task = json.loads(json.dumps(challenges[tid]))
        gold = solutions[tid][0]
        prompt = build_prompt(task, tokenizer, ck)
        gold_id = gold_first_token_id(tokenizer, gold)
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        base = final_stats(forward_logits(model, tokens, None, "z"), gold_id)
        samples.append({"task_id": tid, "tokens": tokens, "gold_id": gold_id, "baseline": base})
        log(f"base {len(samples)}/{len(task_ids)} {tid} logit={base['gold_logit']:.2f} ok={base['correct']}")

    probe = samples[0]
    zero_z = final_stats(forward_logits(model, probe["tokens"], [], "z"), probe["gold_id"])
    kind = "z"
    if abs(zero_z["gold_logit"] - probe["baseline"]["gold_logit"]) < 0.5:
        zero_p = final_stats(forward_logits(model, probe["tokens"], [], "pattern"), probe["gold_id"])
        log(
            f"hook_z 几乎没动 logit ({probe['baseline']['gold_logit']:.3f} -> {zero_z['gold_logit']:.3f})，"
            f"pattern -> {zero_p['gold_logit']:.3f}"
        )
        if abs(zero_p["gold_logit"] - probe["baseline"]["gold_logit"]) >= 0.5:
            kind = "pattern"
    log(f"use hook_{kind} zero {probe['baseline']['gold_logit']:.3f} -> {final_stats(forward_logits(model, probe['tokens'], [], kind), probe['gold_id'])['gold_logit']:.3f}")

    per = []
    for i, sample in enumerate(samples):
        kept = final_stats(forward_logits(model, sample["tokens"], keep, kind), sample["gold_id"])
        none = final_stats(forward_logits(model, sample["tokens"], [], kind), sample["gold_id"])
        base = sample["baseline"]
        per.append(
            {
                "task_id": sample["task_id"],
                "base": base["gold_logit"],
                "kept": kept["gold_logit"],
                "none": none["gold_logit"],
                "delta": kept["gold_logit"] - base["gold_logit"],
                "base_ok": base["correct"],
                "kept_ok": kept["correct"],
                "none_ok": none["correct"],
                "base_pred": tokenizer.decode([base["pred"]]),
                "kept_pred": tokenizer.decode([kept["pred"]]),
            }
        )
        del sample["tokens"]
        if (i + 1) % 5 == 0:
            free_cuda()
        log(
            f"{sample['task_id']} {base['gold_logit']:.2f} -> {kept['gold_logit']:.2f} "
            f"(off {none['gold_logit']:.2f}) {int(base['correct'])}->{int(kept['correct'])}"
        )

    n = len(per)

    def mean(key):
        return sum(p[key] for p in per) / n

    out = {
        "time": now_str(),
        "hook": kind,
        "n": n,
        "n_heads": len(keep),
        "task_ids": task_ids,
        "mean_base": mean("base"),
        "mean_kept": mean("kept"),
        "mean_none": mean("none"),
        "mean_delta": mean("delta"),
        "base_correct": sum(1 for p in per if p["base_ok"]),
        "kept_correct": sum(1 for p in per if p["kept_ok"]),
        "none_correct": sum(1 for p in per if p["none_ok"]),
        "per": per,
    }
    (TEMP / "keep_found_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# 只保留找到的注意力头",
        "",
        f"- 时间：{out['time']}",
        f"- 数据：预测测试答案第一格，关系扫描用过的 {n} 条，3 条示例。",
        f"- 头：各注意关系里记下的头，去重后 {len(keep)} 颗。其余头的 hook_{kind} 置零，MLP 不动。",
        f"- 金标 logit：全部头 {out['mean_base']:.3f}，只留这些头 {out['mean_kept']:.3f}（Δ {out['mean_delta']:+.3f}），注意力全关 {out['mean_none']:.3f}。",
        f"- 第一格仍正确：{out['base_correct']}/{n} → {out['kept_correct']}/{n}。注意力全关 {out['none_correct']}/{n}。",
        "",
        "| 题 | 全部头 | 只留找到的头 | Δ | 注意力全关 | 预测 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for p in per:
        lines.append(
            f"| {p['task_id']} | {p['base']:.2f} | {p['kept']:.2f} | {p['delta']:+.3f} | {p['none']:.2f} | "
            f"{'对' if p['base_ok'] else '错'}→{'对' if p['kept_ok'] else '错'} |"
        )
    text = "\n".join(lines) + "\n"
    (TEMP / "keep_found_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    log(f"DONE {gpu_mem()}")


if __name__ == "__main__":
    main()
