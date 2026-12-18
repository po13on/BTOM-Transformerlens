#!/usr/bin/env python3
"""预测最后一格的 100 条上，看 Final→Copy 的头在 FinalN- 是否仍读 Copy。"""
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
KEYS = ("Copy", "DemoOutN", "DemoOut1", "Demo1Out1", "Demo2Out1", "QLast", "WinDigit", "FinalN-")


def positions_of(loc: dict, seq_len: int) -> dict[str, int]:
    pos = {}
    for key, val in loc.items():
        if isinstance(val, int) and 0 <= int(val) < seq_len:
            pos[key] = int(val)
    pos["FinalN-"] = seq_len - 1
    return pos


def main():
    import numpy as np
    import torch

    from export_mtm_csv import locate_attribution_spans
    from run_followup import apply_bos_shift, free_cuda, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    log("copy_at_finaln start")
    rel = [
        r
        for r in json.loads((TEMP / "scan_relations_results.json").read_text())["relations"]
        if r["name"] == "Final→Copy" and r["tier"] == "强"
    ][0]
    heads = [(int(h["layer"]), int(h["head"])) for h in rel["heads"]]
    prompts = [json.loads(line) for line in (TEMP / "finaln_minus_data.jsonl").read_text().splitlines() if line.strip()]
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    layers = sorted({L for L, _ in heads})
    log(f"heads={len(heads)} layers={layers} prompts={len(prompts)}")

    model, tokenizer = load_model()
    model.tokenizer = tokenizer

    samples = []
    for row in prompts:
        tid = row["task_id"]
        task = json.loads(json.dumps(challenges[tid]))
        task["test"][0]["output"] = [[int(v) for v in r] for r in solutions[tid][0]]
        prompt = row["prompt"]
        spans = dict(locate_attribution_spans(prompt, task, tokenizer))
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        seq_len = int(tokens.shape[1])
        pos = positions_of(apply_bos_shift(spans, n_encode, seq_len), seq_len)
        if "Copy" not in pos:
            log(f"skip {tid}: no Copy")
            del tokens
            continue
        samples.append({"task_id": tid, "tokens": tokens, "pos": pos})
    log(f"kept {len(samples)} with Copy {gpu_mem()}")

    n_heads = len(heads)
    acc = {k: np.zeros(n_heads, dtype=np.float64) for k in KEYS}
    hit = {k: np.zeros(n_heads, dtype=np.float64) for k in KEYS}
    cnt = {k: np.zeros(n_heads, dtype=np.int32) for k in KEYS}
    by_layer = {}
    for i, (layer, head) in enumerate(heads):
        by_layer.setdefault(layer, []).append((i, head))

    for si, sample in enumerate(samples):
        log(f"scan {si+1}/{len(samples)} {sample['task_id']}")
        tokens = sample["tokens"]
        pos = sample["pos"]
        q = pos["FinalN-"]
        for layer in layers:
            hook = f"blocks.{layer}.attn.hook_pattern"
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens, names_filter=[hook])
            pat = cache[hook]
            if pat.dim() == 4:
                pat = pat[0]
            row = pat[:, q, :]
            argmax = row.argmax(dim=-1)
            for i, head in by_layer.get(layer, []):
                for key, src in pos.items():
                    if key not in acc or src > q:
                        continue
                    acc[key][i] += float(row[head, src].item())
                    hit[key][i] += float(int(argmax[head].item()) == src)
                    cnt[key][i] += 1
            del cache, pat, row, argmax
        del sample["tokens"]
        if si % 10 == 9:
            free_cuda()

    n = len(samples)
    rows = []
    for i, (layer, head) in enumerate(heads):
        scores = {}
        rates = {}
        for key in KEYS:
            if cnt[key][i] == 0:
                continue
            scores[key] = float(acc[key][i] / cnt[key][i])
            rates[key] = float(hit[key][i] / cnt[key][i])
        others = {k: v for k, v in scores.items() if k != "Copy"}
        rival = max(others, key=others.get) if others else ""
        rival_score = others.get(rival, 1.0)
        score = scores.get("Copy", 0.0)
        rows.append(
            {
                "layer": layer,
                "head": head,
                "copy": score,
                "copy_hit": rates.get("Copy", 0.0),
                "demo_out_n": scores.get("DemoOutN"),
                "demo_out_1": scores.get("DemoOut1"),
                "rival": rival,
                "rival_score": rival_score,
                "beats": score >= 0.15 and score > rival_score,
            }
        )
    rows.sort(key=lambda r: r["copy"], reverse=True)
    n_beat = sum(1 for r in rows if r["beats"])
    log(f"FinalN-→Copy specialists {n_beat}/{len(rows)}")
    for r in rows[:12]:
        log(
            f"  ({r['layer']},{r['head']}) Copy={r['copy']:.3f} hit={r['copy_hit']:.2f} "
            f"DemoOutN={r['demo_out_n']:.3f} rival {r['rival']}={r['rival_score']:.3f} beat={r['beats']}"
        )

    def mean(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return sum(vals) / len(vals) if vals else float("nan")

    out = {
        "time": now_str(),
        "n": n,
        "n_heads": len(rows),
        "n_beat": n_beat,
        "mean_copy": mean("copy"),
        "mean_copy_hit": mean("copy_hit"),
        "mean_demo_out_n": mean("demo_out_n"),
        "mean_demo_out_1": mean("demo_out_1"),
        "rows": rows,
    }
    (TEMP / "copy_at_finaln_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Final→Copy 的头在 FinalN- 上看 Copy",
        "",
        f"- 时间：{out['time']}",
        f"- 数据：答案写到最后一格之前的 {n} 条。Query 是 FinalN-，也就是末格前那个 token。",
        f"- 头：三条示例下 Final→Copy 的 {len(rows)} 颗强头。",
        f"- Copy 仍是赢家块左上角，也就是第一格要抄的那一格，不是末格对应的那一格。",
        f"- 平均：Copy {out['mean_copy']:.3f}（最高点比例 {out['mean_copy_hit']:.2f}），"
        f"DemoOutN {out['mean_demo_out_n']:.3f}，DemoOut1 {out['mean_demo_out_1']:.3f}。",
        f"- 在 FinalN- 上仍算 Copy 头（≥ 0.15 且高于 DemoOutN、DemoOut1、示例首位、QLast、WinDigit、自身）：{n_beat}/{len(rows)}。",
        "",
        "| 头 | FinalN-→Copy | 最高点在 Copy | FinalN-→DemoOutN | 最强对照 | 仍是 Copy 头 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| ({r['layer']},{r['head']}) | {r['copy']:.3f} | {r['copy_hit']:.2f} | "
            f"{r['demo_out_n']:.3f} | {r['rival']} {r['rival_score']:.3f} | "
            f"{'是' if r['beats'] else '否'} |"
        )
    text = "\n".join(lines) + "\n"
    (TEMP / "copy_at_finaln_report.md").write_text(text, encoding="utf-8")
    print(text[:2500], flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
