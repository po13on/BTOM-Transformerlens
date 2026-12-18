#!/usr/bin/env python3
"""两组头互换：最后一例首位 vs 示例1首位，在 3 条和 2 条示例下。"""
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
EDGES = ("DemoOut1", "Demo1Out1")


def positions_of(loc: dict, seq_len: int) -> dict[str, int]:
    pos = {}
    for key, val in loc.items():
        if isinstance(val, int) and 0 <= int(val) < seq_len:
            pos[key] = int(val)
    if "Final" in pos:
        pos["Final"] = seq_len - 1
    return pos


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import (
        apply_bos_shift,
        build_prompt,
        free_cuda,
        gpu_mem,
        locate_and_alias,
        log,
        make_two_shot_task,
        now_str,
    )
    from run_scat_targeted_attr import load_model

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    log("cross_first start")
    payload = json.loads((TEMP / "scan_relations_results.json").read_text())
    by_name = {r["name"]: r for r in payload["relations"]}
    groups = {
        "最后一例": [(int(h["layer"]), int(h["head"])) for h in by_name["Final→DemoOut1"]["heads"]],
        "示例1": [(int(h["layer"]), int(h["head"])) for h in by_name["Final→Demo1Out1"]["heads"]],
    }
    layers = sorted({L for heads in groups.values() for L, _ in heads})
    log("最后一例 %d 示例1 %d layers %s" % (len(groups["最后一例"]), len(groups["示例1"]), layers))

    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())

    samples = []
    for tid in payload["task_ids"]:
        task = challenges[tid]
        gold = solutions[tid][0]
        packed = {"task_id": tid, "shots": {}}
        for shot, maker, two in (("3", lambda t: t, False), ("2", make_two_shot_task, True)):
            t = maker(dict(task))
            t["test"] = [dict(t["test"][0])]
            t["test"][0]["output"] = [[int(v) for v in row] for row in gold]
            prompt = build_prompt(t, tokenizer, ck)
            spans = locate_and_alias(prompt, t, tokenizer, two_shot=two)
            n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
            tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
            seq_len = int(tokens.shape[1])
            pos = positions_of(apply_bos_shift(spans, n_encode, seq_len), seq_len)
            if "Final" not in pos or any(k not in pos for k in EDGES):
                raise SystemExit(f"{tid} shot {shot} missing {pos.keys()}")
            if not (pos["Demo1Out1"] < pos["DemoOut1"] <= pos["Final"]):
                raise SystemExit(f"{tid} shot {shot} order {pos['Demo1Out1']} {pos['DemoOut1']} {pos['Final']}")
            packed["shots"][shot] = {"tokens": tokens, "pos": pos}
        samples.append(packed)
        log(f"keep {len(samples)} {tid} {gpu_mem()}")

    acc = {
        name: {shot: {edge: np.zeros(len(heads)) for edge in EDGES} for shot in ("3", "2")}
        for name, heads in groups.items()
    }
    hit = {
        name: {shot: {edge: np.zeros(len(heads)) for edge in EDGES} for shot in ("3", "2")}
        for name, heads in groups.items()
    }
    by_layer = {}
    for name, heads in groups.items():
        for i, (layer, head) in enumerate(heads):
            by_layer.setdefault(layer, []).append((name, i, head))

    n = len(samples)
    for si, sample in enumerate(samples):
        log(f"scan {si+1}/{n} {sample['task_id']}")
        for shot in ("3", "2"):
            tokens = sample["shots"][shot]["tokens"]
            pos = sample["shots"][shot]["pos"]
            q = pos["Final"]
            for layer in layers:
                name_hook = f"blocks.{layer}.attn.hook_pattern"
                with torch.no_grad():
                    _, cache = model.run_with_cache(tokens, names_filter=[name_hook])
                pat = cache[name_hook]
                if pat.dim() == 4:
                    pat = pat[0]
                row = pat[:, q, :]
                argmax = row.argmax(dim=-1)
                for gname, i, head in by_layer.get(layer, []):
                    for edge in EDGES:
                        k = pos[edge]
                        acc[gname][shot][edge][i] += float(row[head, k].item())
                        hit[gname][shot][edge][i] += float(int(argmax[head].item()) == k)
                del cache, pat, row, argmax
            del sample["shots"][shot]["tokens"]
            free_cuda()

    rows = []
    for gname, heads in groups.items():
        for i, (layer, head) in enumerate(heads):
            rec = {"group": gname, "layer": layer, "head": head}
            for shot in ("3", "2"):
                for edge in EDGES:
                    rec[f"{shot}_{edge}"] = acc[gname][shot][edge][i] / n
                    rec[f"{shot}_{edge}_hit"] = hit[gname][shot][edge][i] / n
            rows.append(rec)
            log(
                f"{gname} ({layer},{head}) "
                f"3最后={rec['3_DemoOut1']:.3f} 3例1={rec['3_Demo1Out1']:.3f} "
                f"2最后={rec['2_DemoOut1']:.3f} 2例1={rec['2_Demo1Out1']:.3f}"
            )

    out = {"time": now_str(), "n": n, "task_ids": payload["task_ids"], "rows": rows}
    (TEMP / "cross_first_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 最后一例首位 与 示例1首位 交叉",
        "",
        f"- 时间：{out['time']}",
        f"- 同一批 {n} 题。3 条时最后一例是示例 3；2 条时最后一例是示例 2，示例 1 仍是示例 1。",
        "- 数字是 Final 对那一格的注意力质量，括号里是最高点落在那一格的比例。",
        "",
    ]
    for gname in ("最后一例", "示例1"):
        sub = [r for r in rows if r["group"] == gname]
        lines.append(f"## 定义在 Final→{gname}首位 的 {len(sub)} 颗头")
        lines.append("")
        lines.append("| 头 | 3条看最后一例 | 3条看示例1 | 2条看最后一例 | 2条看示例1 |")
        lines.append("|---|---:|---:|---:|---:|")
        for r in sub:
            lines.append(
                f"| ({r['layer']},{r['head']}) | "
                f"{r['3_DemoOut1']:.3f} ({r['3_DemoOut1_hit']:.2f}) | "
                f"{r['3_Demo1Out1']:.3f} ({r['3_Demo1Out1_hit']:.2f}) | "
                f"{r['2_DemoOut1']:.3f} ({r['2_DemoOut1_hit']:.2f}) | "
                f"{r['2_Demo1Out1']:.3f} ({r['2_Demo1Out1_hit']:.2f}) |"
            )
        def mean(key):
            return sum(r[key] for r in sub) / len(sub)
        lines.append(
            f"| 平均 | {mean('3_DemoOut1'):.3f} ({mean('3_DemoOut1_hit'):.2f}) | "
            f"{mean('3_Demo1Out1'):.3f} ({mean('3_Demo1Out1_hit'):.2f}) | "
            f"{mean('2_DemoOut1'):.3f} ({mean('2_DemoOut1_hit'):.2f}) | "
            f"{mean('2_Demo1Out1'):.3f} ({mean('2_Demo1Out1_hit'):.2f}) |"
        )
        lines.append("")
    text = "\n".join(lines) + "\n"
    (TEMP / "cross_first_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
