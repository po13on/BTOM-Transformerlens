#!/usr/bin/env python3
"""预测最后一格时，Final→Copy 的头是否改为读 CopyN。

Copy 是赢家块里与答案左上角重合的那一格。
CopyN 是同一块里与答案右下角（最后一格）重合的那一格。
"""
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
NAMED = ("Copy", "CopyN", "Sub", "DemoOutN", "DemoOut1", "Demo1Out1", "Demo2Out1", "QLast", "WinDigit", "FinalN-")


def matched_cells(prompt: str, task: dict, tokenizer) -> dict[str, int] | None:
    from export_mtm_csv import _cand_cell_tok, _pick_unique_or_first, _section_starts, split_canvas

    gold = task["test"][0].get("output")
    cands, _ = split_canvas(task["test"][0]["input"])
    if gold is None or cands is None:
        return None
    winner, origin = _pick_unique_or_first(cands, gold)
    if winner is None:
        return None
    test_at = _section_starts(prompt).get("Test", -1)
    if test_at < 0:
        return None
    test_part = prompt[test_at:]
    gh, gw = len(gold), len(gold[0])
    cells: dict[str, int] = {}
    subs: list[int] = []
    for i in range(gh):
        for j in range(gw):
            tok = _cand_cell_tok(
                tokenizer, prompt, test_at, test_part, winner, origin[0] + i, origin[1] + j
            )
            if tok is None:
                return None
            if (i, j) == (0, 0):
                cells["Copy"] = tok
            elif (i, j) == (gh - 1, gw - 1):
                cells["CopyN"] = tok
            else:
                subs.append(tok)
    if "CopyN" not in cells:
        return None
    cells["Sub"] = subs
    return cells


def main():
    import numpy as np
    import torch

    from export_mtm_csv import locate_attribution_spans
    from run_followup import apply_bos_shift, free_cuda, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    log("copyn_at_finaln start")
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
    n_same = 0
    for row in prompts:
        tid = row["task_id"]
        task = json.loads(json.dumps(challenges[tid]))
        task["test"][0]["output"] = [[int(v) for v in r] for r in solutions[tid][0]]
        prompt = row["prompt"]
        cells = matched_cells(prompt, task, tokenizer)
        if cells is None:
            log(f"skip {tid}: no winner block")
            continue
        spans = dict(locate_attribution_spans(prompt, task, tokenizer))
        if spans.get("Copy") != cells["Copy"]:
            log(f"skip {tid}: Copy mismatch {spans.get('Copy')} vs {cells['Copy']}")
            continue
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        seq_len = int(tokens.shape[1])
        pos = apply_bos_shift(spans, n_encode, seq_len)
        shift = 1 if seq_len == n_encode + 1 else 0
        pos["CopyN"] = int(cells["CopyN"]) + shift
        pos["Sub"] = [int(x) + shift for x in cells["Sub"]]
        pos["FinalN-"] = seq_len - 1
        if pos["CopyN"] == pos["Copy"]:
            n_same += 1
        last = int(solutions[tid][0][-1][-1])
        got = tokenizer.decode([int(tokens[0, pos["CopyN"]].item())]).strip()
        if got != str(last):
            log(f"skip {tid}: CopyN tok {got!r} != last {last}")
            del tokens
            continue
        samples.append({"task_id": tid, "tokens": tokens, "pos": pos})
    log(f"kept {len(samples)} Copy==CopyN {n_same} {gpu_mem()}")

    n_heads = len(heads)
    acc = {k: np.zeros(n_heads, dtype=np.float64) for k in NAMED}
    hit = {k: np.zeros(n_heads, dtype=np.float64) for k in NAMED}
    cnt = {k: np.zeros(n_heads, dtype=np.int32) for k in NAMED}
    by_layer = {}
    for i, (layer, head) in enumerate(heads):
        by_layer.setdefault(layer, []).append((i, head))

    for si, sample in enumerate(samples):
        log(f"scan {si + 1}/{len(samples)} {sample['task_id']}")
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
                for key in NAMED:
                    src = pos.get(key)
                    if src is None:
                        continue
                    if key == "Sub":
                        srcs = [s for s in src if s <= q]
                        if not srcs:
                            continue
                        vals = row[head, srcs]
                        best = int(vals.argmax().item())
                        acc[key][i] += float(vals[best].item())
                        hit[key][i] += float(int(argmax[head].item()) in srcs)
                    else:
                        if src > q:
                            continue
                        acc[key][i] += float(row[head, src].item())
                        hit[key][i] += float(int(argmax[head].item()) == src)
                    cnt[key][i] += 1
            del cache, pat, row, argmax
        del sample["tokens"]
        if si % 10 == 9:
            free_cuda()

    rows = []
    for i, (layer, head) in enumerate(heads):
        scores, rates = {}, {}
        for key in NAMED:
            if cnt[key][i] == 0:
                continue
            scores[key] = float(acc[key][i] / cnt[key][i])
            rates[key] = float(hit[key][i] / cnt[key][i])
        others = {k: v for k, v in scores.items() if k != "CopyN"}
        rival = max(others, key=others.get) if others else ""
        rival_score = others.get(rival, 1.0)
        score = scores.get("CopyN", 0.0)
        rows.append(
            {
                "layer": layer,
                "head": head,
                "copyn": score,
                "copyn_hit": rates.get("CopyN", 0.0),
                "copy": scores.get("Copy"),
                "sub": scores.get("Sub"),
                "demo_out_n": scores.get("DemoOutN"),
                "rival": rival,
                "rival_score": rival_score,
                "beats": score >= 0.15 and score > rival_score,
            }
        )
    rows.sort(key=lambda r: r["copyn"], reverse=True)
    n_beat = sum(1 for r in rows if r["beats"])
    log(f"FinalN-→CopyN specialists {n_beat}/{len(rows)}")
    for r in rows[:12]:
        log(
            f"  ({r['layer']},{r['head']}) CopyN={r['copyn']:.3f} hit={r['copyn_hit']:.2f} "
            f"Copy={r['copy']:.3f} Sub={r['sub']:.3f} rival {r['rival']}={r['rival_score']:.3f} beat={r['beats']}"
        )

    def mean(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return sum(vals) / len(vals) if vals else float("nan")

    out = {
        "time": now_str(),
        "n": len(samples),
        "n_same_cell": n_same,
        "n_heads": len(rows),
        "n_beat": n_beat,
        "mean_copyn": mean("copyn"),
        "mean_copyn_hit": mean("copyn_hit"),
        "mean_copy": mean("copy"),
        "mean_sub": mean("sub"),
        "mean_demo_out_n": mean("demo_out_n"),
        "rows": rows,
    }
    (TEMP / "copyn_at_finaln_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Final→Copy 的头在预测末格时是否读 CopyN",
        "",
        f"- 时间：{out['time']}",
        f"- 数据：答案写到最后一格之前的 {out['n']} 条。Query 是 FinalN-。",
        "- CopyN：赢家块里与正确答案右下角重合的那一格，数字等于要预测的最后一位。",
        "- Copy：同一块的左上角，也就是预测第一格时要抄的那一格。",
        "- Sub：同一块里除这两角以外的格子里，注意力最高的一格。",
        f"- 头：三条示例下 Final→Copy 的 {len(rows)} 颗强头。Copy 与 CopyN 落在同一 token 的样本：{n_same}。",
        f"- 平均：CopyN {out['mean_copyn']:.3f}（最高点比例 {out['mean_copyn_hit']:.2f}），"
        f"Copy {out['mean_copy']:.3f}，Sub {out['mean_sub']:.3f}，DemoOutN {out['mean_demo_out_n']:.3f}。",
        f"- 仍算在读末格来源（CopyN ≥ 0.15 且高于 Copy、块内其他格、示例输出、QLast、WinDigit、自身）：{n_beat}/{len(rows)}。",
        "",
        "| 头 | FinalN-→CopyN | 最高点在 CopyN | FinalN-→Copy | 块内其他格 | 最强对照 | 是 CopyN 头 |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| ({r['layer']},{r['head']}) | {r['copyn']:.3f} | {r['copyn_hit']:.2f} | "
            f"{(r['copy'] or 0):.3f} | {(r['sub'] or 0):.3f} | {r['rival']} {r['rival_score']:.3f} | "
            f"{'是' if r['beats'] else '否'} |"
        )
    (TEMP / "copyn_at_finaln_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wrote {TEMP / 'copyn_at_finaln_report.md'}")
    log("DONE")


if __name__ == "__main__":
    main()
