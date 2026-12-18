#!/usr/bin/env python3
"""示例 1 的答案从第一格到最后一格，已有头对对应来源格的分数是否递增。

对应来源格 = 该答案格在赢家里被抄出的那一格。
两组已有头：
- 答案末格看来源块时最强的 12 颗
- 预测测试第一格时 Final→Copy 的强头
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("QLAST_GPU", "4")
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))
TEMP = ROOT / "temp"

# 答案末格对自身来源块的前 12 颗，见 k_to_source_results.json 的 E1。
ANSWER_HEADS = (
    (45, 11), (45, 13), (45, 8), (38, 36), (45, 14), (38, 33),
    (42, 7), (42, 4), (42, 1), (41, 41), (48, 3), (41, 44),
)


def example1_cells(tokenizer, prompt, ex):
    from export_mtm_csv import (
        _DIGIT_RE,
        _char_to_tok,
        _query_output_char_spans,
        _section_starts,
        find_output_subgrid,
        split_canvas,
    )
    from query_index_chain import cell_tok, nine, pick_winner

    starts = _section_starts(prompt)
    a = starts.get(1, -1)
    b = starts.get(2, starts.get("Test", -1))
    if a < 0 or b <= a:
        return None
    section = prompt[a:b]
    cands, _query = split_canvas(ex["input"])
    name, origin = pick_winner(cands, ex["output"])
    if name is None:
        return None
    grid = cands["ABC".index(name)]
    unique = len(find_output_subgrid(grid, ex["output"])) == 1
    _qspan, ospan = _query_output_char_spans(section, a)
    if not ospan:
        return None
    flat = [int(v) for row in ex["output"] for v in row]
    digits = list(_DIGIT_RE.finditer(prompt[ospan[0]:ospan[1]]))
    gh, gw = len(ex["output"]), len(ex["output"][0])
    if len(digits) != len(flat) or gh * gw != len(flat):
        return None
    cells = nine(tokenizer, prompt, a, section, name)
    if cells is None:
        return None
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    r0, c0 = origin
    out_toks, src_toks, wrong, rest = [], [], [], []
    for i, match in enumerate(digits):
        tok = _char_to_tok(tokenizer, prompt, ospan[0] + match.start())
        src_i = (r0 + i // gw) * 3 + (c0 + i % gw)
        src = cells[src_i]
        if tokenizer.decode([ids[tok]]).strip() != str(flat[i]):
            return None
        if tokenizer.decode([ids[src]]).strip() != str(flat[i]):
            return None
        if src >= tok:
            return None
        rivals = []
        for other in "ABC":
            if other == name:
                continue
            rival = cell_tok(tokenizer, prompt, a, section, other, src_i)
            if rival is None or rival >= tok:
                return None
            rivals.append(int(rival))
        out_toks.append(int(tok))
        src_toks.append(int(src))
        wrong.append(rivals)
        rest.append([int(cells[j]) for j in range(9) if j != src_i])
    return {
        "out": out_toks,
        "src": src_toks,
        "wrong": wrong,
        "rest": rest,
        "unique": unique,
        "n": len(out_toks),
    }


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from qlast_outn import build_shot, shared_k
    from run_followup import free_cuda, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    log("answer_copy_ramp start")
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("QLAST_GPU", "4")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    n_total = n_layers * n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

    relations = json.loads((TEMP / "scan_relations_results.json").read_text())
    copy_heads = []
    for rel in relations["relations"]:
        if rel["name"] == "Final→Copy":
            copy_heads = [(h["layer"], h["head"]) for h in rel["heads"]]
            break
    if not copy_heads:
        raise SystemExit("missing Final→Copy heads")

    early = json.loads((TEMP / "query_index_early_results.json").read_text())
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    prepared = []
    for tid in early["task_ids"]:
        task = json.loads(json.dumps(challenges[tid]))
        gold = solutions[tid][0]
        k = shared_k(task, gold)
        if k is None:
            log(f"skip {tid}: k")
            continue
        built = build_shot(task, gold, "3", k, tokenizer, ck)
        if built is None:
            log(f"skip {tid}: prompt")
            continue
        prompt, pos, _sites = built
        aligned = example1_cells(tokenizer, prompt, task["train"][0])
        if aligned is None:
            log(f"skip {tid}: align")
            continue
        if aligned["out"][0] != pos.get("Demo1Out1") or aligned["out"][-1] != pos.get("Demo1OutN"):
            log(f"skip {tid}: out ends")
            continue
        aligned["task_id"] = tid
        aligned["prompt"] = prompt
        prepared.append(aligned)
        log(f"keep {len(prepared)} {tid} cells={aligned['n']} unique={aligned['unique']}")
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    records = []
    for si, sample in enumerate(prepared):
        prompt = sample["prompt"]
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        seq_len = int(tokens.shape[1])
        shift = 1 if seq_len == n_encode + 1 else 0
        out = [t + shift for t in sample["out"]]
        src = [t + shift for t in sample["src"]]
        wrong = [[t + shift for t in row] for row in sample["wrong"]]
        rest = [[t + shift for t in row] for row in sample["rest"]]
        n_cells = len(out)
        acc = {
            key: torch.zeros(n_cells, n_total)
            for key in ("src", "wrong", "rest", "self", "hit")
        }

        def keep(layer, out=out, src=src, wrong=wrong, rest=rest, acc=acc):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                sl = slice(layer * n_heads, (layer + 1) * n_heads)
                for i, q in enumerate(out):
                    row = pat[:, q, :]
                    arg = row.argmax(dim=-1)
                    acc["src"][i, sl] = row[:, src[i]].detach().float().cpu()
                    acc["hit"][i, sl] = (arg == src[i]).detach().float().cpu()
                    acc["wrong"][i, sl] = row[:, wrong[i]].max(dim=-1).values.detach().float().cpu()
                    acc["rest"][i, sl] = row[:, rest[i]].max(dim=-1).values.detach().float().cpu()
                    acc["self"][i, sl] = row[:, q].detach().float().cpu()
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
        del tokens
        torch.cuda.empty_cache()
        rec = {key: val.numpy() for key, val in acc.items()}
        rec["n"] = n_cells
        rec["task_id"] = sample["task_id"]
        records.append(rec)
        log(f"scan {si+1}/{len(prepared)} {sample['task_id']} cells={n_cells}")
        if si % 4 == 3:
            free_cuda()

    def idx(layer, head):
        return layer * n_heads + head

    def mean_at(group, key, step, only_n=None):
        used = [r for r in records if r["n"] > step and (only_n is None or r["n"] == only_n)]
        if not used:
            return None
        cols = [idx(L, H) for L, H in group]
        score = np.mean([r[key][step, cols].mean() for r in used])
        if key == "src":
            hit = np.mean([r["hit"][step, cols].mean() for r in used])
            return len(used), float(score), float(hit)
        return len(used), float(score), None

    def head_curve(layer, head, key="src", only_n=4):
        col = idx(layer, head)
        used = [r for r in records if r["n"] == only_n]
        steps = only_n
        score = [float(np.mean([r[key][s, col] for r in used])) for s in range(steps)]
        hit = [float(np.mean([r["hit"][s, col] for r in used])) for s in range(steps)]
        rising = 0
        for r in used:
            vals = r["src"][:, col]
            if vals[-1] > vals[0] + 0.05 and np.all(np.diff(vals) > -0.02):
                rising += 1
        last_gt = sum(1 for r in used if r["src"][-1, col] > r["src"][0, col])
        return score, hit, last_gt, rising, len(used)

    def fmt(score, hit):
        return f"{score:.3f}/{hit:.2f}"

    four = [r for r in records if r["n"] == 4]
    lines = [
        "# 示例 1 答案逐格看对应来源格",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{len(records)} 条。答案格数："
        + ", ".join(f"{n} 格 × {sum(r['n']==n for r in records)}" for n in sorted({r['n'] for r in records}))
        + "。下面的逐格曲线只用 4 格的 "
        + str(len(four))
        + " 条。",
        "- 分数是该答案格对上它自己那一格来源的注意力。对照是另外两个候选的同一坐标，以及赢家其余 8 格里的最高分。",
        "- 答案头：上一轮答案末格看来源块最强的 12 颗。Copy 头：Final→Copy 的 "
        + str(len(copy_heads))
        + " 颗。",
        "",
        "## 12 颗答案头在 4 格答案上",
        "",
        "| 头 | 第1格 | 第2格 | 第3格 | 第4格 | 末−首 | 末格更高 | 逐格上升 |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    dump_heads = []
    for layer, head in ANSWER_HEADS:
        score, hit, last_gt, rising, n = head_curve(layer, head)
        delta = score[-1] - score[0]
        lines.append(
            f"| ({layer},{head}) | {fmt(score[0], hit[0])} | {fmt(score[1], hit[1])} | "
            f"{fmt(score[2], hit[2])} | {fmt(score[3], hit[3])} | {delta:+.3f} | {last_gt}/{n} | {rising}/{n} |"
        )
        dump_heads.append({
            "layer": layer, "head": head, "score": score, "hit": hit,
            "delta": delta, "last_gt": last_gt, "rising": rising,
        })

    lines += ["", "12 颗放在一起的平均，以及两个对照：", "", "| 位置 | 对应来源 | 其他候选同位置 | 赢家其余格 |", "|---|---|---|---|"]
    group_rows = []
    for step, label in enumerate(("第1格", "第2格", "第3格", "第4格")):
        src = mean_at(ANSWER_HEADS, "src", step, 4)
        wrong = mean_at(ANSWER_HEADS, "wrong", step, 4)
        rest = mean_at(ANSWER_HEADS, "rest", step, 4)
        lines.append(
            f"| {label} | {fmt(src[1], src[2])} | {wrong[1]:.3f} | {rest[1]:.3f} |"
        )
        group_rows.append({"step": step, "src": src[1], "hit": src[2], "wrong": wrong[1], "rest": rest[1]})

    lines += ["", "## Final→Copy 的头在同一批 4 格答案上", ""]
    top_copy = copy_heads[:8]
    lines.append("| 头 | 第1格 | 第2格 | 第3格 | 第4格 | 末−首 | 末格更高 |")
    lines.append("|---|---|---|---|---|---:|---:|")
    dump_copy = []
    for layer, head in top_copy:
        score, hit, last_gt, _rising, n = head_curve(layer, head)
        delta = score[-1] - score[0]
        lines.append(
            f"| ({layer},{head}) | {fmt(score[0], hit[0])} | {fmt(score[1], hit[1])} | "
            f"{fmt(score[2], hit[2])} | {fmt(score[3], hit[3])} | {delta:+.3f} | {last_gt}/{n} |"
        )
        dump_copy.append({"layer": layer, "head": head, "score": score, "hit": hit, "delta": delta, "last_gt": last_gt})
    copy_rows = []
    lines += ["", "| 位置 | 58 颗平均对应来源 | 其他候选同位置 | 赢家其余格 |", "|---|---|---|---|"]
    for step, label in enumerate(("第1格", "第2格", "第3格", "第4格")):
        src = mean_at(copy_heads, "src", step, 4)
        wrong = mean_at(copy_heads, "wrong", step, 4)
        rest = mean_at(copy_heads, "rest", step, 4)
        lines.append(f"| {label} | {fmt(src[1], src[2])} | {wrong[1]:.3f} | {rest[1]:.3f} |")
        copy_rows.append({"step": step, "src": src[1], "hit": src[2], "wrong": wrong[1], "rest": rest[1]})

    # 每一步全体头里的最高分，看上升是不是只发生在这 12 颗之外。
    lines += ["", "## 4 格答案上，全体头对对应来源的最高分", "", "| 位置 | 最高头 | 分数 | ≥0.15 的头数 |", "|---|---|---:|---:|"]
    best_rows = []
    for step, label in enumerate(("第1格", "第2格", "第3格", "第4格")):
        used = four
        mean = np.mean([r["src"][step] for r in used], axis=0)
        hit = np.mean([r["hit"][step] for r in used], axis=0)
        i = int(mean.argmax())
        best_rows.append({
            "step": step,
            "layer": i // n_heads,
            "head": i % n_heads,
            "score": float(mean[i]),
            "hit": float(hit[i]),
            "n_ge": int(np.sum(mean >= 0.15)),
        })
        lines.append(
            f"| {label} | ({i // n_heads},{i % n_heads}) | {fmt(float(mean[i]), float(hit[i]))} | {int(np.sum(mean >= 0.15))} |"
        )

    text = "\n".join(lines) + "\n"
    (TEMP / "answer_copy_ramp_report.md").write_text(text, encoding="utf-8")
    (TEMP / "answer_copy_ramp_results.json").write_text(json.dumps({
        "n": len(records),
        "n4": len(four),
        "answer_heads": dump_heads,
        "answer_group": group_rows,
        "copy_top": dump_copy,
        "copy_group": copy_rows,
        "best": best_rows,
        "lengths": {r["task_id"]: r["n"] for r in records},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
