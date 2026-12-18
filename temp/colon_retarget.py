#!/usr/bin/env python3
"""把示例 1 的 query 改成指向另一张候选，看冒号对 A、B、C 的注意力跟不跟着走。

规则：一条任务的三个例子共用若干固定位置。query 第 1 个数字等于赢家该位置的数，
最后一个数字等于另一个固定位置。三格 query 的中间数字也对应一个固定位置。
改写时只换这些数字，换成目标候选在同样位置上的数。候选网格不动。
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("QLAST_GPU", "1")
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))

from why_first_output import locate, prompt_of, query_cells

HEADS = (
    (58, 60), (52, 51), (54, 22), (52, 36),
    (51, 6), (52, 48), (49, 57), (55, 37),
)


def flat(grid):
    return [int(v) for row in grid for v in row]


def rule_of(task):
    from export_mtm_csv import find_output_subgrid, split_canvas

    triples = []
    for ex in task["train"]:
        cands, query = split_canvas(ex["input"])
        if not cands or not query:
            return None
        hits = []
        for name, grid in zip("ABC", cands):
            origins = find_output_subgrid(grid, ex["output"])
            if len(origins) == 1:
                hits.append((name, grid))
            elif origins:
                return None
        if len(hits) != 1:
            return None
        triples.append((flat(query), flat(hits[0][1]), hits[0][0]))
    qlen = len(triples[0][0])
    if any(len(item[0]) != qlen for item in triples):
        return None

    def shared(digit_at):
        wanted = [item[0][digit_at] for item in triples]
        return [i for i in range(9) if all(item[1][i] == wanted[e] for e, item in enumerate(triples))]

    first = shared(0)
    last = shared(-1)
    if len(first) != 1 or len(last) != 1 or first[0] == last[0]:
        return None
    if qlen == 3:
        mid = shared(1)
        if len(mid) != 1 or mid[0] in (first[0], last[0]):
            return None
        positions = [first[0], mid[0], last[0]]
    elif qlen == 2:
        positions = [first[0], last[0]]
    else:
        return None
    winner = triples[0][2]
    cands, query = split_canvas(task["train"][0]["input"])
    grids = {name: flat(grid) for name, grid in zip("ABC", cands)}
    if [grids[winner][p] for p in positions] != flat(query):
        return None
    targets = []
    for name in "ABC":
        if name == winner:
            continue
        digits = [grids[name][p] for p in positions]
        matched = [other for other, grid in grids.items() if [grid[p] for p in positions] == digits]
        if matched == [name]:
            targets.append({"name": name, "digits": digits})
    if len(targets) != 2:
        return None
    return {"winner": winner, "positions": positions, "targets": targets, "query": flat(query)}


def rewrite(ex, digits):
    grid = copy.deepcopy(ex["input"])
    cells = query_cells(grid)
    if len(cells) != len(digits):
        return None
    for (row, col), digit in zip(cells, digits):
        grid[row][col] = int(digit)
    out = copy.deepcopy(ex)
    out["input"] = grid
    return out


def pick(pool, n=6):
    groups = {}
    for item in pool:
        groups.setdefault((item["split"], item["winner"]), []).append(item)
    chosen = []
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda item: item["task_id"])
        if len(items) <= n:
            chosen.extend(items)
        else:
            chosen.extend(items[int(i * (len(items) - 1) / (n - 1))] for i in range(n))
    return chosen


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import gpu_mem, log
    from run_scat_targeted_attr import load_model

    log("colon_retarget start")
    files = {
        split: json.loads((ROOT / f"data/scat_targeted/{split}_challenges.json").read_text())
        for split in ("train", "test")
    }
    pool = []
    for split, data in files.items():
        for tid, task in data.items():
            info = rule_of(task)
            if info is None:
                continue
            pool.append({"split": split, "task_id": tid, **info})
    chosen = pick(pool, n=6)
    log(f"eligible {len(pool)} sample {len(chosen)}")

    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    head_index = [(layer, head, layer * n_heads + head) for layer, head in HEADS]
    log(f"loaded {gpu_mem()}")

    records = []
    for item in chosen:
        ex = files[item["split"]][item["task_id"]]["train"][0]
        modes = {"orig": ex}
        for target in item["targets"]:
            modes[target["name"]] = rewrite(ex, target["digits"])
        located = {}
        ok = True
        for mode, sample_ex in modes.items():
            if sample_ex is None:
                ok = False
                break
            sample = locate(tokenizer, prompt_of(tokenizer, ck, sample_ex), sample_ex)
            if sample is None:
                ok = False
                break
            located[mode] = sample
        if not ok:
            log(f"skip {item['task_id']} locate")
            continue
        base_groups = located["orig"]["groups"]
        if any(sample["groups"] != base_groups for sample in located.values()):
            log(f"skip {item['task_id']} groups moved")
            continue
        ids = tokenizer.encode(located["orig"]["prompt"], add_special_tokens=False)
        if tokenizer.decode([ids[located["orig"]["ans"] - 1]]) != ":\n":
            log(f"skip {item['task_id']} colon")
            continue
        measured = {}
        for mode, sample in located.items():
            tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
            n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
            bos = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
            colon = sample["ans"] - 1 + bos
            groups = [[t + bos for t in g] for g in sample["groups"]]
            bucket = {}

            def keep(layer, bucket=bucket, colon=colon, groups=groups):
                def hook_fn(pattern, hook):
                    pat = pattern[0] if pattern.dim() == 4 else pattern
                    device = pat.device
                    row = pat[:, colon]
                    sums = torch.stack([
                        row.index_select(-1, torch.tensor(groups[k], device=device)).sum(-1)
                        for k in range(3)
                    ])
                    bucket[layer] = sums.detach().float().cpu().numpy()
                    return pattern

                return hook_fn

            with torch.no_grad():
                model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
            del tokens
            torch.cuda.empty_cache()
            per_head = {}
            for layer, head, _flat in head_index:
                per_head[f"{layer}.{head}"] = [round(float(x), 4) for x in bucket[layer][:, head]]
            stack = np.array([bucket[layer][:, head] for layer, head, _flat in head_index])
            measured[mode] = {
                "mean": [round(float(x), 4) for x in stack.mean(axis=0)],
                "heads": per_head,
            }
        record = {
            "split": item["split"],
            "task_id": item["task_id"],
            "winner": item["winner"],
            "query": item["query"],
            "targets": item["targets"],
            "attn": measured,
        }
        records.append(record)
        log(
            f"{item['split']} {item['task_id']} win={item['winner']} "
            f"orig={measured['orig']['mean']} "
            + " ".join(f"to{name}={measured[name]['mean']}" for name in "ABC" if name in measured)
        )

    def argmax(sums):
        order = sorted(range(3), key=lambda i: sums[i], reverse=True)
        return order[0] if sums[order[0]] > sums[order[1]] else None

    lines = [f"n={len(records)}", "冒号上 8 个头对三张候选 9 格的平均注意力。", ""]
    # 原来指向赢家
    orig_hit = 0
    orig_means = np.zeros(3)
    for rec in records:
        sums = rec["attn"]["orig"]["mean"]
        win = "ABC".index(rec["winner"])
        orig_hit += int(argmax(sums) == win)
        orig_means += sums
    orig_means /= max(len(records), 1)
    lines.append(
        f"原 query：注意力最高的候选就是赢家 {orig_hit}/{len(records)}。"
        f"平均 A/B/C = {orig_means.round(3).tolist()}"
    )
    lines.append("")
    # 按「原来的赢家 → 改去的目标」
    buckets = {}
    for rec in records:
        win = rec["winner"]
        for target in rec["targets"]:
            name = target["name"]
            buckets.setdefault((win, name), []).append(rec["attn"][name]["mean"])
    lines.append("改写之后（行是原来的赢家，列是 query 改去的目标）：")
    for win in "ABC":
        for name in "ABC":
            if win == name or (win, name) not in buckets:
                continue
            rows = np.array(buckets[(win, name)])
            hit = sum(argmax(row) == "ABC".index(name) for row in rows)
            stay = sum(argmax(row) == "ABC".index(win) for row in rows)
            lines.append(
                f"  原赢家 {win}，query 改成 {name} 的数：n={len(rows)}，"
                f"平均 A/B/C = {rows.mean(0).round(3).tolist()}，"
                f"最高落在 {name} 的 {hit}/{len(rows)}，仍落在 {win} 的 {stay}/{len(rows)}"
            )
    # 三个代表头
    lines.append("")
    lines.append("三个头单独看。每个数是：改去该目标后，落在 A/B/C 上的平均。")
    for layer, head in ((58, 60), (52, 51), (54, 22)):
        key = f"{layer}.{head}"
        lines.append(f"({layer},{head})")
        for win in "ABC":
            for name in "ABC":
                rows = []
                for rec in records:
                    if rec["winner"] != win or name not in rec["attn"]:
                        continue
                    rows.append(rec["attn"][name]["heads"][key])
                if not rows:
                    continue
                arr = np.array(rows)
                hit = sum(argmax(row) == "ABC".index(name) for row in rows)
                lines.append(
                    f"  原{win}→{name} n={len(rows)} A/B/C={arr.mean(0).round(3).tolist()} 落在{name} {hit}/{len(rows)}"
                )
    text = "\n".join(lines)
    print(text, flush=True)
    (ROOT / "temp/colon_retarget_report.md").write_text(text + "\n", encoding="utf-8")
    slim = []
    for rec in records:
        slim.append({
            "split": rec["split"],
            "task_id": rec["task_id"],
            "winner": rec["winner"],
            "query": rec["query"],
            "targets": rec["targets"],
            "mean": {mode: rec["attn"][mode]["mean"] for mode in rec["attn"]},
        })
    (ROOT / "temp/colon_retarget.json").write_text(json.dumps(slim, ensure_ascii=False), encoding="utf-8")
    log("DONE")


if __name__ == "__main__":
    main()
