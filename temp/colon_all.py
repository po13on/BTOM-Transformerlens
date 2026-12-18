#!/usr/bin/env python3
"""方格数据：每个任务的第一个例子，在冒号上核对两件事。

1. 冒号是否看 query。
2. 赢家唯一时，冒号是否已经把注意力放在正确候选上。

训练和测试全部用上，按批写出，不限以前那 50 条反例。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["QLAST_GPU"] = os.environ.get("QLAST_GPU", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["QLAST_GPU"]
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))

from why_first_output import locate, prompt_of

# 原先 50 条上冒号看 query、看正确候选的头。
QUERY_HEADS = ((47, 57), (49, 30), (47, 61), (56, 21), (49, 37), (17, 37), (51, 20), (51, 4))
WIN_HEADS = ((58, 60), (52, 51), (54, 22), (52, 36), (51, 6), (52, 48), (49, 57), (55, 37))
JSONL = ROOT / "temp/colon_all.jsonl"
REPORT = ROOT / "temp/colon_all_report.md"
LOG = ROOT / "temp/colon_all.log"


def log(msg: str) -> None:
    line = msg.rstrip()
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def unique_winner(ex):
    from export_mtm_csv import find_output_subgrid, split_canvas

    cands, _query = split_canvas(ex["input"])
    if not cands:
        return None
    hits = []
    for name, grid in zip("ABC", cands):
        if len(find_output_subgrid(grid, ex["output"])) == 1:
            hits.append(name)
    if len(hits) != 1:
        return None
    return hits[0]


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs, find_output_subgrid, split_canvas
    from run_followup import gpu_mem
    from run_scat_targeted_attr import load_model

    LOG.write_text("", encoding="utf-8")
    done = set()
    if JSONL.exists():
        for line in JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add((json.loads(line)["s"], json.loads(line)["id"]))
    log(f"colon_all start resume {len(done)}")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

    acc_path = ROOT / "temp/colon_all_acc.npz"
    if acc_path.exists() and done:
        saved = np.load(acc_path)
        q_sum = saved["q_sum"]
        q_hit = saved["q_hit"]
        w_sum = saved["w_sum"]
        o_sum = saved["o_sum"]
        w_hit = saved["w_hit"]
        n_q = int(saved["n_q"])
        n_w = int(saved["n_w"])
    else:
        q_sum = np.zeros((n_layers, n_heads))
        q_hit = np.zeros((n_layers, n_heads))
        w_sum = np.zeros((n_layers, n_heads))
        o_sum = np.zeros((n_layers, n_heads))
        w_hit = np.zeros((n_layers, n_heads))
        n_q = 0
        n_w = 0

    files = {
        "train": json.loads((ROOT / "data/scat_targeted/train_challenges.json").read_text()),
        "test": json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text()),
    }
    jobs = [(split, tid) for split, data in files.items() for tid in data]
    log(f"jobs {len(jobs)} already {len(done)}")
    fresh = JSONL.open("a", encoding="utf-8")
    skipped = 0
    batch = 0

    for split, tid in jobs:
        if (split, tid) in done:
            continue
        ex = files[split][tid]["train"][0]
        sample = locate(tokenizer, prompt_of(tokenizer, ck, ex), ex)
        if sample is None:
            skipped += 1
            continue
        winner = unique_winner(ex)
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
        bos = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        ids = tokenizer.encode(sample["prompt"], add_special_tokens=False)
        colon = sample["ans"] - 1
        if colon < 0 or tokenizer.decode([ids[colon]]) != ":\n":
            skipped += 1
            del tokens
            continue
        qpos = colon + bos
        qtoks = [t + bos for t in sample["qtoks"]]
        groups = [[t + bos for t in g] for g in sample["groups"]]
        bucket = {}

        def keep(layer, bucket=bucket, qpos=qpos, qtoks=qtoks, groups=groups):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                device = pat.device
                row = pat[:, qpos]
                q = row.index_select(-1, torch.tensor(qtoks, device=device)).sum(-1)
                qf = row.index_select(-1, torch.tensor([qtoks[0]], device=device)).squeeze(-1)
                ql = row.index_select(-1, torch.tensor([qtoks[-1]], device=device)).squeeze(-1)
                nines = torch.stack([
                    row.index_select(-1, torch.tensor(groups[k], device=device)).sum(-1) for k in range(3)
                ])
                bucket[layer] = (
                    q.detach().float().cpu().numpy(),
                    qf.detach().float().cpu().numpy(),
                    ql.detach().float().cpu().numpy(),
                    nines.detach().float().cpu().numpy(),
                )
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
        del tokens
        q = np.stack([bucket[layer][0] for layer in range(n_layers)])
        qf = np.stack([bucket[layer][1] for layer in range(n_layers)])
        ql = np.stack([bucket[layer][2] for layer in range(n_layers)])
        nines = np.stack([bucket[layer][3] for layer in range(n_layers)])
        q_sum += q
        q_hit += q >= 0.25
        n_q += 1
        win_k = None
        if winner is not None and "ABC"[sample["win_k"]] == winner:
            win_k = sample["win_k"]
            nine = nines[:, win_k, :]
            other_idx = [k for k in range(3) if k != win_k]
            other = np.maximum(nines[:, other_idx[0], :], nines[:, other_idx[1], :])
            w_sum += nine
            o_sum += other
            w_hit += (nine >= 0.15) & (nine > other)
            n_w += 1
        else:
            nine = other = None
        rec = {
            "s": split,
            "id": tid,
            "u": int(win_k is not None),
            "sf": int(bool(sample["src_is_first"])),
            "nq": len(qtoks),
            "q": [round(float(q[a, b]), 4) for a, b in QUERY_HEADS],
            "qf": [round(float(qf[a, b]), 4) for a, b in QUERY_HEADS],
            "ql": [round(float(ql[a, b]), 4) for a, b in QUERY_HEADS],
        }
        if nine is not None:
            rec["w"] = [round(float(nine[a, b]), 4) for a, b in WIN_HEADS]
            rec["o"] = [round(float(other[a, b]), 4) for a, b in WIN_HEADS]
        fresh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        batch += 1
        if batch % 100 == 0:
            fresh.flush()
            np.savez(
                ROOT / "temp/colon_all_acc.npz",
                q_sum=q_sum, q_hit=q_hit, w_sum=w_sum, o_sum=o_sum, w_hit=w_hit,
                n_q=np.array(n_q), n_w=np.array(n_w),
            )
            log(f"done {n_q} unique {n_w} skip {skipped}")
        if batch % 20 == 0:
            torch.cuda.empty_cache()
    fresh.close()
    np.savez(
        ROOT / "temp/colon_all_acc.npz",
        q_sum=q_sum, q_hit=q_hit, w_sum=w_sum, o_sum=o_sum, w_hit=w_hit,
        n_q=np.array(n_q), n_w=np.array(n_w),
    )
    log(f"forward done n_q={n_q} n_w={n_w} skip={skipped}")
    write_report(np, q_sum, q_hit, w_sum, o_sum, w_hit, n_q, n_w, skipped)
    log("DONE")


def write_report(np, q_sum, q_hit, w_sum, o_sum, w_hit, n_q, n_w, skipped):
    rows = [json.loads(line) for line in JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    unique = [r for r in rows if r["u"]]
    lines = [
        f"第一个例子的冒号。能定位冒号的 {len(rows)} 条，赢家唯一的 {len(unique)} 条，跳过 {skipped} 条。",
        "分数是 Pattern Score，一行加起来是 1。",
        "",
        "冒号看 query。表里是原先那批头在全部例子上的合计，以及不低于 0.25 的比例。",
    ]
    for i, (layer, head) in enumerate(QUERY_HEADS):
        vals = np.array([r["q"][i] for r in rows])
        first = np.array([r["qf"][i] for r in rows])
        last = np.array([r["ql"][i] for r in rows])
        lines.append(
            f"  ({layer},{head}) 合计 {vals.mean():.3f}，十分位 {np.quantile(vals, 0.1):.3f}，"
            f"不低于 0.25 的比例 {(vals >= 0.25).mean():.2f}，不低于 0.15 的比例 {(vals >= 0.15).mean():.2f}；"
            f"首格 {first.mean():.3f}，末格 {last.mean():.3f}"
        )
    best = np.array([max(r["q"]) for r in rows])
    lines.append(
        f"这 8 颗里至少一颗不低于 0.25：{(best >= 0.25).mean():.2f}；至少一颗不低于 0.15：{(best >= 0.15).mean():.2f}。"
    )
    lines.append("")
    lines.append("全头里，query 合计平均不低于 0.25、且在至少一半例子上不低于 0.25 的头：")
    mean_q = q_sum / max(n_q, 1)
    rate = q_hit / max(n_q, 1)
    order = np.argsort(mean_q.reshape(-1))[::-1]
    shown = 0
    for idx in order:
        layer, head = divmod(int(idx), mean_q.shape[1])
        if mean_q[layer, head] < 0.25 or rate[layer, head] < 0.50:
            continue
        lines.append(f"  ({layer},{head}) 平均 {mean_q[layer, head]:.3f}，不低于 0.25 的比例 {rate[layer, head]:.2f}")
        shown += 1
        if shown >= 12:
            break
    if shown == 0:
        lines.append("  没有。")
    lines.append("")
    lines.append("冒号看正确候选。只统计赢家唯一的例子。九格合计要高于另一张候选里较高的那张。")
    for i, (layer, head) in enumerate(WIN_HEADS):
        nine = np.array([r["w"][i] for r in unique])
        other = np.array([r["o"][i] for r in unique])
        hit = (nine >= 0.15) & (nine > other)
        lines.append(
            f"  ({layer},{head}) 正确候选 {nine.mean():.3f}，另一张 {other.mean():.3f}，"
            f"十分位 {np.quantile(nine, 0.1):.3f}，选中比例 {hit.mean():.2f}"
        )
    if unique:
        nine_m = np.array([np.mean(r["w"]) for r in unique])
        other_m = np.array([np.mean(r["o"]) for r in unique])
        lines.append(
            f"8 颗平均：正确候选 {nine_m.mean():.3f}，另一张 {other_m.mean():.3f}，"
            f"平均后仍选中 {(nine_m > other_m).mean():.2f}。"
        )
    lines.append("")
    lines.append("全头里，正确候选平均不低于 0.30、高于另一张、且至少一半例子选中：")
    if n_w:
        mean_w = w_sum / n_w
        mean_o = o_sum / n_w
        rate_w = w_hit / n_w
        order = np.argsort(np.where(mean_w > mean_o, mean_w, 0).reshape(-1))[::-1]
        shown = 0
        for idx in order:
            layer, head = divmod(int(idx), mean_w.shape[1])
            if mean_w[layer, head] < 0.30 or mean_w[layer, head] <= mean_o[layer, head] or rate_w[layer, head] < 0.50:
                continue
            lines.append(
                f"  ({layer},{head}) 正确候选 {mean_w[layer, head]:.3f}，另一张 {mean_o[layer, head]:.3f}，"
                f"选中比例 {rate_w[layer, head]:.2f}"
            )
            shown += 1
            if shown >= 12:
                break
        if shown == 0:
            lines.append("  没有。")
    same = [r for r in unique if r["sf"]]
    diff = [r for r in unique if not r["sf"]]
    lines.append("")
    lines.append(f"赢家唯一里，同色第一格就是来源格的 {len(same)} 条，不是的 {len(diff)} 条。")
    if same and diff:
        for label, group in (("同格", same), ("不同格", diff)):
            nine_m = np.mean([np.mean(r["w"]) for r in group])
            other_m = np.mean([np.mean(r["o"]) for r in group])
            q_m = np.mean([np.mean(r["q"]) for r in group])
            lines.append(f"  {label}：8 颗看 query 的平均 {q_m:.3f}，看正确候选 {nine_m:.3f}，另一张 {other_m:.3f}")
    text = "\n".join(lines) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
