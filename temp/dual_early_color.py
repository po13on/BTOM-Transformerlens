#!/usr/bin/env python3
"""散点数据：示例 1 的 output 第一格，看的是正确候选里更早的同色格，还是真正的答案格。

答案格是规则里答案编号的第一格，不是子块左上角。
只保留这两格不是同一格的例子，再和 move-to-match 上那 12 个头比较。
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["DUAL_GPU"] = os.environ.get("DUAL_GPU", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["DUAL_GPU"]
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))

from dual_colon import flat, load_dual, locate_example, solve_query
from why_first_output import KNOWN

def solve_answer(examples, qidx, winners):
    an = len(examples[0][2])
    if any(len(answer) != an for _, _, answer in examples):
        return None
    qset = set(qidx)
    found = []
    for aidx in itertools.permutations(range(9), an):
        if set(aidx) & qset:
            continue
        ok = True
        for (cands, query, answer), winner in zip(examples, winners):
            owners = []
            for name, cand in zip("ABC", cands):
                cells = flat(cand)
                if all(cells[i] == query[t] for t, i in enumerate(qidx)) and all(
                    cells[i] == answer[t] for t, i in enumerate(aidx)
                ):
                    owners.append(name)
            if owners != [winner]:
                ok = False
                break
        if ok:
            found.append(aidx)
            if len(found) > 1:
                return None
    if len(found) != 1:
        return None
    return found[0]


def describe(task):
    from export_mtm_csv import split_canvas

    examples = []
    for ex in task["train"]:
        cands, query = split_canvas(ex["input"])
        if not cands or not query or not ex.get("output"):
            return None
        examples.append((cands, flat(query), flat(ex["output"])))
    solved = solve_query([(cands, query) for cands, query, _answer in examples])
    if solved is None:
        return None
    qidx, winners = solved
    aidx = solve_answer(examples, qidx, winners)
    if aidx is None:
        return None
    cands, _query, answer = examples[0]
    winner = winners[0]
    cells = flat(cands["ABC".index(winner)])
    src = aidx[0]
    digit = answer[0]
    if cells[src] != digit:
        return None
    early = next(i for i, value in enumerate(cells) if value == digit)
    if early == src:
        return None
    global_first = None
    for k, cand in enumerate(cands):
        for index, value in enumerate(flat(cand)):
            if value == digit:
                global_first = (k, index)
                break
        if global_first is not None:
            break
    return {
        "winner": winner,
        "digit": digit,
        "src": src,
        "early": early,
        "global": global_first,
    }


def pick(pool, n=8):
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
    from why_first_output import prompt_of

    log("dual_early_color start")
    files = {
        split: json.loads((ROOT / f"data/dual_scat/{split}_challenges.json").read_text())
        for split in ("train", "test")
    }
    pool = []
    for split, data in files.items():
        for tid, task in data.items():
            info = describe(task)
            if info is None:
                continue
            pool.append({"split": split, "task_id": tid, **info})
    chosen = pick(pool, n=8)
    log(f"counter {len(pool)} sample {len(chosen)}")

    model, tokenizer = load_dual()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

    early_sum = np.zeros((n_layers, n_heads))
    src_sum = np.zeros((n_layers, n_heads))
    glob_sum = np.zeros((n_layers, n_heads))
    early_wins = np.zeros((n_layers, n_heads))
    n = 0
    known_rows = []

    for item in chosen:
        ex = files[item["split"]][item["task_id"]]["train"][0]
        sample = locate_example(tokenizer, prompt_of(tokenizer, ck, ex))
        if sample is None:
            log(f"skip {item['task_id']}")
            continue
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
        bos = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        q = sample["ans"] + bos
        groups = [[t + bos for t in g] for g in sample["groups"]]
        win = "ABC".index(item["winner"])
        early_tok = groups[win][item["early"]]
        src_tok = groups[win][item["src"]]
        gk, gi = item["global"]
        glob_tok = groups[gk][gi]
        if early_tok == src_tok:
            log(f"skip {item['task_id']} same token")
            del tokens
            continue
        bucket = {}

        def keep(layer, bucket=bucket, q=q, early_tok=early_tok, src_tok=src_tok, glob_tok=glob_tok):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                row = pat[:, q]
                bucket[layer] = torch.stack([row[:, early_tok], row[:, src_tok], row[:, glob_tok]]).detach().float().cpu().numpy()
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
        del tokens
        torch.cuda.empty_cache()
        known = []
        for layer in range(n_layers):
            early, src, glob = bucket[layer]
            early_sum[layer] += early
            src_sum[layer] += src
            glob_sum[layer] += glob
            early_wins[layer] += early > src
        for layer, head in KNOWN:
            early, src, glob = bucket[layer][:, head]
            known.append((float(early), float(src), float(glob)))
        known_mean = np.mean(known, axis=0)
        known_rows.append(known_mean)
        n += 1
        log(
            f"{item['split']} {item['task_id']} win={item['winner']} "
            f"early={item['early']} src={item['src']} known={known_mean.round(3).tolist()}"
        )

    early_mean = early_sum / max(n, 1)
    src_mean = src_sum / max(n, 1)
    glob_mean = glob_sum / max(n, 1)
    rate = early_wins / max(n, 1)
    strong = (early_mean >= 0.15) & (early_mean > src_mean) & (rate >= 0.50)
    score = np.where(strong, early_mean - src_mean, 0)
    order = np.argsort(score.reshape(-1))[::-1]
    top = []
    for idx in order:
        if score.reshape(-1)[int(idx)] <= 0:
            break
        layer, head = divmod(int(idx), n_heads)
        top.append((layer, head))
        if len(top) >= 15:
            break
    known_set = set(KNOWN)
    dual_set = {(layer, head) for layer in range(n_layers) for head in range(n_heads) if strong[layer, head]}
    lines = [
        f"样本 {n} 条。这些例子里，正确候选从左上角数起的第一格同色格，不是 output 第一格真正对应的答案格。",
        f"更看同色格、且平均至少 0.15、一半以上例子如此的头：{len(dual_set)} 个。",
        f"和 move-to-match 那 12 个头重合 {len(dual_set & known_set)} 个：{sorted(dual_set & known_set)}。",
        "",
        "散点上最强的头（更早同色格 / 真正答案格 / 三张里第一格同色，更早更高的比例）：",
    ]
    for layer, head in top:
        lines.append(
            f"  ({layer},{head}) {early_mean[layer, head]:.3f} / {src_mean[layer, head]:.3f} / {glob_mean[layer, head]:.3f}，"
            f"更早更高 {rate[layer, head]:.2f}"
        )
    lines.append("")
    lines.append("move-to-match 那 12 个头在散点上的分数：")
    for layer, head in KNOWN:
        mark = "重合" if (layer, head) in dual_set else "未过线"
        lines.append(
            f"  ({layer},{head}) {early_mean[layer, head]:.3f} / {src_mean[layer, head]:.3f} / {glob_mean[layer, head]:.3f}，"
            f"更早更高 {rate[layer, head]:.2f} {mark}"
        )
    if known_rows:
        arr = np.array(known_rows)
        lines.append(
            f"这 12 个头平均：更早同色 {arr[:, 0].mean():.3f}，真正答案格 {arr[:, 1].mean():.3f}，"
            f"三张里第一格同色 {arr[:, 2].mean():.3f}。"
        )
    text = "\n".join(lines)
    print(text, flush=True)
    (ROOT / "temp/dual_early_color_report.md").write_text(text + "\n", encoding="utf-8")
    log("DONE")


if __name__ == "__main__":
    main()
