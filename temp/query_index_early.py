#!/usr/bin/env python3
"""示例 1、示例 2 的 query 末格是否已经在看赢家第 K 格。

只保留 K 在三条示例和测试里都相同的题，这样每一例的第 K 格都等于该例 query 末格。
"""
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

# 每个 query 只和它看得到的格子比。K 是本例赢家第 K 格，Other 是同赢家其余格，Loser 是另外两张候选的第 K 格。
SITES = (
    ("示例1", "Demo1QLast", "D1K", "D1Other", "D1Loser", ()),
    ("示例2", "Demo2QLast", "D2K", "D2Other", "D2Loser", ("Demo1QLast",)),
    ("示例3", "DemoQLast", "D3K", "D3Other", "D3Loser", ("Demo2QLast", "Demo1QLast")),
    ("测试", "QLast", "WinK", "WinOther", "LoserK", ("DemoQLast", "Demo2QLast", "Demo1QLast")),
)


def main():
    import numpy as np
    import torch

    from export_mtm_csv import _section_starts, chat_kwargs, locate_attribution_spans, split_canvas
    from query_index_chain import cell_tok, match_ids, nine, pick_winner
    from run_followup import apply_bos_shift, build_prompt, free_cuda, gpu_mem, log, now_str

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    from run_scat_targeted_attr import load_model

    log("query_index_early start")
    task_ids = json.loads((TEMP / "scan_relations_results.json").read_text())["task_ids"]
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    n_heads = model.cfg.n_heads
    n_total = model.cfg.n_layers * n_heads
    ck = chat_kwargs(tokenizer)

    samples = []
    for tid in task_ids:
        task = json.loads(json.dumps(challenges[tid]))
        gold = [[int(v) for v in row] for row in solutions[tid][0]]
        task["test"][0]["output"] = gold
        prompt = build_prompt(task, tokenizer, ck)
        spans = dict(locate_attribution_spans(prompt, task, tokenizer))
        starts = _section_starts(prompt)
        test_at = starts.get("Test", -1)
        bounds = {
            1: (starts.get(1, -1), starts.get(2, test_at)),
            2: (starts.get(2, -1), starts.get(3, test_at)),
            3: (starts.get(3, -1), test_at),
        }
        parsed = []
        ok = True
        for ex_i, ex in enumerate(task["train"]):
            cands, query = split_canvas(ex["input"])
            name, _origin = pick_winner(cands, ex["output"])
            a, b = bounds[ex_i + 1]
            if cands is None or name is None or not query or a < 0 or b <= a:
                ok = False
                break
            section = prompt[a:b]
            cells = nine(tokenizer, prompt, a, section, name)
            if cells is None:
                ok = False
                break
            last = int(query[-1][-1])
            parsed.append(
                {
                    "name": name,
                    "cands": cands,
                    "cells": cells,
                    "section": section,
                    "abs0": a,
                    "matches": match_ids(cands["ABC".index(name)], last),
                    "last": last,
                }
            )
        cands, query = split_canvas(task["test"][0]["input"])
        name, _origin = pick_winner(cands, gold)
        if not ok or cands is None or name is None or not query or test_at < 0:
            log(f"skip {tid}: parse")
            continue
        test_sec = prompt[test_at:]
        test_cells = nine(tokenizer, prompt, test_at, test_sec, name)
        if test_cells is None:
            log(f"skip {tid}: test cells")
            continue
        last = int(query[-1][-1])
        test_matches = match_ids(cands["ABC".index(name)], last)
        sets = [set(ex["matches"]) for ex in parsed] + [set(test_matches)]
        shared = set.intersection(*sets) if all(sets) else set()
        if len(shared) != 1:
            log(f"skip {tid}: K not shared { [sorted(s) for s in sets] }")
            continue
        k = next(iter(shared))
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        seq_len = int(tokens.shape[1])
        pos = apply_bos_shift(spans, n_encode, seq_len)
        shift = 1 if seq_len == n_encode + 1 else 0

        def sh(tok):
            return int(tok) + shift

        def pack(ex, abs0, section, cells, winner_name, cand_list):
            other = [sh(tok) for i, tok in enumerate(cells) if i != k]
            losers = []
            for cand_name in "ABC":
                if cand_name == winner_name:
                    continue
                tok = cell_tok(tokenizer, prompt, abs0, section, cand_name, k)
                if tok is not None:
                    losers.append(sh(tok))
            return sh(cells[k]), other, losers

        d1k, d1o, d1l = pack(parsed[0], parsed[0]["abs0"], parsed[0]["section"], parsed[0]["cells"], parsed[0]["name"], parsed[0]["cands"])
        d2k, d2o, d2l = pack(parsed[1], parsed[1]["abs0"], parsed[1]["section"], parsed[1]["cells"], parsed[1]["name"], parsed[1]["cands"])
        d3k, d3o, d3l = pack(parsed[2], parsed[2]["abs0"], parsed[2]["section"], parsed[2]["cells"], parsed[2]["name"], parsed[2]["cands"])
        wink, wino, winl = pack(None, test_at, test_sec, test_cells, name, cands)
        pos.update(
            {
                "D1K": d1k,
                "D1Other": d1o,
                "D1Loser": d1l,
                "D2K": d2k,
                "D2Other": d2o,
                "D2Loser": d2l,
                "D3K": d3k,
                "D3Other": d3o,
                "D3Loser": d3l,
                "WinK": wink,
                "WinOther": wino,
                "LoserK": winl,
            }
        )
        order = [pos["D1K"], pos.get("Demo1QLast"), pos["D2K"], pos.get("Demo2QLast"), pos["D3K"], pos.get("DemoQLast"), pos["WinK"], pos.get("QLast")]
        if any(not isinstance(x, int) for x in order) or order != sorted(order):
            log(f"skip {tid}: order {order}")
            del tokens
            continue
        digit = str(int(parsed[0]["cands"]["ABC".index(parsed[0]["name"])][k // 3][k % 3]))
        got = tokenizer.decode([int(tokens[0, pos["D1K"]].item())]).strip()
        if got != digit or digit != str(parsed[0]["last"]):
            log(f"skip {tid}: D1K {got!r} grid {digit} qlast {parsed[0]['last']}")
            del tokens
            continue
        samples.append({"task_id": tid, "tokens": tokens, "pos": pos, "k": k + 1})
        log(f"keep {tid} K={k+1}")

    log(f"kept {len(samples)} {gpu_mem()}")
    if len(samples) < 8:
        raise SystemExit("too few")

    keys = sorted({key for site in SITES for key in (site[2], site[3], site[4], "Self", *site[5])})
    acc = {site[1]: {key: np.zeros(n_total) for key in keys} for site in SITES}
    hit = {site[1]: {key: np.zeros(n_total) for key in keys} for site in SITES}
    cnt = {site[1]: {key: np.zeros(n_total, dtype=np.int32) for key in keys} for site in SITES}

    for si, sample in enumerate(samples):
        log(f"scan {si+1}/{len(samples)} {sample['task_id']}")
        tokens = sample["tokens"]
        pos = sample["pos"]
        for layer in range(model.cfg.n_layers):
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens, names_filter=[f"blocks.{layer}.attn.hook_pattern"])
            pat = cache[f"blocks.{layer}.attn.hook_pattern"]
            if pat.dim() == 4:
                pat = pat[0]
            sl = slice(layer * n_heads, (layer + 1) * n_heads)
            for _title, qname, target, other, loser, prevs in SITES:
                q = pos[qname]
                row = pat[:, q, :]
                argmax = row.argmax(dim=-1)
                items = [(target, pos[target]), ("Self", q)]
                for key in prevs:
                    if isinstance(pos.get(key), int):
                        items.append((key, pos[key]))
                for key, src in items:
                    if src > q:
                        continue
                    acc[qname][key][sl] += row[:, src].detach().float().cpu().numpy()
                    hit[qname][key][sl] += (argmax == src).detach().float().cpu().numpy()
                    cnt[qname][key][sl] += 1
                for key in (other, loser):
                    srcs = [s for s in pos[key] if s <= q]
                    if not srcs:
                        continue
                    vals = row[:, srcs]
                    best_i = vals.argmax(dim=-1)
                    best = vals[torch.arange(vals.shape[0], device=vals.device), best_i]
                    acc[qname][key][sl] += best.detach().float().cpu().numpy()
                    picked = torch.tensor(srcs, device=argmax.device)[best_i]
                    hit[qname][key][sl] += (argmax == picked).detach().float().cpu().numpy()
                    cnt[qname][key][sl] += 1
            del cache, pat
        del sample["tokens"]
        if si % 5 == 4:
            free_cuda()

    def score_of(qname, key):
        out = np.full(n_total, np.nan)
        used = cnt[qname][key] > 0
        out[used] = acc[qname][key][used] / cnt[qname][key][used]
        rate = np.full(n_total, np.nan)
        rate[used] = hit[qname][key][used] / cnt[qname][key][used]
        return out, rate

    rows = []
    sets = {}
    for title, qname, target, other, loser, prevs in SITES:
        target_s, target_r = score_of(qname, target)
        other_s, _ = score_of(qname, other)
        loser_s, _ = score_of(qname, loser)
        self_s, _ = score_of(qname, "Self")
        prev_scores = [score_of(qname, key)[0] for key in prevs]
        local = (
            (target_s >= 0.15)
            & (target_s > other_s)
            & (target_s > loser_s)
            & (target_s > self_s)
        )
        strict = local.copy()
        for prev in prev_scores:
            strict &= target_s > prev
        ge = target_s >= 0.15
        local_ids = np.flatnonzero(local)
        sets[title] = {
            "local": set(local_ids.tolist()),
            "strict": set(np.flatnonzero(strict).tolist()),
            "ge": set(np.flatnonzero(ge).tolist()),
            "score": {int(i): float(target_s[i]) for i in local_ids},
            "argmax": {int(i): float(target_r[i]) for i in local_ids},
        }

        def head_name(i):
            return f"({i // n_heads},{i % n_heads})"

        order = np.argsort(-np.nan_to_num(target_s, nan=-1))
        top = []
        for i in order[:8]:
            if not np.isfinite(target_s[i]):
                continue
            top.append(f"{head_name(int(i))} {target_s[i]:.3f}/{target_r[i]:.2f}")
        strong = target_s[ge]
        strong_r = target_r[ge]
        rows.append(
            {
                "title": title,
                "n_ge": int(ge.sum()),
                "n_local": int(local.sum()),
                "n_strict": int(strict.sum()),
                "strong_mean": float(strong.mean()) if ge.any() else 0.0,
                "strong_argmax": float(strong_r.mean()) if ge.any() else 0.0,
                "local_mean": float(target_s[local].mean()) if local.any() else 0.0,
                "top": top,
            }
        )
        log(
            f"{title} ge={int(ge.sum())} local={int(local.sum())} strict={int(strict.sum())} "
            f"mean={rows[-1]['strong_mean']:.3f} top {top[0] if top else '-'}"
        )

    def head_of(i):
        return (i // n_heads, i % n_heads)

    all_four = set.intersection(*(sets[title]["local"] for title in ("示例1", "示例2", "示例3", "测试")))
    inter_rows = []
    for i in sorted(all_four, key=lambda i: sets["测试"]["score"][i], reverse=True):
        inter_rows.append(
            {
                "layer": i // n_heads,
                "head": i % n_heads,
                "scores": {title: sets[title]["score"][i] for title in ("示例1", "示例2", "示例3", "测试")},
                "argmax": {title: sets[title]["argmax"][i] for title in ("示例1", "示例2", "示例3", "测试")},
            }
        )
    log(f"all four {len(inter_rows)} " + ", ".join(f"({r['layer']},{r['head']})" for r in inter_rows[:12]))

    test_local = sets["测试"]["local"]
    overlap = {
        title: {
            "of_test_local": len(sets[title]["local"] & test_local),
            "test_local": len(test_local),
        }
        for title in sets
    }
    out = {
        "time": now_str(),
        "n": len(samples),
        "task_ids": [s["task_id"] for s in samples],
        "rows": rows,
        "overlap_with_test_local": overlap,
        "all_four": inter_rows,
    }
    (TEMP / "query_index_early_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# 前两例的 query 末格看第 K 格",
        "",
        f"- 时间：{out['time']}",
        f"- 样本：K 在三条示例和测试里都相同的 {out['n']} 条。每一例赢家的第 K 格都等于该例 query 末格。",
        "- 局部成立：分数 ≥ 0.15，且高于本例赢家里其他格、另外两张候选的第 K 格、以及自身。",
        "- 严格成立：在局部成立之外，还高于它能看到的更早 query 末格。",
        "",
        "| 位置 | ≥0.15 | 局部成立 | 严格成立 | ≥0.15 的平均 | 最强头 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['title']} | {row['n_ge']} | {row['n_local']} | {row['n_strict']} | "
            f"{row['strong_mean']:.3f} / {row['strong_argmax']:.2f} | {row['top'][0]} |"
        )
    lines += [
        "",
        f"测试上局部成立的 {len(test_local)} 颗里，在更早位置也局部成立的：",
        "",
    ]
    for title, item in overlap.items():
        lines.append(f"- {title}：{item['of_test_local']}/{item['test_local']}")
    lines += [
        "",
        f"四个位置都局部成立的头：{len(inter_rows)} 颗。",
        "",
        "| 头 | 示例1 | 示例2 | 示例3 | 测试 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in inter_rows:
        lines.append(
            f"| ({r['layer']},{r['head']}) | "
            f"{r['scores']['示例1']:.3f}/{r['argmax']['示例1']:.2f} | "
            f"{r['scores']['示例2']:.3f}/{r['argmax']['示例2']:.2f} | "
            f"{r['scores']['示例3']:.3f}/{r['argmax']['示例3']:.2f} | "
            f"{r['scores']['测试']:.3f}/{r['argmax']['测试']:.2f} |"
        )
    text = "\n".join(lines) + "\n"
    (TEMP / "query_index_early_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
