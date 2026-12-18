#!/usr/bin/env python3
"""示例 1、2、3 的 query、冒号、output 第一格，看正确候选占 27 格的比例有没有升高。

头在示例 1 上按「27 格注意力 ≥ 0.15」选定，不看哪一张是正确候选，再拿到后两个示例上。
另记一组更严的头：示例 1 上正确候选 9 格 ≥ 0.30，且高于另外两张。
"""
from __future__ import annotations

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
TEMP = ROOT / "temp"

from ex2_query_grid import CORE, N_EXTRA, locate_query

ROLES = ("query", "query末格", "冒号", "output第一格")
COLON_HEADS = ((58, 60), (54, 22), (52, 51), (52, 36), (51, 6), (52, 48), (49, 57), (55, 37))
OUT_HEADS = ((45, 11), (41, 44), (45, 8), (45, 13), (45, 14), (39, 35), (42, 7))


def enrich(tokenizer, prompt, ex, which, loc):
    from export_mtm_csv import find_output_subgrid, split_canvas

    ids = tokenizer.encode(prompt, add_special_tokens=False)
    colon = loc["out_toks"][0] - 1
    if colon < 0 or tokenizer.decode([ids[colon]]) != ":\n":
        return None
    cands, _query = split_canvas(ex["input"])
    grid = cands["ABC".index(loc["winner"])]
    hits = find_output_subgrid(grid, ex["output"])
    if len(hits) != 1:
        return None
    r0, c0 = hits[0]
    flat_grid = [int(v) for row in grid for v in row]
    digit0 = int(ex["output"][0][0])
    early = next((i for i, val in enumerate(flat_grid) if val == digit0), None)
    if early is None:
        return None
    win_k = "ABC".index(loc["winner"])
    loc = dict(loc)
    loc["which"] = which
    loc["colon"] = colon
    loc["out"] = loc["out_toks"][0]
    loc["src"] = win_k * 9 + r0 * 3 + c0
    loc["early"] = win_k * 9 + early
    loc["tl"] = win_k * 9
    loc["left"] = [win_k * 9 + i for i in (0, 3, 6)]
    if any(slot[0] >= loc["out"] for slot in loc["slots"]):
        return None
    return loc


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import build_prompt, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    log("ex_colon_out start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    n_total = n_layers * n_heads
    hook_names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    order = [tid for tid in CORE if tid in challenges]
    for tid in challenges:
        if tid not in order:
            order.append(tid)
    prepared = []
    n_extra = 0
    for tid in order:
        task = json.loads(json.dumps(challenges[tid]))
        if len(task.get("train") or []) < 3:
            continue
        prompt = build_prompt(task, tokenizer, ck)
        locs = []
        ok = True
        for which, ex in ((1, task["train"][0]), (2, task["train"][1]), (3, task["train"][2])):
            loc = locate_query(tokenizer, prompt, ex, which)
            if loc is None:
                ok = False
                break
            loc = enrich(tokenizer, prompt, ex, which, loc)
            if loc is None:
                ok = False
                break
            locs.append(loc)
        if not ok:
            continue
        core = tid in CORE
        if not core:
            if n_extra >= N_EXTRA:
                continue
            n_extra += 1
        prepared.append({"task_id": tid, "core": core, "prompt": prompt, "locs": locs})
        log(f"keep {len(prepared)} {tid} core={int(core)} win={'/'.join(loc['winner'] for loc in locs)}")
        if sum(1 for row in prepared if row["core"]) >= len(CORE) - 2 and n_extra >= N_EXTRA:
            break
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    n_role, n_ex = 4, 3
    keys = ("g_all", "g_win", "g_share", "left", "tl", "early", "src", "p_win", "b_win")
    acc = {key: np.zeros((n_role, n_ex, n_total)) for key in keys}
    cnt = {key: np.zeros((n_role, n_ex, n_total)) for key in keys}
    saved = []

    for si, sample in enumerate(prepared):
        prompt = sample["prompt"]
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        seq = int(tokens.shape[1])
        items = []
        for loc in sample["locs"]:
            cand = [slot[0] + shift for slot in loc["slots"]]
            if max(cand) >= seq or loc["out"] + shift >= seq:
                raise SystemExit(f"oob {sample['task_id']}")
            queries = [cell["q"] + shift for cell in loc["queries"]]
            last = queries[-1]
            same_cells = []
            for cell in loc["cells"]:
                same_cells.append({
                    "q": cell["q"] + shift,
                    "same": cell["same"],
                    "win": cell["win"],
                    "n_same": cell["n_same"],
                    "n_win": cell["n_win"],
                    "last": cell["q"] + shift == last,
                })
            items.append({
                "which": loc["which"] - 1,
                "cand": cand,
                "queries": queries,
                "last": last,
                "colon": loc["colon"] + shift,
                "out": loc["out"] + shift,
                "win9": [j for j, slot in enumerate(loc["slots"]) if slot[2]],
                "left": loc["left"],
                "tl": loc["tl"],
                "early": loc["early"],
                "src": loc["src"],
                "same_cells": same_cells,
            })

        sums = {
            (item["which"], role): {key: np.zeros(n_total) for key in ("g_all", "g_share", "p_win", "b_win")}
            for item in items
            for role in range(n_role)
        }
        nsum = {key: {name: np.zeros(n_total) for name in ("g_all", "g_share", "p_win", "b_win")} for key in sums}

        def keep(layer, items=items, sums=sums, nsum=nsum):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                base = layer * n_heads
                sl = slice(base, base + n_heads)
                ones = np.ones(n_heads)

                def add(role, which, key, values, weight):
                    acc[key][role, which, sl] += values
                    cnt[key][role, which, sl] += weight
                    if key in sums[(which, role)]:
                        sums[(which, role)][key][sl] += values
                        nsum[(which, role)][key][sl] += weight

                for item in items:
                    idx = torch.tensor(item["cand"], dtype=torch.long, device=pat.device)
                    win9 = item["win9"]
                    which = item["which"]

                    def grid_at(q):
                        scores = pat[:, q, idx]
                        g_all = scores.sum(dim=-1)
                        g_win = scores[:, win9].sum(dim=-1)
                        use = (g_all > 1e-5).detach().float().cpu().numpy()
                        share = (g_win / g_all.clamp_min(1e-8)).detach().float().cpu().numpy()
                        g_all_np = g_all.detach().float().cpu().numpy()
                        g_win_np = g_win.detach().float().cpu().numpy()
                        win_use = (g_win > 1e-5).detach().float().cpu().numpy()
                        left = scores[:, item["left"]].sum(dim=-1)
                        left_share = (left / g_win.clamp_min(1e-8)).detach().float().cpu().numpy()
                        tl = scores[:, item["tl"]].detach().float().cpu().numpy()
                        early = scores[:, item["early"]].detach().float().cpu().numpy()
                        src = scores[:, item["src"]].detach().float().cpu().numpy()
                        return g_all_np, g_win_np, share, use, left_share, win_use, tl, early, src

                    def store(role, packed):
                        g_all_np, g_win_np, share, use, left_share, win_use, tl, early, src = packed
                        add(role, which, "g_all", g_all_np, ones)
                        add(role, which, "g_win", g_win_np, ones)
                        add(role, which, "g_share", share * use, use)
                        add(role, which, "left", left_share * win_use, win_use)
                        add(role, which, "tl", tl, ones)
                        add(role, which, "early", early, ones)
                        add(role, which, "src", src, ones)

                    packs = []
                    for q in item["queries"]:
                        packed = grid_at(q)
                        packs.append(packed)
                        store(0, packed)
                    store(1, grid_at(item["last"]))
                    store(2, grid_at(item["colon"]))
                    store(3, grid_at(item["out"]))

                    for cell in item["same_cells"]:
                        scores = pat[:, cell["q"], idx]
                        same = cell["same"]
                        picked = scores[:, same]
                        color = picked.sum(dim=-1)
                        use_t = color > 1e-5
                        share = picked / color.clamp_min(1e-8)[:, None]
                        p_win = share[:, cell["win"]].sum(dim=-1).detach().float().cpu().numpy()
                        use = use_t.detach().float().cpu().numpy()
                        base = cell["n_win"] / cell["n_same"]
                        roles = [0, 1] if cell["last"] else [0]
                        for role in roles:
                            add(role, which, "p_win", p_win * use, use)
                            add(role, which, "b_win", base * use, use)
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(hook_names[layer], keep(layer)) for layer in range(n_layers)])
        del tokens
        recs = []
        for key, bucket in sums.items():
            which, role = key
            rec = {"task_id": sample["task_id"], "which": which, "role": role}
            for name, total in bucket.items():
                used = nsum[key][name]
                rec[name] = np.divide(total, used, out=np.full(n_total, np.nan), where=used > 0)
            recs.append(rec)
        saved.extend(recs)
        log(f"scan {si + 1}/{len(prepared)} {sample['task_id']}")

    def mean(key, role, which):
        out = np.full(n_total, np.nan)
        used = cnt[key][role, which] > 0
        out[used] = acc[key][role, which, used] / cnt[key][role, which, used]
        return out

    def fmt(value, digits=3):
        return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"

    def gm(ids, key, role, which):
        if len(ids) == 0:
            return None
        values = mean(key, role, which)[list(ids)]
        values = values[np.isfinite(values)]
        return None if len(values) == 0 else float(values.mean())

    def mass_ids(role, which):
        mass = mean("g_all", role, which)
        return np.flatnonzero(np.isfinite(mass) & (mass >= 0.15))

    def strict_ids(role):
        win = mean("g_win", role, 0)
        other = mean("g_all", role, 0) - win
        return np.flatnonzero(np.isfinite(win) & (win >= 0.30) & (win > other))

    lines = [
        "# 三个示例的 query、冒号、output 对正确候选的注意力",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{len(prepared)} 题，三个示例都能定位，冒号 token 都是 `:\\n`。",
        "- 网格份额 = 正确候选 9 格 / 三张候选 27 格。均分是 0.333。",
        "- 左列份额 = 赢家左列 3 格 / 赢家 9 格。左上是赢家第 1 格的注意力。",
        "- 宽头：示例 1 上该位置的 27 格之和 ≥ 0.15。严头：示例 1 上赢家 9 格 ≥ 0.30 且高于另外两张。两组都固定拿到示例 2、3。",
        "- 同色份额只对 query 计算，基线是正确候选里的同色格个数占比。",
        "",
        "| 位置 | 头组 | 头数 | 示例1网格 | 示例2网格 | 示例3网格 | 示例1的27格 | 示例2的27格 | 示例3的27格 | 示例1左列 | 示例2左列 | 示例3左列 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    named = {
        "冒号已知": np.array([a * n_heads + b for a, b in COLON_HEADS]),
        "output已知": np.array([a * n_heads + b for a, b in OUT_HEADS]),
    }
    for role, label in enumerate(ROLES):
        groups = [
            ("示例1宽头", mass_ids(role, 0)),
            ("示例2宽头", mass_ids(role, 1)),
            ("示例3宽头", mass_ids(role, 2)),
            ("示例1严头", strict_ids(role)),
        ]
        if role == 2:
            groups.append(("冒号已知", named["冒号已知"]))
        if role == 3:
            groups.append(("output已知", named["output已知"]))
        for title, ids in groups:
            lines.append(
                f"| {label} | {title} | {len(ids)} | "
                f"{fmt(gm(ids, 'g_share', role, 0))} | {fmt(gm(ids, 'g_share', role, 1))} | {fmt(gm(ids, 'g_share', role, 2))} | "
                f"{fmt(gm(ids, 'g_all', role, 0))} | {fmt(gm(ids, 'g_all', role, 1))} | {fmt(gm(ids, 'g_all', role, 2))} | "
                f"{fmt(gm(ids, 'left', role, 0))} | {fmt(gm(ids, 'left', role, 1))} | {fmt(gm(ids, 'left', role, 2))} |"
            )
    lines += [
        "",
        "| 位置 | 头组 | 示例1同色/基线 | 示例2同色/基线 | 示例3同色/基线 | 示例1左上 | 示例2左上 | 示例3左上 | 示例1来源格 | 示例2来源格 | 示例3来源格 | 示例1同色第一格 | 示例2同色第一格 | 示例3同色第一格 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for role, label in enumerate(ROLES):
        ids = mass_ids(role, 0)
        lines.append(
            f"| {label} | 示例1宽头 | "
            f"{fmt(gm(ids, 'p_win', role, 0))}/{fmt(gm(ids, 'b_win', role, 0))} | "
            f"{fmt(gm(ids, 'p_win', role, 1))}/{fmt(gm(ids, 'b_win', role, 1))} | "
            f"{fmt(gm(ids, 'p_win', role, 2))}/{fmt(gm(ids, 'b_win', role, 2))} | "
            f"{fmt(gm(ids, 'tl', role, 0))} | {fmt(gm(ids, 'tl', role, 1))} | {fmt(gm(ids, 'tl', role, 2))} | "
            f"{fmt(gm(ids, 'src', role, 0))} | {fmt(gm(ids, 'src', role, 1))} | {fmt(gm(ids, 'src', role, 2))} | "
            f"{fmt(gm(ids, 'early', role, 0))} | {fmt(gm(ids, 'early', role, 1))} | {fmt(gm(ids, 'early', role, 2))} |"
        )
    lines.append("")
    lines.append("## 按题：示例 1 宽头的网格份额，后例减示例 1")
    lines.append("")
    for role, label in enumerate(ROLES):
        ids = mass_ids(role, 0)
        deltas = {1: [], 2: []}
        by_task = {}
        for rec in saved:
            if rec["role"] != role:
                continue
            share = rec["g_share"][ids]
            ok = np.isfinite(share)
            if ok.sum() == 0:
                continue
            by_task.setdefault(rec["task_id"], {})[rec["which"]] = float(np.nanmean(share[ok]))
        for tid, row in by_task.items():
            if 0 not in row:
                continue
            for which in (1, 2):
                if which in row:
                    deltas[which].append(row[which] - row[0])
        def brief(which):
            vals = np.array(deltas[which])
            if len(vals) == 0:
                return "—"
            up = int((vals > 0.05).sum())
            return f"中位 {np.median(vals):+.3f}，平均 {np.mean(vals):+.3f}，高于示例1达0.05的 {up}/{len(vals)}"
        lines.append(f"- {label}：示例2减示例1，{brief(1)}。示例3减示例1，{brief(2)}。")
    lines.append("")
    text = "\n".join(lines) + "\n"
    (TEMP / "ex_colon_out_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
