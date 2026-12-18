#!/usr/bin/env python3
"""示例 1 与示例 2 的 query，是否已经偏向自己的正确候选。

份额沿用 query_color_norm：同色格注意力里，正确候选占多少，对照按格子数均分的基线。
另外看 27 个候选格里，正确网格 9 格占多少，对照 1/3。
示例 2 还能看见示例 1，所以同时记下它看回示例 1 的网格和 output。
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
STRONG = 0.15
CORE = [
    "move_to_match_0000",
    "move_to_match_0001",
    "move_to_match_0009",
    "move_to_match_0011",
    "move_to_match_0014",
    "move_to_match_0018",
    "move_to_match_0022",
    "move_to_match_0024",
    "move_to_match_0027",
    "move_to_match_0028",
    "move_to_match_0050",
    "move_to_match_0051",
    "move_to_match_0053",
    "move_to_match_0055",
    "move_to_match_0058",
]
N_EXTRA = 15


def nine(tokenizer, prompt, abs0, section, name):
    from export_mtm_csv import _cand_cell_tok

    out = []
    for index in range(9):
        tok = _cand_cell_tok(tokenizer, prompt, abs0, section, name, index // 3, index % 3)
        if tok is None:
            return None
        out.append(int(tok))
    return out


def locate_query(tokenizer, prompt, ex, which):
    from export_mtm_csv import (
        _DIGIT_RE,
        _char_to_tok,
        _query_output_char_spans,
        _section_starts,
        find_output_subgrid,
        split_canvas,
    )

    starts = _section_starts(prompt)
    a = starts.get(which, -1)
    nxt = {1: 2, 2: 3, 3: "Test"}.get(which, "Test")
    b = starts.get(nxt, -1)
    if a < 0 or b <= a:
        return None
    section = prompt[a:b]
    cands, query = split_canvas(ex["input"])
    if cands is None or not query:
        return None
    name = None
    hits_n = []
    for cand_name, grid in zip("ABC", cands):
        hits = find_output_subgrid(grid, ex["output"])
        hits_n.append(len(hits))
        if len(hits) == 1 and name is None:
            name = cand_name
    if name is None or hits_n.count(1) != 1:
        return None
    qspan, ospan = _query_output_char_spans(section, a)
    if not qspan or not ospan:
        return None
    flat = [int(v) for row in query for v in row]
    digits = list(_DIGIT_RE.finditer(prompt[qspan[0]:qspan[1]]))
    if len(digits) != len(flat):
        return None
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    slots = []
    for cand_name, grid in zip("ABC", cands):
        toks = nine(tokenizer, prompt, a, section, cand_name)
        if toks is None:
            return None
        for index, tok in enumerate(toks):
            digit = int(grid[index // 3][index % 3])
            if tokenizer.decode([ids[tok]]).strip() != str(digit):
                return None
            slots.append((int(tok), digit, cand_name == name))
    out_flat = [int(v) for row in ex["output"] for v in row]
    out_digits = list(_DIGIT_RE.finditer(prompt[ospan[0]:ospan[1]]))
    if len(out_digits) != len(out_flat):
        return None
    out_toks = []
    for match, digit in zip(out_digits, out_flat):
        tok = int(_char_to_tok(tokenizer, prompt, ospan[0] + match.start()))
        if tokenizer.decode([ids[tok]]).strip() != str(digit):
            return None
        out_toks.append(tok)
    cells = []
    queries = []
    for i, match in enumerate(digits):
        tok = int(_char_to_tok(tokenizer, prompt, qspan[0] + match.start()))
        if tokenizer.decode([ids[tok]]).strip() != str(flat[i]):
            return None
        if any(slot[0] >= tok for slot in slots):
            return None
        same = [j for j, slot in enumerate(slots) if slot[1] == flat[i]]
        n_win = sum(1 for j in same if slots[j][2])
        queries.append({"q": tok, "pos": i, "n_q": len(flat)})
        if len(same) < 2 or n_win < 1 or n_win == len(same):
            continue
        cells.append({
            "q": tok,
            "pos": i,
            "n_q": len(flat),
            "same": same,
            "win": [k for k, j in enumerate(same) if slots[j][2]],
            "lose": [k for k, j in enumerate(same) if not slots[j][2]],
            "n_same": len(same),
            "n_win": n_win,
        })
    if not queries:
        return None
    win9 = [j for j, slot in enumerate(slots) if slot[2]]
    if len(win9) != 9:
        return None
    return {
        "slots": slots,
        "cells": cells,
        "queries": queries,
        "out_toks": out_toks,
        "winner": name,
    }


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import build_prompt, free_cuda, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    log("ex2_query_grid start")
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
        if len(task.get("train") or []) < 2:
            continue
        prompt = build_prompt(task, tokenizer, ck)
        exs = []
        ok = True
        for which, ex in ((1, task["train"][0]), (2, task["train"][1])):
            located = locate_query(tokenizer, prompt, ex, which)
            if located is None:
                ok = False
                break
            located["which"] = which
            exs.append(located)
        if not ok:
            continue
        core = tid in CORE
        if not core:
            if n_extra >= N_EXTRA:
                continue
            n_extra += 1
        prepared.append({"task_id": tid, "core": core, "prompt": prompt, "exs": exs})
        log(
            f"keep {len(prepared)} {tid} core={int(core)} "
            f"q1={len(exs[0]['cells'])}/{len(exs[0]['queries'])} "
            f"q2={len(exs[1]['cells'])}/{len(exs[1]['queries'])} "
            f"win={exs[0]['winner']}/{exs[1]['winner']}"
        )
        if sum(1 for row in prepared if row["core"]) == len(CORE) and n_extra >= N_EXTRA:
            break
    n_core = sum(1 for row in prepared if row["core"])
    if n_core < 8 or len(prepared) < 8:
        raise SystemExit(f"too few core={n_core} all={len(prepared)}")

    # group 0 = 原先 15 题，group 1 = 全部。例 0/1 = 示例 1/2。bin 0 首 1 末 2 中 3 全部。
    keys = (
        "color", "diff", "p_win", "b_win", "h_win",
        "g_win", "g_all", "g_share", "g_hit",
        "prev_all", "prev_share", "out_sum",
    )
    acc = {key: np.zeros((2, 2, 4, n_total)) for key in keys}
    cnt = {key: np.zeros((2, 2, 4, n_total)) for key in keys}
    # 每条示例、全部 query 格的头向量，用来数有多少题超过基线。
    saved = []

    for si, sample in enumerate(prepared):
        prompt = sample["prompt"]
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        groups = (0, 1) if sample["core"] else (1,)
        pack = []
        for ex in sample["exs"]:
            cand = [slot[0] + shift for slot in ex["slots"]]
            if max(cand) >= int(tokens.shape[1]):
                raise SystemExit(f"cand oob {sample['task_id']}")
            metas = []
            for cell in ex["cells"]:
                pos = cell["pos"]
                n_q = cell["n_q"]
                bins = [3]
                if pos == 0:
                    bins.append(0)
                if pos == n_q - 1:
                    bins.append(1)
                if n_q == 3 and pos == 1:
                    bins.append(2)
                metas.append({
                    "q": cell["q"] + shift,
                    "same": cell["same"],
                    "win": cell["win"],
                    "n_same": cell["n_same"],
                    "n_win": cell["n_win"],
                    "bins": bins,
                })
            queries = []
            for cell in ex["queries"]:
                pos = cell["pos"]
                n_q = cell["n_q"]
                bins = [3]
                if pos == 0:
                    bins.append(0)
                if pos == n_q - 1:
                    bins.append(1)
                if n_q == 3 and pos == 1:
                    bins.append(2)
                queries.append({"q": cell["q"] + shift, "bins": bins})
            pack.append({
                "which": ex["which"] - 1,
                "cand": torch.tensor(cand, dtype=torch.long),
                "metas": metas,
                "queries": queries,
                "win9": [j for j, slot in enumerate(ex["slots"]) if slot[2]],
                "out": [t + shift for t in ex["out_toks"]],
            })
        prev = pack[0]
        for item in pack:
            item["prev_cand"] = None if item["which"] == 0 else prev["cand"]
            item["prev_win9"] = None if item["which"] == 0 else prev["win9"]
            item["prev_out"] = None if item["which"] == 0 else prev["out"]

        sums = {
            item["which"]: {key: np.zeros(n_total) for key in ("p_win", "b_win", "color", "g_share", "g_all", "prev_all", "out_sum")}
            for item in pack
        }
        nsum = {item["which"]: {key: np.zeros(n_total) for key in sums[item["which"]]} for item in pack}

        def keep(layer, pack=pack, groups=groups, sums=sums, nsum=nsum):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                base = layer * n_heads
                sl = slice(base, base + n_heads)
                ones = np.ones(n_heads)
                for item in pack:
                    idx = item["cand"].to(pat.device)
                    which = item["which"]
                    for meta in item["metas"]:
                        picked_scores = pat[:, meta["q"], idx]
                        same = meta["same"]
                        picked = picked_scores[:, same]
                        color = picked.sum(dim=-1)
                        others = [j for j in range(27) if j not in set(same)]
                        diff = picked_scores[:, others].sum(dim=-1) if others else torch.zeros_like(color)
                        use_t = color > 1e-5
                        share = picked / color.clamp_min(1e-8)[:, None]
                        p_win = share[:, meta["win"]].sum(dim=-1)
                        color_np = color.detach().float().cpu().numpy()
                        diff_np = diff.detach().float().cpu().numpy()
                        use = use_t.detach().float().cpu().numpy()
                        p_np = p_win.detach().float().cpu().numpy()
                        argmax = share.detach().float().cpu().numpy().argmax(axis=1)
                        hit = np.isin(argmax, meta["win"]).astype(np.float64)
                        base_win = meta["n_win"] / meta["n_same"]
                        for g in groups:
                            for bin_id in meta["bins"]:
                                acc["color"][g, which, bin_id, sl] += color_np
                                acc["diff"][g, which, bin_id, sl] += diff_np
                                cnt["color"][g, which, bin_id, sl] += ones
                                cnt["diff"][g, which, bin_id, sl] += ones
                                acc["p_win"][g, which, bin_id, sl] += p_np * use
                                acc["b_win"][g, which, bin_id, sl] += base_win * use
                                acc["h_win"][g, which, bin_id, sl] += hit * use
                                cnt["p_win"][g, which, bin_id, sl] += use
                                cnt["b_win"][g, which, bin_id, sl] += use
                                cnt["h_win"][g, which, bin_id, sl] += use
                        if 3 in meta["bins"]:
                            sums[which]["color"][sl] += color_np
                            sums[which]["p_win"][sl] += p_np * use
                            sums[which]["b_win"][sl] += base_win * use
                            nsum[which]["color"][sl] += ones
                            nsum[which]["p_win"][sl] += use
                            nsum[which]["b_win"][sl] += use
                    for meta in item["queries"]:
                        grid_scores = pat[:, meta["q"], idx]
                        g_all = grid_scores.sum(dim=-1)
                        g_win = grid_scores[:, item["win9"]].sum(dim=-1)
                        use_t = g_all > 1e-5
                        share = g_win / g_all.clamp_min(1e-8)
                        hit = torch.isin(grid_scores.argmax(dim=-1), torch.tensor(item["win9"], device=pat.device)).float()
                        g_all_np = g_all.detach().float().cpu().numpy()
                        g_win_np = g_win.detach().float().cpu().numpy()
                        share_np = share.detach().float().cpu().numpy()
                        use = use_t.detach().float().cpu().numpy()
                        hit_np = hit.detach().float().cpu().numpy()
                        prev_all_np = np.zeros(n_heads)
                        prev_share_np = np.zeros(n_heads)
                        prev_use = np.zeros(n_heads)
                        if item["prev_cand"] is not None:
                            prev_scores = pat[:, meta["q"], item["prev_cand"].to(pat.device)]
                            prev_all_t = prev_scores.sum(dim=-1)
                            prev_win = prev_scores[:, item["prev_win9"]].sum(dim=-1)
                            prev_use_t = prev_all_t > 1e-5
                            prev_all_np = prev_all_t.detach().float().cpu().numpy()
                            prev_share_np = (prev_win / prev_all_t.clamp_min(1e-8)).detach().float().cpu().numpy()
                            prev_use = prev_use_t.detach().float().cpu().numpy()
                        out_np = np.zeros(n_heads)
                        if item["prev_out"]:
                            out_idx = torch.tensor(item["prev_out"], dtype=torch.long, device=pat.device)
                            out_np = pat[:, meta["q"], out_idx].sum(dim=-1).detach().float().cpu().numpy()
                        for g in groups:
                            for bin_id in meta["bins"]:
                                acc["g_all"][g, which, bin_id, sl] += g_all_np
                                acc["g_win"][g, which, bin_id, sl] += g_win_np
                                acc["g_share"][g, which, bin_id, sl] += share_np * use
                                acc["g_hit"][g, which, bin_id, sl] += hit_np * use
                                cnt["g_all"][g, which, bin_id, sl] += ones
                                cnt["g_win"][g, which, bin_id, sl] += ones
                                cnt["g_share"][g, which, bin_id, sl] += use
                                cnt["g_hit"][g, which, bin_id, sl] += use
                                if item["prev_cand"] is not None:
                                    acc["prev_all"][g, which, bin_id, sl] += prev_all_np
                                    acc["prev_share"][g, which, bin_id, sl] += prev_share_np * prev_use
                                    cnt["prev_all"][g, which, bin_id, sl] += ones
                                    cnt["prev_share"][g, which, bin_id, sl] += prev_use
                                if item["prev_out"]:
                                    acc["out_sum"][g, which, bin_id, sl] += out_np
                                    cnt["out_sum"][g, which, bin_id, sl] += ones
                        if 3 in meta["bins"]:
                            sums[which]["g_share"][sl] += share_np * use
                            sums[which]["g_all"][sl] += g_all_np
                            nsum[which]["g_share"][sl] += use
                            nsum[which]["g_all"][sl] += ones
                            if item["prev_cand"] is not None:
                                sums[which]["prev_all"][sl] += prev_all_np
                                nsum[which]["prev_all"][sl] += ones
                            if item["prev_out"]:
                                sums[which]["out_sum"][sl] += out_np
                                nsum[which]["out_sum"][sl] += ones
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(
                tokens,
                fwd_hooks=[(hook_names[layer], keep(layer)) for layer in range(n_layers)],
            )
        del tokens
        torch.cuda.empty_cache()
        for which, bucket in sums.items():
            rec = {"task_id": sample["task_id"], "core": sample["core"], "which": which}
            for key, total in bucket.items():
                used = nsum[which][key]
                rec[key] = np.divide(total, used, out=np.full(n_total, np.nan), where=used > 0)
            saved.append(rec)
        log(f"scan {si + 1}/{len(prepared)} {sample['task_id']}")
        if si % 4 == 3:
            free_cuda()

    def mean(key, group, which, bin_id):
        out = np.full(n_total, np.nan)
        used = cnt[key][group, which, bin_id] > 0
        out[used] = acc[key][group, which, bin_id, used] / cnt[key][group, which, bin_id, used]
        return out

    def specialists(group, which):
        color = mean("color", group, which, 3)
        diff = mean("diff", group, which, 3)
        return np.flatnonzero(np.isfinite(color) & (color >= STRONG) & (color > diff))

    def grid_heads(group, which):
        mass = mean("g_all", group, which, 3)
        return np.flatnonzero(np.isfinite(mass) & (mass >= STRONG))

    def fmt(value, digits=3):
        return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"

    def gm(ids, key, group, which, bin_id):
        if len(ids) == 0:
            return None
        values = mean(key, group, which, bin_id)[list(ids)]
        values = values[np.isfinite(values)]
        return None if len(values) == 0 else float(values.mean())

    lines = [
        "# 示例 1 和示例 2 的 query 是否偏向正确候选",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：原先 15 题里定位成功 {n_core} 题，另加 {n_extra} 题。完整提示，一次前向同时读两个示例。",
        "- 同色份额 = 该格注意力 / 三张候选里同色格注意力之和。基线 = 正确候选里的同色格数 / 同色格总数。",
        "- 网格份额 = 正确候选 9 格的注意力 / 三张候选 27 格的注意力。均分基线是 0.333。",
        "- 同色头：该示例全部可比 query 格上，同色总和 ≥ 0.15，且高于候选里的异色总和。选头不用正确候选。",
        "- 网格头：27 格注意力之和 ≥ 0.15。选头不用哪一张是正确候选。",
        "",
    ]

    def section(title, group):
        out = [f"## {title}", ""]
        labels = ("首格", "末格", "中间格", "全部 query 格")
        out += [
            "| 示例 | 位置 | 头 | 同色总和 | 正确同色份额 | 基线 | 最高点在正确候选 | 27格总和 | 正确网格份额 | 最高格在正确网格 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for which, name in ((0, "示例1"), (1, "示例2")):
            ids = specialists(group, which)
            for bin_id, label in enumerate(labels):
                out.append(
                    f"| {name} | {label} | {len(ids)} | {fmt(gm(ids, 'color', group, which, bin_id))} | "
                    f"{fmt(gm(ids, 'p_win', group, which, bin_id))} | {fmt(gm(ids, 'b_win', group, which, bin_id))} | "
                    f"{fmt(gm(ids, 'h_win', group, which, bin_id), 2)} | "
                    f"{fmt(gm(ids, 'g_all', group, which, bin_id))} | {fmt(gm(ids, 'g_share', group, which, bin_id))} | "
                    f"{fmt(gm(ids, 'g_hit', group, which, bin_id), 2)} |"
                )
        out.append("")
        out += [
            "| 示例 | 网格头 | 27格总和 | 正确网格份额 | 最高格在正确网格 | 看回上一例27格 | 上一例正确网格份额 | 看回上一例 output |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for which, name in ((0, "示例1"), (1, "示例2")):
            ids = grid_heads(group, which)
            out.append(
                f"| {name} | {len(ids)} | {fmt(gm(ids, 'g_all', group, which, 3))} | "
                f"{fmt(gm(ids, 'g_share', group, which, 3))} | {fmt(gm(ids, 'g_hit', group, which, 3), 2)} | "
                f"{fmt(gm(ids, 'prev_all', group, which, 3))} | {fmt(gm(ids, 'prev_share', group, which, 3))} | "
                f"{fmt(gm(ids, 'out_sum', group, which, 3))} |"
            )
        out.append("")
        return out

    lines += section(f"原先 {n_core} 题", 0)
    lines += section(f"全部 {len(prepared)} 题", 1)

    # 用全部题选出的头，数每题自己的均值是否高于基线。
    lines += ["## 按题计数", ""]
    for which, name in ((0, "示例1"), (1, "示例2")):
        ids = specialists(1, which)
        rows = [rec for rec in saved if rec["which"] == which]
        if len(ids) == 0 or not rows:
            lines.append(f"- {name}：没有同色头。")
            continue
        above = 0
        gaps = []
        for rec in rows:
            p = rec["p_win"][ids]
            b = rec["b_win"][ids]
            ok = np.isfinite(p) & np.isfinite(b)
            if ok.sum() == 0:
                continue
            gap = float(np.nanmean(p[ok]) - np.nanmean(b[ok]))
            gaps.append(gap)
            if gap > 0.05:
                above += 1
        lines.append(
            f"- {name} 同色头 {len(ids)} 颗，{len(gaps)} 题。份额减基线的中位数 {np.median(gaps):.3f}，"
            f"平均 {np.mean(gaps):.3f}。高于基线 0.05 的有 {above}/{len(gaps)} 题。"
        )
        ids = grid_heads(1, which)
        above = 0
        gaps = []
        for rec in rows:
            share = rec["g_share"][ids]
            ok = np.isfinite(share)
            if ok.sum() == 0:
                continue
            gap = float(np.nanmean(share[ok]) - (1 / 3))
            gaps.append(gap)
            if gap > 0.05:
                above += 1
        lines.append(
            f"- {name} 网格头 {len(ids)} 颗。网格份额减 0.333 的中位数 {np.median(gaps):.3f}，"
            f"平均 {np.mean(gaps):.3f}。高于 0.383 的有 {above}/{len(gaps)} 题。"
        )
    lines.append("")

    lines += [
        "## 示例 2 同色份额高出基线最多的头",
        "",
        "头在全部题的示例 2 上选出。同一行给出这些头在示例 1 上的份额。",
        "",
        "| 头 | 示例2同色 | 示例2份额/基线 | 示例2最高点 | 示例1同色 | 示例1份额/基线 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ids = specialists(1, 1)
    gap = mean("p_win", 1, 1, 3) - mean("b_win", 1, 1, 3)
    order_ids = ids[np.argsort(-gap[ids])] if len(ids) else ids
    top = []
    for i in order_ids[:12]:
        layer, head = divmod(int(i), n_heads)
        lines.append(
            f"| ({layer},{head}) | {fmt(mean('color', 1, 1, 3)[i])} | "
            f"{fmt(mean('p_win', 1, 1, 3)[i])}/{fmt(mean('b_win', 1, 1, 3)[i])} | "
            f"{fmt(mean('h_win', 1, 1, 3)[i], 2)} | {fmt(mean('color', 1, 0, 3)[i])} | "
            f"{fmt(mean('p_win', 1, 0, 3)[i])}/{fmt(mean('b_win', 1, 0, 3)[i])} |"
        )
        top.append({
            "layer": layer,
            "head": head,
            "ex2_p": float(mean("p_win", 1, 1, 3)[i]),
            "ex2_b": float(mean("b_win", 1, 1, 3)[i]),
            "ex1_p": float(mean("p_win", 1, 0, 3)[i]),
            "ex1_b": float(mean("b_win", 1, 0, 3)[i]),
        })
    lines.append("")
    text = "\n".join(lines) + "\n"
    (TEMP / "ex2_query_grid_report.md").write_text(text, encoding="utf-8")
    (TEMP / "ex2_query_grid_results.json").write_text(
        json.dumps({"n": len(prepared), "n_core": n_core, "top": top}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
