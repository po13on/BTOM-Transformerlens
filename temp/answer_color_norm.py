#!/usr/bin/env python3
"""示例 1 的答案格只在同色候选格里归一化，看它偏向哪一格。

答案格颜色为 c。三张候选里数字等于 c 的格子组成 S。
份额 p_i = 该格注意力 / S 上的注意力之和。均匀对照是格子数占比。
来源格只作为事后标签，不参与选头。选头只看同色总和是否高于异色总和。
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
STRONG = 0.15
ANSWER_HEADS = (
    (45, 11), (45, 13), (45, 8), (38, 36), (45, 14), (38, 33),
    (42, 7), (42, 4), (42, 1), (41, 41), (48, 3), (41, 44),
)


def example1_color(tokenizer, prompt, ex):
    from export_mtm_csv import (
        _DIGIT_RE,
        _char_to_tok,
        _query_output_char_spans,
        _section_starts,
        find_output_subgrid,
        split_canvas,
    )
    from query_index_chain import nine, pick_winner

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
    winner_grid = cands["ABC".index(name)]
    unique = len(find_output_subgrid(winner_grid, ex["output"])) == 1
    _qspan, ospan = _query_output_char_spans(section, a)
    if not ospan:
        return None
    flat = [int(v) for row in ex["output"] for v in row]
    digits = list(_DIGIT_RE.finditer(prompt[ospan[0]:ospan[1]]))
    gh, gw = len(ex["output"]), len(ex["output"][0])
    if len(digits) != len(flat) or gh * gw != len(flat):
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
            slots.append((int(tok), digit, cand_name == name, index))
    r0, c0 = origin
    cells = []
    for i, match in enumerate(digits):
        tok = int(_char_to_tok(tokenizer, prompt, ospan[0] + match.start()))
        if tokenizer.decode([ids[tok]]).strip() != str(flat[i]):
            return None
        src_i = (r0 + i // gw) * 3 + (c0 + i % gw)
        src_hits = [j for j, slot in enumerate(slots) if slot[2] and slot[3] == src_i]
        if len(src_hits) != 1 or slots[src_hits[0]][0] >= tok:
            return None
        if slots[src_hits[0]][1] != flat[i]:
            return None
        if any(slot[0] >= tok for slot in slots):
            return None
        same = [j for j, slot in enumerate(slots) if slot[1] == flat[i]]
        same.sort(key=lambda j: slots[j][0])
        cells.append({
            "out": tok,
            "color": flat[i],
            "src": src_hits[0],
            "same": same,
            "n_same": len(same),
            "n_win": sum(1 for j in same if slots[j][2]),
        })
    return {
        "slots": slots,
        "cells": cells,
        "unique": unique,
        "n": len(cells),
    }


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from qlast_outn import build_shot, shared_k
    from run_followup import free_cuda, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    log("answer_color_norm start")
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("QLAST_GPU", "4")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    n_total = n_layers * n_heads
    hook_names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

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
        aligned = example1_color(tokenizer, prompt, task["train"][0])
        if aligned is None:
            log(f"skip {tid}: align")
            continue
        if aligned["cells"][0]["out"] != pos.get("Demo1Out1") or aligned["cells"][-1]["out"] != pos.get("Demo1OutN"):
            log(f"skip {tid}: out ends")
            continue
        aligned["task_id"] = tid
        aligned["prompt"] = prompt
        prepared.append(aligned)
        log(f"keep {len(prepared)} {tid} cells={aligned['n']} unique={aligned['unique']}")
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    # 0..3 是 4 格答案的每一格，4 是全部答案格。
    bins = 5
    keys = (
        "color", "diff", "p_src", "p_win", "p_lose", "p_first", "p_last",
        "b_src", "b_win", "b_lose", "b_first", "b_last",
        "h_src", "h_win", "h_lose", "h_first", "h_last",
        "p_src_win", "b_src_win", "n_same", "n_win",
    )
    acc = {key: np.zeros((bins, n_total)) for key in keys}
    cnt = {key: np.zeros((bins, n_total)) for key in keys}

    def add(key, bin_id, values, mask):
        acc[key][bin_id] += values * mask
        cnt[key][bin_id] += mask

    for si, sample in enumerate(prepared):
        prompt = sample["prompt"]
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        cand = [slot[0] + shift for slot in sample["slots"]]
        cand_t = torch.tensor(cand, dtype=torch.long)
        cell_meta = []
        for cell in sample["cells"]:
            same = cell["same"]
            src_local = same.index(cell["src"])
            win_local = [k for k, j in enumerate(same) if sample["slots"][j][2] and j != cell["src"]]
            lose_local = [k for k, j in enumerate(same) if not sample["slots"][j][2]]
            cell_meta.append({
                "q": cell["out"] + shift,
                "same": same,
                "src_local": src_local,
                "win_local": win_local,
                "lose_local": lose_local,
                "n_same": cell["n_same"],
                "n_win": cell["n_win"],
            })

        def keep(layer, cell_meta=cell_meta, cand_t=cand_t):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                base = layer * n_heads
                cand_idx = cand_t.to(pat.device)
                for i, meta in enumerate(cell_meta):
                    scores = pat[:, meta["q"], cand_idx]
                    same = meta["same"]
                    picked = scores[:, same]
                    color = picked.sum(dim=-1)
                    others = [j for j in range(27) if j not in set(same)]
                    diff = scores[:, others].sum(dim=-1) if others else torch.zeros_like(color)
                    share = (picked / color.clamp_min(1e-8)[:, None]).detach().float().cpu().numpy()
                    use = (color > 1e-5).detach().float().cpu().numpy()
                    color_np = color.detach().float().cpu().numpy()
                    diff_np = diff.detach().float().cpu().numpy()
                    argmax = share.argmax(axis=1)
                    src_local = meta["src_local"]
                    p_src = share[:, src_local]
                    p_win = share[:, meta["win_local"]].sum(axis=1) if meta["win_local"] else np.zeros(n_heads)
                    p_lose = share[:, meta["lose_local"]].sum(axis=1) if meta["lose_local"] else np.zeros(n_heads)
                    n_same = meta["n_same"]
                    n_win = meta["n_win"]
                    bins_here = [4]
                    if sample["n"] == 4 and i < 4:
                        bins_here.append(i)
                    sl = slice(base, base + n_heads)
                    ones = np.ones(n_heads)
                    for bin_id in bins_here:
                        acc["color"][bin_id, sl] += color_np
                        cnt["color"][bin_id, sl] += ones
                        acc["diff"][bin_id, sl] += diff_np
                        cnt["diff"][bin_id, sl] += ones
                        if n_same < 2:
                            continue
                        acc["p_src"][bin_id, sl] += p_src * use
                        acc["p_win"][bin_id, sl] += p_win * use
                        acc["p_lose"][bin_id, sl] += p_lose * use
                        acc["p_first"][bin_id, sl] += share[:, 0] * use
                        acc["p_last"][bin_id, sl] += share[:, -1] * use
                        acc["b_src"][bin_id, sl] += (1.0 / n_same) * use
                        acc["b_win"][bin_id, sl] += (max(n_win - 1, 0) / n_same) * use
                        acc["b_lose"][bin_id, sl] += ((n_same - n_win) / n_same) * use
                        acc["b_first"][bin_id, sl] += (1.0 / n_same) * use
                        acc["b_last"][bin_id, sl] += (1.0 / n_same) * use
                        acc["h_src"][bin_id, sl] += (argmax == src_local).astype(np.float64) * use
                        acc["h_win"][bin_id, sl] += np.isin(argmax, meta["win_local"]).astype(np.float64) * use
                        acc["h_lose"][bin_id, sl] += np.isin(argmax, meta["lose_local"]).astype(np.float64) * use
                        acc["h_first"][bin_id, sl] += (argmax == 0).astype(np.float64) * use
                        acc["h_last"][bin_id, sl] += (argmax == (n_same - 1)).astype(np.float64) * use
                        acc["n_same"][bin_id, sl] += float(n_same) * use
                        acc["n_win"][bin_id, sl] += float(n_win) * use
                        for key in (
                            "p_src", "p_win", "p_lose", "p_first", "p_last",
                            "b_src", "b_win", "b_lose", "b_first", "b_last",
                            "h_src", "h_win", "h_lose", "h_first", "h_last",
                            "n_same", "n_win",
                        ):
                            cnt[key][bin_id, sl] += use
                        if n_win >= 2:
                            win_mass = p_src + p_win
                            ok = use * (win_mass > 1e-6)
                            acc["p_src_win"][bin_id, sl] += (p_src / np.maximum(win_mass, 1e-8)) * ok
                            acc["b_src_win"][bin_id, sl] += (1.0 / n_win) * ok
                            cnt["p_src_win"][bin_id, sl] += ok
                            cnt["b_src_win"][bin_id, sl] += ok
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(
                tokens, fwd_hooks=[(hook_names[layer], keep(layer)) for layer in range(n_layers)]
            )
        del tokens
        torch.cuda.empty_cache()
        log(f"scan {si + 1}/{len(prepared)} {sample['task_id']} cells={sample['n']}")
        if si % 4 == 3:
            free_cuda()

    def mean(key, bin_id):
        out = np.full(n_total, np.nan)
        used = cnt[key][bin_id] > 0
        out[used] = acc[key][bin_id, used] / cnt[key][bin_id, used]
        return out

    color4 = np.nanmean([mean("color", s) for s in range(4)], axis=0)
    diff4 = np.nanmean([mean("diff", s) for s in range(4)], axis=0)
    specialists = np.flatnonzero(np.isfinite(color4) & (color4 >= STRONG) & (color4 > diff4))
    order = specialists[np.argsort(-color4[specialists])] if len(specialists) else specialists

    def head_at(i):
        return int(i) // n_heads, int(i) % n_heads

    def group_mean(ids, key, bin_id):
        values = mean(key, bin_id)[ids]
        values = values[np.isfinite(values)]
        if len(values) == 0:
            return None
        return float(values.mean())

    def fmt(value, digits=3):
        return "—" if value is None else f"{value:.{digits}f}"

    def line_for(title, ids, bin_id):
        if len(ids) == 0:
            return f"| {title} | 0 | — | — | — | — | — | — | — |"
        return (
            f"| {title} | {len(ids)} | {fmt(group_mean(ids, 'color', bin_id))} | {fmt(group_mean(ids, 'diff', bin_id))} | "
            f"{fmt(group_mean(ids, 'p_src', bin_id))} / {fmt(group_mean(ids, 'b_src', bin_id))} | "
            f"{fmt(group_mean(ids, 'p_win', bin_id))} / {fmt(group_mean(ids, 'b_win', bin_id))} | "
            f"{fmt(group_mean(ids, 'p_lose', bin_id))} / {fmt(group_mean(ids, 'b_lose', bin_id))} | "
            f"{fmt(group_mean(ids, 'p_src_win', bin_id))} / {fmt(group_mean(ids, 'b_src_win', bin_id))} | "
            f"{fmt(group_mean(ids, 'h_src', bin_id), 2)} |"
        )

    known = np.array([layer * n_heads + head for layer, head in ANSWER_HEADS])
    labels = ("第1格", "第2格", "第3格", "第4格", "全部答案格")
    lines = [
        "# 示例 1 答案格在同色候选格上的归一化份额",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{len(prepared)} 条。份额 = 该格注意力 / 三张候选里同色格的注意力之和。斜线后是按格子数均分的基线。",
        "- 同色格至少 2 个才进入份额。来源格是事后标签。专项头只要求同色总和 ≥ 0.15，且高于候选里的异色总和，按 4 格答案的平均来选。",
        f"- 4 格答案上的专项头：{len(order)}。",
        "",
        "| 位置 | 头 | 同色总和 | 异色总和 | 来源格份额 | 赢家其余同色 | 其他候选同色 | 赢家同色里来源格 | 最高点在来源 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    dump = {"n": len(prepared), "n_spec": int(len(order)), "rows": []}
    for bin_id, label in enumerate(labels):
        lines.append(line_for(label + " 专项", order, bin_id))
        lines.append(line_for(label + " 已知12", known, bin_id))
        dump["rows"].append({
            "label": label,
            "spec": {key: group_mean(order, key, bin_id) for key in (
                "color", "diff", "p_src", "b_src", "p_win", "b_win", "p_lose", "b_lose",
                "p_src_win", "b_src_win", "h_src", "h_win", "h_lose", "h_first", "h_last",
                "p_first", "p_last", "b_first", "n_same", "n_win",
            )},
            "known": {key: group_mean(known, key, bin_id) for key in (
                "color", "diff", "p_src", "b_src", "p_win", "b_win", "p_lose", "b_lose",
                "p_src_win", "b_src_win", "h_src", "p_first", "p_last",
            )},
        })

    lines += [
        "",
        "阅读顺序上的最早同色格、最晚同色格。份额斜线后是 1/同色格数。",
        "",
        "| 位置 | 头 | 最早同色份额 | 最晚同色份额 | 最高点在最早 | 最高点在最晚 | 最高点在其他候选 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def short(title, ids, bin_id):
        if len(ids) == 0:
            return f"| {title} | 0 | — | — | — | — | — |"
        return (
            f"| {title} | {len(ids)} | "
            f"{fmt(group_mean(ids, 'p_first', bin_id))} / {fmt(group_mean(ids, 'b_first', bin_id))} | "
            f"{fmt(group_mean(ids, 'p_last', bin_id))} / {fmt(group_mean(ids, 'b_last', bin_id))} | "
            f"{fmt(group_mean(ids, 'h_first', bin_id), 2)} | {fmt(group_mean(ids, 'h_last', bin_id), 2)} | "
            f"{fmt(group_mean(ids, 'h_lose', bin_id), 2)} |"
        )

    for bin_id, label in enumerate(labels):
        lines.append(short(label + " 专项", order, bin_id))
        lines.append(short(label + " 已知12", known, bin_id))

    lines += ["", "## 同色总和最高的头", "", "| 头 | 同色总和 | 异色总和 | 来源份额/基线 | 赢家其余/基线 | 其他候选/基线 | 赢家同色里来源/基线 | 最高点在来源 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    top = []
    for i in order[:12]:
        layer, head = head_at(i)
        def g(key, i=i):
            return float(mean(key, 4)[i])
        lines.append(
            f"| ({layer},{head}) | {g('color'):.3f} | {g('diff'):.3f} | {g('p_src'):.3f}/{g('b_src'):.3f} | "
            f"{g('p_win'):.3f}/{g('b_win'):.3f} | {g('p_lose'):.3f}/{g('b_lose'):.3f} | "
            f"{g('p_src_win'):.3f}/{g('b_src_win'):.3f} | {g('h_src'):.2f} |"
        )
        top.append({"layer": layer, "head": head, "color": g("color"), "p_src": g("p_src"), "b_src": g("b_src"), "h_src": g("h_src")})
    dump["top"] = top
    text = "\n".join(lines) + "\n"
    (TEMP / "answer_color_norm_report.md").write_text(text, encoding="utf-8")
    (TEMP / "answer_color_norm_results.json").write_text(
        json.dumps(dump, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(text, flush=True)
    log(f"specialists {len(order)}")
    log("DONE")


if __name__ == "__main__":
    main()
