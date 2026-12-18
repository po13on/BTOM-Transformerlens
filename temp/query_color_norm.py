#!/usr/bin/env python3
"""示例 1 的每个 query 格，在三张候选的同色格里做归一化。

份额 = 该格注意力 / 同色候选格注意力之和。
均匀基线 = 该类格子数 / 同色格总数。
看正确候选拿到的份额是否高于基线。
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
KNOWN = (
    (39, 35), (42, 7), (41, 44), (15, 32), (43, 14), (42, 4),
    (42, 1), (45, 8), (45, 11), (45, 13), (45, 14), (48, 3),
)


def locate_query(tokenizer, prompt, ex):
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
    cands, query = split_canvas(ex["input"])
    name, _origin = pick_winner(cands, ex["output"])
    if name is None or not query:
        return None
    qspan, _ospan = _query_output_char_spans(section, a)
    if not qspan:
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
    cells = []
    for i, match in enumerate(digits):
        tok = int(_char_to_tok(tokenizer, prompt, qspan[0] + match.start()))
        if tokenizer.decode([ids[tok]]).strip() != str(flat[i]):
            return None
        if any(slot[0] >= tok for slot in slots):
            return None
        same = [j for j, slot in enumerate(slots) if slot[1] == flat[i]]
        if len(same) < 2:
            return None
        n_win = sum(1 for j in same if slots[j][2])
        if n_win < 1 or n_win == len(same):
            return None
        cells.append({
            "q": tok,
            "color": flat[i],
            "same": same,
            "win": [k for k, j in enumerate(same) if slots[j][2]],
            "lose": [k for k, j in enumerate(same) if not slots[j][2]],
            "n_same": len(same),
            "n_win": n_win,
        })
    if not cells:
        return None
    return {"slots": slots, "cells": cells}


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import build_prompt, free_cuda, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    log("query_color_norm start")
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("QLAST_GPU", "1")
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
    prepared = []
    for tid in early["task_ids"]:
        task = json.loads(json.dumps(challenges[tid]))
        prompt = build_prompt(task, tokenizer, ck)
        aligned = locate_query(tokenizer, prompt, task["train"][0])
        if aligned is None:
            log(f"skip {tid}")
            continue
        aligned["task_id"] = tid
        aligned["prompt"] = prompt
        prepared.append(aligned)
        log(f"keep {len(prepared)} {tid} q={len(aligned['cells'])}")
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    # 0 首格，1 末格，2 三格 query 的中间格，3 全部 query 格。
    bins = 4
    keys = ("color", "diff", "p_win", "p_lose", "b_win", "b_lose", "h_win", "n_same", "n_win")
    acc = {key: np.zeros((bins, n_total)) for key in keys}
    cnt = {key: np.zeros((bins, n_total)) for key in keys}

    for si, sample in enumerate(prepared):
        prompt = sample["prompt"]
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        cand = [slot[0] + shift for slot in sample["slots"]]
        cand_t = torch.tensor(cand, dtype=torch.long)
        metas = []
        n_q = len(sample["cells"])
        for i, cell in enumerate(sample["cells"]):
            metas.append({
                "q": cell["q"] + shift,
                "same": cell["same"],
                "win": cell["win"],
                "lose": cell["lose"],
                "n_same": cell["n_same"],
                "n_win": cell["n_win"],
                "bins": [3, 0] if i == 0 else [3, 1] if i == n_q - 1 else [3],
            })
            if n_q == 3 and i == 1:
                metas[-1]["bins"].append(2)

        def keep(layer, metas=metas, cand_t=cand_t):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                base = layer * n_heads
                sl = slice(base, base + n_heads)
                idx = cand_t.to(pat.device)
                for meta in metas:
                    scores = pat[:, meta["q"], idx]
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
                    p_win = share[:, meta["win"]].sum(axis=1)
                    p_lose = share[:, meta["lose"]].sum(axis=1)
                    n_same = meta["n_same"]
                    n_win = meta["n_win"]
                    ones = np.ones(n_heads)
                    for bin_id in meta["bins"]:
                        acc["color"][bin_id, sl] += color_np
                        cnt["color"][bin_id, sl] += ones
                        acc["diff"][bin_id, sl] += diff_np
                        cnt["diff"][bin_id, sl] += ones
                        acc["p_win"][bin_id, sl] += p_win * use
                        acc["p_lose"][bin_id, sl] += p_lose * use
                        acc["b_win"][bin_id, sl] += (n_win / n_same) * use
                        acc["b_lose"][bin_id, sl] += ((n_same - n_win) / n_same) * use
                        acc["h_win"][bin_id, sl] += np.isin(argmax, meta["win"]).astype(np.float64) * use
                        acc["n_same"][bin_id, sl] += float(n_same) * use
                        acc["n_win"][bin_id, sl] += float(n_win) * use
                        for key in ("p_win", "p_lose", "b_win", "b_lose", "h_win", "n_same", "n_win"):
                            cnt[key][bin_id, sl] += use
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(hook_names[layer], keep(layer)) for layer in range(n_layers)])
        del tokens
        torch.cuda.empty_cache()
        log(f"scan {si + 1}/{len(prepared)} {sample['task_id']} q={n_q}")
        if si % 4 == 3:
            free_cuda()

    def mean(key, bin_id):
        out = np.full(n_total, np.nan)
        used = cnt[key][bin_id] > 0
        out[used] = acc[key][bin_id, used] / cnt[key][bin_id, used]
        return out

    color = mean("color", 3)
    diff = mean("diff", 3)
    specialists = np.flatnonzero(np.isfinite(color) & (color >= STRONG) & (color > diff))
    order = specialists[np.argsort(-color[specialists])] if len(specialists) else specialists
    known = np.array([layer * n_heads + head for layer, head in KNOWN])

    def group_mean(ids, key, bin_id):
        if len(ids) == 0:
            return None
        values = mean(key, bin_id)[list(ids)]
        values = values[np.isfinite(values)]
        return None if len(values) == 0 else float(values.mean())

    def fmt(value, digits=3):
        return "—" if value is None else f"{value:.{digits}f}"

    def line_for(title, ids, bin_id):
        if len(ids) == 0:
            return f"| {title} | 0 | — | — | — | — | — |"
        return (
            f"| {title} | {len(ids)} | {fmt(group_mean(ids, 'color', bin_id))} | "
            f"{fmt(group_mean(ids, 'diff', bin_id))} | "
            f"{fmt(group_mean(ids, 'p_win', bin_id))} / {fmt(group_mean(ids, 'b_win', bin_id))} | "
            f"{fmt(group_mean(ids, 'p_lose', bin_id))} / {fmt(group_mean(ids, 'b_lose', bin_id))} | "
            f"{fmt(group_mean(ids, 'h_win', bin_id), 2)} |"
        )

    labels = ("首格", "末格", "中间格", "全部 query 格")
    lines = [
        "# 示例 1 的 query 格在同色候选格上的归一化份额",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{len(prepared)} 条，query 格共 {sum(len(s['cells']) for s in prepared)} 个。6 条是 2 格，9 条是 3 格。",
        "- 份额 = 该格注意力 / 三张候选里同色格的注意力之和。斜线后是按格子数均分的基线。",
        "- 39 个 query 格的同色格都同时出现在正确候选和另外两张候选里。",
        "- 专项头：全部 query 格上同色总和 ≥ 0.15，且高于候选里的异色总和。正确候选不参与选头。",
        f"- 专项头 {len(order)} 颗。",
        "",
        "| 位置 | 头 | 同色总和 | 异色总和 | 正确候选份额 | 其他候选份额 | 最高点在正确候选 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    dump = {"n": len(prepared), "n_spec": int(len(order)), "rows": []}
    for bin_id, label in enumerate(labels):
        lines.append(line_for(label + " 专项", order, bin_id))
        lines.append(line_for(label + " 已知", known, bin_id))
        dump["rows"].append({
            "label": label,
            "spec": {key: group_mean(order, key, bin_id) for key in keys},
            "known": {key: group_mean(known, key, bin_id) for key in keys},
        })

    lines += [
        "",
        "## 同色总和最高的头",
        "",
        "| 头 | 同色总和 | 异色总和 | 正确候选/基线 | 其他候选/基线 | 最高点在正确候选 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    top = []
    for i in order[:12]:
        layer, head = divmod(int(i), n_heads)
        def g(key, i=i):
            value = mean(key, 3)[i]
            return None if not np.isfinite(value) else float(value)
        lines.append(
            f"| ({layer},{head}) | {fmt(g('color'))} | {fmt(g('diff'))} | "
            f"{fmt(g('p_win'))}/{fmt(g('b_win'))} | {fmt(g('p_lose'))}/{fmt(g('b_lose'))} | {fmt(g('h_win'), 2)} |"
        )
        top.append({"layer": layer, "head": head, "p_win": g("p_win"), "b_win": g("b_win"), "color": g("color")})
    dump["top"] = top
    text = "\n".join(lines) + "\n"
    (TEMP / "query_color_norm_report.md").write_text(text, encoding="utf-8")
    (TEMP / "query_color_norm_results.json").write_text(
        json.dumps(dump, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(text, flush=True)
    log(f"specialists {len(order)}")
    log("DONE")


if __name__ == "__main__":
    main()
