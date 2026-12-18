#!/usr/bin/env python3
"""示例 1 答案第一格的前一个 token 在看哪里。

前一个 token 记为 Pre。用答案第一格的颜色，在三张候选的同色格里做和上次一样的归一化。
同时记下整张候选、query 数字，以及答案第一格自己的同一套分数。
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
    (45, 11), (45, 13), (45, 8), (39, 35), (42, 7), (42, 6),
    (41, 44), (42, 4), (42, 1), (48, 3), (33, 2), (15, 32),
)


def locate(tokenizer, prompt, ex):
    from export_mtm_csv import (
        _DIGIT_RE,
        _char_to_tok,
        _query_output_char_spans,
        _section_starts,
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
    name, origin = pick_winner(cands, ex["output"])
    if name is None or not query or not ex.get("output"):
        return None
    qspan, ospan = _query_output_char_spans(section, a)
    if not qspan or not ospan:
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
    qtoks = []
    for match in _DIGIT_RE.finditer(prompt[qspan[0]:qspan[1]]):
        tok = int(_char_to_tok(tokenizer, prompt, qspan[0] + match.start()))
        qtoks.append(tok)
    out = ex["output"]
    flat = [int(v) for row in out for v in row]
    digits = list(_DIGIT_RE.finditer(prompt[ospan[0]:ospan[1]]))
    if len(digits) != len(flat) or not qtoks:
        return None
    gh, gw = len(out), len(out[0])
    match = digits[0]
    tok = int(_char_to_tok(tokenizer, prompt, ospan[0] + match.start()))
    if tokenizer.decode([ids[tok]]).strip() != str(flat[0]) or tok < 1:
        return None
    r0, c0 = origin
    src_i = r0 * 3 + c0
    src_hits = [j for j, slot in enumerate(slots) if slot[2] and slot[3] == src_i]
    if len(src_hits) != 1 or slots[src_hits[0]][1] != flat[0]:
        return None
    same = [j for j, slot in enumerate(slots) if slot[1] == flat[0]]
    if len(same) < 2:
        return None
    pre = tok - 1
    window = [tokenizer.decode([ids[i]]) for i in range(max(0, pre - 6), tok + 1)]
    return {
        "slots": slots,
        "qtoks": qtoks,
        "ans": tok,
        "pre": pre,
        "src": src_hits[0],
        "same": same,
        "win": [k for k, j in enumerate(same) if slots[j][2]],
        "lose": [k for k, j in enumerate(same) if not slots[j][2]],
        "n_same": len(same),
        "n_win": sum(1 for j in same if slots[j][2]),
        "pre_text": tokenizer.decode([ids[pre]]),
        "window": window,
        "groups": [[slot[0] for slot in slots[9 * k: 9 * k + 9]] for k in range(3)],
        "win_k": next(k for k in range(3) if slots[9 * k][2]),
    }


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import build_prompt, free_cuda, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    log("answer_pre_norm start")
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
        aligned = locate(tokenizer, prompt, task["train"][0])
        if aligned is None:
            log(f"skip {tid}")
            continue
        aligned["task_id"] = tid
        aligned["prompt"] = prompt
        prepared.append(aligned)
        shown = json.dumps(aligned["window"], ensure_ascii=False)
        log(f"keep {len(prepared)} {tid} pre={aligned['pre_text']!r} n_same={aligned['n_same']} window={shown}")
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    # 0 = Pre，1 = 答案第一格。
    keys = (
        "color", "diff", "p_src", "p_win", "p_lose", "b_src", "b_win", "b_lose",
        "h_src", "h_win", "h_lose", "h_query", "h_self",
        "win9", "other9", "qsum", "qlast", "qfirst",
    )
    acc = {key: np.zeros((2, n_total)) for key in keys}
    cnt = {key: np.zeros((2, n_total)) for key in keys}

    for si, sample in enumerate(prepared):
        n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0

        def plus(xs, shift=shift):
            return [int(x) + shift for x in xs]

        groups = [plus(g) for g in sample["groups"]]
        qtoks = plus(sample["qtoks"])
        same_local = list(sample["same"])
        flat = [t for g in sample["groups"] for t in g]
        src = flat[sample["src"]] + shift
        src_local = same_local.index(sample["src"])
        win_local = list(sample["win"])
        lose_local = list(sample["lose"])
        positions = (sample["pre"] + shift, sample["ans"] + shift)
        cand_t = torch.tensor(plus(flat), dtype=torch.long)
        n_same = sample["n_same"]
        n_win = sample["n_win"]
        win_k = sample["win_k"]

        def keep(layer, groups=groups, qtoks=qtoks, same_local=same_local, src=src, src_local=src_local, win_local=win_local, lose_local=lose_local, positions=positions, cand_t=cand_t, n_same=n_same, n_win=n_win, win_k=win_k):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                sl = slice(layer * n_heads, (layer + 1) * n_heads)
                device = pat.device
                cand_idx = cand_t.to(device)
                q_idx = torch.tensor(qtoks, device=device)
                for bin_id, q in enumerate(positions):
                    row = pat[:, q]
                    scores = row.index_select(-1, cand_idx)
                    same_idx = torch.tensor(same_local, device=device)
                    picked = scores.index_select(-1, same_idx)
                    color = picked.sum(dim=-1)
                    others = [j for j in range(27) if j not in set(same_local)]
                    diff = scores[:, others].sum(dim=-1) if others else torch.zeros_like(color)
                    share = (picked / color.clamp_min(1e-8)[:, None]).detach().float().cpu().numpy()
                    use = (color > 1e-5).detach().float().cpu().numpy()
                    argmax = row.argmax(dim=-1).detach().cpu().numpy()
                    color_np = color.detach().float().cpu().numpy()
                    diff_np = diff.detach().float().cpu().numpy()
                    p_src = share[:, src_local]
                    win_rest = [k for k in win_local if k != src_local]
                    p_win = share[:, win_rest].sum(axis=1) if win_rest else np.zeros(n_heads)
                    p_lose = share[:, lose_local].sum(axis=1) if lose_local else np.zeros(n_heads)
                    win_ids = torch.tensor(groups[win_k], device=device)
                    other_ids = [groups[k] for k in range(3) if k != win_k]
                    win9 = row.index_select(-1, win_ids).sum(-1).detach().float().cpu().numpy()
                    other_sums = [row.index_select(-1, torch.tensor(g, device=device)).sum(-1).detach().float().cpu().numpy() for g in other_ids]
                    other9 = np.maximum(other_sums[0], other_sums[1])
                    qsum = row.index_select(-1, q_idx).sum(-1).detach().float().cpu().numpy()
                    qfirst = row[:, qtoks[0]].detach().float().cpu().numpy()
                    qlast = row[:, qtoks[-1]].detach().float().cpu().numpy()
                    ones = np.ones(n_heads)
                    acc["color"][bin_id, sl] += color_np
                    cnt["color"][bin_id, sl] += ones
                    acc["diff"][bin_id, sl] += diff_np
                    cnt["diff"][bin_id, sl] += ones
                    acc["win9"][bin_id, sl] += win9
                    cnt["win9"][bin_id, sl] += ones
                    acc["other9"][bin_id, sl] += other9
                    cnt["other9"][bin_id, sl] += ones
                    acc["qsum"][bin_id, sl] += qsum
                    cnt["qsum"][bin_id, sl] += ones
                    acc["qfirst"][bin_id, sl] += qfirst
                    cnt["qfirst"][bin_id, sl] += ones
                    acc["qlast"][bin_id, sl] += qlast
                    cnt["qlast"][bin_id, sl] += ones
                    acc["p_src"][bin_id, sl] += p_src * use
                    acc["p_win"][bin_id, sl] += p_win * use
                    acc["p_lose"][bin_id, sl] += p_lose * use
                    acc["b_src"][bin_id, sl] += (1.0 / n_same) * use
                    acc["b_win"][bin_id, sl] += (max(n_win - 1, 0) / n_same) * use
                    acc["b_lose"][bin_id, sl] += ((n_same - n_win) / n_same) * use
                    acc["h_src"][bin_id, sl] += (argmax == src).astype(np.float64) * use
                    acc["h_query"][bin_id, sl] += np.isin(argmax, qtoks).astype(np.float64) * use
                    acc["h_self"][bin_id, sl] += (argmax == q).astype(np.float64) * use
                    win_set = set(groups[win_k])
                    lose_set = set(t for k, g in enumerate(groups) if k != win_k for t in g)
                    acc["h_win"][bin_id, sl] += np.isin(argmax, list(win_set - {src})).astype(np.float64) * use
                    acc["h_lose"][bin_id, sl] += np.isin(argmax, list(lose_set)).astype(np.float64) * use
                    for key in (
                        "p_src", "p_win", "p_lose", "b_src", "b_win", "b_lose",
                        "h_src", "h_win", "h_lose", "h_query", "h_self",
                    ):
                        cnt[key][bin_id, sl] += use
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(hook_names[layer], keep(layer)) for layer in range(n_layers)])
        del tokens
        torch.cuda.empty_cache()
        log(f"scan {si + 1}/{len(prepared)} {sample['task_id']}")
        if si % 4 == 3:
            free_cuda()

    def mean(key, bin_id):
        out = np.full(n_total, np.nan)
        used = cnt[key][bin_id] > 0
        out[used] = acc[key][bin_id, used] / cnt[key][bin_id, used]
        return out

    color = mean("color", 0)
    diff = mean("diff", 0)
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
            return f"| {title} | 0 | — | — | — | — | — | — | — |"
        return (
            f"| {title} | {len(ids)} | {fmt(group_mean(ids, 'color', bin_id))} | {fmt(group_mean(ids, 'diff', bin_id))} | "
            f"{fmt(group_mean(ids, 'p_src', bin_id))} / {fmt(group_mean(ids, 'b_src', bin_id))} | "
            f"{fmt(group_mean(ids, 'p_win', bin_id))} / {fmt(group_mean(ids, 'b_win', bin_id))} | "
            f"{fmt(group_mean(ids, 'p_lose', bin_id))} / {fmt(group_mean(ids, 'b_lose', bin_id))} | "
            f"{fmt(group_mean(ids, 'win9', bin_id))} / {fmt(group_mean(ids, 'other9', bin_id))} | "
            f"{fmt(group_mean(ids, 'qsum', bin_id))} |"
        )

    pre_texts = {}
    for sample in prepared:
        pre_texts[sample["pre_text"]] = pre_texts.get(sample["pre_text"], 0) + 1
    text_bits = ", ".join(f"{json.dumps(k, ensure_ascii=False)} × {v}" for k, v in pre_texts.items())
    lines = [
        "# 示例 1 答案第一格的前一个 token",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{len(prepared)} 条。前一个 token：{text_bits}。",
        "- 同色归一化用的是答案第一格的颜色，不是前一个 token 自己的文字。份额斜线后是格子数基线。",
        "- 候选列是赢家 9 格之和 / 另外两张里较高的那张之和。query 列是全部 query 数字的注意力之和。",
        f"- 专项头按 Pre 上的同色总和 ≥ 0.15 且高于异色来选，共 {len(order)} 颗。",
        "",
        "| 谁在看 | 头 | 同色总和 | 异色总和 | 来源格份额 | 赢家其余同色 | 其他候选同色 | 赢家9格/另一张 | query |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        line_for("Pre 专项", order, 0),
        line_for("Pre 已知", known, 0),
        line_for("答案第一格 专项", order, 1),
        line_for("答案第一格 已知", known, 1),
        "",
        "最高点落在哪里。来源格、赢家其他格、其他候选、query 数字、自身，五项加起来不一定是 1，其余注意力在候选和 query 之外。",
        "",
        "| 谁在看 | 头 | 来源格 | 赢家其他格 | 其他候选 | query | 自身 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for title, ids, bin_id in (
        ("Pre 专项", order, 0),
        ("Pre 已知", known, 0),
        ("答案第一格 已知", known, 1),
    ):
        lines.append(
            f"| {title} | {len(ids)} | {fmt(group_mean(ids, 'h_src', bin_id), 2)} | "
            f"{fmt(group_mean(ids, 'h_win', bin_id), 2)} | {fmt(group_mean(ids, 'h_lose', bin_id), 2)} | "
            f"{fmt(group_mean(ids, 'h_query', bin_id), 2)} | {fmt(group_mean(ids, 'h_self', bin_id), 2)} |"
        )
    lines += [
        "",
        "## Pre 上同色总和最高的头",
        "",
        "| 头 | 同色 | 来源/基线 | 赢家其余/基线 | 其他候选/基线 | 赢家9格 | query | 最高点在来源 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    top = []
    for i in list(order[:8]):
        layer, head = divmod(int(i), n_heads)
        def g(key, i=i, bin_id=0):
            value = mean(key, bin_id)[i]
            return None if not np.isfinite(value) else float(value)
        lines.append(
            f"| ({layer},{head}) | {fmt(g('color'))} | {fmt(g('p_src'))}/{fmt(g('b_src'))} | "
            f"{fmt(g('p_win'))}/{fmt(g('b_win'))} | {fmt(g('p_lose'))}/{fmt(g('b_lose'))} | "
            f"{fmt(g('win9'))} | {fmt(g('qsum'))} | {fmt(g('h_src'), 2)} |"
        )
        top.append({"layer": layer, "head": head, "p_src": g("p_src"), "qsum": g("qsum"), "win9": g("win9")})
    text = "\n".join(lines) + "\n"
    (TEMP / "answer_pre_report.md").write_text(text, encoding="utf-8")
    (TEMP / "answer_pre_results.json").write_text(json.dumps({
        "n": len(prepared),
        "pre_texts": pre_texts,
        "n_spec": int(len(order)),
        "top": top,
        "windows": {s["task_id"]: s["window"] for s in prepared},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
