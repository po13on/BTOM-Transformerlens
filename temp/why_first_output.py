#!/usr/bin/env python3
"""示例 1 答案第一格为什么偏向来源格：把 query 换成别的数字，看这个偏向还在不在。

只用第一条示例，序列停在答案第一格，避免长提示。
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

KNOWN = (
    (45, 11), (45, 13), (45, 8), (45, 14), (48, 3), (42, 7),
    (42, 4), (42, 1), (41, 44), (38, 36), (38, 33), (39, 35),
)


def query_cells(canvas):
    seps = [c for c in range(len(canvas[0])) if all(int(canvas[r][c]) == 10 for r in range(len(canvas)))]
    start = 0
    blocks = []
    for c in seps + [len(canvas[0])]:
        if c > start:
            blocks.append(list(range(start, c)))
        start = c + 1
    cols = blocks[3]
    return [(r, c) for r in range(len(canvas)) for c in cols if int(canvas[r][c]) != 10]


def shift_query(ex):
    import copy

    grid = copy.deepcopy(ex["input"])
    for r, c in query_cells(grid):
        grid[r][c] = (int(grid[r][c]) + 1) % 10
    out = copy.deepcopy(ex)
    out["input"] = grid
    return out


def locate(tokenizer, prompt, ex):
    from export_mtm_csv import (
        _DIGIT_RE,
        _cand_cell_tok,
        _char_to_tok,
        _query_output_char_spans,
        _section_starts,
        find_output_subgrid,
        split_canvas,
    )

    starts = _section_starts(prompt)
    a = starts.get(1, -1)
    if a < 0:
        return None
    b = len(prompt)
    section = prompt[a:b]
    cands, query = split_canvas(ex["input"])
    name, origin = None, None
    for cand_name, grid in zip("ABC", cands):
        hits = find_output_subgrid(grid, ex["output"])
        if len(hits) == 1:
            name, origin = cand_name, hits[0]
            break
    if name is None:
        for cand_name, grid in zip("ABC", cands):
            hits = find_output_subgrid(grid, ex["output"])
            if hits:
                name, origin = cand_name, hits[0]
                break
    if name is None or origin is None or not query:
        return None
    qspan, ospan = _query_output_char_spans(section, a)
    if not qspan or not ospan:
        return None
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    groups = []
    win_k = None
    for k, (cand_name, grid) in enumerate(zip("ABC", cands)):
        toks = []
        for index in range(9):
            tok = _cand_cell_tok(tokenizer, prompt, a, section, cand_name, index // 3, index % 3)
            if tok is None:
                return None
            toks.append(int(tok))
        if toks is None:
            return None
        groups.append([int(t) for t in toks])
        if cand_name == name:
            win_k = k
    qtoks = [
        int(_char_to_tok(tokenizer, prompt, qspan[0] + m.start()))
        for m in _DIGIT_RE.finditer(prompt[qspan[0]:qspan[1]])
    ]
    flat = [int(v) for row in ex["output"] for v in row]
    digits = list(_DIGIT_RE.finditer(prompt[ospan[0]:ospan[1]]))
    if len(digits) != len(flat) or not qtoks or win_k is None:
        return None
    ans = int(_char_to_tok(tokenizer, prompt, ospan[0] + digits[0].start()))
    if tokenizer.decode([ids[ans]]).strip() != str(flat[0]) or ans < 1:
        return None
    r0, c0 = origin
    src = r0 * 3 + c0
    if int(cands["ABC".index(name)][r0][c0]) != flat[0]:
        return None
    same = []
    for k, grid in enumerate(cands):
        for index, value in enumerate(int(v) for row in grid for v in row):
            if value == flat[0]:
                same.append((k, index))
    first_win = next(index for index, value in enumerate(int(v) for row in cands["ABC".index(name)] for v in row) if value == flat[0])
    # 截到答案第一格，后面的格子这个位置本来就看不见。
    prefix_ids = ids[: ans + 1]
    prefix = tokenizer.decode(prefix_ids)
    if tokenizer.encode(prefix, add_special_tokens=False) != prefix_ids:
        prefix = prompt
        cut = False
    else:
        cut = True
    return {
        "prompt": prefix,
        "groups": groups,
        "win_k": win_k,
        "src": src,
        "same": same,
        "first_win": first_win,
        "qtoks": qtoks,
        "ans": ans,
        "pre": ans - 1,
        "cut": cut,
        "n_same": len(same),
        "src_is_first": first_win == src,
    }


def prompt_of(tokenizer, ck, ex):
    from export_mtm_csv import SYSTEM_PROMPT, format_block

    user = format_block("Example 1", ex["input"], ex["output"])
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=False,
        **ck,
    )


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import gpu_mem, log
    from run_scat_targeted_attr import load_model

    log("why_first_output start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    known = np.array([layer * n_heads + head for layer, head in KNOWN])
    log(f"loaded {gpu_mem()}")

    early = json.loads((ROOT / "temp/query_index_early_results.json").read_text())
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    prepared = []
    for tid in early["task_ids"]:
        ex = challenges[tid]["train"][0]
        modes = {"orig": ex, "shift": shift_query(ex)}
        item = {"task_id": tid}
        ok = True
        for mode, sample in modes.items():
            aligned = locate(tokenizer, prompt_of(tokenizer, ck, sample), sample)
            if aligned is None:
                ok = False
                break
            item[mode] = aligned
        if not ok:
            log(f"skip {tid}")
            continue
        # 候选格的 token 位置在两种 prompt 里必须一样，否则比的不是同一格。
        if item["orig"]["groups"] != item["shift"]["groups"]:
            log(f"skip {tid} groups moved")
            continue
        prepared.append(item)
        log(
            f"keep {len(prepared)} {tid} cut={item['orig']['cut']} same={item['orig']['n_same']} "
            f"src_is_first={item['orig']['src_is_first']}"
        )
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    keys = ("src", "other_same", "query", "pre", "first_win", "hit_src")
    acc = {mode: {key: np.zeros(n_layers * n_heads) for key in keys} for mode in ("orig", "shift")}
    # 来源不是赢家里第一个同色格的题，单独记 known 的来源与那个更早的格子。
    odd = {mode: {"src": [], "first": []} for mode in ("orig", "shift")}

    for item in prepared:
        for mode in ("orig", "shift"):
            sample = item[mode]
            tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
            n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
            shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
            q = sample["ans"] + shift
            groups = [[t + shift for t in g] for g in sample["groups"]]
            src_tok = groups[sample["win_k"]][sample["src"]]
            first_tok = groups[sample["win_k"]][sample["first_win"]]
            same_toks = [groups[k][index] for k, index in sample["same"]]
            qtoks = [t + shift for t in sample["qtoks"]]
            pre = sample["pre"] + shift
            bucket = {}

            def keep(layer, q=q, groups=groups, src_tok=src_tok, first_tok=first_tok, same_toks=same_toks, qtoks=qtoks, pre=pre, bucket=bucket):
                def hook_fn(pattern, hook):
                    pat = pattern[0] if pattern.dim() == 4 else pattern
                    row = pat[:, q]
                    sl = slice(layer * n_heads, (layer + 1) * n_heads)
                    src = row[:, src_tok]
                    first = row[:, first_tok]
                    same_idx = torch.tensor(same_toks, device=row.device)
                    same = row.index_select(-1, same_idx).sum(-1)
                    qry = row.index_select(-1, torch.tensor(qtoks, device=row.device)).sum(-1)
                    bucket[layer] = {
                        "src": src.detach().float().cpu().numpy(),
                        "other": (same - src).detach().float().cpu().numpy(),
                        "query": qry.detach().float().cpu().numpy(),
                        "pre": row[:, pre].detach().float().cpu().numpy(),
                        "first": first.detach().float().cpu().numpy(),
                        "hit": (row.argmax(-1) == src_tok).detach().float().cpu().numpy(),
                    }
                    return pattern

                return hook_fn

            with torch.no_grad():
                model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
            for layer in range(n_layers):
                sl = slice(layer * n_heads, (layer + 1) * n_heads)
                acc[mode]["src"][sl] += bucket[layer]["src"]
                acc[mode]["other_same"][sl] += bucket[layer]["other"]
                acc[mode]["query"][sl] += bucket[layer]["query"]
                acc[mode]["pre"][sl] += bucket[layer]["pre"]
                acc[mode]["first_win"][sl] += bucket[layer]["first"]
                acc[mode]["hit_src"][sl] += bucket[layer]["hit"]
            if not sample["src_is_first"]:
                odd[mode]["src"].append(np.concatenate([bucket[layer]["src"] for layer in range(n_layers)])[known])
                odd[mode]["first"].append(np.concatenate([bucket[layer]["first"] for layer in range(n_layers)])[known])
            del tokens
            torch.cuda.empty_cache()
        log(f"scan {item['task_id']}")

    n = len(prepared)
    n_odd = len(odd["orig"]["src"])

    def mean(mode, key):
        return acc[mode][key] / n

    lines = [
        f"n={n} odd_src_not_first={n_odd}",
        "known12 原样 / query 每位 +1",
    ]
    for key in ("src", "other_same", "query", "pre", "first_win", "hit_src"):
        a = float(mean("orig", key)[known].mean())
        b = float(mean("shift", key)[known].mean())
        lines.append(f"{key}: {a:.3f} -> {b:.3f}")
    # 最高的来源头在换 query 之后还看不看来源
    order = np.argsort(-mean("orig", "src"))
    lines.append("top5 src orig -> shift, query, other_same")
    for i in order[:5]:
        layer, head = divmod(int(i), n_heads)
        lines.append(
            f"({layer},{head}) {mean('orig','src')[i]:.3f} -> {mean('shift','src')[i]:.3f} "
            f"q {mean('orig','query')[i]:.3f}->{mean('shift','query')[i]:.3f} "
            f"other {mean('orig','other_same')[i]:.3f}->{mean('shift','other_same')[i]:.3f}"
        )
    if n_odd:
        for mode in ("orig", "shift"):
            src_m = np.stack(odd[mode]["src"]).mean()
            first_m = np.stack(odd[mode]["first"]).mean()
            lines.append(f"odd {mode} known src {src_m:.3f} earlier_same {first_m:.3f}")
    text = "\n".join(lines)
    print(text, flush=True)
    (ROOT / "temp/why_first_output_report.md").write_text(text + "\n", encoding="utf-8")
    log("DONE")


if __name__ == "__main__":
    main()
