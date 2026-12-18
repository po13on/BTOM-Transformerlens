#!/usr/bin/env python3
"""示例 2 起，query 末格从哪个更早的 token 得知自己对应第 K 格。

猜想：抄上一条 query 的末格。对照是上一条 query 的首格、上一条赢家的 K 格、冒号、output 和示例开头。
只清掉第 0–39 层在该 query 上对来源 token 的注意力，再看第 40 层以后盯住 K 的头掉多少。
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
CUT = 40
TRACK = ((48, 3), (45, 8), (45, 11), (45, 13), (45, 14), (46, 29), (42, 6), (40, 58))
CORE = [
    "move_to_match_0000", "move_to_match_0001", "move_to_match_0009", "move_to_match_0011",
    "move_to_match_0014", "move_to_match_0018", "move_to_match_0022", "move_to_match_0024",
    "move_to_match_0027", "move_to_match_0028", "move_to_match_0050", "move_to_match_0051",
    "move_to_match_0053", "move_to_match_0055", "move_to_match_0058",
]


def nine(tokenizer, prompt, abs0, section, name):
    from export_mtm_csv import _cand_cell_tok

    out = []
    for index in range(9):
        tok = _cand_cell_tok(tokenizer, prompt, abs0, section, name, index // 3, index % 3)
        if tok is None:
            return None
        out.append(int(tok))
    return out


def pick_winner(cands, gold):
    from export_mtm_csv import find_output_subgrid

    hits = [(name, find_output_subgrid(grid, gold)) for name, grid in zip("ABC", cands)]
    one = [name for name, found in hits if len(found) == 1]
    if one:
        return one[0]
    any_hit = [name for name, found in hits if found]
    return any_hit[0] if any_hit else None


def prepare_task(tokenizer, task, gold, ck):
    from export_mtm_csv import (
        _first_last_digit_tok,
        _query_output_char_spans,
        _section_starts,
        locate_attribution_spans,
        split_canvas,
    )
    from run_followup import build_prompt, log

    task = json.loads(json.dumps(task))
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
    for ex_i, ex in enumerate(task["train"]):
        cands, query = split_canvas(ex["input"])
        name = None if cands is None else pick_winner(cands, ex["output"])
        a, b = bounds[ex_i + 1]
        if cands is None or name is None or not query or a < 0 or b <= a:
            log(f"skip parse ex{ex_i + 1}")
            return None
        section = prompt[a:b]
        cells = nine(tokenizer, prompt, a, section, name)
        qspan, ospan = _query_output_char_spans(section, a)
        if cells is None or not qspan or not ospan:
            log(f"skip cells ex{ex_i + 1}")
            return None
        qfirst, qlast = _first_last_digit_tok(tokenizer, prompt, qspan[0], qspan[1])
        ofirst, olast = _first_last_digit_tok(tokenizer, prompt, ospan[0], ospan[1])
        if None in (qfirst, qlast, ofirst, olast):
            log(f"skip digits ex{ex_i + 1}")
            return None
        grid = cands["ABC".index(name)]
        last = int(query[-1][-1])
        matches = [i for i, val in enumerate(int(v) for row in grid for v in row) if val == last]
        parsed.append({
            "cells": cells,
            "matches": set(matches),
            "last": last,
            "qfirst": int(qfirst),
            "qlast": int(qlast),
            "ofirst": int(ofirst),
            "olast": int(olast),
            "colon": int(ofirst) - 1,
        })
    cands, query = split_canvas(task["test"][0]["input"])
    name = None if cands is None else pick_winner(cands, gold)
    if name is None or not query or test_at < 0 or len(parsed) < 3:
        log("skip test parse")
        return None
    test_sec = prompt[test_at:]
    cells = nine(tokenizer, prompt, test_at, test_sec, name)
    if cells is None:
        log("skip test cells")
        return None
    last = int(query[-1][-1])
    grid = cands["ABC".index(name)]
    matches = [i for i, val in enumerate(int(v) for row in grid for v in row) if val == last]
    shared = set.intersection(*[ex["matches"] for ex in parsed], set(matches))
    if len(shared) != 1:
        log(f"skip shared {sorted(shared)}")
        return None
    k = next(iter(shared))
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    for ex_i, ex in enumerate(parsed):
        if tokenizer.decode([ids[ex["colon"]]]) != ":\n":
            log(f"skip colon ex{ex_i + 1} {tokenizer.decode([ids[ex['colon']]])!r}")
            return None
        if tokenizer.decode([ids[ex["cells"][k]]]).strip() != str(ex["last"]):
            log(f"skip K digit ex{ex_i + 1}")
            return None
    if spans.get("QLast") is None or spans.get("Demo1Beg") is None:
        log("skip spans")
        return None
    pos = {
        "D1K": parsed[0]["cells"][k],
        "D2K": parsed[1]["cells"][k],
        "D3K": parsed[2]["cells"][k],
        "WinK": cells[k],
        "Demo1QLast": parsed[0]["qlast"],
        "Demo2QLast": parsed[1]["qlast"],
        "Demo3QLast": parsed[2]["qlast"],
        "QLast": int(spans["QLast"]),
        "Demo1QFirst": parsed[0]["qfirst"],
        "Demo2QFirst": parsed[1]["qfirst"],
        "Colon1": parsed[0]["colon"],
        "Colon2": parsed[1]["colon"],
        "Colon3": parsed[2]["colon"],
        "Out1": parsed[0]["ofirst"],
        "Out2": parsed[1]["ofirst"],
        "Out3": parsed[2]["ofirst"],
        "OutN1": parsed[0]["olast"],
        "Beg1": int(spans["Demo1Beg"]),
    }
    order = [
        pos["D1K"], pos["Demo1QLast"], pos["D2K"], pos["Demo2QLast"],
        pos["D3K"], pos["Demo3QLast"], pos["WinK"], pos["QLast"],
    ]
    if order != sorted(order) or len(set(order)) != len(order):
        log(f"skip order {order}")
        return None
    return {"prompt": prompt, "pos": pos, "k": k}


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    log("query_source start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    n_total = n_layers * n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded L={n_layers} H={n_heads} {gpu_mem()}")

    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    prepared = []
    for tid in CORE:
        built = prepare_task(tokenizer, challenges[tid], solutions[tid][0], ck)
        if built is None:
            log(f"skip {tid}")
            continue
        built["task_id"] = tid
        prepared.append(built)
        log(f"keep {len(prepared)} {tid} K={built['k']}")
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    menus = {
        "ex2": ("Demo2QLast", ["D2K", "Demo1QLast", "Demo1QFirst", "Colon1", "Out1", "OutN1", "D1K", "Beg1"]),
        "ex3": ("Demo3QLast", ["D3K", "Demo2QLast", "Demo1QLast", "Colon2", "Out2", "D2K", "D1K"]),
        "test": ("QLast", ["WinK", "Demo3QLast", "Demo2QLast", "Demo1QLast", "Colon3", "Out3", "D3K"]),
        "ex2first": ("Demo2QFirst", ["Demo1QFirst", "Demo1QLast", "Colon1", "D1K"]),
    }
    tests = [
        ("ex2", "Demo2QLast", "D2K", "Demo1QLast", "抄上一条query末格的头"),
        ("ex2", "Demo2QLast", "D2K", "Demo1QFirst", "抄上一条query首格的头"),
        ("ex3", "Demo3QLast", "D3K", "Demo2QLast", "抄紧邻query末格的头"),
        ("ex3", "Demo3QLast", "D3K", "Demo1QLast", "抄更早query末格的头"),
    ]
    acc = {role: {src: np.zeros(n_total) for src in srcs} for role, (_q, srcs) in menus.items()}
    track_ids = [layer * n_heads + head for layer, head in TRACK]
    clean_k = {role: np.zeros(len(TRACK)) for role in ("ex2", "ex3")}
    ab_k = {label: np.zeros(len(TRACK)) for *_rest, label in tests}
    ab_n = {label: 0 for *_rest, label in tests}

    def shifted(pos, n):
        return {key: int(val) + n for key, val in pos.items()}

    snap = {role: {src: np.zeros(n_total) for src in srcs} for role, (_q, srcs) in menus.items()}

    def run_clean(tokens, pos):
        def hook_fn(pattern, hook):
            layer = int(hook.name.split(".")[1])
            pat = pattern[0] if pattern.dim() == 4 else pattern
            sl = slice(layer * n_heads, (layer + 1) * n_heads)
            for role, (qname, srcs) in menus.items():
                row = pat[:, pos[qname], :].detach().float().cpu().numpy()
                for src in srcs:
                    taken = row[:, pos[src]]
                    acc[role][src][sl] += taken
                    snap[role][src][sl] = taken
            return pattern

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(name, hook_fn) for name in names])

    def run_ablate(tokens, pos, qname, srcname, kname, heads):
        q = pos[qname]
        src = pos[srcname]
        kpos = pos[kname]
        head_set = set(int(i) for i in heads)
        got = {}

        def hook_fn(pattern, hook, q=q, src=src, kpos=kpos, head_set=head_set):
            layer = int(hook.name.split(".")[1])
            pat = pattern
            local = [flat for flat in head_set if flat // n_heads == layer]
            if local:
                pat = pat.clone()
                for flat in local:
                    head = flat % n_heads
                    row = pat[:, head, q, :].clone()
                    row[:, src] = 0
                    pat[:, head, q, :] = row / row.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            view = pat[0] if pat.dim() == 4 else pat
            for i, flat in enumerate(track_ids):
                if flat // n_heads == layer:
                    got[i] = float(view[flat % n_heads, q, kpos].detach().float().cpu())
            return pat

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(name, hook_fn) for name in names])
        return [got.get(i, float("nan")) for i in range(len(TRACK))]

    for si, sample in enumerate(prepared):
        prompt = sample["prompt"]
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        pos = shifted(sample["pos"], shift)
        if max(pos.values()) >= int(tokens.shape[1]):
            raise SystemExit(f"oob {sample['task_id']}")
        before = {role: acc[role]["D2K" if role == "ex2" else "D3K"].copy() for role in ("ex2", "ex3")}
        run_clean(tokens, pos)
        for role, key in (("ex2", "D2K"), ("ex3", "D3K")):
            delta = acc[role][key] - before[role]
            clean_k[role] += delta[track_ids]
        for role, qname, kname, src, label in tests:
            scores = snap[role][src]
            own = snap[role][kname]
            heads = np.flatnonzero((scores >= 0.15) & (own < 0.15))
            ab_n[label] += int(len(heads))
            got = run_ablate(tokens, pos, qname, src, kname, heads)
            ab_k[label] += np.array(got, dtype=np.float64)
        del tokens
        log(f"scan {si + 1}/{len(prepared)} {sample['task_id']}")

    n = len(prepared)
    mean = {role: {src: acc[role][src] / n for src in acc[role]} for role in acc}
    clean_mean = {role: clean_k[role] / n for role in clean_k}
    ab_mean = {key: val / n for key, val in ab_k.items()}

    def fmt(value, digits=3):
        return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"

    def strong_line(role, src):
        scores = mean[role][src]
        ids = np.flatnonzero(np.isfinite(scores) & (scores >= 0.15))
        early = [i for i in ids if i < CUT * n_heads]
        top_i = int(np.nanargmax(scores)) if np.isfinite(scores).any() else None
        top = "—"
        if top_i is not None:
            layer, head = divmod(top_i, n_heads)
            top = f"({layer},{head}) {scores[top_i]:.3f}"
        early_mean = float(scores[early].mean()) if early else None
        return len(ids), len(early), early_mean, top, float(scores[ids].mean()) if len(ids) else None

    lines = [
        "# query 末格从前面哪个 token 得到对应格",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{n} 题，K 在三个示例和测试题里是同一个下标。",
        "- 猜想：示例 2 的 query 末格抄示例 1 的 query 末格。对照是示例 1 的 query 首格、赢家第 K 格、冒号、output 第一格和示例开头。",
        "- 消融按题选头：看来源不低于 0.15、且看自己 K 低于 0.15 的头。只清这些头对来源 token 的注意力，不改盯住 K 的头自己的注意力行。",
        "",
        "## 注意力落在哪",
        "",
        "| 谁在看 | 来源 | ≥0.15 | 其中前40层 | 前40层这些头的平均 | 最强头 | ≥0.15的平均 |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    labels = {
        "ex2": "示例2 query末格",
        "ex3": "示例3 query末格",
        "test": "测试 query末格",
        "ex2first": "示例2 query首格",
    }
    src_name = {
        "D2K": "自己的K", "D3K": "自己的K", "WinK": "自己的K", "D1K": "示例1的K",
        "Demo1QLast": "示例1 query末格", "Demo2QLast": "示例2 query末格", "Demo3QLast": "示例3 query末格",
        "Demo1QFirst": "示例1 query首格", "Colon1": "示例1冒号", "Colon2": "示例2冒号", "Colon3": "示例3冒号",
        "Out1": "示例1 output第一格", "Out2": "示例2 output第一格", "Out3": "示例3 output第一格",
        "OutN1": "示例1 output末格", "Beg1": "示例1开头",
    }
    def nice(role, src):
        own = {"ex2": "D2K", "ex3": "D3K", "test": "WinK", "ex2first": None}
        if src in ("D1K", "D2K", "D3K", "WinK"):
            if src == own[role]:
                return "自己的K"
            return {"D1K": "示例1的K", "D2K": "示例2的K", "D3K": "示例3的K", "WinK": "测试的K"}[src]
        return src_name[src]

    for role, (_q, srcs) in menus.items():
        for src in srcs:
            n_ge, n_early, early_mean, top, ge_mean = strong_line(role, src)
            lines.append(
                f"| {labels[role]} | {nice(role, src)} | {n_ge} | {n_early} | {fmt(early_mean)} | {top} | {fmt(ge_mean)} |"
            )
    lines += [
        "",
        "## 消融抄来源的头之后，盯住 K 的头还剩多少",
        "",
        "括号里是相对原分数的变化。头数是每题平均清掉几颗。",
        "",
        "| 位置 | 清掉的头 | 头数 | " + " | ".join(f"({a},{b})" for a, b in TRACK) + " |",
        "|---|---|---:|" + "---:|" * len(TRACK),
    ]
    shown = set()
    for role, _qname, _kname, _src, label in tests:
        if role not in shown:
            base = clean_mean[role]
            title = "示例2" if role == "ex2" else "示例3"
            lines.append("| " + title + " 原分数 | — | — | " + " | ".join(fmt(v) for v in base) + " |")
            shown.add(role)
        delta = ab_mean[label] - clean_mean[role]
        lines.append(
            "| " + ("示例2" if role == "ex2" else "示例3") + " | " + label + f" | {ab_n[label] / n:.1f} | "
            + " | ".join(f"{fmt(ab_mean[label][i])} ({delta[i]:+.3f})" for i in range(len(TRACK)))
            + " |"
        )
    lines.append("")
    text = "\n".join(lines) + "\n"
    (TEMP / "query_source_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
