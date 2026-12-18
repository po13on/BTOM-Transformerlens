#!/usr/bin/env python3
"""示例 1 为什么能选中正确候选：只改 query，候选和答案不动。

三种对照：
- shift：每个 query 颜色 +1（模 10），颜色身份被换掉
- reverse：颜色集合不变，顺序倒过来
- plant：query 各格改成另一张候选在同一坐标上的颜色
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
SEP = 10
KNOWN = (
    (45, 11), (45, 13), (45, 8), (38, 36), (45, 14), (38, 33),
    (42, 7), (42, 4), (42, 1), (41, 41), (48, 3), (41, 44),
)


def blocks_of(grid):
    arr = [list(map(int, row)) for row in grid]
    n_rows, n_cols = len(arr), len(arr[0])
    seps = [c for c in range(n_cols) if all(arr[r][c] == SEP for r in range(n_rows))]
    parts, start = [], 0
    for c in seps + [n_cols]:
        if c > start:
            parts.append([row[start:c] for row in arr])
        start = c + 1
    return arr, parts, seps


def mutate_query(grid, mode, winner):
    """返回新画布，以及这次改写是否真的改了 query。plant 时还返回被栽入的候选下标。"""
    from export_mtm_csv import find_output_subgrid

    arr, parts, seps = blocks_of(grid)
    q = parts[3]
    cells = [(r, c) for r in range(len(q)) for c in range(len(q[0])) if q[r][c] != SEP]
    origin_col = (seps[-1] + 1) if seps else 0
    vals = [arr[r][origin_col + c] for r, c in cells]
    plant = None
    if mode == "orig":
        new = vals
    elif mode == "shift":
        new = [(v + 1) % 10 for v in vals]
    elif mode == "reverse":
        new = list(reversed(vals))
    elif mode == "plant":
        cands = parts[:3]
        w_idx = "ABC".index(winner)
        new = vals
        for li in range(3):
            if li == w_idx:
                continue
            trial = []
            good = True
            for r, c in cells:
                g = cands[li]
                if r >= len(g) or c >= len(g[0]):
                    good = False
                    break
                trial.append(int(g[r][c]))
            if good and trial != vals:
                new = trial
                plant = li
                break
        if plant is None:
            return None
    else:
        raise ValueError(mode)
    for (r, c), v in zip(cells, new):
        arr[r][origin_col + c] = int(v)
    changed = new != vals
    return arr, changed, plant


def query_tokens(tokenizer, prompt):
    from export_mtm_csv import _DIGIT_RE, _char_to_tok, _query_output_char_spans, _section_starts

    starts = _section_starts(prompt)
    a, b = starts.get(1, -1), starts.get(2, -1)
    if a < 0 or b <= a:
        return None
    qspan, _ospan = _query_output_char_spans(prompt[a:b], a)
    if not qspan:
        return None
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    toks = []
    for match in _DIGIT_RE.finditer(prompt[qspan[0]:qspan[1]]):
        tok = int(_char_to_tok(tokenizer, prompt, qspan[0] + match.start()))
        text = tokenizer.decode([ids[tok]]).strip()
        if not text.isdigit():
            return None
        toks.append(tok)
    return toks or None


def main():
    import numpy as np
    import torch

    from answer_color_norm import example1_color
    from export_mtm_csv import chat_kwargs, find_output_subgrid, split_canvas
    from run_followup import build_prompt, free_cuda, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    log("query_select_ctrl start")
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
    modes = ("orig", "shift", "reverse", "plant")
    prepared = []
    for tid in early["task_ids"]:
        raw = json.loads(json.dumps(challenges[tid]))
        ex = raw["train"][0]
        cands, _query = split_canvas(ex["input"])
        winner = None
        for name, grid in zip("ABC", cands):
            if len(find_output_subgrid(grid, ex["output"])) == 1:
                winner = name
                break
        if winner is None:
            log(f"skip {tid}: winner")
            continue
        bundle = {"task_id": tid, "winner": winner, "conds": {}}
        base_len = None
        ok = True
        for mode in modes:
            task = json.loads(json.dumps(raw))
            mutated = mutate_query(task["train"][0]["input"], mode, winner)
            if mutated is None:
                log(f"skip {tid} {mode}: plant")
                ok = False
                break
            new_grid, changed, plant = mutated
            task["train"][0]["input"] = new_grid
            prompt = build_prompt(task, tokenizer, ck)
            n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
            if base_len is None:
                base_len = n_encode
            elif n_encode != base_len:
                log(f"skip {tid} {mode}: len {n_encode}!={base_len}")
                ok = False
                break
            aligned = example1_color(tokenizer, prompt, task["train"][0])
            qtoks = query_tokens(tokenizer, prompt)
            if aligned is None or qtoks is None or aligned["n"] < 1:
                log(f"skip {tid} {mode}: align")
                ok = False
                break
            groups = [[slot[0] for slot in aligned["slots"][9 * k: 9 * k + 9]] for k in range(3)]
            win_k = next(k for k in range(3) if aligned["slots"][9 * k][2])
            if "ABC"[win_k] != winner:
                log(f"skip {tid} {mode}: win mismatch")
                ok = False
                break
            bundle["conds"][mode] = {
                "prompt": prompt,
                "groups": groups,
                "win_k": win_k,
                "plant": plant,
                "changed": changed,
                "qtoks": qtoks,
                "cells": aligned["cells"],
                "n_encode": n_encode,
            }
        if ok and len(bundle["conds"]) == 4:
            prepared.append(bundle)
            log(
                f"keep {len(prepared)} {tid} winner={winner} "
                f"rev_changed={bundle['conds']['reverse']['changed']} plant={bundle['conds']['plant']['plant']}"
            )
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    records = []
    for si, sample in enumerate(prepared):
        for mode in modes:
            cond = sample["conds"][mode]
            tokens = model.to_tokens(cond["prompt"], prepend_bos=False, padding_side="left")
            shift = 1 if int(tokens.shape[1]) == cond["n_encode"] + 1 else 0

            def plus(xs, shift=shift):
                return [int(x) + shift for x in xs]

            groups = [plus(g) for g in cond["groups"]]
            qtoks = plus(cond["qtoks"])
            cell0 = cond["cells"][0]
            celln = cond["cells"][-1]
            queries = {
                "qfirst": qtoks[0],
                "qlast": qtoks[-1],
                "ans0": cell0["out"] + shift,
                "ansn": celln["out"] + shift,
            }
            def tok_of(cell, cond=cond, shift=shift):
                # cell['same'] 和 cell['src'] 是 27 格里的下标，顺序是 A、B、C。
                flat = [t for g in cond["groups"] for t in g]
                return [flat[j] + shift for j in cell["same"]], flat[cell["src"]] + shift

            same0, src0 = tok_of(cell0)
            samen, srcn = tok_of(celln)
            store = {
                key: np.zeros((3, n_total))
                for key in ("qfirst", "qlast", "qmean", "ans0", "ansn")
            }
            extra = {key: np.zeros(n_total) for key in ("psrc0", "psrcn", "src0", "srcn", "qread")}

            def keep(layer, groups=groups, qtoks=qtoks, queries=queries, same0=same0, src0=src0, samen=samen, srcn=srcn):
                def hook_fn(pattern, hook):
                    pat = pattern[0] if pattern.dim() == 4 else pattern
                    base = layer * n_heads
                    sl = slice(base, base + n_heads)
                    device = pat.device

                    def cand_sum(q):
                        row = pat[:, q]
                        out = []
                        for group in groups:
                            idx = torch.tensor(group, device=device)
                            out.append(row.index_select(-1, idx).sum(dim=-1))
                        return torch.stack(out, dim=0).detach().float().cpu().numpy()

                    store["qfirst"][:, sl] = cand_sum(queries["qfirst"])
                    store["qlast"][:, sl] = cand_sum(queries["qlast"])
                    acc = None
                    for q in qtoks:
                        piece = cand_sum(q)
                        acc = piece if acc is None else acc + piece
                    store["qmean"][:, sl] = acc / len(qtoks)
                    store["ans0"][:, sl] = cand_sum(queries["ans0"])
                    store["ansn"][:, sl] = cand_sum(queries["ansn"])

                    def share(q, same, src):
                        row = pat[:, q]
                        idx = torch.tensor(same, device=device)
                        picked = row.index_select(-1, idx)
                        color = picked.sum(dim=-1).clamp_min(1e-8)
                        src_i = same.index(src)
                        return (picked[:, src_i] / color).detach().float().cpu().numpy(), row[:, src].detach().float().cpu().numpy()

                    p0, s0 = share(queries["ans0"], same0, src0)
                    pn, sn = share(queries["ansn"], samen, srcn)
                    extra["psrc0"][sl] = p0
                    extra["psrcn"][sl] = pn
                    extra["src0"][sl] = s0
                    extra["srcn"][sl] = sn
                    qidx = torch.tensor(qtoks, device=device)
                    extra["qread"][sl] = pat[:, queries["ans0"]].index_select(-1, qidx).sum(dim=-1).detach().float().cpu().numpy()
                    return pattern

                return hook_fn

            with torch.no_grad():
                model.run_with_hooks(tokens, fwd_hooks=[(hook_names[layer], keep(layer)) for layer in range(n_layers)])
            del tokens
            torch.cuda.empty_cache()
            rec = {
                "task_id": sample["task_id"],
                "mode": mode,
                "win": cond["win_k"],
                "plant": cond["plant"],
                "changed": cond["changed"],
                "n_same0": cell0["n_same"],
                "base0": 1.0 / cell0["n_same"] if cell0["n_same"] else None,
                "n_samen": celln["n_same"],
                "basen": 1.0 / celln["n_same"] if celln["n_same"] else None,
            }
            rec.update({key: val.copy() for key, val in store.items()})
            rec.update({key: val.copy() for key, val in extra.items()})
            records.append(rec)
        log(f"scan {si + 1}/{len(prepared)} {sample['task_id']}")
        if si % 4 == 3:
            free_cuda()

    def select(mode, changed_only=False):
        rows = []
        for rec in records:
            if rec["mode"] != mode:
                continue
            if changed_only and not rec["changed"]:
                continue
            rows.append(rec)
        return rows

    def head_mean(rows, key, cand="win"):
        out = []
        for rec in rows:
            if cand == "win":
                out.append(rec[key][rec["win"]])
            elif cand == "plant":
                if rec["plant"] is None:
                    continue
                out.append(rec[key][rec["plant"]])
            elif cand == "other":
                vals = [rec[key][k] for k in range(3) if k != rec["win"]]
                out.append(np.maximum(vals[0], vals[1]))
            else:
                out.append(rec[key])
        return np.mean(out, axis=0) if out else None

    def argmax_rate(rows, key):
        hit = []
        for rec in rows:
            choice = rec[key].argmax(axis=0)
            hit.append(choice == rec["win"])
        return np.mean(hit, axis=0) if hit else None

    orig = select("orig")
    shift = select("shift")
    rev = select("reverse", changed_only=True)
    plant = select("plant", changed_only=True)
    log(f"n orig {len(orig)} shift {len(shift)} rev {len(rev)} plant {len(plant)}")

    q_win = head_mean(orig, "qlast", "win")
    q_other = head_mean(orig, "qlast", "other")
    q_rate = argmax_rate(orig, "qlast")
    specialists = np.flatnonzero((q_win >= 0.15) & (q_win > q_other))
    order = specialists[np.argsort(-q_win[specialists])] if len(specialists) else specialists

    def pack(i):
        layer, head = divmod(int(i), n_heads)
        def g(rows, key, cand, i=i):
            val = head_mean(rows, key, cand)
            return None if val is None else float(val[i])
        def r(rows, key, i=i):
            val = argmax_rate(rows, key)
            return None if val is None else float(val[i])
        return {
            "layer": layer, "head": head,
            "qlast_win": g(orig, "qlast", "win"),
            "qlast_other": g(orig, "qlast", "other"),
            "qlast_rate": r(orig, "qlast"),
            "qlast_shift": g(shift, "qlast", "win"),
            "qlast_rev": g(rev, "qlast", "win"),
            "qlast_plant_old": g(plant, "qlast", "win"),
            "qlast_plant_new": g(plant, "qlast", "plant"),
            "qfirst_win": g(orig, "qfirst", "win"),
            "qmean_win": g(orig, "qmean", "win"),
            "psrc": g(orig, "psrc0", "raw"),
            "psrc_shift": g(shift, "psrc0", "raw"),
            "psrc_rev": g(rev, "psrc0", "raw"),
            "psrcn": g(orig, "psrcn", "raw"),
            "psrcn_shift": g(shift, "psrcn", "raw"),
            "qread": g(orig, "qread", "raw"),
            "ans_win": g(orig, "ans0", "win"),
            "ans_win_shift": g(shift, "ans0", "win"),
        }

    # head_mean for a raw vector key: cand other than win/plant/other falls through to rec[key]
    # psrc0 is 1d, so cand "raw" hits the else branch. Good.

    known_ids = [layer * n_heads + head for layer, head in KNOWN]
    top = [pack(int(i)) for i in list(order[:12]) + known_ids]

    def fmt(v, nd=3):
        return "—" if v is None else f"{v:.{nd}f}"

    def row(item):
        return (
            f"| ({item['layer']},{item['head']}) | {fmt(item['qlast_win'])} | {fmt(item['qlast_other'])} | "
            f"{fmt(item['qlast_rate'], 2)} | {fmt(item['qlast_shift'])} | {fmt(item['qlast_rev'])} | "
            f"{fmt(item['qlast_plant_old'])} | {fmt(item['qlast_plant_new'])} | "
            f"{fmt(item['psrc'])} | {fmt(item['psrc_shift'])} | {fmt(item['qread'])} |"
        )

    # 答案第一格上，来源份额依赖 query 的头。
    psrc = head_mean(orig, "psrc0", "raw")
    psrc_s = head_mean(shift, "psrc0", "raw")
    base0 = float(np.mean([rec["base0"] for rec in orig if rec["n_same0"] >= 2]))
    depend = np.flatnonzero((psrc >= 0.15) & (psrc > base0 + 0.05) & ((psrc - psrc_s) >= 0.10))
    depend = depend[np.argsort(-(psrc - psrc_s)[depend])] if len(depend) else depend

    lines = [
        "# 示例 1 选候选是否依赖 query",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{len(prepared)} 条。只改示例 1 的 query，三张候选和答案原文不动。",
        f"- 倒序后颜色顺序确实变化的有 {len(rev)} 条；栽入另一候选且颜色有变化的有 {len(plant)} 条。",
        "- QLast 专项：原样下赢家 9 格的注意力之和 ≥ 0.15，且高于另外两张候选里较高的那张。",
        f"- 这样的头有 {len(order)} 颗。答案第一格的同色均匀基线是 {base0:.3f}。",
        "",
        "| 头 | QLast赢家 | 另两张里较高 | 最高点在赢家 | +1后赢家 | 倒序后赢家 | 栽入后原赢家 | 栽入后新候选 | 答案首格来源份额 | +1后来源份额 | 答案首格读query |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    seen = set()
    dump_top = []
    lines.append("QLast 上选出的头：")
    lines.append("")
    for i in order[:12]:
        item = pack(int(i))
        lines.append(row(item))
        dump_top.append(item)
        seen.add((item["layer"], item["head"]))
    lines += ["", "先前答案格看来源的 12 颗：", ""]
    for i in known_ids:
        item = pack(int(i))
        lines.append(row(item))
        dump_top.append(item)
    lines += [
        "",
        f"答案第一格上来源份额 ≥ 0.15、高于基线 0.05，并且颜色 +1 后至少掉 0.10 的头：{len(depend)}。",
        "",
        "| 头 | 原份额 | +1 | 倒序 | 掉幅 | QLast赢家 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    dump_dep = []
    for i in depend[:12]:
        item = pack(int(i))
        lines.append(
            f"| ({item['layer']},{item['head']}) | {fmt(item['psrc'])} | {fmt(item['psrc_shift'])} | "
            f"{fmt(item['psrc_rev'])} | {fmt((item['psrc'] or 0) - (item['psrc_shift'] or 0))} | {fmt(item['qlast_win'])} |"
        )
        dump_dep.append(item)
    # 组平均
    def group(ids, rows, key, cand):
        if len(ids) == 0:
            return None
        val = head_mean(rows, key, cand)
        return None if val is None else float(val[list(ids)].mean())

    lines += ["", "| 组 | QLast赢家原样 | +1 | 倒序 | 栽入后原赢家 | 栽入后新候选 | 答案首格来源 | +1后 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, ids in (("QLast专项", order), ("已知12", known_ids), ("来源份额依赖query", depend[:20])):
        lines.append(
            f"| {name} {len(ids)} | {fmt(group(ids, orig, 'qlast', 'win'))} | {fmt(group(ids, shift, 'qlast', 'win'))} | "
            f"{fmt(group(ids, rev, 'qlast', 'win'))} | {fmt(group(ids, plant, 'qlast', 'win'))} | "
            f"{fmt(group(ids, plant, 'qlast', 'plant'))} | {fmt(group(ids, orig, 'psrc0', 'raw'))} | "
            f"{fmt(group(ids, shift, 'psrc0', 'raw'))} |"
        )
    text = "\n".join(lines) + "\n"
    (TEMP / "query_select_ctrl_report.md").write_text(text, encoding="utf-8")
    (TEMP / "query_select_ctrl_results.json").write_text(json.dumps({
        "n": len(prepared),
        "n_rev": len(rev),
        "n_plant": len(plant),
        "n_qlast": int(len(order)),
        "n_depend": int(len(depend)),
        "base0": base0,
        "top": dump_top,
        "depend": dump_dep,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
