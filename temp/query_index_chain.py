#!/usr/bin/env python3
"""探索 query 九宫格编号的注意力链。

编号 1..9 按行优先，从左到右、从上到下。
K 是各示例里，query 末格数字在赢家 3×3 中共同落点；没有唯一共同落点时用测试赢家里最后一个同数字格。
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

QUERIES = ("QLast", "Final", "DemoQLast", "WinK")
# WinOther / D3Other / LoserK 是若干格子里注意力最高的一格，按样本取最大再平均。
SCALAR = ("WinK", "D3K", "D2K", "D1K", "DemoQLast", "Demo2QLast", "Demo1QLast", "Copy", "DemoOut1", "DemoOutN")
LISTS = ("WinOther", "D3Other", "LoserK")


def match_ids(grid, last: int) -> list[int]:
    return [r * 3 + c for r, row in enumerate(grid) for c, val in enumerate(row) if int(val) == last]


def pick_winner(cands, gold):
    from export_mtm_csv import find_output_subgrid

    for name, cand in zip("ABC", cands):
        hits = find_output_subgrid(cand, gold)
        if len(hits) == 1:
            return name, hits[0]
    for name, cand in zip("ABC", cands):
        hits = find_output_subgrid(cand, gold)
        if hits:
            return name, hits[0]
    return None, None


def cell_tok(tokenizer, prompt, abs0, section, name, index):
    from export_mtm_csv import _cand_cell_tok

    row, col = divmod(index, 3)
    return _cand_cell_tok(tokenizer, prompt, abs0, section, name, row, col)


def nine(tokenizer, prompt, abs0, section, name):
    out = []
    for index in range(9):
        tok = cell_tok(tokenizer, prompt, abs0, section, name, index)
        if tok is None:
            return None
        out.append(int(tok))
    return out


def main():
    import numpy as np
    import torch

    from export_mtm_csv import _section_starts, locate_attribution_spans, split_canvas
    from run_followup import apply_bos_shift, free_cuda, gpu_mem, log, now_str

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    from run_scat_targeted_attr import load_model

    log("query_index_chain start")
    meta = json.loads((TEMP / "scan_relations_results.json").read_text())
    task_ids = meta["task_ids"]
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())

    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    n_heads_total = model.cfg.n_layers * model.cfg.n_heads
    log(f"layers={model.cfg.n_layers} heads={model.cfg.n_heads} samples={len(task_ids)} {gpu_mem()}")

    samples = []
    for tid in task_ids:
        task = json.loads(json.dumps(challenges[tid]))
        gold = [[int(v) for v in row] for row in solutions[tid][0]]
        task["test"][0]["output"] = gold
        from run_followup import build_prompt
        from export_mtm_csv import chat_kwargs

        prompt = build_prompt(task, tokenizer, chat_kwargs(tokenizer))
        spans = dict(locate_attribution_spans(prompt, task, tokenizer))
        starts = _section_starts(prompt)
        test_at = starts.get("Test", -1)
        bounds = {
            1: (starts.get(1, -1), starts.get(2, test_at)),
            2: (starts.get(2, -1), starts.get(3, test_at)),
            3: (starts.get(3, -1), test_at),
        }
        examples = []
        ok = True
        for ex_i, ex in enumerate(task["train"]):
            cands, query = split_canvas(ex["input"])
            name, _origin = pick_winner(cands, ex["output"])
            a, b = bounds[ex_i + 1]
            if cands is None or name is None or query is None or a < 0 or b <= a:
                ok = False
                break
            section = prompt[a:b]
            cells = nine(tokenizer, prompt, a, section, name)
            if cells is None:
                ok = False
                break
            last = int(query[-1][-1])
            examples.append(
                {
                    "name": name,
                    "cands": cands,
                    "cells": cells,
                    "section": section,
                    "abs0": a,
                    "matches": match_ids(cands["ABC".index(name)], last),
                }
            )
        cands, query = split_canvas(task["test"][0]["input"])
        name, _origin = pick_winner(cands, gold)
        if not ok or cands is None or name is None or query is None or test_at < 0:
            log(f"skip {tid}: parse")
            continue
        test_sec = prompt[test_at:]
        test_cells = nine(tokenizer, prompt, test_at, test_sec, name)
        if test_cells is None:
            log(f"skip {tid}: test cells")
            continue
        last = int(query[-1][-1])
        test_matches = match_ids(cands["ABC".index(name)], last)
        sets = [set(ex["matches"]) for ex in examples] + [set(test_matches)]
        shared = set.intersection(*sets) if all(sets) else set()
        if len(shared) == 1:
            k = next(iter(shared))
            shared_flag = True
        elif test_matches:
            k = test_matches[-1]
            shared_flag = False
        else:
            log(f"skip {tid}: no K")
            continue
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        seq_len = int(tokens.shape[1])
        pos = apply_bos_shift(spans, n_encode, seq_len)
        shift = 1 if seq_len == n_encode + 1 else 0

        def sh(tok):
            return int(tok) + shift

        pos["WinK"] = sh(test_cells[k])
        pos["WinOther"] = [sh(tok) for i, tok in enumerate(test_cells) if i != k]
        losers = []
        for cand_name, cand in zip("ABC", cands):
            if cand_name == name:
                continue
            tok = cell_tok(tokenizer, prompt, test_at, test_sec, cand_name, k)
            if tok is not None:
                losers.append(sh(tok))
        pos["LoserK"] = losers
        for label, ex in zip(("D1K", "D2K", "D3K"), examples):
            pos[label] = sh(ex["cells"][k])
        d3 = examples[2]
        pos["D3Other"] = [sh(tok) for i, tok in enumerate(d3["cells"]) if i != k]
        pos["Final"] = seq_len - 1
        got = tokenizer.decode([int(tokens[0, pos["WinK"]].item())]).strip()
        if got != str(int(cands["ABC".index(name)][k // 3][k % 3])):
            log(f"skip {tid}: WinK tok {got!r}")
            del tokens
            continue
        if "QLast" not in pos or "DemoQLast" not in pos:
            log(f"skip {tid}: QLast missing")
            del tokens
            continue
        samples.append(
            {
                "task_id": tid,
                "tokens": tokens,
                "pos": {key: pos.get(key) for key in (*SCALAR, *LISTS, *QUERIES)},
                "k": k + 1,
                "shared": shared_flag,
                "winner": name,
            }
        )
        log(f"keep {tid} K={k+1} shared={shared_flag} winner={name}")

    log(f"kept {len(samples)} shared {sum(s['shared'] for s in samples)} {gpu_mem()}")
    if len(samples) < 8:
        raise SystemExit("too few samples")

    acc = {q: {k: np.zeros(n_heads_total, dtype=np.float64) for k in (*SCALAR, *LISTS, "Self")} for q in QUERIES}
    hit = {q: {k: np.zeros(n_heads_total, dtype=np.float64) for k in (*SCALAR, *LISTS, "Self")} for q in QUERIES}
    cnt = {q: {k: np.zeros(n_heads_total, dtype=np.int32) for k in (*SCALAR, *LISTS, "Self")} for q in QUERIES}
    hit9 = {q: np.zeros(n_heads_total, dtype=np.float64) for q in QUERIES}
    cnt9 = {q: np.zeros(n_heads_total, dtype=np.int32) for q in QUERIES}

    for si, sample in enumerate(samples):
        log(f"scan {si+1}/{len(samples)} {sample['task_id']}")
        tokens = sample["tokens"]
        pos = sample["pos"]
        for layer in range(model.cfg.n_layers):
            name = f"blocks.{layer}.attn.hook_pattern"
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens, names_filter=[name])
            pat = cache[name]
            if pat.dim() == 4:
                pat = pat[0]
            sl = slice(layer * model.cfg.n_heads, (layer + 1) * model.cfg.n_heads)
            for qname in QUERIES:
                q = pos.get(qname)
                if not isinstance(q, int):
                    continue
                row = pat[:, q, :]
                argmax = row.argmax(dim=-1)
                nine_src = []
                if isinstance(pos.get("WinK"), int):
                    nine_src.append(pos["WinK"])
                nine_src.extend(s for s in pos.get("WinOther") or [] if s <= q)
                if nine_src:
                    vals = row[:, nine_src]
                    choice = vals.argmax(dim=-1)
                    # 九格里的最高点是否是 WinK。WinK 放在 nine_src[0]。
                    on_k = choice == 0
                    hit9[qname][sl] += on_k.detach().float().cpu().numpy()
                    cnt9[qname][sl] += 1
                for key in SCALAR:
                    src = pos.get(key)
                    if not isinstance(src, int) or src > q:
                        continue
                    acc[qname][key][sl] += row[:, src].detach().float().cpu().numpy()
                    hit[qname][key][sl] += (argmax == src).detach().float().cpu().numpy()
                    cnt[qname][key][sl] += 1
                src = q
                acc[qname]["Self"][sl] += row[:, src].detach().float().cpu().numpy()
                hit[qname]["Self"][sl] += (argmax == src).detach().float().cpu().numpy()
                cnt[qname]["Self"][sl] += 1
                for key in LISTS:
                    srcs = [s for s in (pos.get(key) or []) if s <= q]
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

    def pack(qname, key):
        used = cnt[qname][key] > 0
        if not used.any():
            return None
        means = acc[qname][key][used] / cnt[qname][key][used]
        rates = hit[qname][key][used] / cnt[qname][key][used]
        order = np.argsort(-means)
        heads = []
        idxs = np.flatnonzero(used)
        for j in order[:12]:
            i = int(idxs[j])
            heads.append(
                {
                    "layer": i // model.cfg.n_heads,
                    "head": i % model.cfg.n_heads,
                    "score": float(means[j]),
                    "argmax": float(rates[j]),
                }
            )
        ge_mask = means >= 0.15
        ge = int(ge_mask.sum())
        return {
            "mean": float(means.mean()),
            "strong_mean": float(means[ge_mask].mean()) if ge else 0.0,
            "strong_argmax": float(rates[ge_mask].mean()) if ge else 0.0,
            "n_ge_015": ge,
            "best": heads[0],
            "top": heads,
        }

    summary = {}
    for qname in QUERIES:
        summary[qname] = {}
        for key in (*SCALAR, *LISTS, "Self"):
            item = pack(qname, key)
            if item:
                summary[qname][key] = item
        if cnt9[qname].any():
            summary[qname]["among9"] = float(
                (hit9[qname][cnt9[qname] > 0] / cnt9[qname][cnt9[qname] > 0]).mean()
            )

    # 专看 QLast→WinK 压过对照的头
    rivals = ("WinOther", "LoserK", "D3K", "D3Other", "D2K", "D1K", "DemoQLast", "Demo2QLast", "Demo1QLast", "Copy", "DemoOut1", "Self")
    specialists = []
    used = cnt["QLast"]["WinK"] > 0
    for i in np.flatnonzero(used):
        score = float(acc["QLast"]["WinK"][i] / cnt["QLast"]["WinK"][i])
        rate = float(hit["QLast"]["WinK"][i] / cnt["QLast"]["WinK"][i])
        other = {}
        for key in rivals:
            if cnt["QLast"][key][i] == 0:
                continue
            other[key] = float(acc["QLast"][key][i] / cnt["QLast"][key][i])
        rival = max(other, key=other.get) if other else ""
        rival_score = other.get(rival, 1.0)
        if score >= 0.15 and score > rival_score:
            specialists.append(
                {
                    "layer": int(i // model.cfg.n_heads),
                    "head": int(i % model.cfg.n_heads),
                    "score": score,
                    "argmax": rate,
                    "rival": rival,
                    "rival_score": rival_score,
                }
            )
    specialists.sort(key=lambda r: r["score"], reverse=True)

    out = {
        "time": now_str(),
        "n": len(samples),
        "n_shared": sum(s["shared"] for s in samples),
        "k_hist": {},
        "task_ids": [s["task_id"] for s in samples],
        "ks": [{"task_id": s["task_id"], "k": s["k"], "shared": s["shared"], "winner": s["winner"]} for s in samples],
        "summary": summary,
        "qlast_wink_specialists": specialists,
    }
    from collections import Counter

    out["k_hist"] = dict(Counter(s["k"] for s in samples))
    (TEMP / "query_index_chain_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    def line(qname, key):
        item = summary.get(qname, {}).get(key)
        if not item:
            return f"| {qname} → {key} | — | — | — |"
        best = item["best"]
        return (
            f"| {qname} → {key} | {item['n_ge_015']} | {item['strong_mean']:.3f} / {item['strong_argmax']:.2f} | "
            f"({best['layer']},{best['head']}) {best['score']:.3f} / {best['argmax']:.2f} |"
        )

    lines = [
        "# query 编号的注意力链",
        "",
        f"- 时间：{out['time']}",
        f"- 样本：{out['n']} 条，其中 {out['n_shared']} 条的编号 K 在全部示例和测试里相同。",
        "- 编号 1 到 9，从左到右、从上到下。WinK 是测试赢家的第 K 格。D1K/D2K/D3K 是前三条示例赢家的同一格。",
        "- LoserK 是另外两张候选的第 K 格里注意力较高的一格。WinOther / D3Other 是同一张赢家里除 K 以外最高的一格。",
        "- 分数是 Pattern Score。斜杠后是全行最高点落在该格的比例。",
        "- 「≥0.15」是分数不低于 0.15 的头数。中间一列只平均这些头。最右列是这一关系上最强的一颗头。",
        "",
        "| 关系 | ≥0.15 | 这些头的平均 | 最强头 |",
        "|---|---:|---:|---|",
    ]
    for qname, key in (
        ("Final", "QLast"),
        ("Final", "Copy"),
        ("Final", "WinK"),
        ("Final", "DemoOut1"),
        ("QLast", "WinK"),
        ("QLast", "WinOther"),
        ("QLast", "LoserK"),
        ("QLast", "D3K"),
        ("QLast", "D2K"),
        ("QLast", "D1K"),
        ("QLast", "D3Other"),
        ("QLast", "DemoQLast"),
        ("QLast", "Demo2QLast"),
        ("QLast", "Demo1QLast"),
        ("QLast", "Copy"),
        ("QLast", "DemoOut1"),
        ("DemoQLast", "D3K"),
        ("DemoQLast", "D3Other"),
        ("DemoQLast", "Demo2QLast"),
        ("DemoQLast", "Demo1QLast"),
        ("WinK", "D3K"),
        ("WinK", "D3Other"),
        ("WinK", "D2K"),
        ("WinK", "D1K"),
        ("WinK", "DemoQLast"),
    ):
        lines.append(line(qname, key))
    lines += [
        "",
        f"- 在测试赢家的 9 格里，最高点落在 K 上的比例（对全体头平均）："
        + ", ".join(f"{q} {summary[q].get('among9', float('nan')):.2f}" for q in QUERIES if "among9" in summary.get(q, {})),
        f"- QLast→WinK 不低于 0.15 且高于对照：{len(specialists)} 颗。",
        "",
        "| 头 | QLast→WinK | 最高点 | 最强对照 |",
        "|---|---:|---:|---|",
    ]
    for r in specialists[:20]:
        lines.append(
            f"| ({r['layer']},{r['head']}) | {r['score']:.3f} | {r['argmax']:.2f} | {r['rival']} {r['rival_score']:.3f} |"
        )
    text = "\n".join(lines) + "\n"
    (TEMP / "query_index_chain_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
