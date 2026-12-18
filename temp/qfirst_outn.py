#!/usr/bin/env python3
"""query 第一格是否看上一例答案的末格。

同一批 15 题，3/2/1 条示例。第一格还能看见本例候选，所以同时记它看第 K 格、
以及看「和 query 首数字相同、各例共同落点」的那一格。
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
TRACK = ((48, 3), (45, 8), (45, 14), (49, 9), (45, 33), (42, 51), (41, 14), (42, 52))


def shared_first(task, gold):
    from export_mtm_csv import split_canvas
    from query_index_chain import match_ids, pick_winner

    sets = []
    examples = list(task["train"]) + [dict(task["test"][0], output=gold)]
    for ex in examples:
        cands, query = split_canvas(ex["input"])
        name, _origin = pick_winner(cands, ex["output"])
        if cands is None or name is None or not query:
            return None
        first = int(query[0][0])
        grid = cands["ABC".index(name)]
        sets.append(set(match_ids(grid, first)))
    shared = set.intersection(*sets) if sets and all(sets) else set()
    if len(shared) != 1:
        return None
    return next(iter(shared))


def add_first(tokenizer, prompt, pos, f_index):
    from export_mtm_csv import _first_last_digit_tok, _query_output_char_spans, _section_starts, split_canvas
    from qlast_outn import cell_pack

    starts = _section_starts(prompt)
    test_at = starts.get("Test", -1)
    order = [i for i in (1, 2, 3) if starts.get(i, -1) not in (None, -1)]
    ends = order[1:] + ["Test"]
    ids = tokenizer.encode(prompt, add_special_tokens=False)

    def q_of(ex):
        _cands, query = split_canvas(ex["input"])
        return query

    # 调用方把 examples 放在 pos 之外。这里只补 token，例子从 prompt 段回读数字。
    for ex_no, end in zip(order, ends):
        b = test_at if end == "Test" else starts[end]
        qspan, _ospan = _query_output_char_spans(prompt[starts[ex_no] : b], starts[ex_no])
        if not qspan:
            return None
        first, _last = _first_last_digit_tok(tokenizer, prompt, qspan[0], qspan[1])
        if first is None:
            return None
        pos[f"Demo{ex_no}QFirst"] = int(first)
    qspan, _ospan = _query_output_char_spans(prompt[test_at:], test_at)
    if not qspan:
        return None
    first, _last = _first_last_digit_tok(tokenizer, prompt, qspan[0], qspan[1])
    if first is None:
        return None
    pos["QFirst"] = int(first)
    if f_index is None:
        return pos
    # F 格在 add_first 的调用方补，这里只负责 query 首 token。
    del ids, q_of, cell_pack
    return pos


def add_f(tokenizer, prompt, pos, examples, f_index):
    from export_mtm_csv import _section_starts, split_canvas
    from qlast_outn import cell_pack

    if f_index is None:
        return pos
    starts = _section_starts(prompt)
    test_at = starts["Test"]
    order = [i for i in (1, 2, 3) if starts.get(i, -1) not in (None, -1)]
    ends = order[1:] + ["Test"]
    bounds = {}
    for i, end in zip(order, ends):
        bounds[i] = (starts[i], test_at if end == "Test" else starts[end])
    train = examples[:-1]
    for ex_i, ex in enumerate(train):
        ex_no = ex_i + 1
        a, b = bounds[ex_no]
        cands, _query = split_canvas(ex["input"])
        packed = cell_pack(tokenizer, prompt, a, prompt[a:b], cands, ex["output"], f_index)
        if packed is None:
            return None
        pos[f"D{ex_no}F"] = packed["k"]
        pos[f"D{ex_no}FOther"] = packed["other"]
        pos[f"D{ex_no}FLoser"] = packed["loser"]
    cands, _query = split_canvas(examples[-1]["input"])
    packed = cell_pack(tokenizer, prompt, test_at, prompt[test_at:], cands, examples[-1]["output"], f_index)
    if packed is None:
        return None
    pos["WinF"] = packed["k"]
    pos["WinFOther"] = packed["other"]
    pos["WinFLoser"] = packed["loser"]
    return pos


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs, split_canvas
    from qlast_outn import build_shot, shared_k, shift_pos
    from run_followup import free_cuda, gpu_mem, log, now_str

    log(f"qfirst_outn start gpu={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("QLAST_GPU", "4")
    from run_scat_targeted_attr import load_model

    early = json.loads((TEMP / "query_index_early_results.json").read_text())
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    n_total = n_layers * n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

    prepared = []
    n_with_f = 0
    for tid in early["task_ids"]:
        task = json.loads(json.dumps(challenges[tid]))
        gold = [[int(v) for v in row] for row in solutions[tid][0]]
        k = shared_k(task, gold)
        f_index = shared_first(task, gold)
        if k is None:
            log(f"skip {tid}: K")
            continue
        shots = {}
        ok = True
        for shot in ("3", "2", "1"):
            built = build_shot(task, gold, shot, k, tokenizer, ck)
            if built is None:
                log(f"skip {tid}: shot {shot}")
                ok = False
                break
            prompt, pos, _sites = built
            made_examples = list((json.loads(json.dumps(task)) if False else None) or [])
            # 重建该 shot 的例子，供首格核对。build_shot 已经把 output 放进 prompt。
            from run_followup import make_two_shot_task
            from run_oneshot import make_one_shot_task

            maker = {"3": lambda t: t, "2": make_two_shot_task, "1": make_one_shot_task}[shot]
            made = maker(json.loads(json.dumps(task)))
            made["test"] = [dict(made["test"][0])]
            made["test"][0]["output"] = gold
            examples = list(made["train"]) + [made["test"][0]]
            pos = add_first(tokenizer, prompt, pos, f_index)
            if pos is None:
                ok = False
                break
            pos = add_f(tokenizer, prompt, pos, examples, f_index)
            if pos is None:
                ok = False
                break
            ids = tokenizer.encode(prompt, add_special_tokens=False)

            def qfirst_digit(ex):
                _c, query = split_canvas(ex["input"])
                return str(int(query[0][0]))

            if tokenizer.decode([ids[pos["QFirst"]]]).strip() != qfirst_digit(examples[-1]):
                log(f"skip {tid}: QFirst text")
                ok = False
                break
            if pos["QFirst"] >= pos["QLast"] or not (pos["WinK"] < pos["QFirst"]):
                log(f"skip {tid}: QFirst place {pos['QFirst']} QLast {pos['QLast']} WinK {pos['WinK']}")
                ok = False
                break
            if f_index is not None and tokenizer.decode([ids[pos["WinF"]]]).strip() != qfirst_digit(examples[-1]):
                log(f"skip {tid}: WinF text")
                ok = False
                break
            chain = {
                "3": ("Demo1OutN", "Demo2QFirst", "Demo2OutN", "Demo3QFirst", "DemoOutN", "QFirst"),
                "2": ("Demo1OutN", "Demo2QFirst", "DemoOutN", "QFirst"),
                "1": ("Demo1QFirst", "DemoOutN", "QFirst"),
            }[shot]
            seq = [pos[key] for key in chain]
            if seq != sorted(seq) or len(set(seq)) != len(seq):
                log(f"skip {tid}: shot {shot} order {list(zip(chain, seq))}")
                ok = False
                break
            shots[shot] = (prompt, pos)
        if not ok:
            continue
        if f_index is not None:
            n_with_f += 1
        prepared.append({"task_id": tid, "k": k + 1, "f": None if f_index is None else f_index + 1, "shots": shots})
        log(f"keep {len(prepared)} {tid} K={k+1} F={prepared[-1]['f']}")
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")
    log(f"kept {len(prepared)} with F {n_with_f}")

    plan = {
        ("3", "示例1"): ("Demo1QFirst", None, None, "D1K", "D1Other", "D1Loser", "D1F", "D1FOther", "D1FLoser", ()),
        ("3", "示例2"): ("Demo2QFirst", "Demo1OutN", "Demo1Out1", "D2K", "D2Other", "D2Loser", "D2F", "D2FOther", "D2FLoser", ("Demo1QFirst",)),
        ("3", "示例3"): ("Demo3QFirst", "Demo2OutN", "Demo2Out1", "D3K", "D3Other", "D3Loser", "D3F", "D3FOther", "D3FLoser", ("Demo2QFirst", "Demo1QFirst")),
        ("3", "测试"): ("QFirst", "DemoOutN", "DemoOut1", "WinK", "WinOther", "LoserK", "WinF", "WinFOther", "WinFLoser", ("Demo3QFirst", "Demo2QFirst", "Demo1QFirst")),
        ("2", "示例1"): ("Demo1QFirst", None, None, "D1K", "D1Other", "D1Loser", "D1F", "D1FOther", "D1FLoser", ()),
        ("2", "示例2"): ("Demo2QFirst", "Demo1OutN", "Demo1Out1", "D2K", "D2Other", "D2Loser", "D2F", "D2FOther", "D2FLoser", ("Demo1QFirst",)),
        ("2", "测试"): ("QFirst", "DemoOutN", "DemoOut1", "WinK", "WinOther", "LoserK", "WinF", "WinFOther", "WinFLoser", ("Demo2QFirst", "Demo1QFirst")),
        ("1", "示例1"): ("Demo1QFirst", None, None, "D1K", "D1Other", "D1Loser", "D1F", "D1FOther", "D1FLoser", ()),
        ("1", "测试"): ("QFirst", "DemoOutN", "DemoOut1", "WinK", "WinOther", "LoserK", "WinF", "WinFOther", "WinFLoser", ("Demo1QFirst",)),
    }
    keys_of = {}
    for slot, spec in plan.items():
        q, out, out1, kkey, other, loser, fkey, fother, floser, prevs = spec
        bag = {q, kkey, other, loser, "Self", *prevs}
        for key in (out, out1, fkey, fother, floser):
            if key:
                bag.add(key)
        keys_of[slot] = bag
    acc = {slot: {key: np.zeros(n_total) for key in keys} for slot, keys in keys_of.items()}
    hit = {slot: {key: np.zeros(n_total) for key in keys} for slot, keys in keys_of.items()}
    cnt = {slot: {key: np.zeros(n_total, dtype=np.int32) for key in keys} for slot, keys in keys_of.items()}

    for si, sample in enumerate(prepared):
        for shot, (prompt, pos0) in sample["shots"].items():
            n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
            tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
            seq_len = int(tokens.shape[1])
            shift = 1 if seq_len == n_encode + 1 else 0
            pos = shift_pos(pos0, shift, seq_len)

            def keep(layer, pos=pos, shot=shot):
                def hook_fn(pattern, hook):
                    pat = pattern[0] if pattern.dim() == 4 else pattern
                    sl = slice(layer * n_heads, (layer + 1) * n_heads)
                    for title, spec in ((t, s) for (sh, t), s in plan.items() if sh == shot):
                        qname, out, out1, kkey, other, loser, fkey, fother, floser, prevs = spec
                        q = pos.get(qname)
                        if not isinstance(q, int):
                            continue
                        rowp = pat[:, q, :]
                        argmax = rowp.argmax(dim=-1)
                        slot = (shot, title)
                        scalars = [("Self", q)]
                        for key in (kkey, out, out1, fkey, *prevs):
                            if key and isinstance(pos.get(key), int):
                                scalars.append((key, pos[key]))
                        for key, src in scalars:
                            if src > q or key not in acc[slot]:
                                continue
                            acc[slot][key][sl] += rowp[:, src].detach().float().cpu().numpy()
                            hit[slot][key][sl] += (argmax == src).detach().float().cpu().numpy()
                            cnt[slot][key][sl] += 1
                        for key in (other, loser, fother, floser):
                            if not key or key not in acc[slot]:
                                continue
                            srcs = [s for s in pos.get(key, []) if isinstance(s, int) and s <= q]
                            if not srcs:
                                continue
                            vals = rowp[:, srcs]
                            best_i = vals.argmax(dim=-1)
                            best = vals[torch.arange(vals.shape[0], device=vals.device), best_i]
                            acc[slot][key][sl] += best.detach().float().cpu().numpy()
                            picked = torch.tensor(srcs, device=argmax.device)[best_i]
                            hit[slot][key][sl] += (argmax == picked).detach().float().cpu().numpy()
                            cnt[slot][key][sl] += 1
                    return pattern

                return hook_fn

            with torch.no_grad():
                model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
            del tokens
            torch.cuda.empty_cache()
        log(f"scan {si+1}/{len(prepared)} {sample['task_id']}")
        if si % 4 == 3:
            free_cuda()

    def score_of(slot, key):
        out = np.full(n_total, np.nan)
        rate = np.full(n_total, np.nan)
        if key not in cnt[slot]:
            return out, rate
        used = cnt[slot][key] > 0
        out[used] = acc[slot][key][used] / cnt[slot][key][used]
        rate[used] = hit[slot][key][used] / cnt[slot][key][used]
        return out, rate

    def head_at(i):
        return (int(i) // n_heads, int(i) % n_heads)

    def best_of(score, rate):
        i = int(np.nan_to_num(score, nan=-1).argmax())
        L, H = head_at(i)
        return {"layer": L, "head": H, "score": float(score[i]), "argmax_rate": float(rate[i]), "n_ge": int(np.nansum(score >= STRONG))}

    def specialist(score, rate, rivals_scores):
        mask = np.isfinite(score) & (score >= STRONG)
        for rival in rivals_scores:
            mask &= np.nan_to_num(score, nan=-1) > np.nan_to_num(rival, nan=-1)
        ids = np.flatnonzero(mask)
        ids = ids[np.argsort(-score[ids])] if len(ids) else ids
        heads = []
        for i in ids[:12]:
            L, H = head_at(i)
            heads.append({"layer": L, "head": H, "score": float(score[i]), "argmax_rate": float(rate[i])})
        return heads

    rows = []
    stored = {}
    for slot, spec in plan.items():
        _q, out, out1, kkey, other, loser, fkey, fother, floser, prevs = spec
        k_s, k_r = score_of(slot, kkey)
        k_rivals = [score_of(slot, key)[0] for key in (other, loser, "Self")]
        k_heads = specialist(k_s, k_r, k_rivals)
        item = {
            "k_n": len(k_heads) if False else int(np.nansum(
                (k_s >= STRONG)
                & np.logical_and.reduce([np.nan_to_num(k_s, nan=-1) > np.nan_to_num(r, nan=-1) for r in k_rivals])
            )),
            "k_best": best_of(k_s, k_r),
            "k_heads": k_heads,
        }
        if out:
            o_s, o_r = score_of(slot, out)
            rival_keys = [out1, kkey, other, loser, "Self", *prevs]
            o_rivals = [score_of(slot, key)[0] for key in rival_keys if key in acc[slot]]
            o_heads = specialist(o_s, o_r, o_rivals)
            item["out_n"] = int(np.nansum(
                (o_s >= STRONG)
                & np.logical_and.reduce([np.nan_to_num(o_s, nan=-1) > np.nan_to_num(r, nan=-1) for r in o_rivals])
            ))
            item["out_best"] = best_of(o_s, o_r)
            item["out_heads"] = o_heads
            item["out1_best"] = best_of(*score_of(slot, out1))
            item["out_score"] = o_s
            item["out_rate"] = o_r
        if fkey in acc[slot]:
            f_s, f_r = score_of(slot, fkey)
            f_rivals = [score_of(slot, key)[0] for key in (fother, floser, "Self") if key in acc[slot]]
            item["f_n"] = int(np.nansum(
                (f_s >= STRONG)
                & np.logical_and.reduce([np.nan_to_num(f_s, nan=-1) > np.nan_to_num(r, nan=-1) for r in f_rivals])
            ))
            item["f_best"] = best_of(f_s, f_r)
            item["f_heads"] = specialist(f_s, f_r, f_rivals)
            item["f_score"] = f_s
            item["f_rate"] = f_r
        item["k_score"] = k_s
        item["k_rate"] = k_r
        stored[slot] = item
        log(
            f"shot {slot[0]} {slot[1]} K={item['k_n']} bestK=({item['k_best']['layer']},{item['k_best']['head']}) {item['k_best']['score']:.3f}"
            + (f" OutN={item['out_n']} best={item['out_best']['score']:.3f}" if "out_n" in item else "")
            + (f" F={item['f_n']} bestF={item['f_best']['score']:.3f}" if "f_n" in item else "")
        )
        rows.append((slot, item))

    def lookup(slot, kind, layer, head):
        key = {"out": "out_score", "k": "k_score", "f": "f_score"}[kind]
        rate_key = {"out": "out_rate", "k": "k_rate", "f": "f_rate"}[kind]
        if key not in stored[slot]:
            return None
        i = layer * n_heads + head
        return float(stored[slot][key][i]), float(stored[slot][rate_key][i])

    lines = [
        "# query 第一格看上一例答案末格",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{len(prepared)} 条。其中 {n_with_f} 条的 query 首数字在赢家里有唯一的共同落点，记为 F。",
        "- 答案末格专项：≥ 0.15，且高于同一条答案的首位、本例第 K 格、赢家里其他格、输家第 K 格、更早的 query 第一格，以及自身。",
        "- 第 K 格、F 格：≥ 0.15，且高于本例赢家里其他格、另外两张候选的同一格，以及自身。",
        "",
        "| 示例数 | 位置 | 末格专项 | 末格最高 | 答案首位最高 | 第 K 格专项 | 第 K 格最高 | F 专项 | F 最高 |",
        "|---|---|---:|---|---|---:|---|---:|---|",
    ]

    def fmt(best):
        if not best:
            return "—"
        return f"({best['layer']},{best['head']}) {best['score']:.3f}/{best['argmax_rate']:.2f}"

    for (shot, title), item in rows:
        lines.append(
            f"| {shot} | {title} | {item.get('out_n', '—')} | {fmt(item.get('out_best'))} | {fmt(item.get('out1_best'))} | "
            f"{item['k_n']} | {fmt(item['k_best'])} | {item.get('f_n', '—')} | {fmt(item.get('f_best'))} |"
        )
    lines += [
        "",
        "几颗已知头在测试 query 第一格上的分数。末格是上一例答案末格，K 是 query 末位的共同编号，F 是 query 首位的共同编号。",
        "",
        "| 头 | 3条末格 | 2条末格 | 1条末格 | 3条K | 2条K | 1条K | 3条F | 1条F |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for layer, head in TRACK:
        cells = []
        for shot in "321":
            got = lookup((shot, "测试"), "out", layer, head)
            cells.append("—" if got is None else f"{got[0]:.3f}/{got[1]:.2f}")
        for shot in "321":
            got = lookup((shot, "测试"), "k", layer, head)
            cells.append("—" if got is None else f"{got[0]:.3f}/{got[1]:.2f}")
        for shot in ("3", "1"):
            got = lookup((shot, "测试"), "f", layer, head)
            cells.append("—" if got is None else f"{got[0]:.3f}/{got[1]:.2f}")
        lines.append(f"| ({layer},{head}) | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (TEMP / "qfirst_outn_report.md").write_text(text, encoding="utf-8")
    # 分数向量不写入 json
    dump = []
    for (shot, title), item in rows:
        dump.append(
            {
                "shot": shot,
                "title": title,
                "out_n": item.get("out_n"),
                "out_best": item.get("out_best"),
                "out1_best": item.get("out1_best"),
                "out_heads": item.get("out_heads"),
                "k_n": item["k_n"],
                "k_best": item["k_best"],
                "k_heads": item["k_heads"],
                "f_n": item.get("f_n"),
                "f_best": item.get("f_best"),
                "f_heads": item.get("f_heads"),
            }
        )
    (TEMP / "qfirst_outn_results.json").write_text(
        json.dumps({"n": len(prepared), "n_with_f": n_with_f, "rows": dump}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
