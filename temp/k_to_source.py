#!/usr/bin/env python3
"""验证：下一例的第 K 格是否看上一例答案的来源格。

来源格 = 答案子块在赢家里占据的格子。第 K 格几乎不在这块里。
对照：上一例第 K 格、答案末位 token、来源块以外的赢家格，以及本例其他格看同一块来源。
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


def source_of(cands, output):
    from export_mtm_csv import find_output_subgrid
    from query_index_chain import pick_winner

    name, origin = pick_winner(cands, output)
    if name is None:
        return None
    grid = cands["ABC".index(name)]
    hits = find_output_subgrid(grid, output)
    gh, gw = len(output), len(output[0])
    r0, c0 = origin
    src = [(r0 + a) * 3 + (c0 + b) for a in range(gh) for b in range(gw)]
    if any(i < 0 or i > 8 for i in src):
        return None
    return name, src, len(hits) == 1


def add_sources(tokenizer, prompt, pos, examples):
    from export_mtm_csv import _section_starts, split_canvas
    from query_index_chain import cell_tok, nine

    starts = _section_starts(prompt)
    test_at = starts["Test"]
    order = [i for i in (1, 2, 3) if starts.get(i, -1) not in (None, -1)]
    ends = order[1:] + ["Test"]
    bounds = {i: (starts[i], test_at if end == "Test" else starts[end]) for i, end in zip(order, ends)}
    ids = tokenizer.encode(prompt, add_special_tokens=False)

    def place(ex_no, abs0, section, ex, prefix):
        cands, _query = split_canvas(ex["input"])
        found = source_of(cands, ex["output"])
        if found is None:
            return False
        name, src, _unique = found
        cells = nine(tokenizer, prompt, abs0, section, name)
        if cells is None:
            return False
        pos[f"{prefix}Src"] = [int(cells[i]) for i in src]
        pos[f"{prefix}Src0"] = int(cells[src[0]])
        pos[f"{prefix}SrcN"] = int(cells[src[-1]])
        pos[f"{prefix}Non"] = [int(cells[i]) for i in range(9) if i not in src]
        last = str(int([v for row in ex["output"] for v in row][-1]))
        first = str(int(ex["output"][0][0]))
        if tokenizer.decode([ids[pos[f"{prefix}SrcN"]]]).strip() != last:
            return False
        if tokenizer.decode([ids[pos[f"{prefix}Src0"]]]).strip() != first:
            return False
        return True

    for ex_i, ex in enumerate(examples[:-1]):
        ex_no = ex_i + 1
        a, b = bounds[ex_no]
        if not place(ex_no, a, prompt[a:b], ex, f"D{ex_no}"):
            return None
    if not place(None, test_at, prompt[test_at:], examples[-1], "Win"):
        return None
    return pos


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from qlast_outn import build_shot, shared_k, shift_pos
    from run_followup import free_cuda, gpu_mem, log, now_str
    from run_oneshot import make_one_shot_task
    from run_followup import make_two_shot_task

    log("k_to_source start")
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

    # 只做 3 条示例。query 位置是第 K 格，key 是上一例来源格。
    edges = (
        ("示例2", "D2K", "D2Other", "D1"),
        ("示例3", "D3K", "D3Other", "D2"),
        ("测试", "WinK", "WinOther", "D3"),
    )
    prepared = []
    for tid in early["task_ids"]:
        task = json.loads(json.dumps(challenges[tid]))
        gold = [[int(v) for v in row] for row in solutions[tid][0]]
        k = shared_k(task, gold)
        if k is None:
            continue
        built = build_shot(task, gold, "3", k, tokenizer, ck)
        if built is None:
            log(f"skip {tid}: prompt")
            continue
        prompt, pos, _sites = built
        made = json.loads(json.dumps(task))
        made["test"] = [dict(made["test"][0])]
        made["test"][0]["output"] = gold
        examples = list(made["train"]) + [made["test"][0]]
        pos = add_sources(tokenizer, prompt, pos, examples)
        if pos is None:
            log(f"skip {tid}: source")
            continue
        # 来源格在上一例，第 K 格在下一例，必须看得见。
        ok = True
        for _title, qkey, _other, prev in edges:
            src = pos[f"{prev}Src"]
            if max(src) >= pos[qkey] or pos[f"{prev}K"] >= pos[qkey]:
                ok = False
        if not ok:
            log(f"skip {tid}: order")
            continue
        prepared.append({"task_id": tid, "prompt": prompt, "pos": pos, "k": k + 1})
        log(f"keep {len(prepared)} {tid}")
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    keys = ["Src", "Src0", "SrcN", "PrevK", "OutN", "Non", "Self", "OtherSrc"]
    acc = {title: {key: np.zeros(n_total) for key in keys} for title, *_ in edges}
    hit = {title: {key: np.zeros(n_total) for key in keys} for title, *_ in edges}
    cnt = {title: {key: np.zeros(n_total, dtype=np.int32) for key in keys} for title, *_ in edges}
    # 答案末格看自己来源，另记一条。
    for extra in ("E1", "E2", "E3"):
        acc[extra] = {key: np.zeros(n_total) for key in ("Src", "Non", "Self", "K")}
        hit[extra] = {key: np.zeros(n_total) for key in ("Src", "Non", "Self", "K")}
        cnt[extra] = {key: np.zeros(n_total, dtype=np.int32) for key in ("Src", "Non", "Self", "K")}

    def add_pair(store, title, key, rowp, argmax, q, srcs, sl):
        srcs = [s for s in srcs if isinstance(s, int) and s <= q]
        if not srcs:
            return
        vals = rowp[:, srcs]
        best_i = vals.argmax(dim=-1)
        best = vals[torch.arange(vals.shape[0], device=vals.device), best_i]
        picked = torch.tensor(srcs, device=argmax.device)[best_i]
        store_acc, store_hit, store_cnt = store
        store_acc[title][key][sl] += best.detach().float().cpu().numpy()
        store_hit[title][key][sl] += (argmax == picked).detach().float().cpu().numpy()
        store_cnt[title][key][sl] += 1

    for si, sample in enumerate(prepared):
        prompt, pos0 = sample["prompt"], sample["pos"]
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        seq_len = int(tokens.shape[1])
        shift = 1 if seq_len == n_encode + 1 else 0
        pos = shift_pos(pos0, shift, seq_len)

        def keep(layer, pos=pos):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                sl = slice(layer * n_heads, (layer + 1) * n_heads)
                bundle = (acc, hit, cnt)
                for title, qkey, other_key, prev in edges:
                    q = pos[qkey]
                    rowp = pat[:, q, :]
                    argmax = rowp.argmax(dim=-1)
                    out_key = "DemoOutN" if prev == "D3" else f"{prev[0]}{prev[1]}OutN" if False else {
                        "D1": "Demo1OutN",
                        "D2": "Demo2OutN",
                        "D3": "DemoOutN",
                    }[prev]
                    add_pair(bundle, title, "Src", rowp, argmax, q, pos[f"{prev}Src"], sl)
                    add_pair(bundle, title, "Src0", rowp, argmax, q, [pos[f"{prev}Src0"]], sl)
                    add_pair(bundle, title, "SrcN", rowp, argmax, q, [pos[f"{prev}SrcN"]], sl)
                    add_pair(bundle, title, "PrevK", rowp, argmax, q, [pos[f"{prev}K"]], sl)
                    add_pair(bundle, title, "OutN", rowp, argmax, q, [pos[out_key]], sl)
                    add_pair(bundle, title, "Non", rowp, argmax, q, pos[f"{prev}Non"], sl)
                    add_pair(bundle, title, "Self", rowp, argmax, q, [q], sl)
                    # 本例其他格里，谁最看上一例来源。取这 8 格的最大。
                    other_best = None
                    other_hit = None
                    for oq in pos[other_key]:
                        if not isinstance(oq, int):
                            continue
                        orow = pat[:, oq, :]
                        oarg = orow.argmax(dim=-1)
                        srcs = [s for s in pos[f"{prev}Src"] if s <= oq]
                        if not srcs:
                            continue
                        vals = orow[:, srcs]
                        bi = vals.argmax(dim=-1)
                        best = vals[torch.arange(vals.shape[0], device=vals.device), bi]
                        picked = torch.tensor(srcs, device=oarg.device)[bi]
                        h = (oarg == picked).float()
                        other_best = best if other_best is None else torch.maximum(other_best, best)
                        other_hit = h if other_hit is None else torch.maximum(other_hit, h)
                    if other_best is not None:
                        acc[title]["OtherSrc"][sl] += other_best.detach().float().cpu().numpy()
                        hit[title]["OtherSrc"][sl] += other_hit.detach().float().cpu().numpy()
                        cnt[title]["OtherSrc"][sl] += 1
                # 答案末格看自己的来源格。
                for extra, qkey, prev in (("E1", "Demo1OutN", "D1"), ("E2", "Demo2OutN", "D2"), ("E3", "DemoOutN", "D3")):
                    q = pos[qkey]
                    rowp = pat[:, q, :]
                    argmax = rowp.argmax(dim=-1)
                    add_pair((acc, hit, cnt), extra, "Src", rowp, argmax, q, pos[f"{prev}Src"], sl)
                    add_pair((acc, hit, cnt), extra, "Non", rowp, argmax, q, pos[f"{prev}Non"], sl)
                    add_pair((acc, hit, cnt), extra, "K", rowp, argmax, q, [pos[f"{prev}K"]], sl)
                    add_pair((acc, hit, cnt), extra, "Self", rowp, argmax, q, [q], sl)
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
        del tokens
        torch.cuda.empty_cache()
        log(f"scan {si+1}/{len(prepared)} {sample['task_id']}")
        if si % 4 == 3:
            free_cuda()

    def score_of(title, key):
        out = np.full(n_total, np.nan)
        rate = np.full(n_total, np.nan)
        used = cnt[title][key] > 0
        out[used] = acc[title][key][used] / cnt[title][key][used]
        rate[used] = hit[title][key][used] / cnt[title][key][used]
        return out, rate

    def head_at(i):
        return (int(i) // n_heads, int(i) % n_heads)

    def best(score, rate):
        i = int(np.nan_to_num(score, nan=-1).argmax())
        L, H = head_at(i)
        return {"layer": L, "head": H, "score": float(score[i]), "argmax": float(rate[i]), "n_ge": int(np.nansum(score >= STRONG))}

    def specialists(title, target, rivals):
        score, rate = score_of(title, target)
        mask = np.isfinite(score) & (score >= STRONG)
        for key in rivals:
            rival, _r = score_of(title, key)
            mask &= np.nan_to_num(score, nan=-1) > np.nan_to_num(rival, nan=-1)
        ids = np.flatnonzero(mask)
        ids = ids[np.argsort(-score[ids])] if len(ids) else ids
        heads = [{"layer": head_at(i)[0], "head": head_at(i)[1], "score": float(score[i]), "argmax": float(rate[i])} for i in ids[:12]]
        return int(mask.sum()), heads, score, rate

    lines = [
        "# 第 K 格看上一例答案的来源格",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{len(prepared)} 条，3 条示例。来源格是答案子块在赢家里的格子，60 个块里只有 1 个把 K 包含在来源里。",
        "- 专项：来源块上的分数 ≥ 0.15，且高于上一例第 K 格、答案末位 token、来源块以外的赢家格、自身，以及本例其他格对同一来源块的最高分。",
        "",
        "| 谁在看 | 来源块专项 | 来源块最高 | 来源首位最高 | 来源末位最高 | 上一例 K 最高 | 答案末位最高 |",
        "|---|---:|---|---|---|---|---|",
    ]
    dump = []
    for title, _q, _o, _p in edges:
        n_spec, heads, score, rate = specialists(title, "Src", ("PrevK", "OutN", "Non", "Self", "OtherSrc"))
        row = {
            "title": title,
            "n": n_spec,
            "best": best(score, rate),
            "src0": best(*score_of(title, "Src0")),
            "srcN": best(*score_of(title, "SrcN")),
            "prevk": best(*score_of(title, "PrevK")),
            "outn": best(*score_of(title, "OutN")),
            "heads": heads,
        }
        dump.append(row)
        b = row["best"]
        lines.append(
            f"| {title} 的第 K 格 | {n_spec} | ({b['layer']},{b['head']}) {b['score']:.3f}/{b['argmax']:.2f} | "
            f"({row['src0']['layer']},{row['src0']['head']}) {row['src0']['score']:.3f}/{row['src0']['argmax']:.2f} | "
            f"({row['srcN']['layer']},{row['srcN']['head']}) {row['srcN']['score']:.3f}/{row['srcN']['argmax']:.2f} | "
            f"({row['prevk']['layer']},{row['prevk']['head']}) {row['prevk']['score']:.3f}/{row['prevk']['argmax']:.2f} | "
            f"({row['outn']['layer']},{row['outn']['head']}) {row['outn']['score']:.3f}/{row['outn']['argmax']:.2f} |"
        )
        log(f"{title} specialists {n_spec} best {b['score']:.3f}")
    lines += ["", "答案末格看自己的来源格：", "", "| 答案 | 来源块专项 | 最高 | 来源以外最高 | 第 K 格最高 |", "|---|---:|---|---|---|"]
    for extra, label in (("E1", "示例1"), ("E2", "示例2"), ("E3", "示例3")):
        n_spec, heads, score, rate = specialists(extra, "Src", ("Non", "Self", "K"))
        b = best(score, rate)
        non = best(*score_of(extra, "Non"))
        kk = best(*score_of(extra, "K"))
        lines.append(
            f"| {label} | {n_spec} | ({b['layer']},{b['head']}) {b['score']:.3f}/{b['argmax']:.2f} | "
            f"({non['layer']},{non['head']}) {non['score']:.3f}/{non['argmax']:.2f} | "
            f"({kk['layer']},{kk['head']}) {kk['score']:.3f}/{kk['argmax']:.2f} |"
        )
        dump.append({"title": extra, "n": n_spec, "best": b, "heads": heads})
    text = "\n".join(lines) + "\n"
    (TEMP / "k_to_source_report.md").write_text(text, encoding="utf-8")
    (TEMP / "k_to_source_results.json").write_text(json.dumps({"n": len(prepared), "rows": dump}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
