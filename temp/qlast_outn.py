#!/usr/bin/env python3
"""从示例 2 起，query 末格是否看上一例答案的末格。

同一批题分别做成 3 条、2 条、1 条示例，对比两条边：
- QLast → 上一例 DemoOutN
- QLast → 本例赢家第 K 格
K 用三条示例加测试共同确定，少示例时仍看这个格子。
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

# 3 条示例上四个位置都看第 K 格的头，以及 query 末格之间的归纳头。
KNOWN_K = (
    (48, 3), (45, 8), (45, 14), (45, 13), (46, 29), (45, 20), (43, 37),
    (1, 60), (43, 14), (42, 1), (42, 4), (18, 6), (36, 23), (40, 59),
)
KNOWN_INDUCT = ((45, 33), (42, 51), (41, 14))


def shared_k(task, gold):
    from export_mtm_csv import split_canvas
    from query_index_chain import match_ids, pick_winner

    sets = []
    parsed = []
    examples = list(task["train"]) + [dict(task["test"][0], output=gold)]
    for ex in examples:
        cands, query = split_canvas(ex["input"])
        name, _origin = pick_winner(cands, ex["output"])
        if cands is None or name is None or not query:
            return None
        last = int(query[-1][-1])
        grid = cands["ABC".index(name)]
        sets.append(set(match_ids(grid, last)))
        parsed.append((cands, query, ex["output"], last))
    shared = set.intersection(*sets) if sets and all(sets) else set()
    if len(shared) != 1:
        return None
    k = next(iter(shared))
    for cands, _query, output, last in parsed:
        name, _origin = pick_winner(cands, output)
        grid = cands["ABC".index(name)]
        if int(grid[k // 3][k % 3]) != last:
            return None
    return k


def shift_pos(pos, shift, seq_len):
    out = {}
    for key, val in pos.items():
        if isinstance(val, int):
            out[key] = int(val) + shift
        elif isinstance(val, list):
            out[key] = [int(x) + shift for x in val]
    out["Final"] = seq_len - 1
    return out


def cell_pack(tokenizer, prompt, abs0, section, cands, output, k):
    from query_index_chain import cell_tok, nine, pick_winner

    name, _origin = pick_winner(cands, output)
    if name is None:
        return None
    cells = nine(tokenizer, prompt, abs0, section, name)
    if cells is None:
        return None
    losers = []
    for cand_name in "ABC":
        if cand_name == name:
            continue
        tok = cell_tok(tokenizer, prompt, abs0, section, cand_name, k)
        if tok is not None:
            losers.append(int(tok))
    return {
        "k": int(cells[k]),
        "other": [int(cells[i]) for i in range(9) if i != k],
        "loser": losers,
    }


def build_shot(task, gold, shot, k, tokenizer, ck):
    from export_mtm_csv import _section_starts, chat_kwargs, split_canvas
    from run_followup import build_prompt, locate_and_alias, make_two_shot_task
    from run_oneshot import locate_one, make_one_shot_task

    del chat_kwargs
    makers = {"3": lambda t: t, "2": make_two_shot_task, "1": make_one_shot_task}
    locators = {
        "3": lambda p, t: locate_and_alias(p, t, tokenizer, two_shot=False),
        "2": lambda p, t: locate_and_alias(p, t, tokenizer, two_shot=True),
        "1": lambda p, t: locate_one(p, t, tokenizer),
    }
    made = makers[shot](task)
    made = json.loads(json.dumps(made))
    made["test"] = [dict(made["test"][0])]
    made["test"][0]["output"] = gold
    prompt = build_prompt(made, tokenizer, ck)
    spans = locators[shot](prompt, made)
    starts = _section_starts(prompt)
    test_at = starts.get("Test", -1)
    if test_at < 0:
        return None
    bounds = {}
    order = [i for i in (1, 2, 3) if starts.get(i, -1) not in (None, -1)]
    ends = order[1:] + ["Test"]
    for i, end in zip(order, ends):
        b = test_at if end == "Test" else starts[end]
        bounds[i] = (starts[i], b)
    pos = {key: int(val) for key, val in spans.items() if isinstance(val, int)}
    examples = list(made["train"]) + [made["test"][0]]
    for ex_i, ex in enumerate(examples):
        cands, query = split_canvas(ex["input"])
        if ex_i == 0 and shot != "1" and 1 not in bounds:
            return None
        if ex_i >= len(order) and ex_i < len(examples) - 1:
            return None
        if ex_i == len(examples) - 1:
            abs0, section = test_at, prompt[test_at:]
            prefix = "Win" if False else None
            packed = cell_pack(tokenizer, prompt, abs0, section, cands, ex["output"], k)
            if packed is None:
                return None
            pos["WinK"] = packed["k"]
            pos["WinOther"] = packed["other"]
            pos["LoserK"] = packed["loser"]
        else:
            ex_no = ex_i + 1
            if ex_no not in bounds:
                return None
            a, b = bounds[ex_no]
            packed = cell_pack(tokenizer, prompt, a, prompt[a:b], cands, ex["output"], k)
            if packed is None:
                return None
            pos[f"D{ex_no}K"] = packed["k"]
            pos[f"D{ex_no}Other"] = packed["other"]
            pos[f"D{ex_no}Loser"] = packed["loser"]
    need = {
        "3": ("Demo2QLast", "Demo1OutN", "DemoQLast", "Demo2OutN", "QLast", "DemoOutN", "D2K", "D3K", "WinK"),
        "2": ("Demo2QLast", "Demo1OutN", "QLast", "DemoOutN", "D2K", "WinK"),
        "1": ("Demo1QLast", "QLast", "DemoOutN", "D1K", "WinK"),
    }[shot]
    if any(key not in pos for key in need):
        return None
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    # 上一例答案末格必须是数字 token，第 K 格必须等于该例 query 末位。
    checks = {
        "3": (("Demo1OutN", examples[0]["output"]), ("D2K", examples[1]["output"] and examples[1])),
        "2": (("Demo1OutN", examples[0]["output"]), ("D2K", examples[1])),
        "1": (("DemoOutN", examples[0]["output"]), ("WinK", examples[-1])),
    }[shot]
    for key, ex in (
        ("Demo1OutN", examples[0]) if shot != "1" else ("DemoOutN", examples[0]),
        ("WinK", examples[-1]),
    ):
        if key not in pos:
            continue
    # 直接核对 token 文本
    def last_digit(grid):
        return str(int([v for row in grid for v in row][-1]))

    def q_last(ex):
        from export_mtm_csv import split_canvas as split

        _cands, query = split(ex["input"])
        return str(int(query[-1][-1]))

    if shot != "1":
        if tokenizer.decode([ids[pos["Demo1OutN"]]]).strip() != last_digit(examples[0]["output"]):
            return None
        if tokenizer.decode([ids[pos["D2K"]]]).strip() != q_last(examples[1]):
            return None
    else:
        if tokenizer.decode([ids[pos["DemoOutN"]]]).strip() != last_digit(examples[0]["output"]):
            return None
    if tokenizer.decode([ids[pos["WinK"]]]).strip() != q_last(examples[-1]):
        return None
    order = {
        "3": ("Demo1OutN", "Demo2QLast", "Demo2OutN", "DemoQLast", "DemoOutN", "QLast"),
        "2": ("Demo1OutN", "Demo2QLast", "DemoOutN", "QLast"),
        "1": ("Demo1QLast", "DemoOutN", "QLast"),
    }[shot]
    chain = [pos[key] for key in order]
    if chain != sorted(chain) or len(set(chain)) != len(chain):
        return None
    if not (pos["WinK"] < pos["QLast"]):
        return None
    sites = {
        "3": (
            ("示例2", "Demo2QLast", "Demo1OutN", "Demo1Out1", "D2K", "D2Other", "D2Loser", ("Demo1QLast",)),
            ("示例3", "DemoQLast", "Demo2OutN", "Demo2Out1", "D3K", "D3Other", "D3Loser", ("Demo2QLast", "Demo1QLast")),
            ("测试", "QLast", "DemoOutN", "DemoOut1", "WinK", "WinOther", "LoserK", ("DemoQLast", "Demo2QLast", "Demo1QLast")),
        ),
        "2": (
            ("示例2", "Demo2QLast", "Demo1OutN", "Demo1Out1", "D2K", "D2Other", "D2Loser", ("Demo1QLast",)),
            ("测试", "QLast", "DemoOutN", "DemoOut1", "WinK", "WinOther", "LoserK", ("Demo2QLast", "Demo1QLast")),
        ),
        "1": (
            ("示例1", "Demo1QLast", None, None, "D1K", "D1Other", "D1Loser", ()),
            ("测试", "QLast", "DemoOutN", "DemoOut1", "WinK", "WinOther", "LoserK", ("Demo1QLast",)),
        ),
    }[shot]
    return prompt, pos, sites


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import free_cuda, gold_first_token_id, gpu_mem, log, now_str

    log(f"qlast_outn start gpu={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("QLAST_GPU", "4")
    from run_scat_targeted_attr import load_model

    early = json.loads((TEMP / "query_index_early_results.json").read_text())
    task_ids = early["task_ids"]
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    n_total = n_layers * n_heads
    log(f"loaded L={n_layers} H={n_heads} {gpu_mem()}")

    prepared = []
    for tid in task_ids:
        task = json.loads(json.dumps(challenges[tid]))
        gold = [[int(v) for v in row] for row in solutions[tid][0]]
        k = shared_k(task, gold)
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
            shots[shot] = built
        if ok:
            prepared.append({"task_id": tid, "k": k + 1, "gold": gold, "shots": shots})
            log(f"keep {len(prepared)} {tid} K={k+1}")
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    # (shot, title) -> key -> vector
    keys_of = {}
    for sample in prepared:
        for shot, (_prompt, _pos, sites) in sample["shots"].items():
            for title, _q, out, out1, kkey, other, loser, prevs in sites:
                bag = keys_of.setdefault((shot, title), set())
                bag.update([kkey, other, loser, "Self", *prevs])
                if out:
                    bag.add(out)
                if out1:
                    bag.add(out1)
    acc, hit, cnt = {}, {}, {}
    for slot, keys in keys_of.items():
        acc[slot] = {key: np.zeros(n_total) for key in keys}
        hit[slot] = {key: np.zeros(n_total) for key in keys}
        cnt[slot] = {key: np.zeros(n_total, dtype=np.int32) for key in keys}
    correct = {shot: 0 for shot in "321"}
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]

    for si, sample in enumerate(prepared):
        gold_id = gold_first_token_id(tokenizer, sample["gold"])
        for shot, (prompt, pos, sites) in sample["shots"].items():
            n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
            tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
            seq_len = int(tokens.shape[1])
            shift = 1 if seq_len == n_encode + 1 else 0
            pos = shift_pos(pos, shift, seq_len)
            def keep_pattern(layer):
                def hook_fn(pattern, hook):
                    pat = pattern[0] if pattern.dim() == 4 else pattern
                    sl = slice(layer * n_heads, (layer + 1) * n_heads)
                    for title, qname, out, out1, kkey, other, loser, prevs in sites:
                        q = pos[qname]
                        if not isinstance(q, int):
                            continue
                        rowp = pat[:, q, :]
                        argmax = rowp.argmax(dim=-1)
                        slot = (shot, title)
                        scalars = [(kkey, pos[kkey]), ("Self", q)]
                        for key in prevs:
                            if isinstance(pos.get(key), int):
                                scalars.append((key, pos[key]))
                        if out and isinstance(pos.get(out), int):
                            scalars.append((out, pos[out]))
                        if out1 and isinstance(pos.get(out1), int) and pos[out1] != pos.get(out):
                            scalars.append((out1, pos[out1]))
                        for key, src in scalars:
                            if not isinstance(src, int) or src > q:
                                continue
                            acc[slot][key][sl] += rowp[:, src].detach().float().cpu().numpy()
                            hit[slot][key][sl] += (argmax == src).detach().float().cpu().numpy()
                            cnt[slot][key][sl] += 1
                        for key in (other, loser):
                            srcs = [s for s in pos[key] if isinstance(s, int) and s <= q]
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
                logits = model.run_with_hooks(
                    tokens,
                    fwd_hooks=[(names[layer], keep_pattern(layer)) for layer in range(n_layers)],
                )
            correct[shot] += int(int(logits[0, -1].argmax().item()) == gold_id)
            del logits, tokens
            torch.cuda.empty_cache()
        log(f"scan {si+1}/{len(prepared)} {sample['task_id']}")
        if si % 4 == 3:
            free_cuda()

    def score_of(slot, key):
        out = np.full(n_total, np.nan)
        rate = np.full(n_total, np.nan)
        used = cnt[slot][key] > 0
        out[used] = acc[slot][key][used] / cnt[slot][key][used]
        rate[used] = hit[slot][key][used] / cnt[slot][key][used]
        return out, rate

    def head_at(i):
        return (int(i) // n_heads, int(i) % n_heads)

    def specialists(slot, target, rivals):
        score, rate = score_of(slot, target)
        masks = np.isfinite(score) & (score >= STRONG)
        rival_best = np.full(n_total, -1.0)
        rival_name = np.array([""] * n_total, dtype=object)
        for key in rivals:
            if key not in acc[slot]:
                continue
            rival, _rate = score_of(slot, key)
            better = np.nan_to_num(rival, nan=-1.0) > rival_best
            rival_name[better] = key
            rival_best = np.maximum(rival_best, np.nan_to_num(rival, nan=-1.0))
            masks &= np.nan_to_num(score, nan=-1.0) > np.nan_to_num(rival, nan=-1.0)
        ids = np.flatnonzero(masks)
        ids = ids[np.argsort(-score[ids])] if len(ids) else ids
        heads = []
        for i in ids:
            L, H = head_at(i)
            heads.append(
                {
                    "layer": L,
                    "head": H,
                    "score": float(score[i]),
                    "argmax_rate": float(rate[i]),
                    "rival": str(rival_name[i]),
                    "rival_score": float(rival_best[i]),
                }
            )
        return score, rate, heads

    # 每个位置上，OutN 的对照包含第 K 格；第 K 格的对照沿用原先的局部定义。
    site_plan = {
        ("3", "示例2"): ("Demo1OutN", "D2K", ("Self", "Demo1Out1", "D2K", "D2Other", "D2Loser", "Demo1QLast"), ("D2Other", "D2Loser", "Self")),
        ("3", "示例3"): ("Demo2OutN", "D3K", ("Self", "Demo2Out1", "D3K", "D3Other", "D3Loser", "Demo2QLast", "Demo1QLast"), ("D3Other", "D3Loser", "Self")),
        ("3", "测试"): ("DemoOutN", "WinK", ("Self", "DemoOut1", "WinK", "WinOther", "LoserK", "DemoQLast", "Demo2QLast", "Demo1QLast"), ("WinOther", "LoserK", "Self")),
        ("2", "示例2"): ("Demo1OutN", "D2K", ("Self", "Demo1Out1", "D2K", "D2Other", "D2Loser", "Demo1QLast"), ("D2Other", "D2Loser", "Self")),
        ("2", "测试"): ("DemoOutN", "WinK", ("Self", "DemoOut1", "WinK", "WinOther", "LoserK", "Demo2QLast", "Demo1QLast"), ("WinOther", "LoserK", "Self")),
        ("1", "示例1"): (None, "D1K", (), ("D1Other", "D1Loser", "Self")),
        ("1", "测试"): ("DemoOutN", "WinK", ("Self", "DemoOut1", "WinK", "WinOther", "LoserK", "Demo1QLast"), ("WinOther", "LoserK", "Self")),
    }
    results = {}
    for slot, (out_key, k_key, out_rivals, k_rivals) in site_plan.items():
        k_score, k_rate, k_heads = specialists(slot, k_key, k_rivals)
        item = {
            "k_key": k_key,
            "k_n": len(k_heads),
            "k_mean": float(np.mean([h["score"] for h in k_heads])) if k_heads else 0.0,
            "k_argmax": float(np.mean([h["argmax_rate"] for h in k_heads])) if k_heads else 0.0,
            "k_heads": k_heads,
            "k_score": k_score,
            "k_rate": k_rate,
        }
        if out_key:
            out_score, out_rate, out_heads = specialists(slot, out_key, out_rivals)
            best_i = int(np.nan_to_num(out_score, nan=-1).argmax())
            bL, bH = head_at(best_i)
            out1_key = {"示例2": "Demo1Out1", "示例3": "Demo2Out1", "测试": "DemoOut1"}.get(slot[1])
            out1_best = None
            if out1_key in acc[slot]:
                s1, r1 = score_of(slot, out1_key)
                j = int(np.nan_to_num(s1, nan=-1).argmax())
                out1_best = {
                    "layer": head_at(j)[0],
                    "head": head_at(j)[1],
                    "score": float(s1[j]),
                    "argmax_rate": float(r1[j]),
                    "n_ge": int((s1 >= STRONG).sum()),
                }
            item.update(
                {
                    "out_key": out_key,
                    "out_n": len(out_heads),
                    "out_ge": int((out_score >= STRONG).sum()),
                    "out_mean": float(np.mean([h["score"] for h in out_heads])) if out_heads else 0.0,
                    "out_argmax": float(np.mean([h["argmax_rate"] for h in out_heads])) if out_heads else 0.0,
                    "out_heads": out_heads,
                    "out_score": out_score,
                    "out_rate": out_rate,
                    "out_best": {
                        "layer": bL,
                        "head": bH,
                        "score": float(out_score[best_i]),
                        "argmax_rate": float(out_rate[best_i]),
                    },
                    "out1_best": out1_best,
                }
            )
        results[slot] = item
        log(
            f"shot {slot[0]} {slot[1]} K={item['k_n']} "
            + (f"OutN={item['out_n']} top=({item['out_heads'][0]['layer']},{item['out_heads'][0]['head']}) {item['out_heads'][0]['score']:.3f}" if item.get("out_heads") else "OutN=0")
        )

    def pairset(slot, kind):
        heads = results[slot]["out_heads" if kind == "out" else "k_heads"]
        return {(h["layer"], h["head"]) for h in heads}

    def lookup(slot, kind, layer, head):
        score = results[slot]["out_score" if kind == "out" else "k_score"]
        rate = results[slot]["out_rate" if kind == "out" else "k_rate"]
        i = layer * n_heads + head
        return float(score[i]), float(rate[i])

    # 示例 2 在 3 条和 2 条里前缀相同，两条分数应该几乎一样。
    s3 = results[("3", "示例2")]["out_score"]
    s2 = results[("2", "示例2")]["out_score"]
    prefix_gap = float(np.nanmax(np.abs(s3 - s2)))
    log(f"example2 OutN max |3shot-2shot| {prefix_gap:.6f}")

    def slim(item):
        keep = {k: v for k, v in item.items() if k not in ("k_score", "k_rate", "out_score", "out_rate")}
        keep["k_heads"] = item["k_heads"][:20]
        if "out_heads" in item:
            keep["out_heads"] = item["out_heads"][:20]
        return keep

    tracked = []
    for layer, head in list(KNOWN_K) + list(KNOWN_INDUCT):
        row = {"layer": layer, "head": head, "kind": "K" if (layer, head) in KNOWN_K else "归纳"}
        for shot in "321":
            if ("1", "测试") in results or True:
                slot = (shot, "测试")
                out_s, out_r = lookup(slot, "out", layer, head)
                k_s, k_r = lookup(slot, "k", layer, head)
                row[f"out{shot}"] = out_s
                row[f"out_arg{shot}"] = out_r
                row[f"k{shot}"] = k_s
                row[f"k_arg{shot}"] = k_r
        tracked.append(row)

    overlaps = {
        "测试OutN 3∩2": len(pairset(("3", "测试"), "out") & pairset(("2", "测试"), "out")),
        "测试OutN 3∩1": len(pairset(("3", "测试"), "out") & pairset(("1", "测试"), "out")),
        "测试OutN 2∩1": len(pairset(("2", "测试"), "out") & pairset(("1", "测试"), "out")),
        "测试K 3∩2": len(pairset(("3", "测试"), "k") & pairset(("2", "测试"), "k")),
        "测试K 3∩1": len(pairset(("3", "测试"), "k") & pairset(("1", "测试"), "k")),
        "测试K 2∩1": len(pairset(("2", "测试"), "k") & pairset(("1", "测试"), "k")),
        "示例2 OutN 3∩2": len(pairset(("3", "示例2"), "out") & pairset(("2", "示例2"), "out")),
    }
    out = {
        "time": now_str(),
        "n": len(prepared),
        "task_ids": [s["task_id"] for s in prepared],
        "correct": correct,
        "prefix_gap": prefix_gap,
        "overlaps": overlaps,
        "sites": {f"{a}:{b}": slim(results[(a, b)]) for a, b in results},
        "tracked": tracked,
    }
    (TEMP / "qlast_outn_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    def fmt_top(heads):
        if not heads:
            return "—"
        h = heads[0]
        return f"({h['layer']},{h['head']}) {h['score']:.3f}/{h['argmax_rate']:.2f}"

    lines = [
        "# query 末格看上一例答案末格",
        "",
        f"- 时间：{out['time']}",
        f"- 样本：{out['n']} 条，K 由三条示例和测试共同确定。2 条、1 条只是删掉后面的示例。",
        f"- 首 token：3 条 {correct['3']}/{out['n']}，2 条 {correct['2']}/{out['n']}，1 条 {correct['1']}/{out['n']}。",
        "- 答案末格成立：分数 ≥ 0.15，且高于同一条答案的首位、本例第 K 格、赢家里其他格、另外两张候选的第 K 格、能看见的更早 query 末格，以及自身。",
        "- 第 K 格成立：与之前相同，≥ 0.15，且高于本例赢家里其他格、另外两张候选的第 K 格、以及自身。",
        f"- 示例 2 在 3 条和 2 条里位于相同前缀，两条 OutN 分数最大差 {prefix_gap:.4f}。",
        "",
        "## 各位置",
        "",
        "| 示例数 | 位置 | 末格专项 | 专项平均 | 末格最高分 | 同一条答案的首位最高分 | 第 K 格专项 | 平均 | 最强 |",
        "|---|---|---:|---:|---|---|---:|---:|---|",
    ]
    for shot, title in (
        ("3", "示例2"), ("3", "示例3"), ("3", "测试"),
        ("2", "示例2"), ("2", "测试"),
        ("1", "示例1"), ("1", "测试"),
    ):
        item = results[(shot, title)]
        if "out_n" in item:
            best = item["out_best"]
            out_cell = f"{item['out_n']}"
            out_mean = f"{item['out_mean']:.3f} / {item['out_argmax']:.2f}"
            out_top = f"({best['layer']},{best['head']}) {best['score']:.3f}/{best['argmax_rate']:.2f}"
            first = item.get("out1_best")
            out_first = (
                f"({first['layer']},{first['head']}) {first['score']:.3f}/{first['argmax_rate']:.2f}，≥0.15 有 {first['n_ge']}"
                if first else "—"
            )
        else:
            out_cell, out_mean, out_top, out_first = "—", "—", "—", "—"
        lines.append(
            f"| {shot} | {title} | {out_cell} | {out_mean} | {out_top} | {out_first} | "
            f"{item['k_n']} | {item['k_mean']:.3f} / {item['k_argmax']:.2f} | {fmt_top(item['k_heads'])} |"
        )
    lines += [
        "",
        "## 测试位置上，头集合是否还是同一批",
        "",
        "| 边 | 3∩2 | 3∩1 | 2∩1 |",
        "|---|---:|---:|---:|",
        f"| 上一例答案末格 | {overlaps['测试OutN 3∩2']} | {overlaps['测试OutN 3∩1']} | {overlaps['测试OutN 2∩1']} |",
        f"| 第 K 格 | {overlaps['测试K 3∩2']} | {overlaps['测试K 3∩1']} | {overlaps['测试K 2∩1']} |",
        "",
        f"示例 2 看示例 1 答案末格：3 条与 2 条重合 {overlaps['示例2 OutN 3∩2']} 颗。",
        "",
        "3 条示例时，测试 query 末格看上一例答案末格的头：",
        "",
        "| 头 | 3条末格 | 2条末格 | 1条末格 | 3条第K格 | 2条第K格 | 1条第K格 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for h in results[("3", "测试")]["out_heads"][:15]:
        cells = []
        for shot in "321":
            s, r = lookup((shot, "测试"), "out", h["layer"], h["head"])
            cells.append(f"{s:.3f}/{r:.2f}")
        for shot in "321":
            s, r = lookup((shot, "测试"), "k", h["layer"], h["head"])
            cells.append(f"{s:.3f}/{r:.2f}")
        lines.append(f"| ({h['layer']},{h['head']}) | " + " | ".join(cells) + " |")
    lines += [
        "",
        "原先第 K 格和归纳头，在测试 query 末格上的分数：",
        "",
        "| 头 | 类型 | 3条末格 | 2条末格 | 1条末格 | 3条第K格 | 2条第K格 | 1条第K格 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in tracked:
        lines.append(
            f"| ({row['layer']},{row['head']}) | {row['kind']} | "
            f"{row['out3']:.3f}/{row['out_arg3']:.2f} | {row['out2']:.3f}/{row['out_arg2']:.2f} | {row['out1']:.3f}/{row['out_arg1']:.2f} | "
            f"{row['k3']:.3f}/{row['k_arg3']:.2f} | {row['k2']:.3f}/{row['k_arg2']:.2f} | {row['k1']:.3f}/{row['k_arg1']:.2f} |"
        )
    text = "\n".join(lines) + "\n"
    (TEMP / "qlast_outn_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
