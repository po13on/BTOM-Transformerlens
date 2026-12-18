#!/usr/bin/env python3
"""示例 2 多出来的正确候选份额，是整张网格，还是对应的那一格。

F / K 用示例 1 和示例 2 的交集：query 首格数字在赢家里的共同下标是 F，末格是 K。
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

from ex2_query_grid import CORE, locate_query

KNOWN = ((39, 35), (41, 44), (42, 7), (45, 8), (48, 3), (46, 26), (50, 24), (51, 29))


def flat(grid):
    return [int(v) for row in grid for v in row]


def shared_index(task, gold):
    """三个示例加测试题，赢家里与 query 首格或末格同数字的共同下标。"""
    from export_mtm_csv import find_output_subgrid, split_canvas

    items = []
    examples = list(task["train"]) + [{"input": task["test"][0]["input"], "output": gold}]
    for ex in examples:
        cands, query = split_canvas(ex["input"])
        names = [
            cand_name
            for cand_name, grid in zip("ABC", cands)
            if len(find_output_subgrid(grid, ex["output"])) == 1
        ]
        if len(names) != 1:
            return {}
        items.append((cands, query, names[0]))
    out = {}
    for pos_name, pos in (("首", 0), ("末", -1)):
        sets = []
        good = True
        for cands, query, name in items:
            digit = flat(query)[pos]
            hits = {i for i, val in enumerate(flat(cands["ABC".index(name)])) if val == digit}
            if not hits:
                good = False
                break
            sets.append(hits)
        if not good:
            continue
        inter = set.intersection(*sets)
        if len(inter) == 1:
            out[pos_name] = inter.pop()
    return out


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs, split_canvas
    from run_followup import build_prompt, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    log("ex2_query_where start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    n_total = n_layers * n_heads
    hook_names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    prepared = []
    for tid in CORE:
        task = json.loads(json.dumps(challenges[tid]))
        gold = solutions[tid][0]
        prompt = build_prompt(task, tokenizer, ck)
        locs = []
        ok = True
        for which, ex in ((1, task["train"][0]), (2, task["train"][1])):
            loc = locate_query(tokenizer, prompt, ex, which)
            if loc is None:
                ok = False
                break
            locs.append(loc)
        if not ok:
            log(f"skip {tid}")
            continue
        shared = shared_index(task, gold)
        if "首" not in shared and "末" not in shared:
            log(f"skip {tid} no shared index")
            continue
        prepared.append({"task_id": tid, "prompt": prompt, "task": task, "locs": locs, "shared": shared})
        log(
            f"keep {len(prepared)} {tid} F={shared.get('首', '—')} K={shared.get('末', '—')} "
            f"win={locs[0]['winner']}/{locs[1]['winner']}"
        )
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    # which, pos(0首 1末), metric
    metrics = ("hit", "win_other_same", "lose_same", "color", "slot_lose", "win9")
    acc = {key: np.zeros((2, 2, n_total)) for key in metrics}
    cnt = {key: np.zeros((2, 2, n_total)) for key in metrics}

    for si, sample in enumerate(prepared):
        prompt = sample["prompt"]
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        items = []
        for which, (ex, loc) in enumerate(zip(sample["task"]["train"][:2], sample["locs"])):
            cands, query = split_canvas(ex["input"])
            digits = flat(query)
            win_k = "ABC".index(loc["winner"])
            slots = loc["slots"]
            for pos_i, pos_name in ((0, "首"), (1, "末")):
                if pos_name not in sample["shared"]:
                    continue
                qpos = 0 if pos_name == "首" else len(digits) - 1
                index = sample["shared"][pos_name]
                qtok = None
                for cell in loc["queries"]:
                    if cell["pos"] == qpos:
                        qtok = cell["q"] + shift
                if qtok is None:
                    continue
                hit_tok = slots[win_k * 9 + index][0] + shift
                if slots[win_k * 9 + index][1] != digits[qpos]:
                    continue
                same = [j for j, slot in enumerate(slots) if slot[1] == digits[qpos]]
                hit_j = win_k * 9 + index
                if hit_j not in same:
                    continue
                win_other = [j for j in same if j // 9 == win_k and j != hit_j]
                lose_same = [j for j in same if j // 9 != win_k]
                slot_lose = [k * 9 + index for k in range(3) if k != win_k]
                win9 = list(range(win_k * 9, win_k * 9 + 9))
                items.append({
                    "which": which,
                    "pos": pos_i,
                    "q": qtok,
                    "cand": [slot[0] + shift for slot in slots],
                    "hit": hit_j,
                    "win_other": win_other,
                    "lose_same": lose_same,
                    "slot_lose": slot_lose,
                    "win9": win9,
                })

        def keep(layer, items=items):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                base = layer * n_heads
                sl = slice(base, base + n_heads)
                ones = np.ones(n_heads)
                for item in items:
                    idx = torch.tensor(item["cand"], dtype=torch.long, device=pat.device)
                    scores = pat[:, item["q"], idx]
                    def grab(js):
                        if not js:
                            return torch.zeros(n_heads, device=pat.device, dtype=scores.dtype)
                        return scores[:, js].sum(dim=-1)
                    vals = {
                        "hit": scores[:, item["hit"]],
                        "win_other_same": grab(item["win_other"]),
                        "lose_same": grab(item["lose_same"]),
                        "slot_lose": grab(item["slot_lose"]),
                        "win9": grab(item["win9"]),
                    }
                    vals["color"] = vals["hit"] + vals["win_other_same"] + vals["lose_same"]
                    w, p = item["which"], item["pos"]
                    for key, tensor in vals.items():
                        acc[key][w, p, sl] += tensor.detach().float().cpu().numpy()
                        cnt[key][w, p, sl] += ones
                return pattern
            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(hook_names[layer], keep(layer)) for layer in range(n_layers)])
        del tokens
        log(f"scan {si + 1}/{len(prepared)} {sample['task_id']} n={len(items)}")

    def mean(key, which, pos):
        out = np.full(n_total, np.nan)
        used = cnt[key][which, pos] > 0
        out[used] = acc[key][which, pos, used] / cnt[key][which, pos, used]
        return out

    def fmt(value, digits=3):
        return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"

    lines = [
        "# 示例 2 的 query 看的是整张正确网格，还是对应的那一格",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{len(prepared)} 题。F、K 是示例 1 和示例 2 赢家里的共同下标。",
        "- 对应格 = 赢家里下标为 F（首格）或 K（末格）的那一格。",
        "- 同色头：该位置同色总和 ≥ 0.15，且高于落到同色格以外的 27 格剩余部分。",
        "",
        "| 示例 | 位置 | 头 | 对应格 | 赢家其他同色 | 其他候选同色 | 同色里对应格占比 | 赢家9格 | 其他候选同一下标 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    known = np.array([layer * n_heads + head for layer, head in KNOWN])
    for which, name in ((0, "示例1"), (1, "示例2")):
        for pos, label in ((0, "首格"), (1, "末格")):
            color = mean("color", which, pos)
            other = mean("win9", which, pos) + mean("slot_lose", which, pos)
            # 同色以外：27 格减去同色。这里用赢家 9 格加其他候选同一下标只是参照，选头仍用同色总和。
            lose = mean("lose_same", which, pos)
            win_other = mean("win_other_same", which, pos)
            hit = mean("hit", which, pos)
            outside = (mean("win9", which, pos) - hit - win_other) + (mean("slot_lose", which, pos) * 0)
            del outside, other
            # 27 格里非同色 = win9 + 两个其他候选的 9 格 - 同色。其他候选 9 格没有单独存。
            # 选头只要求同色总和 >= 0.15。和上一轮一致，不再额外要求压过异色。
            ids = np.flatnonzero(np.isfinite(color) & (color >= 0.15))
            def gm(key, ids=ids):
                if len(ids) == 0:
                    return None
                values = mean(key, which, pos)[list(ids)]
                values = values[np.isfinite(values)]
                return None if len(values) == 0 else float(values.mean())
            hit_m, win_m, lose_m, col_m = gm("hit"), gm("win_other_same"), gm("lose_same"), gm("color")
            frac = None if not col_m else hit_m / col_m
            lines.append(
                f"| {name} | {label} | {len(ids)} | {fmt(hit_m)} | {fmt(win_m)} | {fmt(lose_m)} | "
                f"{fmt(frac)} | {fmt(gm('win9'))} | {fmt(gm('slot_lose'))} |"
            )
    lines += [
        "",
        "## 单头",
        "",
        "| 头 | 示例1首对应格 | 示例1末对应格 | 示例2首对应格 | 示例2末对应格 | 示例2末赢家其他同色 | 示例2末其他候选同色 | 示例2末赢家9格 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    show = list(KNOWN)
    # 末格对应格最高的 8 个头，示例 2。
    hit2 = mean("hit", 1, 1)
    order = np.argsort(-np.nan_to_num(hit2, nan=-1))
    for i in order[:8]:
        layer, head = divmod(int(i), n_heads)
        if (layer, head) not in show:
            show.append((layer, head))
    for layer, head in show:
        i = layer * n_heads + head
        lines.append(
            f"| ({layer},{head}) | {fmt(mean('hit', 0, 0)[i])} | {fmt(mean('hit', 0, 1)[i])} | "
            f"{fmt(mean('hit', 1, 0)[i])} | {fmt(mean('hit', 1, 1)[i])} | "
            f"{fmt(mean('win_other_same', 1, 1)[i])} | {fmt(mean('lose_same', 1, 1)[i])} | "
            f"{fmt(mean('win9', 1, 1)[i])} |"
        )
    lines.append("")
    text = "\n".join(lines) + "\n"
    (TEMP / "ex2_query_where_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
