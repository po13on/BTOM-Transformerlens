#!/usr/bin/env python3
"""在反例上核对两件事。

1. 答案第一格看的是赢家里更早的同色格，还是真正的来源格；这张赢家是不是被选中。
2. query 最后一格之后、output 第一格之前的每个 token，有没有在看 query，以及有没有已经把注意力收到正确候选上。

每个例子做两次前向：原 query，以及 query 每个数字加 1。候选和 output 不动。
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

from why_first_output import KNOWN, locate, prompt_of, shift_query

FORCE = {"move_to_match_0011", "move_to_match_0018", "move_to_match_0051"}


def pick(rows, n=8):
    groups = {}
    for row in rows:
        groups.setdefault((row["split"], row["winner"]), []).append(row)
    picked = []
    seen = set()
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda r: r["task_id"])
        if len(items) <= n:
            chosen = items
        else:
            chosen = [items[int(i * (len(items) - 1) / (n - 1))] for i in range(n)]
        for row in chosen:
            ident = (row["split"], row["task_id"])
            if ident not in seen:
                seen.add(ident)
                picked.append(row)
    for row in rows:
        ident = (row["split"], row["task_id"])
        if row["split"] == "test" and row["task_id"] in FORCE and ident not in seen:
            picked.append(row)
            seen.add(ident)
    return picked


def measure(model, tokenizer, sample, names, n_layers, n_heads):
    import numpy as np
    import torch

    tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
    n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
    bos = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
    ids = tokenizer.encode(sample["prompt"], add_special_tokens=False)
    qlast = sample["qtoks"][-1]
    ans = sample["ans"]
    raw = list(range(qlast, ans + 1))
    pos = [p + bos for p in raw]
    groups = [[t + bos for t in g] for g in sample["groups"]]
    qtoks = [t + bos for t in sample["qtoks"]]
    by_cand = {k: [groups[k][index] for kk, index in sample["same"] if kk == k] for k in range(3)}
    src_tok = groups[sample["win_k"]][sample["src"]]
    first_tok = groups[sample["win_k"]][sample["first_win"]]
    global_tok = groups[sample["same"][0][0]][sample["same"][0][1]]
    bucket = {}

    def keep(layer):
        def hook_fn(pattern, hook, bucket=bucket):
            pat = pattern[0] if pattern.dim() == 4 else pattern
            device = pat.device
            rows = pat.index_select(1, torch.tensor(pos, device=device))
            qsum = rows.index_select(-1, torch.tensor(qtoks, device=device)).sum(-1)
            sums = []
            for k in range(3):
                if by_cand[k]:
                    sums.append(rows.index_select(-1, torch.tensor(by_cand[k], device=device)).sum(-1))
                else:
                    sums.append(torch.zeros(rows.shape[0], rows.shape[1], device=device))
            point = torch.stack([
                rows[:, :, src_tok],
                rows[:, :, first_tok],
                rows[:, :, global_tok],
            ], dim=-1)
            qmax, qhead = qsum.max(dim=0)
            bucket[layer] = {
                "qmax": qmax.detach().float().cpu().numpy(),
                "qmean": qsum.mean(dim=0).detach().float().cpu().numpy(),
                "qhead": qhead.detach().cpu().numpy(),
                "sum": torch.stack(sums, dim=-1).detach().float().cpu().numpy(),
                "point": point.detach().float().cpu().numpy(),
                "hquery": qsum.detach().float().cpu().numpy(),
            }
            return pattern

        return hook_fn

    with torch.no_grad():
        model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
    del tokens
    torch.cuda.empty_cache()

    texts = [tokenizer.decode([ids[p]]) for p in raw]
    roles = []
    for p in raw:
        if p == qlast:
            roles.append("qlast")
        elif p == ans:
            roles.append("ans")
        else:
            roles.append("gap")
    out = []
    for i, (role, text) in enumerate(zip(roles, texts)):
        known_sum = np.mean([bucket[layer]["sum"][head, i] for layer, head in KNOWN], axis=0)
        known_point = np.mean([bucket[layer]["point"][head, i] for layer, head in KNOWN], axis=0)
        known_query = float(np.mean([bucket[layer]["hquery"][head, i] for layer, head in KNOWN]))
        out.append({
            "role": role,
            "dist": int(ans - raw[i]),
            "text": text,
            "qmax": [round(float(bucket[layer]["qmax"][i]), 3) for layer in range(n_layers)],
            "qmean": [round(float(bucket[layer]["qmean"][i]), 3) for layer in range(n_layers)],
            "qhead": [int(bucket[layer]["qhead"][i]) for layer in range(n_layers)],
            "h_sum": [round(float(bucket[45]["sum"][11, i, k]), 4) for k in range(3)],
            "h_src": round(float(bucket[45]["point"][11, i, 0]), 4),
            "h_first": round(float(bucket[45]["point"][11, i, 1]), 4),
            "h_global": round(float(bucket[45]["point"][11, i, 2]), 4),
            "h_query": round(float(bucket[45]["hquery"][11, i]), 4),
            "k_sum": [round(float(x), 4) for x in known_sum],
            "k_src": round(float(known_point[0]), 4),
            "k_first": round(float(known_point[1]), 4),
            "k_global": round(float(known_point[2]), 4),
            "k_query": round(known_query, 4),
        })
    return out


def winner_hit(sums, winner):
    order = sorted(range(3), key=lambda i: sums[i], reverse=True)
    return order[0] == winner and sums[winner] > sums[order[1]]


def main():
    import numpy as np

    from export_mtm_csv import chat_kwargs
    from run_followup import gpu_mem, log
    from run_scat_targeted_attr import load_model

    log("gap_query_read start")
    filt = json.loads((ROOT / "temp/src_not_first.json").read_text())
    chosen = pick(filt["rows"], n=8)
    log(f"sample {len(chosen)} / counter {filt['n']}")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

    files = {
        "train": json.loads((ROOT / "data/scat_targeted/train_challenges.json").read_text()),
        "test": json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text()),
    }
    records = []
    for row in chosen:
        ex = files[row["split"]][row["task_id"]]["train"][0]
        item = {"split": row["split"], "task_id": row["task_id"], "winner": row["winner"]}
        located = {}
        ok = True
        for mode, sample_ex in (("orig", ex), ("shift", shift_query(ex))):
            sample = locate(tokenizer, prompt_of(tokenizer, ck, sample_ex), sample_ex)
            if sample is None or sample["src_is_first"] or "ABC"[sample["win_k"]] != row["winner"]:
                ok = False
                break
            located[mode] = sample
        if not ok:
            log(f"skip {row['split']} {row['task_id']}")
            continue
        if located["orig"]["groups"] != located["shift"]["groups"] or located["orig"]["qtoks"] != located["shift"]["qtoks"]:
            log(f"skip {row['task_id']} positions moved")
            continue
        item["global_in_winner"] = located["orig"]["same"][0][0] == located["orig"]["win_k"]
        for mode in ("orig", "shift"):
            item[mode] = measure(model, tokenizer, located[mode], names, n_layers, n_heads)
        gap = " ".join(repr(p["text"]) for p in item["orig"] if p["role"] == "gap")
        ans = next(p for p in item["orig"] if p["role"] == "ans")
        log(
            f"{row['split']} {row['task_id']} win={row['winner']} gap={gap} "
            f"ans h_sum={ans['h_sum']} first={ans['h_first']} src={ans['h_src']}"
        )
        records.append(item)

    def at(rec, mode, dist):
        return next(p for p in rec[mode] if p["dist"] == dist)

    def column(dist):
        orig = [at(r, "orig", dist) for r in records if any(p["dist"] == dist for p in r["orig"])]
        shift = [at(r, "shift", dist) for r in records if any(p["dist"] == dist for p in r["shift"])]
        paired = [
            (r, at(r, "orig", dist), at(r, "shift", dist))
            for r in records
            if any(p["dist"] == dist for p in r["orig"]) and any(p["dist"] == dist for p in r["shift"])
        ]
        texts = {}
        for p in orig:
            texts[repr(p["text"])] = texts.get(repr(p["text"]), 0) + 1
        win = ["ABC".index(r["winner"]) for r, _, _ in paired]
        def pack(side):
            idx = 1 if side == "orig" else 2
            rows = [pair[idx] for pair in paired]
            h_win = [rows[i]["h_sum"][win[i]] for i in range(len(rows))]
            h_lose = [max(rows[i]["h_sum"][k] for k in range(3) if k != win[i]) for i in range(len(rows))]
            k_win = [rows[i]["k_sum"][win[i]] for i in range(len(rows))]
            k_lose = [max(rows[i]["k_sum"][k] for k in range(3) if k != win[i]) for i in range(len(rows))]
            return {
                "h_win": float(np.mean(h_win)),
                "h_lose": float(np.mean(h_lose)),
                "h_hit": float(np.mean([winner_hit(rows[i]["h_sum"], win[i]) for i in range(len(rows))])),
                "h_first": float(np.mean([p["h_first"] for p in rows])),
                "h_src": float(np.mean([p["h_src"] for p in rows])),
                "h_global": float(np.mean([p["h_global"] for p in rows])),
                "h_query": float(np.mean([p["h_query"] for p in rows])),
                "k_win": float(np.mean(k_win)),
                "k_lose": float(np.mean(k_lose)),
                "k_hit": float(np.mean([winner_hit(rows[i]["k_sum"], win[i]) for i in range(len(rows))])),
                "k_first": float(np.mean([p["k_first"] for p in rows])),
                "k_src": float(np.mean([p["k_src"] for p in rows])),
                "k_query": float(np.mean([p["k_query"] for p in rows])),
            }
        base = pack("orig")
        moved = pack("shift")
        drop = float(np.mean([
            a["h_sum"][w] - b["h_sum"][w] for (r, a, b), w in zip(paired, win)
        ])) if paired else 0.0
        qmax = np.mean([p["qmax"] for p in orig], axis=0) if orig else np.zeros(n_layers)
        hot = [int(layer) for layer, value in enumerate(qmax) if value >= 0.25]
        heads = {}
        for p in orig:
            for layer, value in enumerate(p["qmax"]):
                if value >= 0.30:
                    key = f"{layer}.{p['qhead'][layer]}"
                    heads[key] = heads.get(key, 0) + 1
        top_heads = sorted(heads.items(), key=lambda kv: kv[1], reverse=True)[:8]
        by_letter = {}
        for letter in "ABC":
            sub = [(r, a) for r, a, _ in paired if r["winner"] == letter]
            if not sub:
                continue
            by_letter[letter] = {
                "n": len(sub),
                "h_hit": float(np.mean([winner_hit(a["h_sum"], "ABC".index(r["winner"])) for r, a in sub])),
                "h_first": float(np.mean([a["h_first"] for _, a in sub])),
                "h_src": float(np.mean([a["h_src"] for _, a in sub])),
            }
        return {
            "n": len(paired),
            "texts": texts,
            "orig": {k: round(v, 3) for k, v in base.items()},
            "shift": {k: round(v, 3) for k, v in moved.items()},
            "h_win_drop": round(drop, 3),
            "query_layers_ge_0.25": hot,
            "query_top_heads": top_heads,
            "by_winner": by_letter,
            "qmax": [round(float(v), 3) for v in qmax],
        }

    dists = sorted({p["dist"] for rec in records for p in rec["orig"]})
    summary = {"n": len(records), "by_dist": {str(d): column(d) for d in dists}}
    # 只在答案格上，按赢家字母再给一行，已经含在 by_winner。
    lines = [f"样本 {len(records)} 条反例（每个 split、每个赢家各取 8 条，并保留原来的 3 条）", ""]
    for dist in dists:
        block = summary["by_dist"][str(dist)]
        name = {0: "output第一格"}.get(dist, f"往前第 {dist} 格")
        if dist == max(dists):
            name = "query最后一格"
        orig, shift = block["orig"], block["shift"]
        lines.append(
            f"{name}  n={block['n']}  token={block['texts']}"
        )
        lines.append(
            f"  (45,11) 赢家同色 {orig['h_win']:.3f} / 另一张最高 {orig['h_lose']:.3f}，选对 {orig['h_hit']:.2f}；"
            f"更早同色 {orig['h_first']:.3f}，来源 {orig['h_src']:.3f}，全场第一同色 {orig['h_global']:.3f}，看 query {orig['h_query']:.3f}"
        )
        lines.append(
            f"  query+1 后：赢家同色 {shift['h_win']:.3f} / 另一张 {shift['h_lose']:.3f}，选对 {shift['h_hit']:.2f}，"
            f"赢家同色下降 {block['h_win_drop']:.3f}"
        )
        lines.append(
            f"  已知 12 头：赢家同色 {orig['k_win']:.3f} / 另一张 {orig['k_lose']:.3f}，选对 {orig['k_hit']:.2f}；"
            f"更早同色 {orig['k_first']:.3f}，来源 {orig['k_src']:.3f}；query+1 后选对 {shift['k_hit']:.2f}"
        )
        lines.append(f"  看 query 的层（该层最高头平均 ≥ 0.25）：{block['query_layers_ge_0.25']}")
        lines.append(f"  这些位置上最常看 query 的头：{block['query_top_heads']}")
        if dist == 0:
            lines.append(f"  按赢家拆开：{block['by_winner']}")
        lines.append("")
    text = "\n".join(lines)
    print(text, flush=True)
    (ROOT / "temp/gap_query_read_report.md").write_text(text, encoding="utf-8")
    slim = []
    for rec in records:
        slim.append({
            "split": rec["split"],
            "task_id": rec["task_id"],
            "winner": rec["winner"],
            "global_in_winner": rec["global_in_winner"],
            "orig": [{k: v for k, v in p.items() if k not in ("qmax", "qmean", "qhead")} for p in rec["orig"]],
            "shift": [{k: v for k, v in p.items() if k not in ("qmax", "qmean", "qhead")} for p in rec["shift"]],
        })
    (ROOT / "temp/gap_query_read.json").write_text(
        json.dumps({"summary_n": len(records), "rows": slim, "qmax_by_dist": {
            dist: summary["by_dist"][dist]["qmax"] for dist in summary["by_dist"]
        }}, ensure_ascii=False),
        encoding="utf-8",
    )
    log("DONE")


if __name__ == "__main__":
    main()
