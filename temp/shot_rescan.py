#!/usr/bin/env python3
"""同一批题上，把已找到的强头在 3/2/1 条示例下重测对应格。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))
TEMP = ROOT / "temp"

# 关系名, json 里的组, 各条数下要量的 (query, key)。
# 两条时「上一例」改成示例 1；一条时没有上一例。
# 示例 2 在两条里变成最后一例，所以对应格改记到 DemoOut* / DemoQLast。
SPECS = [
    ("Final→Copy", "Final→Copy", {"3": ("Final", "Copy"), "2": ("Final", "Copy"), "1": ("Final", "Copy")}),
    ("Final→最后一例首位", "Final→DemoOut1", {"3": ("Final", "DemoOut1"), "2": ("Final", "DemoOut1"), "1": ("Final", "DemoOut1")}),
    ("Final→示例1首位", "Final→Demo1Out1", {"3": ("Final", "Demo1Out1"), "2": ("Final", "Demo1Out1"), "1": ("Final", "DemoOut1")}),
    ("Final→示例2首位", "Final→Demo2Out1", {"3": ("Final", "Demo2Out1"), "2": ("Final", "DemoOut1"), "1": None}),
    ("Final→最后一例写出前", "Final→DemoOut1-", {"3": ("Final", "DemoOut1-"), "2": ("Final", "DemoOut1-"), "1": ("Final", "DemoOut1-")}),
    ("Final→示例1写出前", "Final→Demo1Out1-", {"3": ("Final", "Demo1Out1-"), "2": ("Final", "Demo1Out1-"), "1": ("Final", "DemoOut1-")}),
    ("Final→示例2写出前", "Final→Demo2Out1-", {"3": ("Final", "Demo2Out1-"), "2": ("Final", "DemoOut1-"), "1": None}),
    ("Final→QLast", "Final→QLast", {"3": ("Final", "QLast"), "2": ("Final", "QLast"), "1": ("Final", "QLast")}),
    ("末例首位→上一例首位", "DemoOut1→Demo2Out1", {"3": ("DemoOut1", "Demo2Out1"), "2": ("DemoOut1", "Demo1Out1"), "1": None}),
    ("末例首位→示例1首位", "DemoOut1→Demo1Out1", {"3": ("DemoOut1", "Demo1Out1"), "2": ("DemoOut1", "Demo1Out1"), "1": None}),
    ("末例末位→上一例末位", "DemoOutN→Demo2OutN", {"3": ("DemoOutN", "Demo2OutN"), "2": ("DemoOutN", "Demo1OutN"), "1": None}),
    ("末例末位→示例1末位", "DemoOutN→Demo1OutN", {"3": ("DemoOutN", "Demo1OutN"), "2": ("DemoOutN", "Demo1OutN"), "1": None}),
    ("末格前→上一例末格", "DemoOutN-→Demo2OutN", {"3": ("DemoOutN-", "Demo2OutN"), "2": ("DemoOutN-", "Demo1OutN"), "1": None}),
    ("末格前→示例1末格", "DemoOutN-→Demo1OutN", {"3": ("DemoOutN-", "Demo1OutN"), "2": ("DemoOutN-", "Demo1OutN"), "1": None}),
    ("示例2末格前→示例1末格", "Demo2OutN-→Demo1OutN", {"3": ("Demo2OutN-", "Demo1OutN"), "2": ("DemoOutN-", "Demo1OutN"), "1": None}),
    ("QLast→最后一例Query末位", "QLast→DemoQLast", {"3": ("QLast", "DemoQLast"), "2": ("QLast", "DemoQLast"), "1": ("QLast", "DemoQLast")}),
    ("QLast→示例1 Query末位", "QLast→Demo1QLast", {"3": ("QLast", "Demo1QLast"), "2": ("QLast", "Demo1QLast"), "1": ("QLast", "DemoQLast")}),
    ("QLast→示例2 Query末位", "QLast→Demo2QLast", {"3": ("QLast", "Demo2QLast"), "2": ("QLast", "DemoQLast"), "1": None}),
]
# 一条示例时，归纳头改到 Final 上看唯一示例的哪一格。
ONE_SHOT_FINAL = {
    "末例首位→上一例首位": ("Final", "DemoOut1"),
    "末例末位→上一例末位": ("Final", "DemoOutN"),
    "末格前→上一例末格": ("Final", "DemoOutN"),
    "示例2末格前→示例1末格": ("Final", "DemoOutN"),
}


def positions_of(loc: dict, seq_len: int) -> dict[str, int]:
    pos = {}
    for key, val in loc.items():
        if isinstance(val, int) and 0 <= int(val) < seq_len:
            pos[key] = int(val)
    if "DemoOutN" in pos and pos["DemoOutN"] - 1 >= 0:
        pos["DemoOutN-"] = pos["DemoOutN"] - 1
    if "Demo2OutN" in pos and pos["Demo2OutN"] - 1 >= 0:
        pos["Demo2OutN-"] = pos["Demo2OutN"] - 1
    if "Final" in pos:
        pos["Final"] = seq_len - 1
    return pos


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import (
        apply_bos_shift,
        build_prompt,
        free_cuda,
        gold_first_token_id,
        gpu_mem,
        locate_and_alias,
        log,
        make_two_shot_task,
        now_str,
    )
    from run_oneshot import locate_one, make_one_shot_task
    from run_scat_targeted_attr import load_model

    os.environ["CUDA_VISIBLE_DEVICES"] = "2"
    log("shot_rescan start")
    payload = json.loads((TEMP / "scan_relations_results.json").read_text())
    by_name = {r["name"]: r for r in payload["relations"]}
    task_ids = payload["task_ids"]

    groups = []
    layers = set()
    for title, src, edges in SPECS:
        rel = by_name[src]
        if rel["tier"] != "强":
            raise SystemExit(f"{src} tier={rel['tier']}")
        heads = [(int(h["layer"]), int(h["head"])) for h in rel["heads"]]
        groups.append(
            {
                "title": title,
                "source": src,
                "edges": edges,
                "heads": heads,
                "stored_mean": sum(h["score"] for h in rel["heads"]) / len(heads),
            }
        )
        layers.update(L for L, _ in heads)
    layers = sorted(layers)
    log(f"groups={len(groups)} head_slots={sum(len(g['heads']) for g in groups)} layers={len(layers)}")

    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())

    samples = []
    correct = {"3": 0, "2": 0, "1": 0}
    for tid in task_ids:
        task = challenges[tid]
        gold = solutions[tid][0]
        gold_id = gold_first_token_id(tokenizer, gold)
        packed = {"task_id": tid, "shots": {}}
        for shot, maker, locator in (
            ("3", lambda t: t, lambda p, t: locate_and_alias(p, t, tokenizer, two_shot=False)),
            ("2", make_two_shot_task, lambda p, t: locate_and_alias(p, t, tokenizer, two_shot=True)),
            ("1", make_one_shot_task, lambda p, t: locate_one(p, t, tokenizer)),
        ):
            t = maker(dict(task))
            t["test"] = [dict(t["test"][0])]
            t["test"][0]["output"] = [[int(v) for v in row] for row in gold]
            prompt = build_prompt(t, tokenizer, ck)
            spans = locator(prompt, t)
            n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
            tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
            seq_len = int(tokens.shape[1])
            loc = apply_bos_shift(spans, n_encode, seq_len)
            pos = positions_of(loc, seq_len)
            with torch.no_grad():
                logits = model(tokens)
            ok = int(logits[0, -1].argmax().item()) == gold_id
            correct[shot] += int(ok)
            del logits
            packed["shots"][shot] = {"tokens": tokens, "pos": pos}
        samples.append(packed)
        log(f"keep {len(samples)}/{len(task_ids)} {tid} {gpu_mem()}")

    log(
        "first-token "
        + " ".join(f"{k}={correct[k]}/{len(samples)}" for k in ("3", "2", "1"))
    )

    for group in groups:
        n = len(group["heads"])
        group["acc"] = {s: np.zeros(n, dtype=np.float64) for s in "321"}
        group["hit"] = {s: np.zeros(n, dtype=np.float64) for s in "321"}
        group["cnt"] = {s: np.zeros(n, dtype=np.int32) for s in "321"}
        group["acc_final"] = np.zeros(n, dtype=np.float64)
        group["hit_final"] = np.zeros(n, dtype=np.float64)
        group["cnt_final"] = np.zeros(n, dtype=np.int32)

    by_layer: dict[int, list[tuple[int, int, int]]] = {}
    for gi, group in enumerate(groups):
        for hi, (layer, head) in enumerate(group["heads"]):
            by_layer.setdefault(layer, []).append((gi, hi, head))

    queries_needed = {"Final", "DemoOut1", "DemoOutN", "DemoOutN-", "Demo2OutN-", "QLast"}

    for si, sample in enumerate(samples):
        log(f"scan {si+1}/{len(samples)} {sample['task_id']} {gpu_mem()}")
        for shot in ("3", "2", "1"):
            tokens = sample["shots"][shot]["tokens"]
            pos = sample["shots"][shot]["pos"]
            for layer in layers:
                name = f"blocks.{layer}.attn.hook_pattern"
                with torch.no_grad():
                    _, cache = model.run_with_cache(tokens, names_filter=[name])
                pat = cache[name]
                if pat.dim() == 4:
                    pat = pat[0]
                rows = {}
                argmax = {}
                for qname, qpos in pos.items():
                    if qname not in queries_needed:
                        continue
                    rows[qname] = pat[:, qpos, :]
                    argmax[qname] = rows[qname].argmax(dim=-1)
                for gi, hi, head in by_layer[layer]:
                    group = groups[gi]
                    edge = group["edges"][shot]
                    if edge is not None:
                        qname, kname = edge
                        if qname in rows and kname in pos and pos[kname] <= pos[qname]:
                            kpos = pos[kname]
                            group["acc"][shot][hi] += float(rows[qname][head, kpos].item())
                            group["hit"][shot][hi] += float(int(argmax[qname][head].item()) == kpos)
                            group["cnt"][shot][hi] += 1
                    if shot == "1" and group["title"] in ONE_SHOT_FINAL:
                        qname, kname = ONE_SHOT_FINAL[group["title"]]
                        if qname in rows and kname in pos and pos[kname] <= pos[qname]:
                            kpos = pos[kname]
                            group["acc_final"][hi] += float(rows[qname][head, kpos].item())
                            group["hit_final"][hi] += float(int(argmax[qname][head].item()) == kpos)
                            group["cnt_final"][hi] += 1
                del cache, pat, rows, argmax
            free_cuda()
        for shot in ("3", "2", "1"):
            del sample["shots"][shot]["tokens"]
        free_cuda()

    def pack(acc, hit, cnt):
        n = int(cnt.sum())
        if n == 0:
            return None
        # 先按头平均，再对有样本的头平均，避免个别缺格的头被丢掉后分母错。
        means = []
        rates = []
        ge = 0
        used = 0
        for i in range(len(cnt)):
            if cnt[i] == 0:
                continue
            used += 1
            m = float(acc[i] / cnt[i])
            means.append(m)
            rates.append(float(hit[i] / cnt[i]))
            ge += int(m >= 0.15)
        return {
            "n_heads": used,
            "n_obs": n,
            "score": sum(means) / len(means),
            "argmax": sum(rates) / len(rates),
            "n_ge_015": ge,
        }

    rows = []
    for group in groups:
        rec = {
            "title": group["title"],
            "source": group["source"],
            "n_heads": len(group["heads"]),
            "stored_mean": group["stored_mean"],
            "shots": {s: pack(group["acc"][s], group["hit"][s], group["cnt"][s]) for s in "321"},
        }
        if group["title"] in ONE_SHOT_FINAL:
            rec["one_final"] = pack(group["acc_final"], group["hit_final"], group["cnt_final"])
            rec["one_final_edge"] = "→".join(ONE_SHOT_FINAL[group["title"]])
        rows.append(rec)
        s3 = rec["shots"]["3"]
        log(
            f"{group['title']} stored={group['stored_mean']:.3f} "
            f"re={s3['score']:.3f}" if s3 else f"{group['title']} missing 3"
        )

    out = {
        "time": now_str(),
        "n": len(samples),
        "task_ids": task_ids,
        "first_token_correct": correct,
        "rows": rows,
    }
    (TEMP / "shot_rescan_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(out)
    print("DONE", flush=True)


def cell(stat) -> str:
    if not stat:
        return "—"
    return f"{stat['score']:.3f} / {stat['argmax']:.2f}"


def write_report(out: dict) -> None:
    n = out["n"]
    c = out["first_token_correct"]
    lines = [
        "# 3/2/1 条示例下已找到强头的变化",
        "",
        f"- 时间：{out['time']}",
        f"- 同一批 {n} 题，就是全头扫描用的那一批。每题各做 3 条、2 条、1 条示例。",
        f"- 第一格仍正确：3 条 {c['3']}/{n}，2 条 {c['2']}/{n}，1 条 {c['1']}/{n}。",
        "- 头是各关系里分数 ≥ 0.15 且高于对照格的强头。格子是「分数 / 最高点落在该格的比例」。",
        "- 两条示例删掉原来的示例 3。最后一例变成原示例 2，上一例变成示例 1。",
        "- 一条示例只留原示例 1。没有上一例的关系不填。示例 1 的格子改记在最后一例上，因为这时它就是最后一例。",
        "",
        "| 关系 | 头数 | 3 条 | 2 条 | 1 条 |",
        "|---|---:|---:|---:|---:|",
    ]
    for rec in out["rows"]:
        lines.append(
            f"| {rec['title']} | {rec['n_heads']} | {cell(rec['shots']['3'])} | "
            f"{cell(rec['shots']['2'])} | {cell(rec['shots']['1'])} |"
        )
    lines += [
        "",
        "## 一条示例时，归纳头改看 Final",
        "",
        "这些头在三条示例里的 query 不是 Final。一条示例没有上一例，改量它们在 Final 上看唯一示例的 Output。",
        "",
        "| 原关系 | 头数 | Final 上看的格 | 分数 / 最高点 |",
        "|---|---:|---|---:|",
    ]
    for rec in out["rows"]:
        if "one_final" not in rec:
            continue
        lines.append(
            f"| {rec['title']} | {rec['n_heads']} | {rec['one_final_edge']} | {cell(rec['one_final'])} |"
        )
    lines.append("")
    text = "\n".join(lines) + "\n"
    (TEMP / "shot_rescan_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
