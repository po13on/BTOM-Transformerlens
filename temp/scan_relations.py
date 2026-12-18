#!/usr/bin/env python3
"""全头扫描已定义的注意关系，按关系分组消融，并记下每一颗头。"""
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
TARGET_N = 20
STRONG = 0.15
WEAK = 0.05

# 每个 query 上要比较的 key。同名 key 是 self，只作对照，不单独成组。
QUERIES = {
    "Final": [
        "Copy", "WinDigit", "DemoCopy", "QLast", "DemoQLast", "Demo1QLast", "Demo2QLast",
        "DemoOut1", "DemoOutN", "Demo1Out1", "Demo1OutN", "Demo2Out1", "Demo2OutN",
        "DemoOut1-", "Demo1Out1-", "Demo2Out1-", "Final",
    ],
    "QLast": [
        "Copy", "WinDigit", "DemoCopy", "DemoQLast", "Demo1QLast", "Demo2QLast",
        "DemoOut1", "DemoOutN", "Demo1Out1", "Demo1OutN", "Demo2Out1", "Demo2OutN",
        "QLast",
    ],
    "DemoOut1": [
        "Demo1Out1", "Demo2Out1", "Demo1OutN", "Demo2OutN",
        "DemoOut1-", "Demo1Out1-", "Demo2Out1-",
        "DemoQLast", "Demo1QLast", "Demo2QLast", "DemoOut1",
    ],
    "DemoOutN": [
        "Demo1Out1", "Demo2Out1", "Demo1OutN", "Demo2OutN", "DemoOut1",
        "DemoQLast", "Demo1QLast", "Demo2QLast", "DemoOutN",
    ],
    "DemoOutN-": [
        "Demo1Out1", "Demo2Out1", "Demo1OutN", "Demo2OutN", "DemoOut1",
        "DemoOut1-", "Demo1Out1-", "Demo2Out1-",
        "DemoQLast", "Demo1QLast", "Demo2QLast", "DemoOutN-",
    ],
    "Demo2OutN-": [
        "Demo1Out1", "Demo1OutN", "Demo2Out1", "Demo1Out1-", "Demo2Out1-",
        "Demo1QLast", "Demo2QLast", "Demo2OutN-",
    ],
}
REQUIRED = (
    "Copy", "QLast", "DemoOut1", "DemoOutN", "Demo1Out1", "Demo1OutN",
    "Demo2Out1", "Demo2OutN", "DemoOut1-", "Demo1Out1-", "Demo2Out1-", "DemoQLast",
)
SITES = ("Final", "QLast", "DemoOut1", "DemoOutN", "DemoOutN-", "Demo2OutN-")


def derive_positions(loc: dict, seq_len: int) -> dict[str, int] | None:
    pos = {}
    for key, val in loc.items():
        if isinstance(val, int) and 0 <= int(val) < seq_len:
            pos[key] = int(val)
    if "DemoOutN" not in pos or "Demo2OutN" not in pos:
        return None
    nminus = pos["DemoOutN"] - 1
    d2minus = pos["Demo2OutN"] - 1
    if nminus < 0 or d2minus < 0:
        return None
    pos["DemoOutN-"] = nminus
    pos["Demo2OutN-"] = d2minus
    if any(k not in pos for k in REQUIRED):
        return None
    if pos.get("Final") != seq_len - 1:
        return None
    for site in ("DemoOut1", "DemoOutN", "QLast"):
        if pos[site] + 1 >= seq_len:
            return None
    return pos


def visible_keys(pos: dict[str, int], qname: str) -> dict[str, int]:
    qpos = pos[qname]
    out = {}
    for key in QUERIES[qname]:
        if key not in pos:
            continue
        kpos = pos[key]
        if kpos <= qpos:
            out[key] = kpos
    return out


def main():
    import numpy as np

    from ablate_role import forward_logits
    from export_mtm_csv import chat_kwargs
    from run_followup import (
        apply_bos_shift,
        build_prompt,
        free_cuda,
        gold_first_token_id,
        gpu_mem,
        locate_and_alias,
        log,
        now_str,
    )
    from run_scat_targeted_attr import load_model

    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    log("scan_relations start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())

    samples = []
    for tid, task in challenges.items():
        if len(samples) >= TARGET_N:
            break
        if tid not in solutions:
            continue
        gold = solutions[tid][0]
        task = dict(task)
        task["test"] = [dict(task["test"][0])]
        task["test"][0]["output"] = [[int(v) for v in row] for row in gold]
        prompt = build_prompt(task, tokenizer, ck)
        spans = locate_and_alias(prompt, task, tokenizer, two_shot=False)
        gold_id = gold_first_token_id(tokenizer, gold)
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        seq_len = int(tokens.shape[1])
        loc = apply_bos_shift(spans, n_encode, seq_len)
        pos = derive_positions(loc, seq_len)
        if pos is None:
            del tokens
            continue
        queries = {}
        keys = {}
        try:
            for qname in QUERIES:
                queries[qname] = pos[qname]
                keys[qname] = visible_keys(pos, qname)
        except KeyError:
            del tokens
            continue
        base_logits = forward_logits(model, tokens, [])
        if int(base_logits[0, -1].argmax().item()) != gold_id:
            del tokens, base_logits
            continue
        ids = tokens[0]
        golds = {
            "Final": gold_id,
            "QLast": int(ids[pos["QLast"] + 1].item()),
            "DemoOut1": int(ids[pos["DemoOut1"] + 1].item()),
            "DemoOutN": int(ids[pos["DemoOutN"] + 1].item()),
            "DemoOutN-": int(ids[pos["DemoOutN"]].item()),
            "Demo2OutN-": int(ids[pos["Demo2OutN"]].item()),
        }
        base = {
            site: float(base_logits[0, pos[site], golds[site]].item()) for site in SITES
        }
        del base_logits
        samples.append(
            {
                "task_id": tid,
                "tokens": tokens,
                "pos": pos,
                "queries": queries,
                "keys": keys,
                "golds": golds,
                "base": base,
            }
        )
        log(f"keep {len(samples)}/{TARGET_N} {tid} {gpu_mem()}")

    if len(samples) < TARGET_N:
        raise SystemExit(f"only kept {len(samples)}")

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    acc = {
        q: {k: np.zeros((n_layers, n_heads), dtype=np.float64) for k in QUERIES[q]}
        for q in QUERIES
    }
    hits = {
        q: {k: np.zeros((n_layers, n_heads), dtype=np.int32) for k in QUERIES[q]}
        for q in QUERIES
    }
    cnt = {q: {k: 0 for k in QUERIES[q]} for q in QUERIES}

    import torch

    for i, sample in enumerate(samples):
        log(f"scan {i+1}/{len(samples)} {sample['task_id']} {gpu_mem()}")
        tokens = sample["tokens"]
        for layer in range(n_layers):
            name = f"blocks.{layer}.attn.hook_pattern"
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens, names_filter=[name])
            pat = cache[name]
            if pat.dim() == 4:
                pat = pat[0]
            for qname, qpos in sample["queries"].items():
                row = pat[:, qpos, :]
                argmax = row.argmax(dim=-1)
                for kname, kpos in sample["keys"][qname].items():
                    acc[qname][kname][layer] += row[:, kpos].detach().float().cpu().numpy()
                    hits[qname][kname][layer] += (argmax == kpos).detach().cpu().numpy().astype(np.int32)
            del cache, pat, row, argmax
            if layer % 16 == 15:
                free_cuda()
        for qname, keymap in sample["keys"].items():
            for kname in keymap:
                cnt[qname][kname] += 1
        free_cuda()

    n = len(samples)
    relations = []
    for qname, key_names in QUERIES.items():
        full = [k for k in key_names if cnt[qname][k] == n]
        if qname not in full:
            log(f"skip query {qname}: self not on every sample")
            continue
        means = {}
        rates = {}
        for kname in full:
            means[kname] = acc[qname][kname] / cnt[qname][kname]
            rates[kname] = hits[qname][kname] / cnt[qname][kname]
        for kname in full:
            if kname == qname:
                continue
            strong = []
            weak = []
            for layer in range(n_layers):
                for head in range(n_heads):
                    score = float(means[kname][layer, head])
                    others = {
                        other: float(means[other][layer, head])
                        for other in full
                        if other != kname
                    }
                    rival_name = max(others, key=others.get)
                    rival = others[rival_name]
                    if not (score > rival):
                        continue
                    rec = {
                        "layer": layer,
                        "head": head,
                        "score": score,
                        "argmax_rate": float(rates[kname][layer, head]),
                        "rival": rival_name,
                        "rival_score": rival,
                    }
                    if score >= STRONG:
                        strong.append(rec)
                    elif score >= WEAK:
                        weak.append(rec)
            strong.sort(key=lambda d: d["score"], reverse=True)
            weak.sort(key=lambda d: d["score"], reverse=True)
            if not strong and not weak:
                best = float(means[kname].max())
                relations.append(
                    {
                        "name": f"{qname}→{kname}",
                        "query": qname,
                        "key": kname,
                        "tier": "无",
                        "heads": [],
                        "weak": [],
                        "best": best,
                    }
                )
                continue
            tier = "强" if strong else "弱"
            relations.append(
                {
                    "name": f"{qname}→{kname}",
                    "query": qname,
                    "key": kname,
                    "tier": tier,
                    "heads": strong if strong else weak,
                    "weak": weak if strong else [],
                    "best": (strong or weak)[0]["score"],
                }
            )
            log(
                f"{qname}→{kname} 强={len(strong)} 弱={len(weak)} "
                f"top={relations[-1]['best']:.3f}"
            )

    # 有头的关系才消融。无头的关系留在清单里，消融表不占一行空转。
    summary = []
    for rel in relations:
        heads = [(h["layer"], h["head"]) for h in rel["heads"]]
        if not heads:
            rel["ablation"] = None
            continue
        site = rel["query"]
        deltas = []
        final_deltas = []
        site_ok = 0
        final_ok = 0
        for sample in samples:
            logits = forward_logits(model, sample["tokens"], heads)
            spos = sample["pos"][site]
            sg = sample["golds"][site]
            deltas.append(float(logits[0, spos, sg].item()) - sample["base"][site])
            site_ok += int(int(logits[0, spos].argmax().item()) == sg)
            fpos = sample["pos"]["Final"]
            fg = sample["golds"]["Final"]
            final_deltas.append(float(logits[0, fpos, fg].item()) - sample["base"]["Final"])
            final_ok += int(int(logits[0, fpos].argmax().item()) == fg)
            del logits
        rec = {
            "mean_base": sum(s["base"][site] for s in samples) / n,
            "mean_delta": sum(deltas) / n,
            "site_still": site_ok,
            "mean_final_base": sum(s["base"]["Final"] for s in samples) / n,
            "mean_final_delta": sum(final_deltas) / n,
            "final_still": final_ok,
        }
        rel["ablation"] = rec
        summary.append(rel)
        log(
            f"ablate {rel['name']} n={len(heads)} tier={rel['tier']} "
            f"d={rec['mean_delta']:+.3f} dFinal={rec['mean_final_delta']:+.3f} "
            f"final={final_ok}/{n}"
        )
        free_cuda()

    for sample in samples:
        del sample["tokens"]

    payload = {
        "time": now_str(),
        "n": n,
        "strong": STRONG,
        "weak": WEAK,
        "task_ids": [s["task_id"] for s in samples],
        "relations": relations,
    }
    (TEMP / "scan_relations_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(payload)
    print("DONE", flush=True)


def head_line(rec: dict) -> str:
    return (
        f"| ({rec['layer']},{rec['head']}) | {rec['score']:.4f} | {rec['argmax_rate']:.2f} | "
        f"{rec['rival']} | {rec['rival_score']:.4f} |"
    )


def write_report(payload: dict) -> None:
    n = payload["n"]
    lines = [
        "# 各注意关系的全头扫描与消融",
        "",
        f"- 时间：{payload['time']}",
        f"- 样本：3 条示例、基线第一格正确，n={n}。",
        f"- 样本编号：{', '.join(payload['task_ids'])}。",
        "- 64 层 × 64 头都量过。分数是该 query 对目标格的注意力质量。",
        f"- 强：分数 ≥ {payload['strong']}，且高于同一 query 上其余每一格（含自身）。",
        f"- 弱：分数 ≥ {payload['weak']} 且同样高于其余格，但不到 {payload['strong']}。",
        "- 消融用强头。某条关系没有强头时，改用弱头，表里档位写「弱」。",
        "- Δ 是这条关系的 query 位置上、下一个金标 token 的 logit 变化。第一格 Δ 是测试答案第一格。",
        "",
        "## 消融",
        "",
        "| 关系 | 档 | 头数 | 计分位置 | 基线 logit | Δ | 该位置仍正确 | 第一格 Δ | 第一格仍正确 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    ablated = [r for r in payload["relations"] if r.get("ablation")]
    ablated.sort(key=lambda r: r["ablation"]["mean_final_delta"])
    for rel in ablated:
        a = rel["ablation"]
        lines.append(
            f"| {rel['name']} | {rel['tier']} | {len(rel['heads'])} | {rel['query']} | "
            f"{a['mean_base']:.2f} | {a['mean_delta']:+.3f} | {a['site_still']}/{n} | "
            f"{a['mean_final_delta']:+.3f} | {a['final_still']}/{n} |"
        )

    lines += ["", "## 没有收到头的关系", ""]
    empty = [r for r in payload["relations"] if r["tier"] == "无"]
    if empty:
        for rel in empty:
            lines.append(f"- {rel['name']}：最高 {rel['best']:.4f}")
    else:
        lines.append("- 无")

    lines += ["", "## 分组清单", ""]
    for rel in payload["relations"]:
        if rel["tier"] == "无":
            continue
        lines.append(f"### {rel['name']}")
        lines.append("")
        lines.append(f"强头 {len(rel['heads']) if rel['tier'] == '强' else 0}，消融用的是{rel['tier']}头。")
        lines.append("")
        lines.append("| 头 | 分数 | 最高点落在目标格 | 最强对照 | 对照分数 |")
        lines.append("|---|---:|---:|---|---:|")
        for rec in rel["heads"]:
            lines.append(head_line(rec))
        weak = rel.get("weak") or []
        if weak:
            lines.append("")
            lines.append(f"另有弱头 {len(weak)}，没有放进这次消融。")
            lines.append("")
            lines.append("| 头 | 分数 | 最高点落在目标格 | 最强对照 | 对照分数 |")
            lines.append("|---|---:|---:|---|---:|")
            for rec in weak:
                lines.append(head_line(rec))
        lines.append("")

    text = "\n".join(lines) + "\n"
    (TEMP / "scan_relations_report.md").write_text(text, encoding="utf-8")
    print(text[:4000], flush=True)


if __name__ == "__main__":
    main()
