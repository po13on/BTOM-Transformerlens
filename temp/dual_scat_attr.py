#!/usr/bin/env python3
"""在 dual_scat 上重做两条规律的归因，并和 scat_targeted 的头比较。

答案位置：Final 看赢家里答案第一格（Copy），也看上一例答案第一格（DemoOut1）。
query 编号：每一例的 query 末格看本例赢家的第 K 格；测试的 query 末格也看上一例 query 末格。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("DUAL_GPU", "0")
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))
TEMP = ROOT / "temp"
MERGED = Path("/data0/hushengchun/qwen3-32b-lora-dual_scat-merged-fp16")
MODEL_DIR = Path("/data0/modelscope/qwen3/models/Qwen/Qwen3-32B")
STRONG = 0.15

QUERIES = ("Final", "QLast", "DemoQLast", "Demo2QLast", "Demo1QLast")
SCALAR = (
    "Copy", "WinK", "QLast", "DemoQLast", "Demo1QLast", "Demo2QLast",
    "DemoOut1", "Demo1Out1", "Demo2Out1",
    "D1K", "D2K", "D3K", "D1Copy", "D2Copy", "D3Copy",
)
LISTS = (
    "WinExceptCopy", "CopyOther", "LoserK",
    "D1Other", "D2Other", "D3Other", "D1Loser", "D2Loser", "D3Loser",
)
SITES = (
    ("示例1", "Demo1QLast", "D1K", "D1Other", "D1Loser", ()),
    ("示例2", "Demo2QLast", "D2K", "D2Other", "D2Loser", ("Demo1QLast",)),
    ("示例3", "DemoQLast", "D3K", "D3Other", "D3Loser", ("Demo2QLast", "Demo1QLast")),
    ("测试", "QLast", "WinK", "WinOther", "LoserK", ("DemoQLast", "Demo2QLast", "Demo1QLast")),
)
# 和 scat_targeted 全扫描里「强」的定义对齐的几条边。
EDGES = (
    ("Final", "Copy", "Final→Copy"),
    ("Final", "DemoOut1", "Final→DemoOut1"),
    ("Final", "Demo1Out1", "Final→Demo1Out1"),
    ("Final", "Demo2Out1", "Final→Demo2Out1"),
    ("Final", "QLast", "Final→QLast"),
    ("QLast", "DemoQLast", "QLast→DemoQLast"),
    ("QLast", "Demo1QLast", "QLast→Demo1QLast"),
    ("QLast", "Demo2QLast", "QLast→Demo2QLast"),
    ("QLast", "WinK", "QLast→WinK"),
)


def load_dual():
    import gc

    import torch
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not (MERGED / "config.json").exists():
        raise SystemExit(f"merged model missing: {MERGED}")
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR), local_files_only=True, trust_remote_code=True, use_fast=False
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    bnbconfig = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model_base = AutoModelForCausalLM.from_pretrained(
        str(MERGED),
        attn_implementation="eager",
        output_hidden_states=True,
        device_map="auto",
        quantization_config=bnbconfig,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
        local_files_only=True,
        trust_remote_code=True,
    )
    model_base.tokenizer = tokenizer
    tl_name = "/".join(MODEL_DIR.parts[-2:])
    model = HookedTransformer.from_pretrained(
        tl_name,
        hf_model=model_base,
        use_split_qkv_attention=False,
        load_in_4bit=True,
        tokenizer=tokenizer,
        device="cuda",
        device_map="auto",
        move_to_device=True,
        torch_dtype=torch.float16,
        center_writing_weights=False,
        center_unembed=False,
        fold_ln=False,
        fold_value_biases=False,
        trust_remote_code=True,
    )
    del model_base
    gc.collect()
    torch.cuda.empty_cache()
    model.device = model.cfg.device
    model.dtype = model.cfg.dtype
    return model, tokenizer


def shift_roles(roles, shift, seq_len):
    pos = {}
    for key, val in roles.items():
        if isinstance(val, int):
            pos[key] = int(val) + shift
        elif isinstance(val, list):
            pos[key] = [int(x) + shift for x in val]
    pos["WinExceptCopy"] = [t for t in pos["WinOther"] if t != pos["Copy"]] + [pos["WinK"]]
    pos["Final"] = seq_len - 1
    return pos


def main():
    import numpy as np
    import torch

    from export_mtm_csv import grid_to_text
    from run_followup import free_cuda, gold_first_token_id, gpu_mem, log, now_str

    log(f"dual_scat_attr start gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} {gpu_mem()}")
    model, tokenizer = load_dual()
    model.tokenizer = tokenizer
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    n_total = n_layers * n_heads
    log(f"loaded L={n_layers} H={n_heads} {gpu_mem()}")

    rows = [json.loads(line) for line in (TEMP / "dual_scat_adapted.jsonl").read_text().splitlines() if line.strip()]
    samples = []
    n_correct = 0
    gold_logits = []
    for row in rows:
        prompt = row["prompt"]
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        seq_len = int(tokens.shape[1])
        shift = 1 if seq_len == n_encode + 1 else 0
        pos = shift_roles(row["roles"], shift, seq_len)
        chain = [
            pos["D1K"], pos["Demo1QLast"], pos["D2K"], pos["Demo2QLast"],
            pos["D3K"], pos["DemoQLast"], pos["DemoOut1"], pos["QLast"], pos["Final"],
        ]
        if chain != sorted(chain) or not (pos["DemoOut1"] < pos["Copy"] < pos["QLast"]):
            log(f"skip {row['task_id']}: order")
            del tokens
            continue
        if not (pos["DemoOut1"] < pos["WinK"] < pos["QLast"]):
            log(f"skip {row['task_id']}: WinK order")
            del tokens
            continue
        first_digit = str(int(row["answer"][0][0]))
        got = tokenizer.decode([int(tokens[0, pos["Copy"]].item())]).strip()
        if got != first_digit:
            log(f"skip {row['task_id']}: Copy token {got!r} != {first_digit}")
            del tokens
            continue
        gold_id = gold_first_token_id(tokenizer, row["answer"])
        samples.append({"task_id": row["task_id"], "k": row["k"], "tokens": tokens, "pos": pos, "gold_id": gold_id})
        log(f"keep {len(samples)} {row['task_id']} K={row['k']} copy={row['copy_index']}")

    if len(samples) < 8:
        raise SystemExit(f"too few samples {len(samples)}")

    keys = list(SCALAR) + list(LISTS) + ["Self", "WinOther"]
    acc = {q: {k: np.zeros(n_total) for k in keys} for q in QUERIES}
    hit = {q: {k: np.zeros(n_total) for k in keys} for q in QUERIES}
    cnt = {q: {k: np.zeros(n_total, dtype=np.int32) for k in keys} for q in QUERIES}
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]

    for si, sample in enumerate(samples):
        log(f"scan {si+1}/{len(samples)} {sample['task_id']}")
        tokens = sample["tokens"]
        pos = sample["pos"]
        with torch.no_grad():
            logits, cache = model.run_with_cache(tokens, names_filter=names)
        last = logits[0, -1]
        pred = int(last.argmax().item())
        ok = pred == sample["gold_id"]
        n_correct += int(ok)
        gold_logits.append(float(last[sample["gold_id"]].item()))
        log(f"  first {'ok' if ok else 'wrong'} gold_logit={gold_logits[-1]:.3f}")
        del logits
        for layer in range(n_layers):
            pat = cache[names[layer]]
            if pat.dim() == 4:
                pat = pat[0]
            sl = slice(layer * n_heads, (layer + 1) * n_heads)
            for qname in QUERIES:
                q = pos[qname]
                rowp = pat[:, q, :]
                argmax = rowp.argmax(dim=-1)
                items = [(key, pos[key]) for key in SCALAR if key in pos and pos[key] <= q]
                items.append(("Self", q))
                for key, src in items:
                    acc[qname][key][sl] += rowp[:, src].detach().float().cpu().numpy()
                    hit[qname][key][sl] += (argmax == src).detach().float().cpu().numpy()
                    cnt[qname][key][sl] += 1
                list_keys = [k for k in LISTS if k in pos] + ["WinOther"]
                for key in list_keys:
                    srcs = [s for s in pos[key] if s <= q]
                    if not srcs:
                        continue
                    vals = rowp[:, srcs]
                    best_i = vals.argmax(dim=-1)
                    best = vals[torch.arange(vals.shape[0], device=vals.device), best_i]
                    acc[qname][key][sl] += best.detach().float().cpu().numpy()
                    picked = torch.tensor(srcs, device=argmax.device)[best_i]
                    hit[qname][key][sl] += (argmax == picked).detach().float().cpu().numpy()
                    cnt[qname][key][sl] += 1
            del pat
        del cache
        del sample["tokens"]
        if si % 4 == 3:
            free_cuda()

    def score_of(qname, key):
        out = np.full(n_total, np.nan)
        rate = np.full(n_total, np.nan)
        used = cnt[qname][key] > 0
        out[used] = acc[qname][key][used] / np.maximum(cnt[qname][key][used], 1)
        rate[used] = hit[qname][key][used] / np.maximum(cnt[qname][key][used], 1)
        return out, rate

    cached = {}

    def get_score(qname, key):
        if (qname, key) not in cached:
            cached[(qname, key)] = score_of(qname, key)
        return cached[(qname, key)]

    def rival_of(qname, target):
        mats = []
        labels = []
        contaminated = {
            "Copy": {"WinOther"},
            "WinK": {"WinExceptCopy"},
        }
        for key in list(SCALAR) + list(LISTS) + ["Self", "WinOther"]:
            if key == target or key in contaminated.get(target, ()):
                continue
            score, _ = get_score(qname, key)
            if not np.isfinite(score).any():
                continue
            mats.append(score)
            labels.append(key)
        stack = np.stack(mats, axis=0)
        filled = np.nan_to_num(stack, nan=-1.0)
        idx = filled.argmax(axis=0)
        best = filled[idx, np.arange(n_total)]
        return best, idx, labels

    def specialists(qname, target):
        score, rate = get_score(qname, target)
        best, idx, labels = rival_of(qname, target)
        mask = np.isfinite(score) & (score >= STRONG) & (score > best)
        return score, rate, mask, best, idx, labels

    def head_name(i):
        return (int(i) // n_heads, int(i) % n_heads)

    edge_info = {}
    for qname, target, name in EDGES:
        score, rate, mask, best, idx, labels = specialists(qname, target)
        ids = np.flatnonzero(mask)
        order = ids[np.argsort(-score[ids])] if len(ids) else ids
        heads = []
        for i in order:
            rival_name = labels[int(idx[i])]
            heads.append(
                {
                    "layer": head_name(i)[0],
                    "head": head_name(i)[1],
                    "score": float(score[i]),
                    "argmax_rate": float(rate[i]),
                    "rival": rival_name,
                    "rival_score": float(best[i]),
                }
            )
        ge = np.isfinite(score) & (score >= STRONG)
        edge_info[name] = {
            "query": qname,
            "key": target,
            "n_ge": int(ge.sum()),
            "n_strong": len(heads),
            "mean_strong": float(score[mask].mean()) if mask.any() else 0.0,
            "mean_argmax": float(rate[mask].mean()) if mask.any() else 0.0,
            "heads": heads,
            "score": score,
            "rate": rate,
            "mask": mask,
        }
        if heads:
            top = heads[0]
            log(
                f"{name} strong={len(heads)} ge={int(ge.sum())} "
                f"top=({top['layer']},{top['head']}) {top['score']:.3f}"
            )
        else:
            log(f"{name} strong=0 ge={int(ge.sum())}")

    site_sets = {}
    site_rows = []
    for title, qname, target, other, loser, prevs in SITES:
        target_s, target_r = get_score(qname, target)
        other_s, _ = get_score(qname, other)
        loser_s, _ = get_score(qname, loser)
        self_s, _ = get_score(qname, "Self")
        local = (target_s >= STRONG) & (target_s > other_s) & (target_s > loser_s) & (target_s > self_s)
        strict = local.copy()
        for key in prevs:
            prev_s, _ = get_score(qname, key)
            strict &= target_s > prev_s
        ids = np.flatnonzero(local)
        site_sets[title] = {
            "local": set(int(i) for i in ids),
            "strict": set(int(i) for i in np.flatnonzero(strict)),
            "score": target_s,
            "argmax": target_r,
        }
        order = np.argsort(-np.nan_to_num(target_s, nan=-1))
        top = []
        for i in order[:8]:
            if not np.isfinite(target_s[i]):
                continue
            L, H = head_name(i)
            top.append(f"({L},{H}) {target_s[i]:.3f}/{target_r[i]:.2f}")
        ge = target_s >= STRONG
        site_rows.append(
            {
                "title": title,
                "n_ge": int(np.isfinite(target_s).sum() and ge.sum()),
                "n_local": int(local.sum()),
                "n_strict": int(strict.sum()),
                "mean": float(target_s[ge].mean()) if ge.any() else 0.0,
                "argmax": float(target_r[ge].mean()) if ge.any() else 0.0,
                "top": top,
            }
        )
        log(f"{title} ge={site_rows[-1]['n_ge']} local={int(local.sum())} strict={int(strict.sum())} {top[0] if top else '-'}")

    all_four_ids = set.intersection(*(site_sets[t]["local"] for t in ("示例1", "示例2", "示例3", "测试")))
    all_four = []
    for i in sorted(all_four_ids, key=lambda i: site_sets["测试"]["score"][i], reverse=True):
        all_four.append(
            {
                "layer": head_name(i)[0],
                "head": head_name(i)[1],
                "scores": {t: float(site_sets[t]["score"][i]) for t in ("示例1", "示例2", "示例3", "测试")},
                "argmax": {t: float(site_sets[t]["argmax"][i]) for t in ("示例1", "示例2", "示例3", "测试")},
            }
        )
    log(f"all four {len(all_four)}")

    scat = json.loads((TEMP / "scan_relations_results.json").read_text())
    early = json.loads((TEMP / "query_index_early_results.json").read_text())
    scat_sets = {}
    for rel in scat["relations"]:
        if rel["tier"] != "强":
            continue
        scat_sets[rel["name"]] = [(h["layer"], h["head"]) for h in rel["heads"]]
    scat_sets["四例第K格"] = [(h["layer"], h["head"]) for h in early["all_four"]]

    def dual_set(name):
        if name == "四例第K格":
            return {(h["layer"], h["head"]) for h in all_four}
        if name == "QLast→WinK":
            # 与 scat 的「四例都成立」对比时，测试上的局部成立单列。
            return {head_name(i) for i in site_sets["测试"]["local"]}
        info = edge_info[name]
        return {(h["layer"], h["head"]) for h in info["heads"]}

    compare_names = (
        "Final→Copy",
        "Final→DemoOut1",
        "Final→Demo1Out1",
        "Final→Demo2Out1",
        "Final→QLast",
        "QLast→DemoQLast",
        "QLast→Demo2QLast",
        "QLast→Demo1QLast",
        "四例第K格",
    )
    comparisons = []
    for name in compare_names:
        old = set(map(tuple, scat_sets.get(name, [])))
        new = dual_set(name)
        both = old & new
        if name == "四例第K格":
            score = site_sets["测试"]["score"]
            rate = site_sets["测试"]["argmax"]
        else:
            score = edge_info[name]["score"]
            rate = edge_info[name]["rate"]
        old_on_dual = []
        for L, H in sorted(old, key=lambda p: -float(score[p[0] * n_heads + p[1]])):
            i = L * n_heads + H
            old_on_dual.append(
                {
                    "layer": L,
                    "head": H,
                    "dual_score": float(score[i]),
                    "dual_argmax": float(rate[i]),
                    "still": (L, H) in new,
                }
            )
        comparisons.append(
            {
                "name": name,
                "scat": len(old),
                "dual": len(new),
                "both": len(both),
                "only_scat": len(old - new),
                "only_dual": len(new - old),
                "overlap_heads": [
                    {"layer": L, "head": H, "dual_score": float(score[L * n_heads + H])}
                    for L, H in sorted(both, key=lambda p: -float(score[p[0] * n_heads + p[1]]))
                ],
                "old_on_dual": old_on_dual[:12],
                "dual_top": (all_four if name == "四例第K格" else edge_info[name]["heads"])[:12],
            }
        )
        log(f"overlap {name}: scat {len(old)} dual {len(new)} both {len(both)}")

    def slim_edge(info):
        return {k: v for k, v in info.items() if k not in ("score", "rate", "mask")}

    out = {
        "time": now_str(),
        "n": len(samples),
        "n_correct": n_correct,
        "mean_gold_logit": float(np.mean(gold_logits)),
        "task_ids": [s["task_id"] for s in samples],
        "k": [s["k"] for s in samples],
        "edges": {name: slim_edge(info) for name, info in edge_info.items()},
        "sites": site_rows,
        "all_four": all_four,
        "comparisons": comparisons,
    }
    (TEMP / "dual_scat_attr_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# dual_scat 上两条规律的头，以及和 scat_targeted 是否重合",
        "",
        f"- 时间：{out['time']}",
        f"- 模型：`/data0/hushengchun/qwen3-32b-lora-dual_scat-merged-fp16`，4bit + TransformerLens。",
        f"- 样本：{out['n']} 条。query 编号和答案编号在三条示例和测试上唯一，且互不重叠。",
        f"- 首 token 正确 {n_correct}/{out['n']}，正确格平均 logit {out['mean_gold_logit']:.3f}。",
        "- Copy 是赢家里答案第一格，不是子块左上角。第 K 格是 query 编号的最后一格。",
        "- 强：该格分数 ≥ 0.15，且高于同一 query 上其余已标注的格子（含自身）。",
        "- 第 K 格的「局部成立」与之前 scat_targeted 相同：≥ 0.15，且高于本例赢家里其他格、另外两张候选的第 K 格、以及自身。",
        "",
        "## 答案位置",
        "",
        "| 关系 | ≥0.15 | 强 | 强头平均 | 最强头 |",
        "|---|---:|---:|---:|---|",
    ]
    for name in ("Final→Copy", "Final→DemoOut1", "Final→Demo1Out1", "Final→Demo2Out1", "Final→QLast"):
        info = edge_info[name]
        top = info["heads"][0] if info["heads"] else None
        top_s = f"({top['layer']},{top['head']}) {top['score']:.3f}/{top['argmax_rate']:.2f}" if top else "—"
        lines.append(
            f"| {name} | {info['n_ge']} | {info['n_strong']} | {info['mean_strong']:.3f} / {info['mean_argmax']:.2f} | {top_s} |"
        )
    lines += [
        "",
        "## query 编号",
        "",
        "| 位置 | ≥0.15 | 局部成立 | 严格成立 | ≥0.15 的平均 | 最强头 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in site_rows:
        lines.append(
            f"| {row['title']} | {row['n_ge']} | {row['n_local']} | {row['n_strict']} | "
            f"{row['mean']:.3f} / {row['argmax']:.2f} | {row['top'][0] if row['top'] else '—'} |"
        )
    lines += [
        "",
        f"四个位置都局部成立的头：{len(all_four)} 颗。",
        "",
        "| 头 | 示例1 | 示例2 | 示例3 | 测试 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in all_four:
        lines.append(
            f"| ({r['layer']},{r['head']}) | "
            f"{r['scores']['示例1']:.3f}/{r['argmax']['示例1']:.2f} | "
            f"{r['scores']['示例2']:.3f}/{r['argmax']['示例2']:.2f} | "
            f"{r['scores']['示例3']:.3f}/{r['argmax']['示例3']:.2f} | "
            f"{r['scores']['测试']:.3f}/{r['argmax']['测试']:.2f} |"
        )
    lines += [
        "",
        "测试 query 末格看上一例 query 末格：",
        "",
        "| 关系 | 强 | 强头平均 | 最强头 |",
        "|---|---:|---:|---|",
    ]
    for name in ("QLast→DemoQLast", "QLast→Demo2QLast", "QLast→Demo1QLast", "QLast→WinK"):
        info = edge_info[name]
        top = info["heads"][0] if info["heads"] else None
        top_s = f"({top['layer']},{top['head']}) {top['score']:.3f}/{top['argmax_rate']:.2f}" if top else "—"
        lines.append(f"| {name} | {info['n_strong']} | {info['mean_strong']:.3f} / {info['mean_argmax']:.2f} | {top_s} |")
    lines += [
        "",
        "## 和 scat_targeted 同类头是否重合",
        "",
        "scat_targeted 的强头来自之前 20 条上的全扫描；四例第 K 格来自 15 条上四个位置都局部成立的 14 颗。",
        "",
        "| 类型 | scat | dual | 重合 | 只在 scat | 只在 dual |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in comparisons:
        lines.append(
            f"| {item['name']} | {item['scat']} | {item['dual']} | {item['both']} | {item['only_scat']} | {item['only_dual']} |"
        )
    lines.append("")
    for item in comparisons:
        both = item["overlap_heads"]
        shown = ", ".join(f"({h['layer']},{h['head']})" for h in both[:16]) or "无"
        if len(both) > 16:
            shown += f" 等 {len(both)} 颗"
        old = ", ".join(
            f"({h['layer']},{h['head']}) {h['dual_score']:.3f}" for h in item["old_on_dual"][:8]
        )
        lines.append(f"- {item['name']} 重合：{shown}")
        lines.append(f"  scat 上这些头在 dual 的分数（前 8）：{old}")
    text = "\n".join(lines) + "\n"
    (TEMP / "dual_scat_attr_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
