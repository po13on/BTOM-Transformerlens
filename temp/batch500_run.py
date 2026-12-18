#!/usr/bin/env python3
"""分批跑 500 条。--which scatter|grid。每 20 条写一次检查点。"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("DUAL_GPU", "0")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["DUAL_GPU"]
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))
STRONG = 0.15
MERGED = {
    "scatter": Path("/data0/hushengchun/qwen3-32b-lora-dual_scat-merged-fp16"),
    "grid": Path("/data0/hushengchun/qwen3-32b-lora-scat_targeted-merged-fp16"),
}
KNOWN = {
    "scatter": {
        "q_prev": [(41, 14), (45, 33)],
        "q_demo2": [(42, 51)],
        "q_demo1": [(42, 48)],
        "q_k": [(48, 3), (45, 11), (45, 8), (45, 14)],
        "k_out": [(44, 38), (39, 47)],
        "k_prev": [(42, 48)],
        "final_qlast": [(41, 36), (51, 20)],
        "final_prev_out": [(47, 20), (41, 11), (41, 15)],
        "final_copy": [(55, 39), (58, 60), (54, 22)],
        "final_ex1_out": [(47, 17), (41, 10)],
    },
    "grid": {
        "q_prev": [(41, 14), (42, 48), (42, 51)],
        "q_k": [(48, 3)],
        "k_out": [(27, 20)],
        "k_prev": [],
        "final_qlast": [(51, 16), (47, 43), (51, 20)],
        "final_prev_out": [(41, 32), (41, 15), (41, 11)],
        "final_copy": [(54, 22), (52, 51), (55, 39)],
        "out_src": [(45, 11)],
    },
}


def load_model(kind):
    import gc

    import torch
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_dir = Path("/data0/modelscope/qwen3/models/Qwen/Qwen3-32B")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True, use_fast=False)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(
        str(MERGED[kind]), attn_implementation="eager", output_hidden_states=True, device_map="auto",
        quantization_config=bnb, low_cpu_mem_usage=True, torch_dtype=torch.float16, local_files_only=True, trust_remote_code=True,
    )
    model = HookedTransformer.from_pretrained(
        "/".join(model_dir.parts[-2:]), hf_model=base, use_split_qkv_attention=False, load_in_4bit=True,
        tokenizer=tokenizer, device="cuda", device_map="auto", move_to_device=True, torch_dtype=torch.float16,
        center_writing_weights=False, center_unembed=False, fold_ln=False, fold_value_biases=False, trust_remote_code=True,
    )
    del base
    gc.collect()
    torch.cuda.empty_cache()
    return model, tokenizer


def max_at(row, idxs):
    import numpy as np

    if not idxs:
        return np.zeros(row.shape[0])
    return row[:, idxs].max(axis=1)


def at(row, idx):
    return row[:, idx]


def main():
    import numpy as np
    import torch

    from run_followup import gpu_mem, log

    kind = sys.argv[1]
    prep = ROOT / f"temp/batch500_{kind}_prep.jsonl"
    ckpt = ROOT / f"temp/batch500_{kind}.json"
    rows = [json.loads(line) for line in prep.read_text().splitlines() if line.strip()]
    done = {}
    if ckpt.exists():
        done = json.loads(ckpt.read_text())
    seen = set(done.get("task_ids") or [])
    log(f"batch500 {kind} gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} prep={len(rows)} done={len(seen)} {gpu_mem()}")
    model, tokenizer = load_model(kind)
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    n_total = n_layers * n_heads
    hook_names = [f"blocks.{i}.attn.hook_pattern" for i in range(n_layers)]
    rel_names = [
        "final_copy", "final_prev_out", "final_ex1_out", "final_qlast",
        "q_prev", "q_demo2", "q_demo1", "q_k", "q_k_all4",
        "k_prev", "k_out", "out_src",
    ]
    acc = {name: np.zeros(n_total) for name in rel_names}
    strong = {name: np.zeros(n_total, dtype=np.int32) for name in rel_names}
    counts = {name: 0 for name in rel_names}
    if done.get("acc"):
        for name in rel_names:
            if name in done["acc"]:
                acc[name] = np.array(done["acc"][name], dtype=float)
                strong[name] = np.array(done["strong"][name], dtype=np.int32)
                counts[name] = int(done["counts"][name])
    task_ids = list(done.get("task_ids") or [])

    def save():
        payload = {
            "kind": kind,
            "n_prep": len(rows),
            "task_ids": task_ids,
            "counts": counts,
            "acc": {k: v.tolist() for k, v in acc.items()},
            "strong": {k: v.tolist() for k, v in strong.items()},
        }
        ckpt.write_text(json.dumps(payload), encoding="utf-8")

    for si, row in enumerate(rows):
        if row["task_id"] in seen:
            continue
        pos = {k: v for k, v in row["pos"].items()}
        n_encode = len(tokenizer.encode(row["prompt"], add_special_tokens=False))
        tokens = model.to_tokens(row["prompt"], prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        seq = int(tokens.shape[1])

        def idx(key):
            val = pos[key]
            if isinstance(val, list):
                return [int(x) + shift for x in val]
            return int(val) + shift

        pos_i = {k: idx(k) for k in pos}
        pos_i["Final"] = seq - 1
        pos_i["SelfFinal"] = seq - 1
        with torch.no_grad():
            cache = model.run_with_cache(tokens, names_filter=hook_names)[1]

        def vec(qkey):
            q = pos_i[qkey]
            parts = []
            for layer in range(n_layers):
                pat = cache[hook_names[layer]]
                if pat.dim() == 4:
                    pat = pat[0]
                parts.append(pat[:, q, :].detach().float().cpu().numpy())
            return np.concatenate(parts, axis=0)

        def add(name, score, rival):
            acc[name] += score
            strong[name] += ((score >= STRONG) & (score > rival)).astype(np.int32)
            counts[name] += 1

        final = vec("Final")
        qlast = vec("QLast")
        d1q, d2q, d3q = vec("Demo1QLast"), vec("Demo2QLast"), vec("DemoQLast")
        d2k = vec("D2K")
        copy_rival_parts = [at(final, pos_i["DemoOut1"]), at(final, pos_i["QLast"]), at(final, pos_i["Final"])]
        prev_parts = [at(final, pos_i["Demo1Out1"]), at(final, pos_i["Demo2Out1"]), at(final, pos_i["QLast"]), at(final, pos_i["Final"])]
        ex1_parts = [at(final, pos_i["DemoOut1"]), at(final, pos_i["Demo2Out1"]), at(final, pos_i["Final"])]
        qlast_parts = [at(final, pos_i["DemoOut1"]), at(final, pos_i["Final"])]
        if "Copy" in pos_i:
            except_copy = [t for t in pos_i["WinOther"] + [pos_i["WinK"]] if t != pos_i["Copy"]]
            copy_rival_parts.append(max_at(final, except_copy))
            prev_parts.append(at(final, pos_i["Copy"]))
            ex1_parts.append(at(final, pos_i["Copy"]))
            qlast_parts.append(at(final, pos_i["Copy"]))
            add("final_copy", at(final, pos_i["Copy"]), np.maximum.reduce(copy_rival_parts))
        add("final_prev_out", at(final, pos_i["DemoOut1"]), np.maximum.reduce(prev_parts))
        add("final_ex1_out", at(final, pos_i["Demo1Out1"]), np.maximum.reduce(ex1_parts))
        add("final_qlast", at(final, pos_i["QLast"]), np.maximum.reduce(qlast_parts))
        add("q_prev", at(qlast, pos_i["DemoQLast"]), np.maximum.reduce([
            at(qlast, pos_i["Demo1QLast"]), at(qlast, pos_i["Demo2QLast"]), at(qlast, pos_i["WinK"]), at(qlast, pos_i["QLast"]),
        ]))
        add("q_demo2", at(qlast, pos_i["Demo2QLast"]), np.maximum.reduce([
            at(qlast, pos_i["DemoQLast"]), at(qlast, pos_i["Demo1QLast"]), at(qlast, pos_i["QLast"]),
        ]))
        add("q_demo1", at(qlast, pos_i["Demo1QLast"]), np.maximum.reduce([
            at(qlast, pos_i["DemoQLast"]), at(qlast, pos_i["Demo2QLast"]), at(qlast, pos_i["QLast"]),
        ]))
        k_scores = []
        k_rivals = []
        for qv, kkey, okey, lkey in (
            (d1q, "D1K", "D1Other", "D1Loser"),
            (d2q, "D2K", "D2Other", "D2Loser"),
            (d3q, "D3K", "D3Other", "D3Loser"),
            (qlast, "WinK", "WinOther", "LoserK"),
        ):
            score = at(qv, pos_i[kkey])
            rival = np.maximum.reduce([max_at(qv, pos_i[okey]), max_at(qv, pos_i[lkey]), at(qv, pos_i[{"D1K":"Demo1QLast","D2K":"Demo2QLast","D3K":"DemoQLast","WinK":"QLast"}[kkey]])])
            k_scores.append(score)
            k_rivals.append(rival)
        add("q_k", k_scores[-1], k_rivals[-1])
        all4 = np.ones(n_total, dtype=bool)
        for score, rival in zip(k_scores, k_rivals):
            all4 &= (score >= STRONG) & (score > rival)
        acc["q_k_all4"] += k_scores[-1]
        strong["q_k_all4"] += all4.astype(np.int32)
        counts["q_k_all4"] += 1
        add("k_prev", at(d2k, pos_i["D1K"]), np.maximum.reduce([
            max_at(d2k, pos_i["D1Other"]), at(d2k, pos_i["D2K"]),
        ]))
        out_sum = d2k[:, pos_i["Demo1Out"]].sum(axis=1)
        add("k_out", out_sum, max_at(d2k, pos_i["Ex1Cells"]))
        if kind == "grid" and "D1Src" in pos_i:
            d1out = vec("Demo1Out1")
            src = pos_i["D1Src"]
            others = [t for t in pos_i["D1Other"] + [pos_i["D1K"]] if t != src]
            add("out_src", at(d1out, src), np.maximum(max_at(d1out, others), at(d1out, pos_i["Demo1Out1"])))
        del cache, tokens
        task_ids.append(row["task_id"])
        seen.add(row["task_id"])
        if len(task_ids) % 20 == 0 or len(task_ids) == len(rows):
            save()
            log(f"{kind} {len(task_ids)}/{len(rows)} {gpu_mem()}")
    save()
    summarize(kind, n_heads, acc, strong, counts, len(task_ids))
    log(f"DONE {kind} {len(task_ids)}")


def summarize(kind, n_heads, acc, strong, counts, n_tasks):
    from run_followup import log

    lines = [f"# {kind} {n_tasks} 条", ""]
    known = KNOWN[kind]
    summary = {"kind": kind, "n": n_tasks, "relations": {}}
    for name, total in counts.items():
        if total == 0:
            continue
        mean = acc[name] / total
        rate = strong[name] / total
        known_set = set(known.get(name, []))
        rows = []
        for j in range(len(mean)):
            if mean[j] < STRONG and strong[name][j] < max(1, int(0.3 * total)):
                continue
            layer, head = divmod(j, n_heads)
            rows.append({
                "layer": layer,
                "head": head,
                "mean": float(mean[j]),
                "n_strong": int(strong[name][j]),
                "rate": float(rate[j]),
                "known": (layer, head) in known_set,
            })
        rows.sort(key=lambda r: r["mean"], reverse=True)
        known_rows = []
        for layer, head in known.get(name, []):
            j = layer * n_heads + head
            known_rows.append({
                "layer": layer, "head": head,
                "mean": float(mean[j]), "n_strong": int(strong[name][j]), "rate": float(rate[j]),
            })
        new_rows = [r for r in rows if not r["known"]][:12]
        summary["relations"][name] = {"n": total, "known": known_rows, "top": rows[:12], "new": new_rows}
        lines.append(f"## {name}  n={total}")
        lines.append("已知头：")
        for r in known_rows:
            lines.append(f"- ({r['layer']},{r['head']}) 平均 {r['mean']:.3f}，过线 {r['n_strong']}/{total}")
        lines.append("新出现、平均不低于 0.15 或至少三成样本过线：")
        if new_rows:
            for r in new_rows:
                lines.append(f"- ({r['layer']},{r['head']}) 平均 {r['mean']:.3f}，过线 {r['n_strong']}/{total}")
        else:
            lines.append("- 无")
        lines.append("")
    out_json = ROOT / f"temp/batch500_{kind}_summary.json"
    out_md = ROOT / f"temp/batch500_{kind}_summary.md"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"summary {out_md}")


if __name__ == "__main__":
    main()
