#!/usr/bin/env python3
"""示例 2 及以后的 query，是否还看上一例 output 到下一张候选网格之前的 token。

区间：上一例 output 的每个 token（数字、空格、换行），以及 output 最后一格之后、
下一例 Candidate 之前的 token（\\n\\n、Example、题号、换行）。
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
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
TRACK = ((48, 3), (45, 8), (45, 11), (45, 13), (45, 14), (41, 14), (42, 51), (45, 33))


def output_digits(tokenizer, prompt, abs0, abs1):
    from export_mtm_csv import _DIGIT_RE, _char_to_tok, _query_output_char_spans

    _qspan, ospan = _query_output_char_spans(prompt[abs0:abs1], abs0)
    if not ospan:
        return None
    digits = list(_DIGIT_RE.finditer(prompt[ospan[0]:ospan[1]]))
    toks = [int(_char_to_tok(tokenizer, prompt, ospan[0] + m.start())) for m in digits]
    return toks or None


def main():
    import numpy as np
    import torch

    from export_mtm_csv import _section_starts, chat_kwargs
    from run_followup import gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model
    from query_source import CORE, prepare_task

    log("query_span start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    n_total = n_layers * n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    prepared = []
    for tid in CORE:
        task = challenges[tid]
        built = prepare_task(tokenizer, task, solutions[tid][0], ck)
        if built is None:
            log(f"skip {tid}")
            continue
        prompt = built["prompt"]
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        starts = _section_starts(prompt)
        bounds = {1: starts[2], 2: starts[3], 3: starts["Test"]}
        prevs = []
        ok = True
        for ex in (1, 2, 3):
            a = starts[ex]
            b = bounds[ex]
            digits = output_digits(tokenizer, prompt, a, b)
            cand_char = b + prompt[b:b + 500].find("Candidate A:\n")
            if digits is None or cand_char < b:
                ok = False
                break
            cand = int(__import__("export_mtm_csv", fromlist=["_char_to_tok"])._char_to_tok(tokenizer, prompt, cand_char))
            slots = []
            digit_at = {t: i for i, t in enumerate(digits)}
            last = digits[-1]
            for tok in range(digits[0], cand):
                text = tokenizer.decode([ids[tok]])
                if tok in digit_at:
                    i = digit_at[tok]
                    slots.append((f"数字第{i + 1}格", tok, text))
                    slots.append((f"数字倒数第{len(digits) - i}格", tok, text))
                elif tok > last:
                    slots.append((f"输出后+{tok - last}", tok, text))
                else:
                    slots.append((f"格间-{last - tok}", tok, text))
            qkey = {1: "Demo1QLast", 2: "Demo2QLast", 3: "Demo3QLast"}[ex]
            prevs.append({"ex": ex, "slots": slots, "qlast": built["pos"][qkey]})
        if not ok:
            log(f"skip span {tid}")
            continue
        built["prevs"] = prevs
        built["task_id"] = tid
        prepared.append(built)
        if len(prepared) == 1:
            log("span example " + ", ".join(f"{name}:{text!r}" for name, _tok, text in prevs[0]["slots"]))
        log(f"keep {len(prepared)} {tid}")
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    roles = ("ex2", "ex3", "test")
    # role -> label -> head sum
    acc = {role: defaultdict(lambda: np.zeros(n_total)) for role in roles}
    seen = {role: defaultdict(int) for role in roles}
    texts = {role: defaultdict(list) for role in roles}

    watch = {
        "ex2": ("Demo2QLast", 0),
        "ex3": ("Demo3QLast", 1),
        "test": ("QLast", 2),
    }

    def shifted_slots(slots, shift):
        return [(name, tok + shift, text) for name, tok, text in slots]

    for si, sample in enumerate(prepared):
        prompt = sample["prompt"]
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        pos = {key: int(val) + shift for key, val in sample["pos"].items()}
        prevs = []
        for prev in sample["prevs"]:
            prevs.append({
                "slots": shifted_slots(prev["slots"], shift),
                "qlast": prev["qlast"] + shift,
            })
        queries = {role: pos[qname] for role, (qname, _i) in watch.items()}

        def hook_fn(pattern, hook, prevs=prevs, queries=queries):
            layer = int(hook.name.split(".")[1])
            pat = pattern[0] if pattern.dim() == 4 else pattern
            sl = slice(layer * n_heads, (layer + 1) * n_heads)
            for role, (_qname, pi) in watch.items():
                row = pat[:, queries[role], :].detach().float().cpu().numpy()
                for name, tok, _text in prevs[pi]["slots"]:
                    acc[role][name][sl] += row[:, tok]
                acc[role]["上一例query末格"][sl] += row[:, prevs[pi]["qlast"]]
            return pattern

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(name, hook_fn) for name in names])
        for role, (_qname, pi) in watch.items():
            for name, _tok, text in prevs[pi]["slots"]:
                seen[role][name] += 1
                texts[role][name].append(text)
            seen[role]["上一例query末格"] += 1
        del tokens
        log(f"scan {si + 1}/{len(prepared)} {sample['task_id']}")

    n = len(prepared)

    def fmt(value, digits=3):
        return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"

    def mode(items):
        if not items:
            return ""
        return max(set(items), key=items.count)

    lines = [
        "# query 是否看上一例 output 到下一张候选之前",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{n} 题。",
        "- 数字第 k 格按 output 从左到右、从上到下。输出后 +k 从 output 最后一个数字往后数，到 Candidate 之前。",
        "- 上一例 query 末格列在表里作对照，不计入 output 段。",
        "",
    ]
    track_ids = [layer * n_heads + head for layer, head in TRACK]
    for role, title in (("ex2", "示例2 query末格看示例1"), ("ex3", "示例3 query末格看示例2"), ("test", "测试 query末格看示例3")):
        rows = []
        for name, total in acc[role].items():
            count = seen[role][name]
            if count == 0:
                continue
            mean = total / count
            ge = np.flatnonzero(mean >= 0.15)
            top_i = int(np.nanargmax(mean))
            layer, head = divmod(top_i, n_heads)
            text = mode(texts[role][name]) if name != "上一例query末格" else "query末格"
            rows.append((float(mean[top_i]), name, text, len(ge), f"({layer},{head})", float(mean[top_i]), mean))
        rows.sort(key=lambda item: -item[0])
        lines += [
            f"## {title}",
            "",
            "| 位置 | 常见token | ≥0.15 | 最强头 | 最强分数 | " + " | ".join(f"({a},{b})" for a, b in TRACK) + " |",
            "|---|---|---:|---|---:|" + "---:|" * len(TRACK),
        ]
        for _sort, name, text, n_ge, top, top_score, mean in rows:
            if n_ge == 0 and top_score < 0.08 and name != "上一例query末格":
                continue
            tracked = " | ".join(fmt(mean[i]) for i in track_ids)
            shown = text if name == "上一例query末格" else f"{text}"
            lines.append(f"| {name} | {shown} | {n_ge} | {top} {fmt(top_score)} | {fmt(top_score)} | {tracked} |")
        span_names = [name for name in acc[role] if name != "上一例query末格" and seen[role][name] > 0]
        span_stack = np.stack([acc[role][name] / seen[role][name] for name in span_names])
        peak_at = span_stack.argmax(axis=0)
        peak_score = span_stack.max(axis=0)
        qmean = acc[role]["上一例query末格"] / seen[role]["上一例query末格"]
        n_span = int((peak_score >= 0.15).sum())
        n_query = int((qmean >= 0.15).sum())
        n_both = int(((peak_score >= 0.15) & (qmean >= 0.15)).sum())
        order = np.argsort(-np.bincount(peak_at, minlength=len(span_names)))
        bits = []
        counts = np.bincount(peak_at, minlength=len(span_names))
        for i in order[:8]:
            if counts[i] < 5:
                break
            bits.append(f"{span_names[i]} {int(counts[i])}颗头")
        lines.append("")
        lines.append(
            f"output 段里至少有一处 ≥0.15 的头：{n_span}。上一例 query 末格 ≥0.15 的头：{n_query}。两处都 ≥0.15 的头：{n_both}。"
        )
        lines.append("每颗头在 output 段里的最高点最常落在：" + ("、".join(bits) if bits else "没有聚集。"))
        lines.append("")
    text = "\n".join(lines) + "\n"
    (TEMP / "query_span_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
