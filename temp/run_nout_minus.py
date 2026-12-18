#!/usr/bin/env python3
"""DemoOutN-（末格前一 token）→ 前两例末格，以及已定义头的 10 条矩阵核对。

三条示例都保留。DemoOutN- = 第三例 Output 最后一个数字的前一个 token
（数据里通常是空格，下一步才是末格数字）。
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib

matplotlib.use("Agg")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
TEMP = ROOT / "temp"
sys.path.insert(0, str(TEMP))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pptree"))

from run_followup import (  # noqa: E402
    CHALLENGES,
    SOLUTIONS,
    Tee,
    build_prompt,
    free_cuda,
    gpu_mem,
    log,
    now_str,
    prepare_sample_tokens,
    token_labels,
)

LOG_PATH = TEMP / "nout_minus.log"
REPORT_PATH = TEMP / "nout_minus_report.md"
JSON_PATH = TEMP / "nout_minus_results.json"
FIGDIR = TEMP / "figures" / "nout_minus"
PREV_IDS = TEMP / "final_early_results.json"
TARGET_N = 50
N_AUDIT = 10
FOUND_MIN = 0.15

# (层, 头, 定义的 query, 定义的 key, 对照 key, 一句话定义)
AUDITS = [
    ((53, 19), "Final", "Copy", ["DemoOut1", "DemoOutN", "QLast"], "Final 读 Test 里要抄的那一格"),
    ((58, 59), "Final", "Copy", ["DemoOut1", "DemoOutN", "QLast"], "Final 读 Test 里要抄的那一格"),
    ((41, 11), "Final", "DemoOut1", ["DemoOutN", "Demo1Out1", "Demo2Out1", "Copy"], "Final 读末例 Output 首位"),
    ((42, 54), "Final", "DemoOutN", ["DemoOut1", "Demo1OutN", "Demo2OutN"], "Final 读末例 Output 末位"),
    ((41, 10), "Final", "Demo1Out1", ["Demo2Out1", "DemoOut1", "Demo1OutN"], "Final 读示例1 Output 首位"),
    ((28, 17), "Final", "Demo1Out1", ["Demo2Out1", "DemoOut1", "Demo1OutN"], "Final 读示例1 Output 首位"),
    ((52, 26), "Final", "Demo2Out1", ["Demo1Out1", "DemoOut1", "Demo2OutN"], "Final 读示例2 Output 首位"),
    ((38, 38), "Final", "Demo1Out1-", ["Demo1Out1", "Demo2Out1-", "DemoOut1-"], "Final 读示例1 写首位之前"),
    ((36, 42), "Final", "Demo2Out1-", ["Demo2Out1", "Demo1Out1-", "DemoOut1-"], "Final 读示例2 写首位之前"),
    ((45, 33), "DemoOutN", "Demo2OutN", ["Demo1OutN", "Demo2Out1", "DemoOut1"], "末例末格看示例2末格"),
    ((45, 33), "DemoOut1", "Demo2Out1", ["Demo1Out1", "Demo2OutN"], "末例首格看示例2首格"),
    ((41, 14), "DemoOutN", "Demo2OutN", ["Demo1OutN", "Demo2Out1"], "末例末格看示例2末格"),
    ((41, 14), "DemoOut1", "Demo2Out1", ["Demo1Out1", "Demo2OutN"], "末例首格看示例2首格"),
    ((42, 51), "DemoOutN", "Demo2OutN", ["Demo1OutN", "Demo2Out1"], "末例末格看示例2末格"),
    ((42, 51), "DemoOut1", "Demo2Out1", ["Demo1Out1", "Demo2OutN"], "末例首格看示例2首格"),
    ((37, 1), "DemoOut1", "Demo2Out1", ["Demo1Out1", "Demo2OutN"], "末例首格看示例2首格"),
    ((42, 48), "QLast", "DemoQLast", ["DemoOutN", "QLast"], "Test Query 末位看末例 Query 末位"),
    ((52, 36), "QLast", "WinDigit", ["Copy", "DemoOut1", "QLast"], "Test Query 末位看赢家里的同数字格"),
    ((54, 59), "Final", "QLast", ["DemoOut1", "Copy", "DemoOutN"], "Final 读 Test Query 末位"),
]


def add_minus(spans: dict) -> dict:
    """BOS 对齐之后再减一，避免只移动了末格、没移动前一 token。"""
    out = dict(spans)
    for src, dst in (
        ("DemoOutN", "DemoOutN-"),
        ("Demo1OutN", "Demo1OutN-"),
        ("Demo2OutN", "Demo2OutN-"),
        ("DemoOut1", "DemoOut1-"),
        ("Demo1Out1", "Demo1Out1-"),
        ("Demo2Out1", "Demo2Out1-"),
    ):
        if src in out and isinstance(out[src], int) and dst not in out:
            out[dst] = int(out[src]) - 1
        elif src in out and isinstance(out[src], int):
            # locate 已经写过 Out1-；OutN- 仍按末格减一
            if dst.endswith("OutN-"):
                out[dst] = int(out[src]) - 1
    return out


def locate3(prompt, task, tokenizer):
    from export_mtm_csv import locate_attribution_spans

    return dict(locate_attribution_spans(prompt, task, tokenizer))


def load_samples(tokenizer, ck):
    challenges = json.loads(CHALLENGES.read_text(encoding="utf-8"))
    solutions = json.loads(SOLUTIONS.read_text(encoding="utf-8"))
    wanted = json.loads(PREV_IDS.read_text(encoding="utf-8"))["task_ids"]
    samples = []
    for tid in wanted:
        task = json.loads(json.dumps(challenges[tid]))
        gold = solutions[tid][0]
        task["test"][0]["output"] = [[int(v) for v in row] for row in gold]
        prompt = build_prompt(task, tokenizer, ck)
        spans = locate3(prompt, task, tokenizer)
        samples.append({"task_id": tid, "prompt": prompt, "spans": spans})
    return samples


# query DemoOutN- 上要累计的 key
MINUS_KEYS = ["Demo2OutN", "Demo1OutN", "Demo2Out1", "Demo1Out1", "DemoOut1", "DemoOutN-", "Demo2OutN-"]
# 末格自己作为 query 时看前两例末格（对照：头是在数字上还是在数字前）
DIGIT_KEYS = ["Demo2OutN", "Demo1OutN", "Demo2Out1"]


def scan(model, samples):
    import numpy as np
    import torch
    from collections import Counter

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    names = [f"m:{k}" for k in MINUS_KEYS] + [f"d:{k}" for k in DIGIT_KEYS]
    names.append("m2:Demo1OutN")  # Demo2OutN- → Demo1OutN
    acc = {k: np.zeros((n_layers, n_heads), dtype=np.float64) for k in names}
    hits = {k: np.zeros((n_layers, n_heads), dtype=np.int32) for k in names}
    cnt = {k: np.zeros((n_layers, n_heads), dtype=np.int32) for k in names}
    pre_tok = Counter()

    for i, s in enumerate(samples):
        log(f"scan {i+1}/{len(samples)} {s['task_id']} {gpu_mem()}")
        tokens, spans, seq_len = prepare_sample_tokens(model, model.tokenizer, s)
        spans = add_minus(spans)
        s["spans_live"] = {k: int(v) for k, v in spans.items() if isinstance(v, int)}
        s["seq_len"] = seq_len
        q = spans.get("DemoOutN-")
        q_digit = spans.get("DemoOutN")
        q2 = spans.get("Demo2OutN-")
        if not isinstance(q, int) or not (0 <= q < seq_len):
            log("  skip: no DemoOutN-")
            del tokens
            continue
        piece = model.tokenizer.convert_ids_to_tokens(int(tokens[0, q].item()))
        pre_tok[piece] += 1
        if i < 3:
            digit = model.tokenizer.convert_ids_to_tokens(int(tokens[0, q_digit].item()))
            log(f"  DemoOutN- token={piece!r} next={digit!r}")

        for layer in range(n_layers):
            hook = f"blocks.{layer}.attn.hook_pattern"
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens, names_filter=[hook])
            pat = cache[hook]
            if pat.dim() == 4:
                pat = pat[0]
            row = pat[:, q, :]
            arg = row.argmax(dim=-1)
            for key in MINUS_KEYS:
                src = spans.get(key)
                if not isinstance(src, int) or not (0 <= src < seq_len):
                    continue
                name = f"m:{key}"
                acc[name][layer] += row[:, src].detach().float().cpu().numpy()
                cnt[name][layer] += 1
                hits[name][layer] += (arg == src).detach().cpu().numpy().astype(np.int32)
            if isinstance(q_digit, int) and 0 <= q_digit < seq_len:
                row_d = pat[:, q_digit, :]
                arg_d = row_d.argmax(dim=-1)
                for key in DIGIT_KEYS:
                    src = spans.get(key)
                    if not isinstance(src, int) or not (0 <= src < seq_len):
                        continue
                    name = f"d:{key}"
                    acc[name][layer] += row_d[:, src].detach().float().cpu().numpy()
                    cnt[name][layer] += 1
                    hits[name][layer] += (arg_d == src).detach().cpu().numpy().astype(np.int32)
            if isinstance(q2, int) and 0 <= q2 < seq_len:
                src = spans.get("Demo1OutN")
                if isinstance(src, int) and 0 <= src < seq_len:
                    row2 = pat[:, q2, :]
                    acc["m2:Demo1OutN"][layer] += row2[:, src].detach().float().cpu().numpy()
                    cnt["m2:Demo1OutN"][layer] += 1
                    hits["m2:Demo1OutN"][layer] += (row2.argmax(-1) == src).detach().cpu().numpy().astype(np.int32)
            del cache, pat
            if layer % 16 == 15:
                free_cuda()
        del tokens
        free_cuda()

    def pack(name):
        rows = []
        c = cnt[name]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.divide(acc[name], c, out=np.full_like(acc[name], np.nan), where=c > 0)
            rate = np.divide(hits[name], c, out=np.full_like(acc[name], np.nan), where=c > 0)
        for li in range(n_layers):
            for hi in range(n_heads):
                if c[li, hi] == 0:
                    continue
                rows.append(
                    {
                        "layer": int(li),
                        "head": int(hi),
                        "score": float(mean[li, hi]),
                        "argmax_rate": float(rate[li, hi]),
                        "n": int(c[li, hi]),
                    }
                )
        rows.sort(key=lambda d: d["score"], reverse=True)
        return rows

    packed = {k: pack(k) for k in names}
    return packed, dict(pre_tok)


def specialists(packed):
    """末格前一 token 看前一例末格，且高于看首位、看自己。"""
    by = {}
    for key in ("m:Demo2OutN", "m:Demo1OutN", "m:Demo2Out1", "m:Demo1Out1", "m:DemoOut1", "m:DemoOutN-"):
        by[key] = {(r["layer"], r["head"]): r for r in packed[key]}
    found = []
    for (L, H), rec in by["m:Demo2OutN"].items():
        score = rec["score"]
        if score < FOUND_MIN:
            continue
        controls = [
            by[k].get((L, H), {}).get("score", 1.0)
            for k in ("m:Demo2Out1", "m:Demo1Out1", "m:DemoOut1", "m:DemoOutN-")
        ]
        if score > max(controls):
            found.append(
                {
                    "layer": L,
                    "head": H,
                    "Demo2OutN": score,
                    "argmax_rate": rec["argmax_rate"],
                    "Demo1OutN": by["m:Demo1OutN"].get((L, H), {}).get("score"),
                    "Demo2Out1": by["m:Demo2Out1"].get((L, H), {}).get("score"),
                    "self": by["m:DemoOutN-"].get((L, H), {}).get("score"),
                    "n": rec["n"],
                }
            )
    found.sort(key=lambda d: d["Demo2OutN"], reverse=True)
    found1 = []
    for (L, H), rec in by["m:Demo1OutN"].items():
        score = rec["score"]
        if score < FOUND_MIN:
            continue
        controls = [
            by[k].get((L, H), {}).get("score", 1.0)
            for k in ("m:Demo1Out1", "m:Demo2Out1", "m:DemoOut1", "m:DemoOutN-", "m:Demo2OutN")
        ]
        if score > max(controls):
            found1.append(
                {
                    "layer": L,
                    "head": H,
                    "Demo1OutN": score,
                    "argmax_rate": rec["argmax_rate"],
                    "n": rec["n"],
                }
            )
    found1.sort(key=lambda d: d["Demo1OutN"], reverse=True)
    return found, found1


def _idx(spans, key, seq_len):
    v = spans.get(key)
    if isinstance(v, int) and 0 <= v < seq_len:
        return v
    return None


def audit(model, samples, extra_heads):
    """每个头至少 10 条：定义格质量、argmax 是否命中、对照格，并保存裁剪热图。"""
    import numpy as np
    import torch
    from plot_head_attn import plot_attn

    specs = list(AUDITS)
    seen = {(a[0][0], a[0][1], a[1], a[2]) for a in specs}
    for h in extra_heads:
        key = (h["layer"], h["head"], "DemoOutN-", "Demo2OutN")
        if key not in seen:
            specs.append(
                (
                    (h["layer"], h["head"]),
                    "DemoOutN-",
                    "Demo2OutN",
                    ["Demo1OutN", "Demo2Out1", "DemoOut1", "DemoOutN-"],
                    "末格前一 token 看示例2末格",
                )
            )
            seen.add(key)

    # 挑 10 条：定义里用到的主位置尽量都在
    need = ["DemoOutN", "DemoOutN-", "Demo1OutN", "Demo2OutN", "DemoOut1", "Demo2Out1", "Copy", "QLast"]
    pool = []
    for s in samples:
        spans = s["spans_live"]
        seq = s["seq_len"]
        if all(_idx(spans, k, seq) is not None for k in need):
            pool.append(s)
    if len(pool) < N_AUDIT:
        log(f"  only {len(pool)} samples have Copy+QLast; filling from the rest")
        have = {id(x) for x in pool}
        for s in samples:
            if id(s) in have:
                continue
            pool.append(s)
            if len(pool) >= N_AUDIT:
                break
    chosen = pool[:N_AUDIT]
    if len(chosen) < N_AUDIT:
        raise RuntimeError(f"audit samples {len(chosen)} < {N_AUDIT}")
    log("audit ids: " + ", ".join(s["task_id"] for s in chosen))

    layers = sorted({lh[0] for lh, *_ in specs})
    by_layer = {}
    for spec in specs:
        by_layer.setdefault(spec[0][0], []).append(spec)
    # results[(L,H,q,k)] = list of per-sample dicts
    bucket = {}
    FIGDIR.mkdir(parents=True, exist_ok=True)
    saved = []

    for si, s in enumerate(chosen):
        tokens, spans, seq_len = prepare_sample_tokens(model, model.tokenizer, s)
        spans = add_minus(spans)
        labels = token_labels(model, s["prompt"])
        log(f"  audit sample {si+1}/{len(chosen)} {s['task_id']}")
        for layer in layers:
            hook = f"blocks.{layer}.attn.hook_pattern"
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens, names_filter=[hook])
            pat = cache[hook]
            if pat.dim() == 4:
                pat = pat[0]
            for (L, H), qkey, kkey, controls, _defn in by_layer[layer]:
                q = _idx(spans, qkey, seq_len)
                k = _idx(spans, kkey, seq_len)
                ident = (L, H, qkey, kkey)
                rec = {"task_id": s["task_id"], "ok": False}
                if q is None or k is None:
                    rec["reason"] = "missing span"
                    bucket.setdefault(ident, []).append(rec)
                    continue
                mat = pat[H]
                row = mat[q]
                masses = {"defined": float(row[k].item())}
                for c in controls:
                    ci = _idx(spans, c, seq_len)
                    if ci is None or ci == k:
                        continue
                    masses[c] = float(row[ci].item())
                amax = int(row.argmax().item())
                amax_tok = labels[amax] if 0 <= amax < len(labels) else "?"
                rec.update(
                    {
                        "ok": True,
                        "mass": masses["defined"],
                        "hit": amax == k,
                        "argmax": amax,
                        "argmax_tok": amax_tok,
                        "controls": {c: masses[c] for c in masses if c != "defined"},
                    }
                )
                bucket.setdefault(ident, []).append(rec)
                y0, y1 = max(q - 2, 0), min(q + 3, seq_len)
                x0, x1 = max(k - 12, 0), min(k + 13, seq_len)
                out = FIGDIR / f"{s['task_id']}_L{L}H{H}_{qkey}_{kkey}.png"
                plot_attn(
                    mat.detach().float().cpu(),
                    labels,
                    ystart=y0,
                    ystop=y1,
                    xstart=x0,
                    xstop=x1,
                    mark_q=q,
                    mark_k=k,
                    figsize=(12, 3.2),
                    fontsize=6,
                    title=f"{s['task_id']} ({L},{H}) {qkey}->{kkey} mass={masses['defined']:.3f} argmax={amax_tok}",
                    out_path=out,
                )
                saved.append(str(out))
            del cache, pat
            free_cuda()
        del tokens
        free_cuda()
    return bucket, [s["task_id"] for s in chosen], saved


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def summarize_audit(bucket, specs_index):
    """specs_index maps ident -> definition text."""
    rows = []
    for ident, recs in bucket.items():
        L, H, qkey, kkey = ident
        ok = [r for r in recs if r.get("ok")]
        masses = [r["mass"] for r in ok]
        hits = [r["hit"] for r in ok]
        # 对照：各 control 的平均
        ctrl_names = set()
        for r in ok:
            ctrl_names.update(r["controls"])
        ctrl = {c: _mean([r["controls"].get(c) for r in ok if c in r["controls"]]) for c in sorted(ctrl_names)}
        mean = _mean(masses)
        hit_rate = _mean([1.0 if h else 0.0 for h in hits]) if hits else float("nan")
        beat = True
        for c, v in ctrl.items():
            if not (mean > v):
                beat = False
        if len(ok) >= N_AUDIT and mean >= FOUND_MIN and hit_rate >= 0.5 and beat:
            verdict = "符合"
        elif len(ok) >= 1 and mean >= FOUND_MIN and (hit_rate >= 0.5 or beat):
            verdict = "部分符合"
        else:
            verdict = "不符合"
        rows.append(
            {
                "layer": L,
                "head": H,
                "query": qkey,
                "key": kkey,
                "definition": specs_index.get(ident, ""),
                "n": len(ok),
                "mean": mean,
                "argmax_rate": hit_rate,
                "controls": ctrl,
                "verdict": verdict,
                "argmax_tokens": [r.get("argmax_tok") for r in ok],
            }
        )
    return rows


def top_table(rows, k=8):
    lines = ["| 名次 | 头 | 分数 | argmax 比例 | n |", "|---:|---|---:|---:|---:|"]
    for i, r in enumerate(rows[:k], 1):
        lines.append(
            f"| {i} | ({r['layer']},{r['head']}) | {r['score']:.4f} | {r['argmax_rate']:.2f} | {r['n']} |"
        )
    return "\n".join(lines)


def write_report(samples, packed, pre_tok, found, found1, audit_rows, audit_ids):
    lines = [
        "# DemoOutN- 与已定义头的矩阵核对",
        "",
        f"- 时间：{now_str()} (UTC+8)",
        "- 三条示例都保留。DemoOutN- 是第三例 Output 最后一个数字的前一个 token。",
        f"- 全头扫描 n={len(samples)}。矩阵核对用 {len(audit_ids)} 条：`{', '.join(audit_ids)}`。",
        f"- DemoOutN- 的 token 计数：{pre_tok}",
        "",
        "这个位置在样本上多半是末格数字前面的空格。末格数字在它后面，因果注意力看不到末格本身，只能看更早的示例。",
        "",
        "## 1. DemoOutN- 看前两例末格",
        "",
    ]
    if found:
        bits = ", ".join(
            f"({r['layer']},{r['head']}) 看示例2末格 {r['Demo2OutN']:.3f}（argmax {r['argmax_rate']:.2f}），看示例1末格 {r['Demo1OutN']:.3f}"
            for r in found[:8]
        )
        lines.append("压过「看首位」和 self 的头：" + bits)
    else:
        best = packed["m:Demo2OutN"][0]
        lines.append(
            f"没有头在 DemoOutN- 上专看示例2末格（≥0.15 且高于首位和 self）。最高 ({best['layer']},{best['head']})={best['score']:.4f}。"
        )
    lines.append("")
    if found1:
        bits = ", ".join(f"({r['layer']},{r['head']})={r['Demo1OutN']:.3f}" for r in found1[:6])
        lines.append("专看示例1末格、且高于示例2末格的头：" + bits)
    else:
        best = packed["m:Demo1OutN"][0]
        lines.append(
            f"没有头专看示例1末格。最高 ({best['layer']},{best['head']})={best['score']:.4f}。"
        )
    lines += [
        "",
        "### DemoOutN- → Demo2OutN 最高 8",
        "",
        top_table(packed["m:Demo2OutN"]),
        "",
        "### DemoOutN- → Demo1OutN 最高 8",
        "",
        top_table(packed["m:Demo1OutN"]),
        "",
        "### 对照：末格数字自己 DemoOutN → Demo2OutN 最高 5",
        "",
        top_table(packed["d:Demo2OutN"], k=5),
        "",
        "### 对照：示例2的末格前一 token → 示例1末格 最高 5",
        "",
        top_table(packed["m2:Demo1OutN"], k=5),
        "",
        "## 2. 每个头在 10 条上的矩阵结论",
        "",
        "符合：10 条都量到，定义格平均 ≥ 0.15，至少一半条数的最高点就在定义格，并且定义格高于列出的对照格。",
        "部分符合：定义格 ≥ 0.15，但最高点经常不在定义格，或没有压过全部对照。",
        "不符合：定义格平均低于 0.15，或多数样本对不上。",
        "",
        "| 头 | 定义边 | n | 定义格平均 | argmax 落在定义格 | 对照 | 结论 |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for r in audit_rows:
        ctrl = ", ".join(f"{k}={v:.3f}" for k, v in r["controls"].items()) or "—"
        lines.append(
            f"| ({r['layer']},{r['head']}) | `{r['query']}→{r['key']}` | {r['n']} | {r['mean']:.3f} | {r['argmax_rate']:.2f} | {ctrl} | {r['verdict']} |"
        )
    lines += ["", "### 逐头", ""]
    # group by head
    from collections import defaultdict

    groups = defaultdict(list)
    for r in audit_rows:
        groups[(r["layer"], r["head"])].append(r)
    for (L, H), rs in groups.items():
        lines.append(f"#### ({L}, {H})")
        lines.append("")
        for r in rs:
            toks = ", ".join(repr(t) for t in r["argmax_tokens"][:10])
            lines.append(
                f"- {r['definition']}（`{r['query']}→{r['key']}`）：{r['n']} 条平均 {r['mean']:.3f}，"
                f"最高点落在定义格的比例 {r['argmax_rate']:.2f}。结论是**{r['verdict']}**。"
            )
            if r["argmax_tokens"]:
                lines.append(f"  这 {r['n']} 条的最高 token：{toks}。")
        lines.append("")
    lines.append(f"热图目录：`{FIGDIR}`。红线是定义的 query 和 key。")
    lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    log(f"report -> {REPORT_PATH}")


def main():
    FIGDIR.mkdir(parents=True, exist_ok=True)
    tee = Tee(LOG_PATH)
    sys.stdout = tee
    sys.stderr = tee
    try:
        log("nout-minus start")
        log(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        from export_mtm_csv import chat_kwargs, load_tokenizer
        from run_scat_targeted_attr import load_model

        log("loading model ...")
        model, tokenizer = load_model()
        model.tokenizer = tokenizer
        ck = chat_kwargs(tokenizer)
        # load_tokenizer 与模型 tokenizer 同一套；build 用模型的
        _ = load_tokenizer
        log(f"model ready {gpu_mem()}")
        samples = load_samples(tokenizer, ck)
        log(f"samples {len(samples)}")
        if len(samples) < TARGET_N:
            raise RuntimeError(f"only {len(samples)} samples")
        samples = samples[:TARGET_N]
        packed, pre_tok = scan(model, samples)
        found, found1 = specialists(packed)
        log(f"specialists Demo2OutN: {len(found)} Demo1OutN: {len(found1)}")
        if found:
            log(f"  top {found[0]}")
        ckpt = {
            "found_demo2": found,
            "found_demo1": found1,
            "top_minus_demo2": packed["m:Demo2OutN"][:15],
            "top_minus_demo1": packed["m:Demo1OutN"][:15],
            "top_digit_demo2": packed["d:Demo2OutN"][:8],
            "pre_tok": pre_tok,
        }
        (TEMP / "nout_minus_ckpt.json").write_text(json.dumps(ckpt, ensure_ascii=False, indent=2), encoding="utf-8")
        log("checkpoint written")
        extra = found[:5] if found else packed["m:Demo2OutN"][:3]
        log("=== audit ===")
        bucket, audit_ids, saved = audit(model, samples, extra)
        specs_index = {}
        for (L, H), q, k, _c, defin in AUDITS:
            specs_index[(L, H, q, k)] = defin
        for h in extra:
            specs_index[(h["layer"], h["head"], "DemoOutN-", "Demo2OutN")] = "末格前一 token 看示例2末格"
        audit_rows = summarize_audit(bucket, specs_index)
        # 稳定顺序：按 AUDITS 再加 extra
        order = {(a[0][0], a[0][1], a[1], a[2]): i for i, a in enumerate(AUDITS)}
        audit_rows.sort(key=lambda r: order.get((r["layer"], r["head"], r["query"], r["key"]), 1000 + r["layer"]))
        payload = {
            "task_ids": [s["task_id"] for s in samples],
            "audit_ids": audit_ids,
            "pre_tok": pre_tok,
            "found_demo2": found,
            "found_demo1": found1,
            "top_minus_demo2": packed["m:Demo2OutN"][:15],
            "top_minus_demo1": packed["m:Demo1OutN"][:15],
            "top_digit_demo2": packed["d:Demo2OutN"][:8],
            "audit": audit_rows,
            "n_figures": len(saved),
        }
        JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        write_report(samples, packed, pre_tok, found, found1, audit_rows, audit_ids)
        log("DONE")
    except Exception:
        log(traceback.format_exc())
        raise
    finally:
        tee.close()


if __name__ == "__main__":
    main()
