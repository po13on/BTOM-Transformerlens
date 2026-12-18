#!/usr/bin/env python3
"""一条示例：已知头 Pattern Score、Final→DemoOutN 全扫、多条样本热图。

避开测试集前 100 条，以及 temp/followup_results.json 里已经用过的 50 条。
只保留 train 的第一条。分数与上次相同：指定格子上的注意力质量。
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import traceback
from collections import defaultdict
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
    FIGURES,
    SOLUTIONS,
    Tee,
    _fill_demo_k_spans,
    apply_bos_shift,
    build_prompt,
    first_token_forward,
    fmt_scan_top,
    fmt_score_table,
    free_cuda,
    gold_first_token_id,
    gpu_mem,
    log,
    now_str,
    prepare_sample_tokens,
    token_labels,
)

PREV_PATH = TEMP / "followup_results.json"
LOG_PATH = TEMP / "oneshot.log"
REPORT_PATH = TEMP / "oneshot_report.md"
JSON_PATH = TEMP / "oneshot_results.json"
FIGDIR = FIGURES / "oneshot"
TARGET_N = 50
N_PLOT = 6
PAD = 12

# 写通路：和上次同一批头，另加上次 Final→DemoOutN 最高的 (39,43) 和电路里的两条弱边
KNOWN = [
    ((53, 19), "Final->Copy"),
    ((58, 59), "Final->Copy"),
    ((41, 11), "Final->DemoOut1"),
    ((42, 54), "Final->DemoOutN"),
    ((39, 43), "Final->DemoOutN"),
    ((54, 59), "Final->QLast"),
    ((54, 60), "Final->QLast"),
    ((52, 36), "QLast->WinDigit"),
    ((42, 48), "QLast->DemoQLast"),
    ((20, 36), "QLast->DemoOutN"),
    # 一条示例没有「上一例」。这些头改看 Final 是否改去读唯一示例的 Output
    ((45, 33), "Final->DemoOut1"),
    ((41, 14), "Final->DemoOut1"),
    ((42, 51), "Final->DemoOutN"),
    ((37, 1), "Final->DemoOut1"),
    ((21, 36), "Final->DemoOutN"),
]


def make_one_shot_task(task: dict) -> dict:
    t = copy.deepcopy(task)
    train = list(t.get("train") or [])
    if train:
        t["train"] = train[:1]
    return t


def locate_one(prompt: str, task: dict, tokenizer) -> dict:
    from export_mtm_csv import _section_starts, locate_attribution_spans

    spans = dict(locate_attribution_spans(prompt, task, tokenizer))
    starts = _section_starts(prompt)
    test_at = starts.get("Test", -1)
    if "Demo1OutN" not in spans and test_at > 0:
        spans = _fill_demo_k_spans(prompt, tokenizer, spans, 1, test_at)
    # 唯一示例就是末例
    if "Demo1Out1" in spans:
        spans["DemoOut1"] = spans["Demo1Out1"]
        if "Demo1Out1-" in spans:
            spans["DemoOut1-"] = spans["Demo1Out1-"]
    if "Demo1OutN" in spans:
        spans["DemoOutN"] = spans["Demo1OutN"]
    if "Demo1QLast" in spans:
        spans["DemoQLast"] = spans["Demo1QLast"]
    return spans


def used_ids() -> set[str]:
    if not PREV_PATH.exists():
        return set()
    data = json.loads(PREV_PATH.read_text(encoding="utf-8"))
    return set(data.get("task_ids") or [])


def score_scan_match(model, samples):
    """逐层 pattern。已知边记均值，并记「该行 argmax 是否就是定义的 key」。"""
    import numpy as np
    import torch

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    by_layer = defaultdict(list)
    for (layer, head), pat in KNOWN:
        by_layer[layer].append((head, pat))

    sums = defaultdict(float)
    counts = defaultdict(int)
    hits = defaultdict(int)
    scan_sums = np.zeros((n_layers, n_heads), dtype=np.float64)
    scan_first = np.zeros((n_layers, n_heads), dtype=np.float64)
    scan_self = np.zeros((n_layers, n_heads), dtype=np.float64)
    scan_counts = np.zeros((n_layers, n_heads), dtype=np.int32)

    for i, s in enumerate(samples):
        log(f"score+scan 1ex {i+1}/{len(samples)} {gpu_mem()}")
        tokens, spans, seq_len = prepare_sample_tokens(model, tokenizer_of(model), s)
        if "DemoOutN" not in spans or "DemoOut1" not in spans or "Final" not in spans:
            log(f"  skip sample {i}: missing DemoOut/Final")
            del tokens
            continue
        dst = int(spans["Final"])
        src_n = int(spans["DemoOutN"])
        src_1 = int(spans["DemoOut1"])
        if not (0 <= dst < seq_len and 0 <= src_n < seq_len and 0 <= src_1 < seq_len):
            log(f"  skip sample {i}: span OOB")
            del tokens
            continue
        s["spans_live"] = spans
        s["seq_len"] = seq_len

        for layer in range(n_layers):
            name = f"blocks.{layer}.attn.hook_pattern"
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens, names_filter=[name])
            pat = cache[name]
            if pat.dim() == 4:
                pat = pat[0]
            for head, pattern in by_layer.get(layer, []):
                try:
                    d_key, s_key = pattern.split("->")
                    if d_key not in spans or s_key not in spans:
                        continue
                    d_i, s_i = int(spans[d_key]), int(spans[s_key])
                    if not (0 <= d_i < seq_len and 0 <= s_i < seq_len):
                        continue
                    row = pat[head, d_i]
                    val = float(row[s_i].item())
                    key = (layer, head, pattern)
                    sums[key] += val
                    counts[key] += 1
                    hits[key] += int(int(row.argmax().item()) == s_i)
                except Exception as e:
                    log(f"  known fail L{layer}H{head} {pattern}: {e}")
            scan_sums[layer] += pat[:, dst, src_n].detach().float().cpu().numpy()
            scan_first[layer] += pat[:, dst, src_1].detach().float().cpu().numpy()
            scan_self[layer] += pat[:, dst, dst].detach().float().cpu().numpy()
            scan_counts[layer] += 1
            del cache, pat
            if layer % 8 == 0:
                free_cuda()
        del tokens
        free_cuda()

    known_out = []
    for (layer, head), pat in KNOWN:
        key = (layer, head, pat)
        n = counts[key]
        mean = sums[key] / n if n else float("nan")
        rate = hits[key] / n if n else float("nan")
        known_out.append(
            {
                "layer": layer,
                "head": head,
                "pattern": pat,
                "score": mean,
                "n": n,
                "argmax_hit_rate": rate,
            }
        )
        log(f"  known ({layer},{head}) {pat} = {mean:.4f} argmax={rate:.2f} (n={n})")

    means = np.divide(scan_sums, scan_counts, out=np.full_like(scan_sums, np.nan), where=scan_counts > 0)
    means_1 = np.divide(scan_first, scan_counts, out=np.full_like(scan_first, np.nan), where=scan_counts > 0)
    means_s = np.divide(scan_self, scan_counts, out=np.full_like(scan_self, np.nan), where=scan_counts > 0)
    flat = []
    for li in range(n_layers):
        for hi in range(n_heads):
            if scan_counts[li, hi] == 0 or math.isnan(float(means[li, hi])):
                continue
            flat.append(
                {
                    "layer": li,
                    "head": hi,
                    "Final->DemoOutN": float(means[li, hi]),
                    "Final->DemoOut1": float(means_1[li, hi]),
                    "Final->Final": float(means_s[li, hi]),
                }
            )
    flat.sort(key=lambda d: d["Final->DemoOutN"], reverse=True)
    if flat:
        log(f"  1ex fullscan top1: {flat[0]}")
    return known_out, flat


def tokenizer_of(model):
    return model.tokenizer


def plot_samples(model, samples, extra_heads):
    import torch
    from plot_head_attn import plot_attn

    edges = list(KNOWN)
    seen = {(L, H, p) for (L, H), p in edges}
    for item in extra_heads:
        key = (item["layer"], item["head"], "Final->DemoOutN")
        if key not in seen:
            edges.append(((item["layer"], item["head"]), "Final->DemoOutN"))
            seen.add(key)

    if len(samples) <= N_PLOT:
        chosen = list(samples)
    else:
        idxs = [round(i * (len(samples) - 1) / (N_PLOT - 1)) for i in range(N_PLOT)]
        chosen = [samples[i] for i in idxs]

    layers = sorted({L for (L, _), _ in edges})
    saved = []
    FIGDIR.mkdir(parents=True, exist_ok=True)
    for si, sample in enumerate(chosen):
        tokens_t, spans, seq_len = prepare_sample_tokens(model, model.tokenizer, sample)
        names = [f"blocks.{L}.attn.hook_pattern" for L in layers]
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens_t, names_filter=names)
        labels = token_labels(model, sample["prompt"])
        tid = sample["task_id"]
        log(f"  heatmap sample {si+1}/{len(chosen)} {tid} seq={seq_len}")
        for (L, H), pattern in edges:
            d_key, s_key = pattern.split("->")
            if d_key not in spans or s_key not in spans:
                log(f"    skip L{L}H{H} {pattern}: missing span")
                continue
            d_i, s_i = int(spans[d_key]), int(spans[s_key])
            pat = cache[f"blocks.{L}.attn.hook_pattern"]
            mat = pat[0, H] if pat.dim() == 4 else pat[H]
            score = float(mat[d_i, s_i].item()) if 0 <= d_i < seq_len and 0 <= s_i < seq_len else float("nan")
            y0 = max(d_i - 2, 0)
            y1 = min(d_i + 2, seq_len)
            x0 = max(s_i - PAD, 0)
            x1 = min(s_i + PAD + 1, seq_len)
            out = FIGDIR / f"{tid}_L{L}H{H}_{pattern.replace('->', '_')}.png"
            plot_attn(
                mat.detach().float().cpu(),
                labels,
                ystart=y0,
                ystop=y1,
                xstart=x0,
                xstop=x1,
                mark_q=d_i,
                mark_k=s_i,
                figsize=(14, 4.5),
                fontsize=7,
                title=f"{tid} ({L},{H}) {pattern} mass={score:.3f}",
                out_path=out,
            )
            saved.append(str(out))
        del cache, tokens_t
        free_cuda()
    log(f"  saved {len(saved)} heatmaps")
    return saved


def prev_lookup():
    if not PREV_PATH.exists():
        return {}, {}, {}
    data = json.loads(PREV_PATH.read_text(encoding="utf-8"))
    table = {}
    for row in data.get("known_3_write") or []:
        table[(row["layer"], row["head"], row["pattern"])] = ("3ex", row["score"])
    for row in data.get("known_2_write") or []:
        table[(row["layer"], row["head"], row["pattern"], "2")] = row["score"]
    # simpler maps
    m3, m2 = {}, {}
    for row in data.get("known_3_write") or []:
        m3[(row["layer"], row["head"], row["pattern"])] = row["score"]
    for row in data.get("known_2_write") or []:
        m2[(row["layer"], row["head"], row["pattern"])] = row["score"]
    return m3, m2, data


def write_report(payload, m3, m2, prev):
    lines = [
        "# 一条示例对比报告",
        "",
        f"- 时间：{now_str()} (UTC+8)",
        f"- CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        "- 样本：跳过测试集前 100 条，并跳过上一次两条/三条实验用过的 50 条。",
        "- 每条只保留第 1 个示例。分数是 Pattern Score。",
        f"- 1 条示例时首 token 正确才留下，共 {payload['n_samples']} 条。扫描了 {payload['scanned']} 条。",
        f"- task_ids：`{', '.join(payload['task_ids'][:8])}...`",
        "",
        "## 1. 和上次同一批写通路头",
        "",
        "| 头 | 模式 | 3 条 | 2 条 | 1 条 | 1 条上 argmax 落在定义格 | n |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in payload["known"]:
        key = (r["layer"], r["head"], r["pattern"])
        s3 = m3.get(key)
        s2 = m2.get(key)
        def fmt(x):
            return f"{x:.4f}" if isinstance(x, float) else "—"
        hit = r["argmax_hit_rate"]
        hit_s = f"{hit:.2f}" if r["n"] else "—"
        lines.append(
            f"| ({r['layer']},{r['head']}) | `{r['pattern']}` | {fmt(s3)} | {fmt(s2)} | {r['score']:.4f} | {hit_s} | {r['n']} |"
        )
    lines += [
        "",
        "argmax 列是：在这 n 条里，该头在定义的 query 位置上，注意力最大的 key 正好是定义的那一格的比例。",
        "对应格头在一条示例下没有「上一例」，表里改成它们在 Final 上看唯一示例的 Output。",
        "",
        "## 2. Final→唯一示例 Output 末位，全头 Top-15",
        "",
        fmt_scan_top(payload["scan"], k=15),
        "",
    ]
    if prev:
        t3 = (prev.get("scan_3") or [{}])[0]
        t2 = (prev.get("scan_2") or [{}])[0]
        t1 = payload["scan"][0] if payload["scan"] else {}
        lines += [
            "## 3. Final→DemoOutN 最高头对照",
            "",
            "| 设置 | 头 | Final→末位 | Final→首位 | self |",
            "|---|---|---:|---:|---:|",
            f"| 3 条（上次另一批 50） | ({t3.get('layer')},{t3.get('head')}) | {t3.get('Final->DemoOutN', float('nan')):.4f} | {t3.get('Final->DemoOut1', float('nan')):.4f} | {t3.get('Final->Final', float('nan')):.4f} |",
            f"| 2 条（上次同一批） | ({t2.get('layer')},{t2.get('head')}) | {t2.get('Final->DemoOutN', float('nan')):.4f} | {t2.get('Final->DemoOut1', float('nan')):.4f} | {t2.get('Final->Final', float('nan')):.4f} |",
            f"| 1 条（本批） | ({t1.get('layer')},{t1.get('head')}) | {t1.get('Final->DemoOutN', float('nan')):.4f} | {t1.get('Final->DemoOut1', float('nan')):.4f} | {t1.get('Final->Final', float('nan')):.4f} |",
            "",
        ]
    lines += ["## 4. 热图", "", "红线标定义的 query 行和 key 列。每类头抽了若干条不同的题。", ""]
    for p in payload["figures"]:
        lines.append(f"- `{p}`")
    lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    log(f"report -> {REPORT_PATH}")


def main():
    FIGDIR.mkdir(parents=True, exist_ok=True)
    tee = Tee(LOG_PATH)
    sys.stdout = tee
    sys.stderr = tee
    try:
        log("oneshot start")
        log(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        from export_mtm_csv import chat_kwargs
        from run_scat_targeted_attr import load_model

        log("loading 4bit merged model ...")
        model, tokenizer = load_model()
        model.tokenizer = tokenizer
        ck = chat_kwargs(tokenizer)
        log(f"model ready L={model.cfg.n_layers} H={model.cfg.n_heads} {gpu_mem()}")

        challenges = json.loads(CHALLENGES.read_text(encoding="utf-8"))
        solutions = json.loads(SOLUTIONS.read_text(encoding="utf-8"))
        items = [(tid, challenges[tid]) for tid in challenges if tid in solutions]
        skip_ids = used_ids()
        log(f"test set size={len(items)}; skip first 100 and {len(skip_ids)} used ids")

        samples = []
        scanned = 0
        for idx, (tid, task) in enumerate(items):
            if idx < 100 or tid in skip_ids:
                continue
            scanned += 1
            gold = solutions[tid][0]
            task1 = make_one_shot_task(task)
            task1["test"][0]["output"] = [[int(v) for v in row] for row in gold]
            prompt = build_prompt(task1, tokenizer, ck)
            spans = locate_one(prompt, task1, tokenizer)
            gold_id = gold_first_token_id(tokenizer, gold)
            ok, pred, _ = first_token_forward(model, tokenizer, prompt, gold_id)
            if scanned % 20 == 0 or ok:
                log(f"scan {scanned} kept={len(samples)} tid={tid} first_ok={ok} pred={pred}")
            if not ok:
                continue
            if "DemoOut1" not in spans or "DemoOutN" not in spans:
                log(f"  skip {tid}: missing DemoOut keys={[k for k in spans if 'Out' in k or k.startswith('Demo')]}")
                continue
            samples.append(
                {
                    "task_id": tid,
                    "prompt": prompt,
                    "spans": spans,
                    "gold_id": gold_id,
                }
            )
            if len(samples) >= TARGET_N:
                break
        log(f"kept {len(samples)}/{TARGET_N} after scanning {scanned}")
        if not samples:
            raise RuntimeError("没有留下任何一条示例样本")

        known, flat = score_scan_match(model, samples)
        extra = flat[:3]
        log("=== heatmaps ===")
        figures = plot_samples(model, samples, extra)
        m3, m2, prev = prev_lookup()
        payload = {
            "n_samples": len(samples),
            "scanned": scanned,
            "task_ids": [s["task_id"] for s in samples],
            "known": known,
            "scan": flat[:30],
            "figures": figures,
        }
        JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        write_report(payload, m3, m2, prev)
        log("DONE")
    except Exception:
        log(traceback.format_exc())
        raise
    finally:
        tee.close()


if __name__ == "__main__":
    main()
