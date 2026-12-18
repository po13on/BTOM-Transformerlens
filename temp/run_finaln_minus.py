#!/usr/bin/env python3
"""100 条未用过的题：Test 答案只留最后一格不写。

FinalN- = prompt 最后一个 token（末格数字前的空格或换行）。
扫 FinalN-→DemoOutN，并和 DemoOutN-→Demo2OutN 的头对比。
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
)

LOG_PATH = TEMP / "finaln_minus.log"
REPORT_PATH = TEMP / "finaln_minus_report.md"
JSON_PATH = TEMP / "finaln_minus_results.json"
DATA_PATH = TEMP / "finaln_minus_data.jsonl"
TARGET_N = 100
FOUND_MIN = 0.15

# query, key 名。FinalN- / AnsPrev 在 tokenize 之后写入 spans。
FN_KEYS = ["DemoOutN", "Demo2OutN", "Demo1OutN", "DemoOut1", "Demo2Out1", "Demo1Out1", "AnsPrev", "FinalN-"]
OLD_KEYS = ["Demo2OutN", "Demo1OutN", "Demo2Out1"]


def partial_body(grid):
    rows = [list(map(int, r)) for r in grid]
    if sum(len(r) for r in rows) < 2:
        return None, None
    last = int(rows[-1][-1])
    if len(rows[-1]) == 1:
        from export_mtm_csv import grid_to_text
        return grid_to_text(rows[:-1]) + "\n", last
    from export_mtm_csv import grid_to_text
    rows[-1] = rows[-1][:-1]
    return grid_to_text(rows) + " ", last


def used_ids():
    used = set()
    for name in (
        "final_early_results.json",
        "followup_results.json",
        "oneshot_results.json",
        "nout_minus_results.json",
    ):
        p = TEMP / name
        if p.exists():
            used.update(json.loads(p.read_text()).get("task_ids") or [])
    return used


def old_heads():
    p = TEMP / "nout_minus_ckpt.json"
    rows = json.loads(p.read_text()).get("found_demo2") or []
    return {(r["layer"], r["head"]) for r in rows}


def add_nout_minus(spans):
    out = dict(spans)
    for src, dst in (("DemoOutN", "DemoOutN-"), ("Demo2OutN", "Demo2OutN-"), ("Demo1OutN", "Demo1OutN-")):
        if isinstance(out.get(src), int):
            out[dst] = int(out[src]) - 1
    return out


def collect(model, tokenizer, ck):
    import torch
    from export_mtm_csv import locate_attribution_spans

    challenges = json.loads(CHALLENGES.read_text(encoding="utf-8"))
    solutions = json.loads(SOLUTIONS.read_text(encoding="utf-8"))
    skip = used_ids()
    items = [(tid, challenges[tid]) for tid in challenges if tid in solutions and tid not in skip]
    log(f"pool {len(items)} skip_used {len(skip)}")
    samples = []
    scanned = 0
    for tid, task in items:
        gold = solutions[tid][0]
        body, last = partial_body(gold)
        if body is None:
            continue
        scanned += 1
        task = json.loads(json.dumps(task))
        task["test"][0]["output"] = [[int(v) for v in row] for row in gold]
        prompt = build_prompt(task, tokenizer, ck) + body
        gold_id = tokenizer.encode(str(last), add_special_tokens=False)[0]
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        with torch.no_grad():
            logits = model(tokens)
        pred = int(logits[0, -1].argmax().item())
        ok = pred == gold_id
        del logits
        if scanned % 20 == 0 or (ok and len(samples) < 3):
            piece = tokenizer.convert_ids_to_tokens(int(tokens[0, -1].item()))
            log(f"scan {scanned} kept={len(samples)} {tid} ok={ok} last_tok={piece!r} gold={last}")
        del tokens
        if scanned % 10 == 0:
            free_cuda()
        if not ok:
            continue
        spans = dict(locate_attribution_spans(prompt, task, tokenizer))
        if "DemoOutN" not in spans:
            log(f"  skip {tid}: no DemoOutN")
            continue
        samples.append(
            {
                "task_id": tid,
                "prompt": prompt,
                "spans": spans,
                "gold_id": gold_id,
                "last_digit": last,
            }
        )
        if len(samples) >= TARGET_N:
            break
    log(f"kept {len(samples)} after scanning {scanned}")
    return samples


def scan(model, samples):
    import numpy as np
    import torch

    nL, nH = model.cfg.n_layers, model.cfg.n_heads
    names = [f"f:{k}" for k in FN_KEYS] + [f"o:{k}" for k in OLD_KEYS]
    acc = {k: np.zeros((nL, nH), dtype=np.float64) for k in names}
    hits = {k: np.zeros((nL, nH), dtype=np.int32) for k in names}
    cnt = {k: np.zeros((nL, nH), dtype=np.int32) for k in names}

    def add_row(layer, row, arg, spans, seq_len, prefix, keys):
        q_ok = True
        for key in keys:
            src = spans.get(key)
            if not isinstance(src, int) or not (0 <= src < seq_len):
                continue
            name = f"{prefix}:{key}"
            acc[name][layer] += row[:, src].detach().float().cpu().numpy()
            cnt[name][layer] += 1
            hits[name][layer] += (arg == src).detach().cpu().numpy().astype(np.int32)
        return q_ok

    for i, s in enumerate(samples):
        log(f"attr {i+1}/{len(samples)} {s['task_id']} {gpu_mem()}")
        tokens, spans, seq_len = prepare_sample_tokens(model, model.tokenizer, s)
        spans = add_nout_minus(spans)
        spans["FinalN-"] = seq_len - 1
        ids = tokens[0].tolist()
        ans_prev = seq_len - 2
        for j in range(seq_len - 2, max(seq_len - 6, 0), -1):
            piece = model.tokenizer.convert_ids_to_tokens(int(ids[j])).replace("Ġ", "").replace("Ċ", "")
            if piece.isdigit():
                ans_prev = j
                break
        spans["AnsPrev"] = ans_prev
        s["spans_live"] = {k: int(v) for k, v in spans.items() if isinstance(v, int)}
        qf = spans["FinalN-"]
        qo = spans.get("DemoOutN-")
        for layer in range(nL):
            hook = f"blocks.{layer}.attn.hook_pattern"
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens, names_filter=[hook])
            pat = cache[hook]
            if pat.dim() == 4:
                pat = pat[0]
            row = pat[:, qf, :]
            add_row(layer, row, row.argmax(-1), spans, seq_len, "f", FN_KEYS)
            if isinstance(qo, int) and 0 <= qo < seq_len:
                row_o = pat[:, qo, :]
                add_row(layer, row_o, row_o.argmax(-1), spans, seq_len, "o", OLD_KEYS)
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
        for li in range(nL):
            for hi in range(nH):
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

    return {k: pack(k) for k in names}


def index(rows):
    return {(r["layer"], r["head"]): r for r in rows}


def specialists_fn(packed):
    maps = {k: index(packed[f"f:{k}"]) for k in FN_KEYS}
    found = []
    for (L, H), rec in maps["DemoOutN"].items():
        score = rec["score"]
        if score < FOUND_MIN:
            continue
        controls = [maps[k].get((L, H), {}).get("score", 1.0) for k in ("DemoOut1", "Demo2Out1", "Demo1Out1", "FinalN-", "AnsPrev")]
        if score > max(controls):
            found.append(
                {
                    "layer": L,
                    "head": H,
                    "score": score,
                    "argmax_rate": rec["argmax_rate"],
                    "Demo2OutN": maps["Demo2OutN"].get((L, H), {}).get("score"),
                    "Demo1OutN": maps["Demo1OutN"].get((L, H), {}).get("score"),
                    "AnsPrev": maps["AnsPrev"].get((L, H), {}).get("score"),
                    "n": rec["n"],
                }
            )
    found.sort(key=lambda d: d["score"], reverse=True)
    return found


def top_table(rows, k=10):
    lines = ["| 名次 | 头 | 分数 | argmax 比例 | n |", "|---:|---|---:|---:|---:|"]
    for i, r in enumerate(rows[:k], 1):
        lines.append(f"| {i} | ({r['layer']},{r['head']}) | {r['score']:.4f} | {r['argmax_rate']:.2f} | {r['n']} |")
    return "\n".join(lines)


def write_report(samples, packed, found, old_set):
    fn = index(packed["f:DemoOutN"])
    old = index(packed["o:Demo2OutN"])
    new_set = {(r["layer"], r["head"]) for r in found}
    overlap = sorted(new_set & old_set)
    only_old = sorted(old_set - new_set)
    only_new = sorted(new_set - old_set)
    maps = {k: index(packed[f"f:{k}"]) for k in FN_KEYS}

    def job_line(L, H):
        scores = {k: maps[k].get((L, H), {}).get("score", float("nan")) for k in FN_KEYS}
        best = max(FN_KEYS, key=lambda k: scores[k] if scores[k] == scores[k] else -1)
        old_s = old.get((L, H), {}).get("score", float("nan"))
        return (
            f"- ({L},{H}) 在新数据上 DemoOutN-→Demo2OutN={old_s:.3f}；"
            f"FinalN- 最高是 {best}={scores[best]:.3f}"
            f"（DemoOutN={scores['DemoOutN']:.3f}，Demo2OutN={scores['Demo2OutN']:.3f}，"
            f"Demo1OutN={scores['Demo1OutN']:.3f}，已写末格 AnsPrev={scores['AnsPrev']:.3f}）"
        )

    lines = [
        "# FinalN- → DemoOutN",
        "",
        f"- 时间：{now_str()} (UTC+8)",
        "- Test 答案写到最后一格之前。FinalN- 是 prompt 末尾那个 token（末格前的空格或换行）。",
        f"- 未用过的题里，末格预测正确的 {len(samples)} 条。",
        f"- task_ids：`{', '.join(s['task_id'] for s in samples[:8])}...`",
        "",
        "## 1. FinalN-→DemoOutN",
        "",
    ]
    if found:
        bits = ", ".join(f"({r['layer']},{r['head']})={r['score']:.3f}（argmax {r['argmax_rate']:.2f}）" for r in found[:8])
        lines.append("高于首位、已写末格和 self 的头：" + bits)
    else:
        best = packed["f:DemoOutN"][0]
        lines.append(f"没有达到 0.15 且压过对照的头。最高 ({best['layer']},{best['head']})={best['score']:.4f}。")
    lines += ["", "### 最高 10", "", top_table(packed["f:DemoOutN"]), ""]
    lines += [
        "## 2. 和 DemoOutN-→Demo2OutN 是否同一批头",
        "",
        f"旧头集合是上次 50 条上压过对照的 {len(old_set)} 个头。新头是这次 FinalN-→DemoOutN 压过对照的头。",
        "",
        f"- 重合 {len(overlap)} 个：" + (", ".join(f"({a},{b})" for a, b in overlap) if overlap else "无"),
        "",
        "### 只在旧任务里、这次 FinalN-→DemoOutN 没入选的头",
        "",
    ]
    if not only_old:
        lines.append("无。")
    else:
        # 按旧边上的新测分数排序
        only_old_sorted = sorted(only_old, key=lambda lh: old.get(lh, {}).get("score", 0), reverse=True)
        for L, H in only_old_sorted[:15]:
            lines.append(job_line(L, H))
        if len(only_old_sorted) > 15:
            lines.append(f"- 其余 {len(only_old_sorted)-15} 个头略。")
    lines += ["", "### 只在 FinalN-→DemoOutN 里、不在旧集合的头", ""]
    if not only_new:
        lines.append("无。")
    else:
        for L, H in only_new[:15]:
            lines.append(job_line(L, H))
    lines += ["", "### 这次数据上 DemoOutN-→Demo2OutN 最高 8（示例部分没改）", "", top_table(packed["o:Demo2OutN"], k=8), ""]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"report -> {REPORT_PATH}")


def main():
    tee = Tee(LOG_PATH)
    sys.stdout = tee
    sys.stderr = tee
    try:
        log("finaln-minus start")
        log(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        from export_mtm_csv import chat_kwargs
        from run_scat_targeted_attr import load_model

        model, tokenizer = load_model()
        model.tokenizer = tokenizer
        ck = chat_kwargs(tokenizer)
        log(f"model ready {gpu_mem()}")
        samples = collect(model, tokenizer, ck)
        if len(samples) < 20:
            raise RuntimeError(f"only kept {len(samples)}")
        with DATA_PATH.open("w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps({"task_id": s["task_id"], "last_digit": s["last_digit"], "prompt": s["prompt"]}, ensure_ascii=False) + "\n")
        packed = scan(model, samples)
        found = specialists_fn(packed)
        old_set = old_heads()
        log(f"new specialists {len(found)} overlap {len({(r['layer'], r['head']) for r in found} & old_set)}")
        payload = {
            "n": len(samples),
            "task_ids": [s["task_id"] for s in samples],
            "found": found,
            "top_fn": packed["f:DemoOutN"][:15],
            "top_old_edge": packed["o:Demo2OutN"][:10],
        }
        JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        write_report(samples, packed, found, old_set)
        log("DONE")
    except Exception:
        log(traceback.format_exc())
        raise
    finally:
        tee.close()


if __name__ == "__main__":
    main()
