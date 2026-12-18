#!/usr/bin/env python3
"""三条示例：全头搜索 Final→Demo1/Demo2 的 Output 首位与末位。

同一趟前向里同时量：数字格、写前位（Out1-）、整段 Output、以及末例对照。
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
    first_token_forward,
    free_cuda,
    gold_first_token_id,
    gpu_mem,
    log,
    now_str,
    prepare_sample_tokens,
)

LOG_PATH = TEMP / "final_early.log"
REPORT_PATH = TEMP / "final_early_report.md"
JSON_PATH = TEMP / "final_early_results.json"
TARGET_N = 50

# query 都是 Final。值是 key 的 span 名。
CELL_KEYS = [
    "Demo1Out1",
    "Demo1OutN",
    "Demo2Out1",
    "Demo2OutN",
    "DemoOut1",
    "DemoOutN",
    "Final",
    "Demo1Out1-",
    "Demo2Out1-",
    "DemoOut1-",
]
REQUIRED = ["Demo1Out1", "Demo1OutN", "Demo2Out1", "Demo2OutN", "DemoOut1", "DemoOutN", "Final"]
TARGETS = ["Demo1Out1", "Demo1OutN", "Demo2Out1", "Demo2OutN"]
# 一条边要算「找到」，得分至少这么高，并且高于末例两位和 self
FOUND_MIN = 0.15


def locate3(prompt: str, task: dict, tokenizer) -> dict:
    from export_mtm_csv import locate_attribution_spans

    return dict(locate_attribution_spans(prompt, task, tokenizer))


def _idx(spans, key, seq_len):
    if key not in spans or not isinstance(spans[key], int):
        return None
    i = int(spans[key])
    if 0 <= i < seq_len:
        return i
    return None


def scan(model, samples):
    import numpy as np
    import torch

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    acc = {k: np.zeros((n_layers, n_heads), dtype=np.float64) for k in CELL_KEYS}
    hits = {k: np.zeros((n_layers, n_heads), dtype=np.int32) for k in CELL_KEYS}
    cnt = {k: np.zeros((n_layers, n_heads), dtype=np.int32) for k in CELL_KEYS}
    span_names = ["Demo1Span", "Demo2Span", "Demo3Span"]
    span_acc = {k: np.zeros((n_layers, n_heads), dtype=np.float64) for k in span_names}
    span_cnt = {k: np.zeros((n_layers, n_heads), dtype=np.int32) for k in span_names}
    # 已知头抽查：末例首位看示例2首位
    sanity_acc = np.zeros((n_layers, n_heads), dtype=np.float64)
    sanity_cnt = np.zeros((n_layers, n_heads), dtype=np.int32)

    for i, s in enumerate(samples):
        log(f"scan {i+1}/{len(samples)} {s['task_id']} {gpu_mem()}")
        tokens, spans, seq_len = prepare_sample_tokens(model, model.tokenizer, s)
        dst = _idx(spans, "Final", seq_len)
        if dst is None:
            log("  skip: no Final")
            del tokens
            continue
        cells = {k: _idx(spans, k, seq_len) for k in CELL_KEYS}
        spans_ok = True
        for k in REQUIRED:
            if cells[k] is None:
                spans_ok = False
                log(f"  skip missing {k}")
                break
        if not spans_ok:
            del tokens
            continue

        ranges = {}
        for name, a, b in (
            ("Demo1Span", cells["Demo1Out1"], cells["Demo1OutN"]),
            ("Demo2Span", cells["Demo2Out1"], cells["Demo2OutN"]),
            ("Demo3Span", cells["DemoOut1"], cells["DemoOutN"]),
        ):
            lo, hi = min(a, b), max(a, b)
            ranges[name] = (lo, hi)

        q_sanity = cells["DemoOut1"]
        k_sanity = cells["Demo2Out1"]

        for layer in range(n_layers):
            name = f"blocks.{layer}.attn.hook_pattern"
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens, names_filter=[name])
            pat = cache[name]
            if pat.dim() == 4:
                pat = pat[0]
            row = pat[:, dst, :]
            argmax = row.argmax(dim=-1)
            for key, src in cells.items():
                if src is None:
                    continue
                acc[key][layer] += row[:, src].detach().float().cpu().numpy()
                cnt[key][layer] += 1
                hits[key][layer] += (argmax == src).detach().cpu().numpy().astype(np.int32)
            for sname, (lo, hi) in ranges.items():
                span_acc[sname][layer] += row[:, lo : hi + 1].sum(dim=-1).detach().float().cpu().numpy()
                span_cnt[sname][layer] += 1
            if q_sanity is not None and k_sanity is not None:
                sanity_acc[layer] += pat[:, q_sanity, k_sanity].detach().float().cpu().numpy()
                sanity_cnt[layer] += 1
            del cache, pat, row, argmax
            if layer % 16 == 15:
                free_cuda()
        del tokens
        free_cuda()

    def pack(acc_a, cnt_a, hit_a=None):
        rows = []
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.divide(acc_a, cnt_a, out=np.full_like(acc_a, np.nan), where=cnt_a > 0)
            rate = None
            if hit_a is not None:
                rate = np.divide(hit_a, cnt_a, out=np.full_like(acc_a, np.nan), where=cnt_a > 0)
        for li in range(n_layers):
            for hi in range(n_heads):
                if cnt_a[li, hi] == 0:
                    continue
                item = {
                    "layer": li,
                    "head": hi,
                    "score": float(mean[li, hi]),
                    "n": int(cnt_a[li, hi]),
                }
                if rate is not None:
                    item["argmax_rate"] = float(rate[li, hi])
                rows.append(item)
        rows.sort(key=lambda d: d["score"], reverse=True)
        return rows

    cell_rows = {k: pack(acc[k], cnt[k], hits[k]) for k in CELL_KEYS}
    span_rows = {k: pack(span_acc[k], span_cnt[k]) for k in span_names}
    sanity_rows = pack(sanity_acc, sanity_cnt)
    return cell_rows, span_rows, sanity_rows


def index_rows(rows):
    return {(r["layer"], r["head"]): r for r in rows}


def specialists(cell_rows):
    """目标格 ≥ FOUND_MIN，且高于末例首位、末例末位、self，也高于另外三个早期格。"""
    maps = {k: index_rows(cell_rows[k]) for k in CELL_KEYS}
    found = {k: [] for k in TARGETS}
    for key in TARGETS:
        others = [o for o in TARGETS if o != key]
        for (L, H), rec in maps[key].items():
            score = rec["score"]
            if score < FOUND_MIN:
                continue
            controls = [
                maps["DemoOut1"].get((L, H), {}).get("score", 1.0),
                maps["DemoOutN"].get((L, H), {}).get("score", 1.0),
                maps["Final"].get((L, H), {}).get("score", 1.0),
            ]
            controls += [maps[o].get((L, H), {}).get("score", 1.0) for o in others]
            if score > max(controls):
                found[key].append(
                    {
                        "layer": L,
                        "head": H,
                        "score": score,
                        "argmax_rate": rec["argmax_rate"],
                        "n": rec["n"],
                        "DemoOut1": maps["DemoOut1"].get((L, H), {}).get("score"),
                        "DemoOutN": maps["DemoOutN"].get((L, H), {}).get("score"),
                        "Final": maps["Final"].get((L, H), {}).get("score"),
                    }
                )
        found[key].sort(key=lambda d: d["score"], reverse=True)
    return found


def top_table(rows, k=12):
    lines = ["| 名次 | 头 | 分数 | argmax 比例 | n |", "|---:|---|---:|---:|---:|"]
    for i, r in enumerate(rows[:k], 1):
        rate = r.get("argmax_rate")
        rate_s = f"{rate:.2f}" if isinstance(rate, float) else "—"
        lines.append(
            f"| {i} | ({r['layer']},{r['head']}) | {r['score']:.4f} | {rate_s} | {r['n']} |"
        )
    return "\n".join(lines)


def write_report(samples, cell_rows, span_rows, sanity_rows, found):
    lines = [
        "# Final → 示例1/示例2 Output 全头搜索",
        "",
        f"- 时间：{now_str()} (UTC+8)",
        f"- CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        "- 三条示例都保留。分数是 Final 这一行打在目标 token 上的注意力质量。",
        f"- 样本：测试集从头起、首 token 正确，且四个目标格都能定位。n={len(samples)}。",
        f"- task_ids：`{', '.join(s['task_id'] for s in samples[:8])}...`",
        "",
        "判定：目标 ≥ 0.15，并且高于该头自己的 Final→末例首位、Final→末例末位、Final→Final，也高于另外三个早期格。",
        "",
        "## 是否找到",
        "",
    ]
    any_found = False
    for key in TARGETS:
        rows = found[key]
        if rows:
            any_found = True
            bits = ", ".join(
                f"({r['layer']},{r['head']})={r['score']:.3f}（argmax {r['argmax_rate']:.2f}）" for r in rows[:8]
            )
            lines.append(f"- Final→{key}：{bits}")
        else:
            best = cell_rows[key][0]
            lines.append(
                f"- Final→{key}：没有达到判定的头。最高是 ({best['layer']},{best['head']})={best['score']:.4f}，"
                f"argmax 比例 {best['argmax_rate']:.2f}。"
            )
    lines.append("")
    # 写前位，常常比数字格更强
    lines += ["## 写前位（数字前面的那个 token）", ""]
    for key in ("Demo1Out1-", "Demo2Out1-", "DemoOut1-"):
        best = cell_rows[key][0] if cell_rows[key] else None
        if best is None:
            lines.append(f"- Final→{key}：没有定位到。")
        else:
            lines.append(
                f"- Final→{key} 最高 ({best['layer']},{best['head']})={best['score']:.4f}，argmax {best['argmax_rate']:.2f}。"
            )
    lines.append("")
    lines += ["## 整段 Output（首位到末位，含中间的空格和换行）", ""]
    for key in ("Demo1Span", "Demo2Span", "Demo3Span"):
        best = span_rows[key][0]
        lines.append(f"- Final→{key} 最高 ({best['layer']},{best['head']})={best['score']:.4f}。")
    lines.append("")
    san = next((r for r in sanity_rows if r["layer"] == 45 and r["head"] == 33), None)
    d1 = next((r for r in cell_rows["DemoOut1"] if r["layer"] == 41 and r["head"] == 11), None)
    lines += [
        "## 抽查（确认位置没标错）",
        "",
        f"- (41,11) Final→DemoOut1 = {d1['score']:.4f}" if d1 else "- (41,11) 未计上",
        f"- (45,33) DemoOut1→Demo2Out1 = {san['score']:.4f}" if san else "- (45,33) 未计上",
        "",
    ]
    for key in TARGETS:
        lines += [f"## Final→{key} 最高 12", "", top_table(cell_rows[key]), ""]
    for key in ("Demo1Out1-", "Demo2Out1-"):
        lines += [f"## Final→{key} 最高 8", "", top_table(cell_rows[key], k=8), ""]
    lines.append("")
    if not any_found:
        lines.append(
            "四个数字格都没有压过末例和 self 的头。上面的最高分就是全库 64×64 的结果，不是残差带漏扫。"
        )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"report -> {REPORT_PATH}")


def main():
    tee = Tee(LOG_PATH)
    sys.stdout = tee
    sys.stderr = tee
    try:
        log("final-early start")
        log(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        from export_mtm_csv import chat_kwargs
        from run_scat_targeted_attr import load_model

        log("loading model ...")
        model, tokenizer = load_model()
        model.tokenizer = tokenizer
        ck = chat_kwargs(tokenizer)
        log(f"model ready {gpu_mem()}")

        challenges = json.loads(CHALLENGES.read_text(encoding="utf-8"))
        solutions = json.loads(SOLUTIONS.read_text(encoding="utf-8"))
        items = [(tid, challenges[tid]) for tid in challenges if tid in solutions]
        samples = []
        scanned = 0
        for tid, task in items:
            scanned += 1
            gold = solutions[tid][0]
            task3 = json.loads(json.dumps(task))
            task3["test"][0]["output"] = [[int(v) for v in row] for row in gold]
            prompt = build_prompt(task3, tokenizer, ck)
            spans = locate3(prompt, task3, tokenizer)
            if any(k not in spans for k in REQUIRED):
                continue
            gold_id = gold_first_token_id(tokenizer, gold)
            ok, pred, _ = first_token_forward(model, tokenizer, prompt, gold_id)
            if scanned % 25 == 0 or ok:
                log(f"fwd {scanned} kept={len(samples)} tid={tid} ok={ok} pred={pred}")
            if not ok:
                continue
            samples.append({"task_id": tid, "prompt": prompt, "spans": spans, "gold_id": gold_id})
            if len(samples) >= TARGET_N:
                break
        log(f"kept {len(samples)} after scanning {scanned}")
        if len(samples) < TARGET_N:
            raise RuntimeError(f"only kept {len(samples)}")

        cell_rows, span_rows, sanity_rows = scan(model, samples)
        found = specialists(cell_rows)
        for key in TARGETS:
            n = len(found[key])
            best = cell_rows[key][0]
            log(f"FOUND {key}: {n} best=({best['layer']},{best['head']}) {best['score']:.4f}")
        payload = {
            "task_ids": [s["task_id"] for s in samples],
            "found": found,
            "top": {k: cell_rows[k][:20] for k in CELL_KEYS},
            "span_top": {k: span_rows[k][:10] for k in span_rows},
            "sanity_45_33": next((r for r in sanity_rows if r["layer"] == 45 and r["head"] == 33), None),
        }
        JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        write_report(samples, cell_rows, span_rows, sanity_rows, found)
        log("DONE")
    except Exception:
        log(traceback.format_exc())
        raise
    finally:
        tee.close()


if __name__ == "__main__":
    main()
