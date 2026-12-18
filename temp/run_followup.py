#!/usr/bin/env python3
"""两条示例对比、hook_z 置零消融、注意力热图。一次加载模型，顺序跑完。

输出：temp/followup_report.md、temp/followup.log、temp/figures/*.png
"""
from __future__ import annotations

import copy
import gc
import json
import os
import sys
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path

# 必须在导入 run_scat_targeted_attr 之前设置（其 setdefault 不会覆盖）
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib

matplotlib.use("Agg")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
TEMP = ROOT / "temp"
FIGURES = TEMP / "figures"
LOG_PATH = TEMP / "followup.log"
REPORT_PATH = TEMP / "followup_report.md"
CHALLENGES = ROOT / "data" / "scat_targeted" / "test_challenges.json"
SOLUTIONS = ROOT / "data" / "scat_targeted" / "test_solutions.json"
MERGED_DIR = Path("/data0/hushengchun/qwen3-32b-lora-scat_targeted-merged-fp16")
TZ = timezone(timedelta(hours=8))

SKIP_FIRST = 100
TARGET_N = 50

KNOWN_WRITE = [
    ((53, 19), "Final->Copy"),
    ((58, 59), "Final->Copy"),
    ((41, 11), "Final->DemoOut1"),
    ((42, 54), "Final->DemoOutN"),
    ((54, 59), "Final->QLast"),
    ((54, 60), "Final->QLast"),
    ((52, 36), "QLast->WinDigit"),
]
KNOWN_INDUCT_3 = [
    ((45, 33), "DemoOut1->Demo2Out1"),
    ((41, 14), "DemoOut1->Demo2Out1"),
    ((42, 51), "DemoOutN->Demo2OutN"),
    ((37, 1), "DemoOut1->Demo1Out1"),
    ((21, 36), "DemoOutN->Demo1OutN"),
]
KNOWN_INDUCT_2 = [
    ((45, 33), "DemoOut1->Demo1Out1"),
    ((41, 14), "DemoOut1->Demo1Out1"),
    ((42, 51), "DemoOutN->Demo1OutN"),
    ((37, 1), "DemoOut1->Demo1Out1"),
    ((21, 36), "DemoOutN->Demo1OutN"),
]
# 对照格：首位 / self / 整段相关
COMPARE_PATTERNS_3 = [
    "Final->DemoOutN",
    "Final->DemoOut1",
    "Final->Final",
    "Final->Copy",
]
COMPARE_PATTERNS_2 = COMPARE_PATTERNS_3

HEATMAP_HEADS = [(45, 33), (41, 14), (42, 51), (41, 11), (53, 19)]

ABLATION_GROUPS = [
    ("baseline", []),
    ("control_(0,0)", [(0, 0)]),
    ("copy_(53,19)+(58,59)", [(53, 19), (58, 59)]),
    ("induction_(45,33)+(41,14)+(42,51)", [(45, 33), (41, 14), (42, 51)]),
    ("alone_(41,11)", [(41, 11)]),
    ("alone_(42,54)", [(42, 54)]),
]


class Tee:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("w", encoding="utf-8")
        self._out = sys.stdout

    def write(self, s):
        self._out.write(s)
        self._fh.write(s)
        self._fh.flush()

    def flush(self):
        self._out.flush()
        self._fh.flush()

    def close(self):
        self._fh.close()


def now_str():
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")


def log(msg: str):
    print(f"[{now_str()}] {msg}", flush=True)


def free_cuda():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_mem():
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    a = torch.cuda.memory_allocated() / 1024**3
    r = torch.cuda.memory_reserved() / 1024**3
    return f"alloc={a:.2f}GiB reserved={r:.2f}GiB"


# ---------------------------------------------------------------------------
# prompt / spans
# ---------------------------------------------------------------------------


def build_prompt(task: dict, tokenizer, ck: dict) -> str:
    from export_mtm_csv import SYSTEM_PROMPT, task_user_content

    user = task_user_content(task)
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        tokenize=False,
        add_generation_prompt=True,
        **ck,
    )


def make_two_shot_task(task: dict) -> dict:
    """删掉 train[2]，系统提示不动；示例编号由 task_user_content 按剩余条数重排。"""
    t = copy.deepcopy(task)
    train = list(t.get("train") or [])
    if len(train) >= 3:
        t["train"] = train[:2]
    return t


def _fill_demo_k_spans(prompt: str, tokenizer, spans: dict, k: int, end_at: int):
    """当 locate 因 starts[k+1]==-1 跳过第 k 例时，手工补 Demo{k}*。"""
    from export_mtm_csv import (
        _char_to_tok,
        _first_last_digit_tok,
        _query_output_char_spans,
        _section_starts,
    )

    starts = _section_starts(prompt)
    a = starts.get(k, -1)
    if a is None or a < 0 or end_at <= a:
        return spans
    block = prompt[a:end_at]
    qspan, ospan = _query_output_char_spans(block, a)
    if qspan:
        _, ql = _first_last_digit_tok(tokenizer, prompt, qspan[0], qspan[1])
        if ql is not None:
            spans[f"Demo{k}QLast"] = ql
    if ospan:
        ov, ol = _first_last_digit_tok(tokenizer, prompt, ospan[0], ospan[1])
        if ov is not None:
            spans[f"Demo{k}Out1"] = ov
            if ov >= 1:
                spans[f"Demo{k}Out1-"] = ov - 1
        if ol is not None:
            spans[f"Demo{k}OutN"] = ol
    if f"Demo{k}Beg" not in spans:
        spans[f"Demo{k}Beg"] = _char_to_tok(tokenizer, prompt, a)
    return spans


def locate_and_alias(prompt: str, task: dict, tokenizer, *, two_shot: bool) -> dict:
    from export_mtm_csv import locate_attribution_spans, _section_starts

    spans = dict(locate_attribution_spans(prompt, task, tokenizer))
    if two_shot:
        # locate 的 bounds[2] 在无 Example 3 时用 starts[3]=-1，会整段跳过示例 2
        starts = _section_starts(prompt)
        test_at = starts.get("Test", -1)
        if "Demo2OutN" not in spans and test_at > 0:
            spans = _fill_demo_k_spans(prompt, tokenizer, spans, 2, test_at)
        # 末例（原示例 2）→ DemoOut*；前一例已是 Demo1*
        if "Demo2Out1" in spans:
            spans["DemoOut1"] = spans["Demo2Out1"]
            if "Demo2Out1-" in spans:
                spans["DemoOut1-"] = spans["Demo2Out1-"]
        if "Demo2OutN" in spans:
            spans["DemoOutN"] = spans["Demo2OutN"]
        if "Demo2QLast" in spans:
            spans["DemoQLast"] = spans["Demo2QLast"]
    return spans


def apply_bos_shift(spans: dict, n_encode: int, seq_len: int) -> dict:
    from export_mtm_csv import SCAT_SHIFT_KEYS

    out = dict(spans)
    if seq_len == n_encode + 1:
        for k in SCAT_SHIFT_KEYS:
            if k in out and isinstance(out[k], int):
                out[k] = int(out[k]) + 1
        if "CandDigits" in out:
            out["CandDigits"] = [int(x) + 1 for x in out["CandDigits"]]
    out["Final"] = out["A-"] = seq_len - 1
    return out


def gold_first_token_id(tokenizer, gold_grid) -> int:
    from export_mtm_csv import grid_to_text

    text = grid_to_text([[int(v) for v in row] for row in gold_grid])
    return tokenizer.encode(text, add_special_tokens=False)[0]


def first_token_forward(model, tokenizer, prompt: str, gold_id: int):
    """轻量前向：只看首 token，不缓存。"""
    import torch

    model_inputs = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
    with torch.no_grad():
        logits = model(model_inputs)
    seq_len = int(model_inputs.shape[1])
    row = logits[0, seq_len - 1]
    pred_id = int(row.argmax(dim=-1).item())
    gold_logit = float(row[gold_id].item())
    del logits, model_inputs, row
    free_cuda()
    return pred_id == gold_id, pred_id, gold_logit


def prepare_sample_tokens(model, tokenizer, sample: dict):
    """tokenize + BOS 偏移后的 spans，不跑模型。"""
    prompt = sample["prompt"]
    n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
    model_inputs = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
    seq_len = int(model_inputs.shape[1])
    loc = apply_bos_shift(sample["spans"], n_encode, seq_len)
    return model_inputs, loc, seq_len


def score_and_scan_streaming(model, tokenizer, samples, known_pairs, tag: str):
    """逐层 hook_pattern（不缓存全层 pattern/resid，避免共享卡 OOM）。

    每条样本每一层一次前向，同时更新已知头与 Final→DemoOutN 全头矩阵。
    """
    import math
    from collections import defaultdict

    import numpy as np
    import torch

    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    known_by_layer = defaultdict(list)
    for (layer, head), pat in known_pairs:
        known_by_layer[layer].append((head, pat))

    sums = defaultdict(float)
    counts = defaultdict(int)
    scan_sums = np.zeros((n_layers, n_heads), dtype=np.float64)
    scan_first = np.zeros((n_layers, n_heads), dtype=np.float64)
    scan_self = np.zeros((n_layers, n_heads), dtype=np.float64)
    scan_counts = np.zeros((n_layers, n_heads), dtype=np.int32)

    for i, s in enumerate(samples):
        log(f"score+scan {tag} {i+1}/{len(samples)} {gpu_mem()}")
        tokens, spans, seq_len = prepare_sample_tokens(model, tokenizer, s)
        if "DemoOutN" not in spans or "DemoOut1" not in spans or "Final" not in spans:
            log(f"  skip sample {i}: missing DemoOut/Final")
            del tokens
            continue
        dst = int(spans["Final"])
        src_n = int(spans["DemoOutN"])
        src_1 = int(spans["DemoOut1"])
        if not (0 <= dst < seq_len and 0 <= src_n < seq_len and 0 <= src_1 < seq_len):
            log(f"  skip sample {i}: span OOB dst={dst} srcN={src_n} seq={seq_len}")
            del tokens
            continue

        for layer in range(n_layers):
            name = f"blocks.{layer}.attn.hook_pattern"
            with torch.no_grad():
                _, cache = model.run_with_cache(tokens, names_filter=[name])
            pat = cache[name]
            if pat.dim() == 4:
                pat = pat[0]
            for head, pattern in known_by_layer.get(layer, []):
                try:
                    d_key, s_key = pattern.split("->")
                    if d_key not in spans or s_key not in spans:
                        continue
                    d_i, s_i = int(spans[d_key]), int(spans[s_key])
                    if 0 <= d_i < seq_len and 0 <= s_i < seq_len:
                        val = float(pat[head, d_i, s_i].item())
                        sums[(layer, head, pattern)] += val
                        counts[(layer, head, pattern)] += 1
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
        if (i + 1) % 5 == 0:
            log(f"  {tag} progress {i+1}/{len(samples)} {gpu_mem()}")

    known_out = []
    for (layer, head), pat in known_pairs:
        key = (layer, head, pat)
        n = counts[key]
        mean = sums[key] / n if n else float("nan")
        known_out.append(
            {"layer": layer, "head": head, "pattern": pat, "score": mean, "n": n}
        )
        log(f"  known ({layer},{head}) {pat} = {mean:.4f} (n={n})")

    means = np.divide(
        scan_sums, scan_counts, out=np.full_like(scan_sums, np.nan), where=scan_counts > 0
    )
    means_1 = np.divide(
        scan_first, scan_counts, out=np.full_like(scan_first, np.nan), where=scan_counts > 0
    )
    means_s = np.divide(
        scan_self, scan_counts, out=np.full_like(scan_self, np.nan), where=scan_counts > 0
    )
    flat = []
    for li in range(n_layers):
        for hi in range(n_heads):
            if scan_counts[li, hi] == 0 or math.isnan(means[li, hi]):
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
        log(f"  {tag} fullscan top1: {flat[0]}")
    return known_out, flat


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------


def zero_heads_hooks(heads: list[tuple[int, int]]):
    """置零指定 (L,H) 的 hook_z（全位置）。"""

    def make_hook(head_idx: int):
        def hook_fn(z, hook):
            # z: [batch, pos, n_heads, d_head]
            z = z.clone()
            z[:, :, head_idx, :] = 0.0
            return z

        return hook_fn

    return [(f"blocks.{L}.attn.hook_z", make_hook(H)) for L, H in heads]


def eval_with_ablation(model, tokenizer, samples_3, heads: list[tuple[int, int]]):
    import torch

    n_ok = 0
    gold_logits = []
    hooks = zero_heads_hooks(heads) if heads else []
    for i, s in enumerate(samples_3):
        tokens = model.to_tokens(s["prompt"], prepend_bos=False, padding_side="left")
        with torch.no_grad():
            if hooks:
                logits = model.run_with_hooks(tokens, fwd_hooks=hooks)
            else:
                logits = model(tokens)
        row = logits[0, -1]
        pred = int(row.argmax().item())
        gold_id = s["gold_id"]
        ok = pred == gold_id
        n_ok += int(ok)
        gold_logits.append(float(row[gold_id].item()))
        del logits, tokens
        if (i + 1) % 10 == 0:
            free_cuda()
            log(f"    ablate fwd {i+1}/{len(samples_3)} acc_so_far={n_ok/(i+1):.3f}")
    free_cuda()
    n = len(samples_3)
    return {
        "n": n,
        "first_token_acc": n_ok / n if n else float("nan"),
        "n_correct": n_ok,
        "mean_gold_logit": sum(gold_logits) / n if n else float("nan"),
    }


# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------


def token_labels(model, prompt: str):
    ids = model.to_tokens(prompt, prepend_bos=False)[0]
    raw = model.tokenizer.convert_ids_to_tokens(ids.tolist())
    return [t.replace("Ġ", " ").replace("Ċ", "\\n") for t in raw]


def crop_ranges(spans: dict, *, two_shot: bool):
    """y: 末例 Output → Final；x: 上一例 候选+Query+Output。"""
    if two_shot:
        last_out1 = spans.get("DemoOut1") or spans.get("Demo2Out1")
        prev_beg = spans.get("Demo1Beg")
        prev_out_n = spans.get("Demo1OutN")
        # 上一例终点：OutN+1；起点：Demo1Beg
    else:
        last_out1 = spans.get("DemoOut1") or spans.get("Demo3Out1")
        prev_beg = spans.get("Demo2Beg")
        prev_out_n = spans.get("Demo2OutN")

    y0 = spans.get("DemoOut1-", last_out1)
    if y0 is None and last_out1 is not None:
        y0 = max(int(last_out1) - 1, 0)
    y1 = int(spans["Final"]) + 1
    x0 = int(prev_beg) if prev_beg is not None else 0
    x1 = int(prev_out_n) + 1 if prev_out_n is not None else x0 + 1
    return int(y0), int(y1), int(x0), int(x1)


def plot_heatmaps(model, tokenizer, sample_3, sample_2):
    import torch

    if str(TEMP) not in sys.path:
        sys.path.insert(0, str(TEMP))
    from plot_head_attn import plot_attn as _plot

    # ensure tokenizer on model for token_labels
    if getattr(model, "tokenizer", None) is None:
        model.tokenizer = tokenizer

    saved = []
    layers_needed = sorted({L for L, _ in HEATMAP_HEADS})
    for tag, sample in (("3ex", sample_3), ("2ex", sample_2)):
        tokens_t, spans, seq_len = prepare_sample_tokens(model, tokenizer, sample)
        names = [f"blocks.{L}.attn.hook_pattern" for L in layers_needed]
        with torch.no_grad():
            _, cache = model.run_with_cache(tokens_t, names_filter=names)
        labels = token_labels(model, sample["prompt"])
        y0, y1, x0, x1 = crop_ranges(spans, two_shot=(tag == "2ex"))
        log(f"  heatmap {tag} crop y=[{y0}:{y1}] x=[{x0}:{x1}] seq={seq_len}")
        for L, H in HEATMAP_HEADS:
            pat = cache[f"blocks.{L}.attn.hook_pattern"]
            if pat.dim() == 4:
                mat = pat[0, H]
            else:
                mat = pat[H]
            out = FIGURES / f"attn_{tag}_L{L}H{H}.png"
            _plot(
                mat.detach().float().cpu(),
                labels,
                ystart=y0,
                ystop=y1,
                xstart=x0,
                xstop=x1,
                title=f"{tag} L{L}H{H}",
                out_path=out,
            )
            saved.append(str(out))
            log(f"    saved {out.name}")
        del cache, tokens_t
        free_cuda()
    return saved


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def fmt_score_table(rows):
    lines = ["| 头 | 模式 | Pattern Score | n |", "|---|---|---:|---:|"]
    for r in rows:
        lines.append(
            f"| ({r['layer']},{r['head']}) | `{r['pattern']}` | {r['score']:.4f} | {r['n']} |"
        )
    return "\n".join(lines)


def fmt_scan_top(flat, k=15):
    lines = [
        "| 名次 | 头 | Final→DemoOutN | Final→DemoOut1 | Final→Final |",
        "|---:|---|---:|---:|---:|",
    ]
    for i, r in enumerate(flat[:k], 1):
        lines.append(
            f"| {i} | ({r['layer']},{r['head']}) | {r['Final->DemoOutN']:.4f} | "
            f"{r['Final->DemoOut1']:.4f} | {r['Final->Final']:.4f} |"
        )
    return "\n".join(lines)


def write_report(payload: dict):
    lines = [
        "# 两条示例对比 / 消融 / 热图 报告",
        "",
        f"- 时间：{now_str()} (UTC+8)",
        f"- CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        f"- 模型：`{MERGED_DIR}`（4bit + TransformerLens）",
        f"- 样本：跳过前 {SKIP_FIRST} 条后，保留 3 条示例时首 token 正确的 {payload['n_samples']} 条",
        f"- task_ids：`{', '.join(payload['task_ids'][:10])}{'...' if len(payload['task_ids'])>10 else ''}`",
        "",
        "## 1. 已知头 Pattern Score（3 条 vs 2 条）",
        "",
        "### 写通路（3 条示例）",
        "",
        fmt_score_table(payload["known_3_write"]),
        "",
        "### 对应格 / 归纳（3 条示例）",
        "",
        fmt_score_table(payload["known_3_induct"]),
        "",
        "### 写通路（2 条示例）",
        "",
        fmt_score_table(payload["known_2_write"]),
        "",
        "### 对应格 / 归纳（2 条示例，仅「末例→前例」）",
        "",
        fmt_score_table(payload["known_2_induct"]),
        "",
        "## 2. Final→末例 Output 末位 全头扫描",
        "",
        "同一批 50 题；分数为 dst→src 单格注意力质量，对样本平均。",
        "",
        "### 3 条示例 Top-15",
        "",
        fmt_scan_top(payload["scan_3"]),
        "",
        "### 2 条示例 Top-15",
        "",
        fmt_scan_top(payload["scan_2"]),
        "",
        "## 3. hook_z 置零消融（仅 3 条示例 prompt）",
        "",
        "在 `blocks.{L}.attn.hook_z` 上把指定头全位置置零；对照头 (0,0)。",
        "",
        "| 条件 | 首 token 正确率 | 正确数 | 金标 logit 均值 | Δacc | Δlogit |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    base = payload["ablation"]["baseline"]
    for name, m in payload["ablation"].items():
        dacc = m["first_token_acc"] - base["first_token_acc"]
        dlog = m["mean_gold_logit"] - base["mean_gold_logit"]
        lines.append(
            f"| {name} | {m['first_token_acc']:.4f} | {m['n_correct']}/{m['n']} | "
            f"{m['mean_gold_logit']:.4f} | {dacc:+.4f} | {dlog:+.4f} |"
        )
    lines += [
        "",
        "## 4. 注意力热图",
        "",
        "第一题；纵轴=末例 Output→Final，横轴=上一例候选+Query+Output。",
        "",
    ]
    for p in payload.get("figures", []):
        lines.append(f"- `{p}`")
    lines += [
        "",
        "## 简要结论",
        "",
        payload.get("conclusion", "（见上表）"),
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    log(f"report -> {REPORT_PATH}")


def make_conclusion(payload: dict) -> str:
    bits = []
    scan3 = payload["scan_3"][:1]
    scan2 = payload["scan_2"][:1]
    if scan3:
        t = scan3[0]
        bits.append(
            f"3 条示例下 Final→DemoOutN 最高头为 ({t['layer']},{t['head']})="
            f"{t['Final->DemoOutN']:.3f}（首位格 {t['Final->DemoOut1']:.3f}，self {t['Final->Final']:.3f}）。"
        )
    if scan2:
        t = scan2[0]
        bits.append(
            f"2 条示例下最高为 ({t['layer']},{t['head']})={t['Final->DemoOutN']:.3f}"
            f"（首位格 {t['Final->DemoOut1']:.3f}，self {t['Final->Final']:.3f}）。"
        )
    abl = payload["ablation"]
    base = abl["baseline"]["first_token_acc"]
    for key in (
        "copy_(53,19)+(58,59)",
        "induction_(45,33)+(41,14)+(42,51)",
        "alone_(41,11)",
        "alone_(42,54)",
        "control_(0,0)",
    ):
        if key in abl:
            bits.append(
                f"{key} 后正确率 {abl[key]['first_token_acc']:.3f}（基线 {base:.3f}）。"
            )
    return " ".join(bits) if bits else "见表格。"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    tee = Tee(LOG_PATH)
    sys.stdout = tee
    sys.stderr = tee

    try:
        log("followup start")
        log(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "pptree"))

        log("importing load_model ...")
        from export_mtm_csv import chat_kwargs
        from run_scat_targeted_attr import load_model

        log("loading 4bit merged model (may take a while) ...")
        model, tokenizer = load_model()
        model.tokenizer = tokenizer
        ck = chat_kwargs(tokenizer)
        log(f"model ready L={model.cfg.n_layers} H={model.cfg.n_heads} {gpu_mem()}")

        challenges = json.loads(CHALLENGES.read_text(encoding="utf-8"))
        solutions = json.loads(SOLUTIONS.read_text(encoding="utf-8"))
        items = [(tid, challenges[tid]) for tid in challenges if tid in solutions]
        log(f"test set size={len(items)}; skip first {SKIP_FIRST}")

        # ---- sample 50 first-token-correct on 3-ex ----
        samples_3 = []
        samples_2 = []
        scanned = 0
        for tid, task in items[SKIP_FIRST:]:
            scanned += 1
            gold = solutions[tid][0]
            task3 = copy.deepcopy(task)
            task3["test"][0]["output"] = [[int(v) for v in row] for row in gold]
            prompt3 = build_prompt(task3, tokenizer, ck)
            spans3 = locate_and_alias(prompt3, task3, tokenizer, two_shot=False)
            gold_id = gold_first_token_id(tokenizer, gold)
            ok, pred, _ = first_token_forward(model, tokenizer, prompt3, gold_id)
            if scanned % 20 == 0 or ok:
                log(
                    f"scan {scanned} kept={len(samples_3)} tid={tid} "
                    f"first_ok={ok} pred={pred} gold={gold_id}"
                )
            if not ok:
                continue
            # 抽样只要求首 token 正确 + 能定位末例 Output 末位（Copy/WinDigit 可选）
            if "DemoOutN" not in spans3 or "DemoOut1" not in spans3:
                log(
                    f"  skip {tid}: missing DemoOut "
                    f"Out1={('DemoOut1' in spans3)} OutN={('DemoOutN' in spans3)} "
                    f"Copy={('Copy' in spans3)}"
                )
                continue

            task2 = make_two_shot_task(task3)
            prompt2 = build_prompt(task2, tokenizer, ck)
            spans2 = locate_and_alias(prompt2, task2, tokenizer, two_shot=True)
            if "DemoOutN" not in spans2 or "DemoOut1" not in spans2:
                log(
                    f"  skip {tid}: 2-shot alias missing DemoOut "
                    f"keys={[k for k in spans2 if k.startswith('Demo')]}"
                )
                continue

            samples_3.append(
                {
                    "task_id": tid,
                    "task": task3,
                    "prompt": prompt3,
                    "spans": spans3,
                    "gold_id": gold_id,
                }
            )
            samples_2.append(
                {
                    "task_id": tid,
                    "task": task2,
                    "prompt": prompt2,
                    "spans": spans2,
                    "gold_id": gold_id,
                }
            )
            if len(samples_3) >= TARGET_N:
                break

        log(f"kept {len(samples_3)}/{TARGET_N} after scanning {scanned} beyond skip")
        if len(samples_3) < TARGET_N:
            log(f"WARNING: only {len(samples_3)} samples; continuing")

        # ---- known heads + fullscan（每条一次前向）----
        known_3_all = KNOWN_WRITE + KNOWN_INDUCT_3
        known_2_all = KNOWN_WRITE + KNOWN_INDUCT_2

        log("=== stage: known heads + fullscan 3-ex ===")
        known_3, scan_3 = score_and_scan_streaming(
            model, tokenizer, samples_3, known_3_all, "3ex"
        )
        known_3_write = [
            next(r for r in known_3 if r["layer"] == L and r["head"] == H and r["pattern"] == p)
            for (L, H), p in KNOWN_WRITE
        ]
        known_3_induct = [
            next(r for r in known_3 if r["layer"] == L and r["head"] == H and r["pattern"] == p)
            for (L, H), p in KNOWN_INDUCT_3
        ]

        log("=== stage: known heads + fullscan 2-ex ===")
        known_2, scan_2 = score_and_scan_streaming(
            model, tokenizer, samples_2, known_2_all, "2ex"
        )
        known_2_write = [
            next(r for r in known_2 if r["layer"] == L and r["head"] == H and r["pattern"] == p)
            for (L, H), p in KNOWN_WRITE
        ]
        known_2_induct = [
            next(r for r in known_2 if r["layer"] == L and r["head"] == H and r["pattern"] == p)
            for (L, H), p in KNOWN_INDUCT_2
        ]

        log("=== stage: ablation (3-ex) ===")
        ablation = {}
        for name, heads in ABLATION_GROUPS:
            log(f"  condition {name} heads={heads}")
            ablation[name] = eval_with_ablation(model, tokenizer, samples_3, heads)
            log(
                f"    acc={ablation[name]['first_token_acc']:.4f} "
                f"logit={ablation[name]['mean_gold_logit']:.4f}"
            )

        log("=== stage: heatmaps ===")
        figures = plot_heatmaps(model, tokenizer, samples_3[0], samples_2[0])

        payload = {
            "n_samples": len(samples_3),
            "task_ids": [s["task_id"] for s in samples_3],
            "known_3_write": known_3_write,
            "known_3_induct": known_3_induct,
            "known_2_write": known_2_write,
            "known_2_induct": known_2_induct,
            "scan_3": scan_3,
            "scan_2": scan_2,
            "ablation": ablation,
            "figures": figures,
        }
        payload["conclusion"] = make_conclusion(payload)
        write_report(payload)

        # 额外落盘 JSON 便于后处理
        (TEMP / "followup_results.json").write_text(
            json.dumps(
                {
                    **payload,
                    "scan_3": scan_3[:50],
                    "scan_2": scan_2[:50],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        log("DONE")
    except Exception:
        log("FATAL:\n" + traceback.format_exc())
        raise
    finally:
        tee.close()


if __name__ == "__main__":
    main()
