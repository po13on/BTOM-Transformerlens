#!/usr/bin/env python3
"""query 的每一格，是否去看上一例 output 里同一序号的格子。

固定槽位的平均会被“每题看的格子不一样”冲掉，所以这里按题先取 output 数字里的最大值，
再和“与自己同序号的那一格”比较。
"""
from __future__ import annotations

import json
import os
import sys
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


def digit_toks(tokenizer, prompt, abs0, abs1, which):
    from export_mtm_csv import _DIGIT_RE, _char_to_tok, _query_output_char_spans

    qspan, ospan = _query_output_char_spans(prompt[abs0:abs1], abs0)
    span = qspan if which == "query" else ospan
    if not span:
        return None
    digits = list(_DIGIT_RE.finditer(prompt[span[0]:span[1]]))
    if not digits:
        return None
    return [int(_char_to_tok(tokenizer, prompt, span[0] + m.start())) for m in digits]


def main():
    import numpy as np
    import torch

    from export_mtm_csv import _section_starts, chat_kwargs
    from run_followup import gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model
    from query_source import CORE, prepare_task

    log("query_span_align start")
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
            continue
        prompt = built["prompt"]
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        starts = _section_starts(prompt)
        bounds = {1: starts[2], 2: starts[3], 3: starts["Test"]}
        pack = {}
        ok = True
        for ex in (1, 2, 3):
            a, b = starts[ex], bounds[ex]
            q = digit_toks(tokenizer, prompt, a, b, "query")
            o = digit_toks(tokenizer, prompt, a, b, "output")
            if not q or not o:
                ok = False
                break
            cand_char = b + prompt[b:b + 500].find("Candidate A:\n")
            if cand_char < b:
                ok = False
                break
            cand = int(__import__("export_mtm_csv", fromlist=["_char_to_tok"])._char_to_tok(tokenizer, prompt, cand_char))
            gap = list(range(o[-1] + 1, cand))
            pack[ex] = {"q": q, "o": o, "gap": gap, "qtext": [tokenizer.decode([ids[t]]) for t in q], "otext": [tokenizer.decode([ids[t]]) for t in o]}
        if not ok:
            log(f"skip {tid}")
            continue
        # 测试 query
        test_at = starts["Test"]
        tq = digit_toks(tokenizer, prompt, test_at, len(prompt), "query")
        if not tq:
            log(f"skip test query {tid}")
            continue
        built["pack"] = pack
        built["tq"] = tq
        built["task_id"] = tid
        prepared.append(built)
        if len(prepared) == 1:
            log(f"align ex1 q={pack[1]['qtext']} o={pack[1]['otext']} gap={len(pack[1]['gap'])}")
        log(f"keep {len(prepared)} {tid}")
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    # 只汇总示例2的每一格，以及示例3、测试的首格和末格
    # key: (role, qi or 'first'/'last') -> sums
    keys = []
    for qi in range(6):
        keys.append(("ex2", qi))
    keys += [("ex3", "first"), ("ex3", "last"), ("test", "first"), ("test", "last")]
    stats = {key: {name: np.zeros(n_total) for name in ("diag", "off", "maxdigit", "sumdigit", "maxgap", "sumgap", "match", "miss")} for key in keys}
    counts = {key: 0 for key in keys}

    def shift_list(xs, n):
        return [x + n for x in xs]

    for si, sample in enumerate(prepared):
        prompt = sample["prompt"]
        n_encode = len(tokenizer.encode(prompt, add_special_tokens=False))
        tokens = model.to_tokens(prompt, prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        pack = {}
        for ex, item in sample["pack"].items():
            pack[ex] = {
                "q": shift_list(item["q"], shift),
                "o": shift_list(item["o"], shift),
                "gap": shift_list(item["gap"], shift),
                "qtext": item["qtext"],
                "otext": item["otext"],
            }
        tq = shift_list(sample["tq"], shift)

        def hook_fn(pattern, hook, pack=pack, tq=tq):
            layer = int(hook.name.split(".")[1])
            pat = pattern[0] if pattern.dim() == 4 else pattern
            sl = slice(layer * n_heads, (layer + 1) * n_heads)

            def take(q_tok, o_toks, gap, q_text, o_text, key):
                row = pat[:, q_tok, :].detach().float().cpu().numpy()
                digit = row[:, o_toks]
                gap_score = row[:, gap].max(axis=1) if gap else np.zeros(n_heads)
                n = digit.shape[1]
                if key[1] == "first":
                    i = 0
                elif key[1] == "last":
                    i = len(q_text) - 1
                else:
                    i = key[1]
                    if i >= len(q_text):
                        return
                if i < n:
                    same = digit[:, i]
                    others = np.delete(digit, i, axis=1)
                    off = others.mean(axis=1) if others.size else np.zeros(n_heads)
                else:
                    same = np.zeros(n_heads)
                    off = digit.mean(axis=1)
                mine = q_text[i]
                match_idx = [j for j, text in enumerate(o_text) if text == mine]
                miss_idx = [j for j, text in enumerate(o_text) if text != mine]
                match = digit[:, match_idx].max(axis=1) if match_idx else np.zeros(n_heads)
                miss = digit[:, miss_idx].max(axis=1) if miss_idx else np.zeros(n_heads)
                bucket = stats[key]
                bucket["diag"][sl] += same
                bucket["off"][sl] += off
                bucket["maxdigit"][sl] += digit.max(axis=1)
                bucket["sumdigit"][sl] += digit.sum(axis=1)
                bucket["maxgap"][sl] += gap_score
                bucket["sumgap"][sl] += row[:, gap].sum(axis=1) if gap else 0
                bucket["match"][sl] += match
                bucket["miss"][sl] += miss
                counts[key] += 1

            n2 = len(pack[2]["q"])
            for qi in range(min(n2, 6)):
                take(pack[2]["q"][qi], pack[1]["o"], pack[1]["gap"], pack[2]["qtext"], pack[1]["otext"], ("ex2", qi))
            take(pack[3]["q"][0], pack[2]["o"], pack[2]["gap"], pack[3]["qtext"], pack[2]["otext"], ("ex3", "first"))
            take(pack[3]["q"][-1], pack[2]["o"], pack[2]["gap"], pack[3]["qtext"], pack[2]["otext"], ("ex3", "last"))
            # 测试 query 对示例3。测试 query 文本不在 pack 里，用 decode 不方便，匹配项只对示例内的 query。
            row_last = pat[:, tq[-1], :].detach().float().cpu().numpy()
            row_first = pat[:, tq[0], :].detach().float().cpu().numpy()
            for key, row, i in ((("test", "first"), row_first, 0), (("test", "last"), row_last, len(pack[3]["o"]) - 1)):
                digit = row[:, pack[3]["o"]]
                gap = pack[3]["gap"]
                bucket = stats[key]
                bucket["diag"][sl] += digit[:, i]
                others = np.delete(digit, i, axis=1)
                bucket["off"][sl] += others.mean(axis=1) if others.size else 0
                bucket["maxdigit"][sl] += digit.max(axis=1)
                bucket["sumdigit"][sl] += digit.sum(axis=1)
                bucket["maxgap"][sl] += row[:, gap].max(axis=1) if gap else 0
                bucket["sumgap"][sl] += row[:, gap].sum(axis=1) if gap else 0
                counts[key] += 1
            return pattern

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(name, hook_fn) for name in names])
        del tokens
        log(f"scan {si + 1}/{len(prepared)} {sample['task_id']}")

    # counts 在 hook 里按层累加了，要除掉层数
    for key in counts:
        counts[key] //= n_layers

    def top_line(mean, k=5):
        idx = np.argsort(-mean)[:k]
        bits = []
        for i in idx:
            if mean[i] < 0.08:
                break
            layer, head = divmod(int(i), n_heads)
            bits.append(f"({layer},{head}) {mean[i]:.3f}")
        return "、".join(bits) if bits else "没有 ≥0.08 的头"

    lines = [
        "# query 第 i 格对上一例 output 第 i 格",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{len(prepared)} 题。query 往往比 output 短，同序号只在 output 够长时有定义。",
        "- 同序号：query 第 i 格对 output 第 i 格。",
        "- output最大：这一题 output 数字里分数最高的一格，再对题平均。间隙最大：output 最后一格之后到 Candidate 之前的最高 token。",
        "",
    ]
    titles = {
        ("ex2", 0): "示例2 query第1格看示例1",
        ("ex3", "first"): "示例3 query第1格看示例2",
        ("ex3", "last"): "示例3 query末格看示例2",
        ("test", "first"): "测试 query第1格看示例3",
        ("test", "last"): "测试 query末格看示例3",
    }
    show = [("ex2", qi) for qi in range(6) if counts[("ex2", qi)] > 0]
    show += [("ex3", "first"), ("ex3", "last"), ("test", "first"), ("test", "last")]
    lines.append("| query | 题数 | 同序号≥0.15 | 同序号最强 | output单格≥0.15 | 单格最强 | output数字加总最强 | 间隙单token最强 | 间隙加总最强 |")
    lines.append("|---|---:|---:|---|---:|---|---|---|---|")
    for key in show:
        c = counts[key]
        if c == 0:
            continue
        diag = stats[key]["diag"] / c
        off = stats[key]["off"] / c
        mx = stats[key]["maxdigit"] / c
        sm = stats[key]["sumdigit"] / c
        gap = stats[key]["maxgap"] / c
        gsum = stats[key]["sumgap"] / c
        name = titles.get(key)
        if name is None:
            name = f"示例2 query第{key[1] + 1}格看示例1"
        d_i = int(np.argmax(diag))
        m_i = int(np.argmax(mx))
        s_i = int(np.argmax(sm))
        g_i = int(np.argmax(gap))

        def fmt(i, arr):
            layer, head = divmod(i, n_heads)
            return f"({layer},{head}) {arr[i]:.3f}"

        lines.append(
            f"| {name} | {c} | {int((diag >= 0.15).sum())} | {fmt(d_i, diag)} | "
            f"{int((mx >= 0.15).sum())} | {fmt(m_i, mx)} | {fmt(s_i, sm)} | {fmt(g_i, gap)} | {fmt(int(np.argmax(gsum)), gsum)} |"
        )
    lines.append("")
    for key, title in (
        (("ex2", 0), "示例2第1格，output 数字里的最大值"),
        (("ex2", counts and 0), "占位"),
    ):
        pass
    # 末格单独展开，因为前面固定槽位表里末格最值得看
    last_qi = max(qi for role, qi in counts if role == "ex2" and isinstance(qi, int) and counts[(role, qi)] > 0)
    for key, title in (
        (("ex2", 0), "示例2 query第1格"),
        (("ex2", last_qi), f"示例2 query第{last_qi + 1}格"),
        (("ex3", "last"), "示例3 query末格"),
        (("test", "last"), "测试 query末格"),
    ):
        c = counts[key]
        mx = stats[key]["maxdigit"] / c
        diag = stats[key]["diag"] / c
        gap = stats[key]["maxgap"] / c
        sm = stats[key]["sumdigit"] / c
        lines.append(f"## {title}")
        lines.append("")
        lines.append(f"- 同序号最强：{top_line(diag)}")
        lines.append(f"- output任一格的最大值：{top_line(mx)}")
        lines.append(f"- output全部数字加总：{top_line(sm)}")
        lines.append(f"- 间隙任一 token 的最大值：{top_line(gap)}")
        if key[0] == "ex2":
            match = stats[key]["match"] / c
            miss = stats[key]["miss"] / c
            lines.append(f"- 与自己数字相同的 output 格：{top_line(match)}")
            lines.append(f"- 与自己数字不同的 output 格：{top_line(miss)}")
        lines.append("")
    text = "\n".join(lines) + "\n"
    (TEMP / "query_span_align_report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
