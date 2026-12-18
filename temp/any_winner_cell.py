#!/usr/bin/env python3
"""示例 1 的两个格式 token 是否看向正确候选的任意一格。

- Pre：答案第一格前面的 token，上次测到是 :\\n
- Post：query 最后一个数字后面的 token
分数是这 9 格的注意力之和，以及其中最高的一格。对照是另外两张候选里较高的那张。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("QLAST_GPU", "1")
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))
TEMP = ROOT / "temp"
STRONG = 0.15
KNOWN = (
    (45, 11), (45, 13), (45, 8), (39, 35), (42, 7), (42, 6),
    (41, 44), (42, 4), (42, 1), (48, 3), (57, 15), (58, 20),
)


def locate(tokenizer, prompt, ex):
    from export_mtm_csv import (
        _DIGIT_RE,
        _char_to_tok,
        _query_output_char_spans,
        _section_starts,
        split_canvas,
    )
    from query_index_chain import nine, pick_winner

    starts = _section_starts(prompt)
    a = starts.get(1, -1)
    b = starts.get(2, starts.get("Test", -1))
    if a < 0 or b <= a:
        return None
    section = prompt[a:b]
    cands, query = split_canvas(ex["input"])
    name, _origin = pick_winner(cands, ex["output"])
    if name is None or not query or not ex.get("output"):
        return None
    qspan, ospan = _query_output_char_spans(section, a)
    if not qspan or not ospan:
        return None
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    groups = []
    win_k = None
    for k, (cand_name, grid) in enumerate(zip("ABC", cands)):
        toks = nine(tokenizer, prompt, a, section, cand_name)
        if toks is None:
            return None
        for index, tok in enumerate(toks):
            digit = int(grid[index // 3][index % 3])
            if tokenizer.decode([ids[tok]]).strip() != str(digit):
                return None
        groups.append([int(t) for t in toks])
        if cand_name == name:
            win_k = k
    qtoks = []
    for match in _DIGIT_RE.finditer(prompt[qspan[0]:qspan[1]]):
        qtoks.append(int(_char_to_tok(tokenizer, prompt, qspan[0] + match.start())))
    flat = [int(v) for row in ex["output"] for v in row]
    digits = list(_DIGIT_RE.finditer(prompt[ospan[0]:ospan[1]]))
    if len(digits) != len(flat) or not qtoks or win_k is None:
        return None
    ans = int(_char_to_tok(tokenizer, prompt, ospan[0] + digits[0].start()))
    if tokenizer.decode([ids[ans]]).strip() != str(flat[0]) or ans < 1:
        return None
    pre = ans - 1
    post = qtoks[-1] + 1
    if not (qtoks[-1] < post < pre < ans):
        return None
    return {
        "groups": groups,
        "win_k": win_k,
        "pre": pre,
        "post": post,
        "pre_text": tokenizer.decode([ids[pre]]),
        "post_text": tokenizer.decode([ids[post]]),
        "window": [tokenizer.decode([ids[i]]) for i in range(qtoks[-1], ans + 1)],
    }


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import build_prompt, free_cuda, gpu_mem, log, now_str
    from run_scat_targeted_attr import load_model

    log("any_winner_cell start")
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("QLAST_GPU", "1")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    n_total = n_layers * n_heads
    hook_names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

    early = json.loads((TEMP / "query_index_early_results.json").read_text())
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    prepared = []
    for tid in early["task_ids"]:
        task = json.loads(json.dumps(challenges[tid]))
        prompt = build_prompt(task, tokenizer, ck)
        aligned = locate(tokenizer, prompt, task["train"][0])
        if aligned is None:
            log(f"skip {tid}")
            continue
        aligned["task_id"] = tid
        aligned["prompt"] = prompt
        prepared.append(aligned)
        log(
            f"keep {len(prepared)} {tid} post={aligned['post_text']!r} pre={aligned['pre_text']!r} "
            f"gap={json.dumps(aligned['window'], ensure_ascii=False)}"
        )
    if len(prepared) < 8:
        raise SystemExit(f"too few {len(prepared)}")

    # 0 Post，1 Pre。每项：赢家 9 格之和、9 格里的最大值、最高点落在这 9 格、另一张候选的 9 格之和。
    keys = ("win_sum", "win_max", "hit", "other_sum", "other_hit")
    acc = {key: np.zeros((2, n_total)) for key in keys}
    cnt = np.zeros(2)

    for si, sample in enumerate(prepared):
        n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        groups = [[t + shift for t in g] for g in sample["groups"]]
        positions = (sample["post"] + shift, sample["pre"] + shift)
        win_k = sample["win_k"]

        def keep(layer, groups=groups, positions=positions, win_k=win_k):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                sl = slice(layer * n_heads, (layer + 1) * n_heads)
                device = pat.device
                idxs = [torch.tensor(group, device=device) for group in groups]
                for bin_id, q in enumerate(positions):
                    row = pat[:, q]
                    cand_sum = []
                    cand_max = []
                    for idx in idxs:
                        taken = row.index_select(-1, idx)
                        cand_sum.append(taken.sum(-1))
                        cand_max.append(taken.max(-1).values)
                    cand_sum = torch.stack(cand_sum, 0).detach().float().cpu().numpy()
                    cand_max = torch.stack(cand_max, 0).detach().float().cpu().numpy()
                    argmax = row.argmax(-1).detach().cpu().numpy()
                    others = [k for k in range(3) if k != win_k]
                    other_sum = np.maximum(cand_sum[others[0]], cand_sum[others[1]])
                    hit = np.isin(argmax, groups[win_k]).astype(np.float64)
                    other_hit = np.isin(argmax, groups[others[0]] + groups[others[1]]).astype(np.float64)
                    acc["win_sum"][bin_id, sl] += cand_sum[win_k]
                    acc["win_max"][bin_id, sl] += cand_max[win_k]
                    acc["hit"][bin_id, sl] += hit
                    acc["other_sum"][bin_id, sl] += other_sum
                    acc["other_hit"][bin_id, sl] += other_hit
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(hook_names[layer], keep(layer)) for layer in range(n_layers)])
        cnt += 1
        del tokens
        torch.cuda.empty_cache()
        log(f"scan {si + 1}/{len(prepared)} {sample['task_id']}")
        if si % 4 == 3:
            free_cuda()

    def mean(key, bin_id):
        return acc[key][bin_id] / cnt[bin_id]

    def specialists(bin_id):
        win = mean("win_sum", bin_id)
        other = mean("other_sum", bin_id)
        ids = np.flatnonzero((win >= STRONG) & (win > other))
        return ids[np.argsort(-win[ids])] if len(ids) else ids

    known = np.array([layer * n_heads + head for layer, head in KNOWN])

    def fmt(value, digits=3):
        return "—" if value is None else f"{value:.{digits}f}"

    def group(ids, key, bin_id):
        if len(ids) == 0:
            return None
        return float(mean(key, bin_id)[list(ids)].mean())

    def best(bin_id, key="win_sum"):
        score = mean(key, bin_id)
        i = int(score.argmax())
        layer, head = divmod(i, n_heads)
        return layer, head, float(score[i]), float(mean("win_max", bin_id)[i]), float(mean("hit", bin_id)[i]), float(mean("other_sum", bin_id)[i])

    post_ids = specialists(0)
    pre_ids = specialists(1)
    post_n = sum(1 for s in prepared if True)
    lines = [
        "# 两个格式 token 是否看向正确候选的任意一格",
        "",
        f"- 时间：{now_str()}",
        f"- 样本：{len(prepared)} 条。",
        "- 正确候选的 9 格之和，以及这 9 格里最高的一格。另一张是另外两个候选里 9 格之和较高的那个。",
        "- 最高点比例是全局注意力最大的那个 token 落在这 9 格里的样本比例。",
        f"- 专项：9 格之和 ≥ 0.15，且高于另一张候选。query 后一格 {len(post_ids)} 颗，答案前的 :\\\\n {len(pre_ids)} 颗。",
        "",
        "| 位置 | 头 | 正确候选 9 格之和 | 9 格里最高一格 | 最高点在这 9 格 | 另一张候选 9 格之和 | 最高点在其他候选 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    labels = (("query 后一格", 0, post_ids), (":\\n", 1, pre_ids))
    dump = {"n": len(prepared), "post_text": {}, "pre_text": {}}
    for sample in prepared:
        dump["post_text"][sample["post_text"]] = dump["post_text"].get(sample["post_text"], 0) + 1
        dump["pre_text"][sample["pre_text"]] = dump["pre_text"].get(sample["pre_text"], 0) + 1
    lines.insert(5, "- query 后一格的文字：" + ", ".join(f"{json.dumps(k, ensure_ascii=False)} × {v}" for k, v in dump["post_text"].items()) + "。")
    lines.insert(6, "- 答案第一格前一格的文字：" + ", ".join(f"{json.dumps(k, ensure_ascii=False)} × {v}" for k, v in dump["pre_text"].items()) + "。")

    def add_row(title, ids, bin_id):
        if len(ids) == 0:
            layer, head, win, wmax, hit, other = best(bin_id)
            lines.append(
                f"| {title} 最高头 ({layer},{head}) | 1 | {win:.3f} | {wmax:.3f} | {hit:.2f} | {other:.3f} | {mean('other_hit', bin_id)[layer * n_heads + head]:.2f} |"
            )
            return
        lines.append(
            f"| {title} 专项 | {len(ids)} | {fmt(group(ids, 'win_sum', bin_id))} | {fmt(group(ids, 'win_max', bin_id))} | "
            f"{fmt(group(ids, 'hit', bin_id), 2)} | {fmt(group(ids, 'other_sum', bin_id))} | {fmt(group(ids, 'other_hit', bin_id), 2)} |"
        )

    for title, bin_id, ids in labels:
        add_row(title, ids, bin_id)
        lines.append(
            f"| {title} 已知12 | 12 | {fmt(group(known, 'win_sum', bin_id))} | {fmt(group(known, 'win_max', bin_id))} | "
            f"{fmt(group(known, 'hit', bin_id), 2)} | {fmt(group(known, 'other_sum', bin_id))} | {fmt(group(known, 'other_hit', bin_id), 2)} |"
        )
        layer, head, win, wmax, hit, other = best(bin_id)
        lines.append(
            f"| {title} 全体最高 ({layer},{head}) | 1 | {win:.3f} | {wmax:.3f} | {hit:.2f} | {other:.3f} | {float(mean('other_hit', bin_id)[layer * n_heads + head]):.2f} |"
        )

    lines += ["", "## 9 格之和最高的头", "", "| 位置 | 头 | 9 格之和 | 最高一格 | 最高点在这 9 格 | 另一张 |", "|---|---|---:|---:|---:|---:|"]
    top = []
    for title, bin_id, ids in labels:
        show = list(ids[:8]) if len(ids) else [int(mean("win_sum", bin_id).argmax())]
        for i in show:
            layer, head = divmod(int(i), n_heads)
            lines.append(
                f"| {title} | ({layer},{head}) | {mean('win_sum', bin_id)[i]:.3f} | {mean('win_max', bin_id)[i]:.3f} | "
                f"{mean('hit', bin_id)[i]:.2f} | {mean('other_sum', bin_id)[i]:.3f} |"
            )
            top.append({"where": title, "layer": layer, "head": head, "win_sum": float(mean("win_sum", bin_id)[i]), "hit": float(mean("hit", bin_id)[i])})
    text = "\n".join(lines) + "\n"
    (TEMP / "any_winner_cell_report.md").write_text(text, encoding="utf-8")
    (TEMP / "any_winner_cell_results.json").write_text(json.dumps({"n": post_n, "top": top, **dump}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(text, flush=True)
    log("DONE")


if __name__ == "__main__":
    main()
