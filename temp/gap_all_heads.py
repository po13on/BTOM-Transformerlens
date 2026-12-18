#!/usr/bin/env python3
"""三个间隔 token 上，全部头有没有已经把注意力收到正确候选。

看两种范围：候选的 9 格，以及和 output 第一格同色的格子。
原 query 和 query 每个数字加 1 各跑一遍。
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

from gap_query_read import pick
from why_first_output import locate, prompt_of, shift_query


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import gpu_mem, log
    from run_scat_targeted_attr import load_model

    log("gap_all_heads start")
    filt = json.loads((ROOT / "temp/src_not_first.json").read_text())
    chosen = pick(filt["rows"], n=8)
    files = {
        "train": json.loads((ROOT / "data/scat_targeted/train_challenges.json").read_text()),
        "test": json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text()),
    }
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()} sample {len(chosen)}")

    # dist -> kind -> (win_sum, lose_sum) accumulated over examples, orig and shift
    acc = {
        mode: {
            dist: {kind: np.zeros((n_layers, n_heads, 2)) for kind in ("nine", "color")}
            for dist in (0, 1, 2, 3)
        }
        for mode in ("orig", "shift")
    }
    hits = {
        dist: {kind: np.zeros((n_layers, n_heads)) for kind in ("nine", "color")}
        for dist in (0, 1, 2, 3)
    }
    n = 0

    for row in chosen:
        ex = files[row["split"]][row["task_id"]]["train"][0]
        located = {}
        ok = True
        for mode, sample_ex in (("orig", ex), ("shift", shift_query(ex))):
            sample = locate(tokenizer, prompt_of(tokenizer, ck, sample_ex), sample_ex)
            if sample is None or sample["src_is_first"] or "ABC"[sample["win_k"]] != row["winner"]:
                ok = False
                break
            located[mode] = sample
        if not ok or located["orig"]["groups"] != located["shift"]["groups"]:
            log(f"skip {row['task_id']}")
            continue
        n += 1
        for mode in ("orig", "shift"):
            sample = located[mode]
            tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
            n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
            bos = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
            ans = sample["ans"]
            raw = [ans - d for d in (0, 1, 2, 3)]
            pos = [p + bos for p in raw]
            groups = [[t + bos for t in g] for g in sample["groups"]]
            by_color = {k: [groups[k][index] for kk, index in sample["same"] if kk == k] for k in range(3)}
            win = sample["win_k"]
            bucket = {}

            def keep(layer, bucket=bucket, pos=pos, groups=groups, by_color=by_color):
                def hook_fn(pattern, hook):
                    pat = pattern[0] if pattern.dim() == 4 else pattern
                    device = pat.device
                    rows = pat.index_select(1, torch.tensor(pos, device=device))
                    nine = torch.stack([
                        rows.index_select(-1, torch.tensor(groups[k], device=device)).sum(-1)
                        for k in range(3)
                    ], dim=-1)
                    color = []
                    for k in range(3):
                        if by_color[k]:
                            color.append(rows.index_select(-1, torch.tensor(by_color[k], device=device)).sum(-1))
                        else:
                            color.append(torch.zeros(rows.shape[0], rows.shape[1], device=device))
                    bucket[layer] = {
                        "nine": nine.detach().float().cpu().numpy(),
                        "color": torch.stack(color, dim=-1).detach().float().cpu().numpy(),
                    }
                    return pattern

                return hook_fn

            with torch.no_grad():
                model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
            del tokens
            for layer in range(n_layers):
                for kind in ("nine", "color"):
                    # [heads, npos, 3]
                    val = bucket[layer][kind]
                    for i, dist in enumerate((0, 1, 2, 3)):
                        taken = val[:, i, :]
                        winner = taken[:, win]
                        other = taken.copy()
                        other[:, win] = -1
                        lose = other.max(axis=1)
                        acc[mode][dist][kind][layer, :, 0] += winner
                        acc[mode][dist][kind][layer, :, 1] += lose
                        if mode == "orig":
                            hits[dist][kind][layer] += (winner >= 0.15) & (winner > lose)
            torch.cuda.empty_cache()
        if n % 10 == 0:
            log(f"done {n}")

    labels = {0: "output第一格", 1: ":\\n", 2: "Output", 3: "\\n\\n"}
    lines = [f"n={n}", ""]
    tops = {}
    for dist, label in labels.items():
        lines.append(f"## {label}")
        for kind in ("nine", "color"):
            win = acc["orig"][dist][kind][:, :, 0] / n
            lose = acc["orig"][dist][kind][:, :, 1] / n
            win_s = acc["shift"][dist][kind][:, :, 0] / n
            rate = hits[dist][kind] / n
            score = (win - lose) * (win >= 0.10)
            flat = score.reshape(-1)
            order = np.argsort(flat)[::-1][:8]
            lines.append(f"{kind} 最高的头（赢家减另一张，且赢家均值至少 0.10）")
            rows = []
            for idx in order:
                layer, head = divmod(int(idx), n_heads)
                if win[layer, head] < 0.10:
                    continue
                rec = {
                    "head": f"({layer},{head})",
                    "win": round(float(win[layer, head]), 3),
                    "lose": round(float(lose[layer, head]), 3),
                    "shift": round(float(win_s[layer, head]), 3),
                    "hit": round(float(rate[layer, head]), 3),
                }
                rows.append(rec)
                lines.append(
                    f"  {rec['head']} 赢家 {rec['win']:.3f} / 另一张 {rec['lose']:.3f}，"
                    f"query+1 后 {rec['shift']:.3f}，达标比例 {rec['hit']:.2f}"
                )
            tops[f"{dist}:{kind}"] = rows
            strong = int(((win >= 0.15) & (win > lose) & (rate >= 0.5)).sum())
            lines.append(f"  达标比例 ≥ 0.50 且均值过线的头：{strong}")
        lines.append("")
    text = "\n".join(lines)
    print(text, flush=True)
    (ROOT / "temp/gap_all_heads_report.md").write_text(text, encoding="utf-8")
    log("DONE")


if __name__ == "__main__":
    main()
