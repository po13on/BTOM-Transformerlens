#!/usr/bin/env python3
"""答案第一格看的同色格，落在 A、B 还是 C。并看每一层有没有在读 query。"""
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

from why_first_output import KNOWN, locate, prompt_of, shift_query


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import gpu_mem, log
    from run_scat_targeted_attr import load_model

    log("where_winner start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    known = [layer * n_heads + head for layer, head in KNOWN]
    head_4511 = 45 * n_heads + 11
    log(f"loaded {gpu_mem()}")

    early = json.loads((ROOT / "temp/query_index_early_results.json").read_text())
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    rows = []
    layer_query = np.zeros(n_layers)
    layer_query_max = np.zeros(n_layers)

    for tid in early["task_ids"]:
        ex = challenges[tid]["train"][0]
        sample = locate(tokenizer, prompt_of(tokenizer, ck, ex), ex)
        if sample is None:
            log(f"skip {tid}")
            continue
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        q = sample["ans"] + shift
        groups = [[t + shift for t in g] for g in sample["groups"]]
        qtoks = [t + shift for t in sample["qtoks"]]
        by_cand = {k: [groups[k][index] for kk, index in sample["same"] if kk == k] for k in range(3)}
        first = {}
        for k in range(3):
            hits = [index for kk, index in sample["same"] if kk == k]
            first[k] = groups[k][min(hits)] if hits else None
        src_tok = groups[sample["win_k"]][sample["src"]]
        bucket = {}

        def keep(layer, q=q, by_cand=by_cand, first=first, qtoks=qtoks, src_tok=src_tok, bucket=bucket):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                row = pat[:, q]
                device = row.device
                sums = []
                firsts = []
                for k in range(3):
                    if by_cand[k]:
                        taken = row.index_select(-1, torch.tensor(by_cand[k], device=device))
                        sums.append(taken.sum(-1))
                    else:
                        sums.append(torch.zeros(row.shape[0], device=device))
                    if first[k] is None:
                        firsts.append(torch.zeros(row.shape[0], device=device))
                    else:
                        firsts.append(row[:, first[k]])
                qry = row.index_select(-1, torch.tensor(qtoks, device=device)).sum(-1)
                bucket[layer] = {
                    "sum": torch.stack(sums).detach().float().cpu().numpy(),
                    "first": torch.stack(firsts).detach().float().cpu().numpy(),
                    "src": row[:, src_tok].detach().float().cpu().numpy(),
                    "query": qry.detach().float().cpu().numpy(),
                }
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
        cat_sum = np.concatenate([bucket[layer]["sum"] for layer in range(n_layers)], axis=1)
        cat_first = np.concatenate([bucket[layer]["first"] for layer in range(n_layers)], axis=1)
        cat_src = np.concatenate([bucket[layer]["src"] for layer in range(n_layers)])
        cat_query = np.concatenate([bucket[layer]["query"] for layer in range(n_layers)])
        for layer in range(n_layers):
            layer_query[layer] += float(bucket[layer]["query"].mean())
            layer_query_max[layer] += float(bucket[layer]["query"].max())
        win = sample["win_k"]
        known_sum = cat_sum[:, known].mean(axis=1)
        known_first = cat_first[:, known].mean(axis=1)
        row = {
            "id": tid[-4:],
            "winner": "ABC"[win],
            "src_is_first": sample["src_is_first"],
            "known_sum": [round(float(x), 3) for x in known_sum],
            "known_first": [round(float(x), 3) for x in known_first],
            "known_src": round(float(cat_src[known].mean()), 3),
            "h_sum": [round(float(x), 3) for x in cat_sum[:, head_4511]],
            "h_first": [round(float(x), 3) for x in cat_first[:, head_4511]],
            "h_src": round(float(cat_src[head_4511]), 3),
            "h_query": round(float(cat_query[head_4511]), 3),
        }
        rows.append(row)
        log(f"{row['id']} win={row['winner']} src_first={row['src_is_first']} known_sum={row['known_sum']} h4511_sum={row['h_sum']} src={row['h_src']}")
        del tokens
        torch.cuda.empty_cache()

    n = len(rows)
    layer_query /= n
    layer_query_max /= n
    lines = [f"n={n}", "每层平均 / 该层最高头 对 query 的注意力"]
    for layer in range(n_layers):
        if layer_query_max[layer] >= 0.05 or layer in (0, 1, 2, 44, 45):
            lines.append(f"L{layer}: mean {layer_query[layer]:.3f} max {layer_query_max[layer]:.3f}")
    text = "\n".join(lines)
    print(text, flush=True)
    print(json.dumps(rows, ensure_ascii=False, indent=2), flush=True)
    (ROOT / "temp/where_winner_report.md").write_text(text + "\n" + json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log("DONE")


if __name__ == "__main__":
    main()
