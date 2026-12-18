#!/usr/bin/env python3
"""方格数据里，输出对不上唯一候选的那些题。

只核对第一个例子的冒号是否看 query。正确候选在这些题上没有唯一几何定义，不记。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["QLAST_GPU"] = os.environ.get("QLAST_GPU", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["QLAST_GPU"]
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))

from why_first_output import locate, prompt_of

QUERY_HEADS = ((47, 57), (49, 30), (47, 61), (56, 21), (49, 37), (17, 37), (51, 20), (51, 4))
JSONL = ROOT / "temp/colon_query_rest.jsonl"
LOG = ROOT / "temp/colon_query_rest.log"


def log(msg: str) -> None:
    line = msg.rstrip()
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def locate_loose(tokenizer, prompt, ex):
    from export_mtm_csv import (
        _DIGIT_RE,
        _cand_cell_tok,
        _char_to_tok,
        _query_output_char_spans,
        _section_starts,
        split_canvas,
    )

    starts = _section_starts(prompt)
    a = starts.get(1, -1)
    if a < 0:
        return None
    section = prompt[a:]
    cands, query = split_canvas(ex["input"])
    if not cands or not query:
        return None
    qspan, ospan = _query_output_char_spans(section, a)
    if not qspan or not ospan:
        return None
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    groups = []
    for cand_name, _grid in zip("ABC", cands):
        toks = []
        for index in range(9):
            tok = _cand_cell_tok(tokenizer, prompt, a, section, cand_name, index // 3, index % 3)
            if tok is None:
                return None
            toks.append(int(tok))
        groups.append(toks)
    qtoks = [
        int(_char_to_tok(tokenizer, prompt, qspan[0] + m.start()))
        for m in _DIGIT_RE.finditer(prompt[qspan[0]:qspan[1]])
    ]
    flat = [int(v) for row in ex["output"] for v in row]
    digits = list(_DIGIT_RE.finditer(prompt[ospan[0]:ospan[1]]))
    if len(digits) != len(flat) or not qtoks:
        return None
    ans = int(_char_to_tok(tokenizer, prompt, ospan[0] + digits[0].start()))
    if tokenizer.decode([ids[ans]]).strip() != str(flat[0]) or ans < 1:
        return None
    prefix_ids = ids[: ans + 1]
    prefix = tokenizer.decode(prefix_ids)
    if tokenizer.encode(prefix, add_special_tokens=False) != prefix_ids:
        prefix = prompt
    return {"prompt": prefix, "groups": groups, "qtoks": qtoks, "ans": ans}


def main():
    import numpy as np
    import torch

    from export_mtm_csv import chat_kwargs
    from run_followup import gpu_mem
    from run_scat_targeted_attr import load_model

    LOG.write_text("", encoding="utf-8")
    done = set()
    if JSONL.exists():
        for line in JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((row["s"], row["id"]))
    log(f"colon_query_rest start resume {len(done)}")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")
    q_sum = np.zeros((n_layers, n_heads))
    q_hit = np.zeros((n_layers, n_heads))
    n_q = 0
    files = {
        "train": json.loads((ROOT / "data/scat_targeted/train_challenges.json").read_text()),
        "test": json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text()),
    }
    fresh = JSONL.open("a", encoding="utf-8")
    skipped = 0
    covered = 0
    batch = 0
    for split, data in files.items():
        for tid, task in data.items():
            if (split, tid) in done:
                continue
            ex = task["train"][0]
            prompt = prompt_of(tokenizer, ck, ex)
            if locate(tokenizer, prompt, ex) is not None:
                covered += 1
                continue
            sample = locate_loose(tokenizer, prompt, ex)
            if sample is None:
                skipped += 1
                continue
            tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
            n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
            bos = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
            ids = tokenizer.encode(sample["prompt"], add_special_tokens=False)
            colon = sample["ans"] - 1
            if colon < 0 or tokenizer.decode([ids[colon]]) != ":\n":
                skipped += 1
                del tokens
                continue
            qpos = colon + bos
            qtoks = [t + bos for t in sample["qtoks"]]
            bucket = {}

            def keep(layer, bucket=bucket, qpos=qpos, qtoks=qtoks):
                def hook_fn(pattern, hook):
                    pat = pattern[0] if pattern.dim() == 4 else pattern
                    row = pat[:, qpos]
                    device = row.device
                    q = row.index_select(-1, torch.tensor(qtoks, device=device)).sum(-1)
                    qf = row.index_select(-1, torch.tensor([qtoks[0]], device=device)).squeeze(-1)
                    ql = row.index_select(-1, torch.tensor([qtoks[-1]], device=device)).squeeze(-1)
                    bucket[layer] = (
                        q.detach().float().cpu().numpy(),
                        qf.detach().float().cpu().numpy(),
                        ql.detach().float().cpu().numpy(),
                    )
                    return pattern

                return hook_fn

            with torch.no_grad():
                model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
            del tokens
            q = np.stack([bucket[layer][0] for layer in range(n_layers)])
            qf = np.stack([bucket[layer][1] for layer in range(n_layers)])
            ql = np.stack([bucket[layer][2] for layer in range(n_layers)])
            q_sum += q
            q_hit += q >= 0.25
            n_q += 1
            fresh.write(json.dumps({
                "s": split,
                "id": tid,
                "nq": len(qtoks),
                "q": [round(float(q[a, b]), 4) for a, b in QUERY_HEADS],
                "qf": [round(float(qf[a, b]), 4) for a, b in QUERY_HEADS],
                "ql": [round(float(ql[a, b]), 4) for a, b in QUERY_HEADS],
            }, ensure_ascii=False) + "\n")
            batch += 1
            if batch % 100 == 0:
                fresh.flush()
                log(f"done {n_q} covered {covered} skip {skipped}")
            if batch % 20 == 0:
                torch.cuda.empty_cache()
    fresh.close()
    np.savez(ROOT / "temp/colon_query_rest_acc.npz", q_sum=q_sum, q_hit=q_hit, n_q=np.array(n_q))
    log(f"forward done n_q={n_q} covered={covered} skip={skipped}")
    log("DONE")


if __name__ == "__main__":
    main()
