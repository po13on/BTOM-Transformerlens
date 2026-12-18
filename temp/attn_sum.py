#!/usr/bin/env python3
"""核对 hook_pattern 在 key 维上是否加总为 1。

含自己：位置 0..q。
只算前面：位置 0..q-1，不含当前 token。
"""
from __future__ import annotations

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


def main():
    import json

    import torch

    from any_winner_cell import locate
    from export_mtm_csv import chat_kwargs
    from run_followup import build_prompt, gpu_mem, log
    from run_scat_targeted_attr import load_model

    log("attn_sum start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded {gpu_mem()}")

    early = json.loads((ROOT / "temp/query_index_early_results.json").read_text())
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    prepared = []
    for tid in early["task_ids"]:
        task = json.loads(json.dumps(challenges[tid]))
        prompt = build_prompt(task, tokenizer, ck)
        aligned = locate(tokenizer, prompt, task["train"][0])
        if aligned is None:
            continue
        aligned["prompt"] = prompt
        aligned["task_id"] = tid
        prepared.append(aligned)

    worst = {
        "all": 0.0,
        "inclusive": 0.0,
        "future": 0.0,
    }
    pre_self = []
    pre_prev = []
    pre_incl = []
    pre_future = []

    for sample in prepared:
        n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        shift = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
        pre = sample["pre"] + shift
        stats = {}

        def keep(layer, pre=pre, stats=stats):
            def hook_fn(pattern, hook):
                pat = pattern[0] if pattern.dim() == 4 else pattern
                total = pat.sum(-1)
                inclusive = pat.cumsum(-1).diagonal(dim1=-2, dim2=-1)
                self_attn = pat.diagonal(dim1=-2, dim2=-1)
                future = total - inclusive
                stats[layer] = {
                    "all": float((total - 1).abs().max()),
                    "inclusive": float((inclusive - 1).abs().max()),
                    "future": float(future.abs().max()),
                    "pre_self": self_attn[:, pre].detach().float().cpu(),
                    "pre_prev": (inclusive[:, pre] - self_attn[:, pre]).detach().float().cpu(),
                    "pre_incl": inclusive[:, pre].detach().float().cpu(),
                    "pre_future": future[:, pre].detach().float().cpu(),
                }
                return pattern

            return hook_fn

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
        for layer in range(n_layers):
            row = stats[layer]
            worst["all"] = max(worst["all"], row["all"])
            worst["inclusive"] = max(worst["inclusive"], row["inclusive"])
            worst["future"] = max(worst["future"], row["future"])
            pre_self.append(row["pre_self"])
            pre_prev.append(row["pre_prev"])
            pre_incl.append(row["pre_incl"])
            pre_future.append(row["pre_future"])
        del tokens
        torch.cuda.empty_cache()
        log(f"scan {sample['task_id']} seq_shift={shift} pre={pre}")

    self_cat = torch.stack(pre_self)
    prev_cat = torch.stack(pre_prev)
    incl_cat = torch.stack(pre_incl)
    fut_cat = torch.stack(pre_future)
    text = "\n".join([
        f"n={len(prepared)} layers={n_layers} heads={n_heads}",
        f"任一位置、任一头，全部 key 之和偏离 1 的最大值 {worst['all']:.3e}",
        f"含自己（0..q）之和偏离 1 的最大值 {worst['inclusive']:.3e}",
        f"后面 token 的注意力绝对值最大 {worst['future']:.3e}",
        f":\\n 含自己：min {float(incl_cat.min()):.8f} max {float(incl_cat.max()):.8f}",
        f":\\n 只算前面：min {float(prev_cat.min()):.6f} mean {float(prev_cat.mean()):.6f} max {float(prev_cat.max()):.6f}",
        f":\\n 看自己：min {float(self_cat.min()):.6f} mean {float(self_cat.mean()):.6f} max {float(self_cat.max()):.6f}",
        f":\\n 看后面：max {float(fut_cat.abs().max()):.3e}",
    ])
    print(text, flush=True)
    (ROOT / "temp/attn_sum_report.md").write_text(text + "\n", encoding="utf-8")
    log("DONE")


if __name__ == "__main__":
    main()
