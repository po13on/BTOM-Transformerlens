#!/usr/bin/env python3
"""把上一次的整段擦除拆开：冒号早期层读的是 query 还是候选，K 格读的是上一例 K 还是 output。"""
from __future__ import annotations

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

from chain_qkv import (  # noqa: E402
    COLON_HEADS,
    K_HEADS,
    LOG_PATH,
    REPORT_PATH,
    locate_one,
    log,
    prepare,
    shift_of,
    site_query,
)


def main():
    import numpy as np
    import torch

    from run_followup import gpu_mem
    from run_scat_targeted_attr import load_model

    # 不覆盖上一次的报告。日志接着写。
    log("chain_split start")
    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    prepared = prepare(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    n_total = n_layers * n_heads
    modes = ("clean", "colon_no_query", "colon_no_grid", "k_no_prevk", "k_no_out")
    buckets = ("K", "same_other", "winner", "other", "query", "prev_K", "prev_out")
    sites = ("ex1_colon", "ex2_qL", "test_qL", "ex2_Kcell")
    acc = {key: np.zeros(n_total) for key in ((m, s, b) for m in modes for s in sites for b in buckets)}
    cnt = {(m, s): 0 for m in modes for s in sites}
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]

    def run(mode):
        for si, sample in enumerate(prepared):
            ids = sample["ids"]
            tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
            shift = shift_of(tokens, len(ids))

            def hook(pattern, hook, sample=sample, shift=shift):
                layer = int(hook.name.split(".")[1])
                pat = pattern
                if mode == "colon_no_query" and layer < 47:
                    for loc in sample["locs"][:3]:
                        q = loc["colon"] + shift
                        src = [t + shift for t in loc["q_digits"]]
                        pat[:, :, q, src] = 0
                        denom = pat[:, :, q, :].sum(-1, keepdim=True).clamp_min(1e-8)
                        pat[:, :, q, :] = pat[:, :, q, :] / denom
                elif mode == "colon_no_grid" and layer < 47:
                    for loc in sample["locs"][:3]:
                        q = loc["colon"] + shift
                        src = [t + shift for group in loc["cells"] for t in group]
                        pat[:, :, q, src] = 0
                        denom = pat[:, :, q, :].sum(-1, keepdim=True).clamp_min(1e-8)
                        pat[:, :, q, :] = pat[:, :, q, :] / denom
                elif mode in ("k_no_prevk", "k_no_out") and layer < 45:
                    k = sample["fk"][1]
                    for ex_i in (1, 2, 3):
                        loc = sample["locs"][ex_i]
                        prev = sample["locs"][ex_i - 1]
                        src_toks = [prev["cells"][prev["win"]][k]] if mode == "k_no_prevk" else list(prev["out_digits"])
                        src = [t + shift for t in src_toks]
                        for group in loc["cells"]:
                            q = group[k] + shift
                            pat[:, :, q, src] = 0
                            denom = pat[:, :, q, :].sum(-1, keepdim=True).clamp_min(1e-8)
                            pat[:, :, q, :] = pat[:, :, q, :] / denom
                rowpat = pat[0] if pat.dim() == 4 else pat
                sl = slice(layer * n_heads, (layer + 1) * n_heads)
                for site in sites:
                    qpos, groups, multi = site_query(sample, shift, site)
                    if multi or qpos is None:
                        continue
                    row = rowpat[:, qpos + shift, :]
                    if layer == 0:
                        cnt[(mode, site)] += 1
                    for bucket in buckets:
                        toks = groups.get(bucket)
                        if not toks:
                            continue
                        idx = [t + shift for t in toks]
                        acc[(mode, site, bucket)][sl] += row[:, idx].detach().float().sum(-1).cpu().numpy()
                return pat

            with torch.no_grad():
                model.run_with_hooks(tokens, fwd_hooks=[(name, hook) for name in names])
            del tokens
            log(f"{mode} {si + 1}/{len(prepared)} {sample['task_id']} {gpu_mem()}")

    for mode in modes:
        run(mode)

    def mean(mode, site, bucket):
        n = cnt[(mode, site)]
        return acc[(mode, site, bucket)] / max(n, 1)

    def idx(layer, head):
        return layer * n_heads + head

    lines = ["# 拆开干预", "", f"题数 {len(prepared)}。冒号干预作用在 47 层之前，K 格干预作用在 45 层之前。", ""]
    lines.append("## 示例1冒号")
    lines.append("")
    lines.append("| 头 | 干净份额 | 早期不能看query | 早期不能看候选 | 干净query注意力 | 不能看query后 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    show = list(COLON_HEADS) + [(47, 61), (49, 30)]
    for layer, head in show:
        i = idx(layer, head)
        def share(mode, i=i):
            win = mean(mode, "ex1_colon", "winner")[i]
            other = mean(mode, "ex1_colon", "other")[i]
            return win / max(win + other, 1e-8)
        lines.append(
            f"| ({layer},{head}) | {share('clean'):.3f} | {share('colon_no_query'):.3f} | "
            f"{share('colon_no_grid'):.3f} | {mean('clean','ex1_colon','query')[i]:.3f} | "
            f"{mean('colon_no_query','ex1_colon','query')[i]:.3f} |"
        )
    lines += ["", "## 示例2和问题的 K", ""]
    lines.append("| 头 | 示例2干净 | 不能看上一例K | 不能看上一例output | 问题干净 | 问题不能看K | 问题不能看output |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for layer, head in K_HEADS:
        i = idx(layer, head)
        lines.append(
            f"| ({layer},{head}) | {mean('clean','ex2_qL','K')[i]:.3f} | {mean('k_no_prevk','ex2_qL','K')[i]:.3f} | "
            f"{mean('k_no_out','ex2_qL','K')[i]:.3f} | {mean('clean','test_qL','K')[i]:.3f} | "
            f"{mean('k_no_prevk','test_qL','K')[i]:.3f} | {mean('k_no_out','test_qL','K')[i]:.3f} |"
        )
    lines += ["", "## 示例2的 K 格还看不看这两个来源", ""]
    lines.append("| 头 | 干净看上一例K | 禁掉之后 | 干净看output | 禁掉之后 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for layer, head in ((27, 20), (41, 14), (45, 33), (42, 48), (37, 1)):
        i = idx(layer, head)
        lines.append(
            f"| ({layer},{head}) | {mean('clean','ex2_Kcell','prev_K')[i]:.3f} | "
            f"{mean('k_no_prevk','ex2_Kcell','prev_K')[i]:.3f} | {mean('clean','ex2_Kcell','prev_out')[i]:.3f} | "
            f"{mean('k_no_out','ex2_Kcell','prev_out')[i]:.3f} |"
        )
    text = "\n".join(lines) + "\n"
    out = ROOT / "temp/chain_split_report.md"
    out.write_text(text, encoding="utf-8")
    log(f"wrote {out}")
    print(text)


if __name__ == "__main__":
    main()
