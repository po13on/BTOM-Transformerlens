#!/usr/bin/env python3
"""第 45 层 K 头的 Q、K 归因。

分数差是 K 格减去其余同色格的平均。Q 看 query 末格的残差，K 看格子上的残差。
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

os.environ["QLAST_GPU"] = os.environ.get("QLAST_GPU", "3")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["QLAST_GPU"]
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))

from chain_qkv import dequant, prepare, rope_vec, shift_of  # noqa: E402
from head_48_3 import right_matrix, rms_vec  # noqa: E402

LAYER = 45
HEADS = (11, 8, 13, 9)
EXS = (0, 1, 3)
LOG = ROOT / "temp/head_45_qk.log"
REPORT = ROOT / "temp/head_45_qk_report.md"


def log(msg: str):
    from datetime import datetime, timedelta, timezone

    line = f"[{datetime.now(timezone(timedelta(hours=8))).strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main():
    import atexit

    import numpy as np
    import torch

    from run_followup import gpu_mem
    from run_scat_targeted_attr import STATUS_PATH, load_model

    LOG.write_text("", encoding="utf-8")
    status_backup = STATUS_PATH.read_text(encoding="utf-8") if STATUS_PATH.exists() else None

    def restore_status():
        if status_backup is not None:
            STATUS_PATH.write_text(status_backup, encoding="utf-8")

    atexit.register(restore_status)
    log("head_45_qk start")
    model, tokenizer = load_model()
    prepared = prepare(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    d_head = model.cfg.d_head
    d_model = model.cfg.d_model
    attn = model.blocks[LAYER].attn
    log(f"loaded {gpu_mem()} qk_norm {bool(attn.cfg.use_qk_norm)}")

    def cube():
        return {h: np.zeros((3, n_layers, n_heads)) for h in HEADS}

    def mat():
        return {h: np.zeros((3, n_layers)) for h in HEADS}

    def vec():
        return {h: np.zeros(3) for h in HEADS}

    q_acc, k_hit, k_oth = cube(), cube(), cube()
    q_mlp, k_mlp, k_oth_mlp = mat(), mat(), mat()
    q_emb, k_emb, k_oth_emb = vec(), vec(), vec()
    gap_true, gap_q, gap_k = vec(), vec(), vec()
    pat = {h: {key: np.zeros(3) for key in ("k", "same", "prev")} for h in HEADS}
    src = {key: np.zeros(n_layers * n_heads) for key in ("q_k", "q_prev", "cell_k", "cell_out", "cell_q")}
    counts = np.zeros(3)
    mats = {}
    wo_cache = {}
    bias_cpu = [model.blocks[layer].attn.b_O.detach().float().cpu() for layer in range(LAYER)]

    def project(layer, z_cpu):
        if layer not in wo_cache:
            weight = dequant(model.blocks[layer].attn.W_O).float().cpu()
            wo_cache[layer] = weight.t().contiguous().view(n_heads, d_head, d_model)
        return torch.einsum("phd,hdm->phm", z_cpu.float(), wo_cache[layer])

    for si, sample in enumerate(prepared):
        ids = sample["ids"]
        tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
        shift = shift_of(tokens, len(ids))
        spec = []
        pos_of = {}
        positions = []

        def add(tok):
            tok = int(tok) + shift
            if tok not in pos_of:
                pos_of[tok] = len(positions)
                positions.append(tok)
            return pos_of[tok]

        for ex in EXS:
            loc = sample["locs"][ex]
            digit = loc["digits"][1]
            k = sample["fk"][1]
            hit = loc["cells"][loc["win"]][k]
            others = [
                tok
                for group, grid in zip(loc["cells"], loc["grids"])
                for tok, val in zip(group, grid)
                if val == digit and tok != hit
            ]
            if not others:
                continue
            prev_q = None
            if ex != 0:
                prev_q = sample["locs"][ex - 1]["q"][1] + shift
            spec.append({
                "ex": ex,
                "q": loc["q"][1] + shift,
                "hit": hit + shift,
                "others": [t + shift for t in others],
                "prev_q": prev_q,
                "q_col": add(loc["q"][1]),
                "hit_col": add(hit),
                "oth_col": [add(t) for t in others],
            })
        if not spec:
            log(f"skip empty {sample['task_id']}")
            continue
        for ex in (1, 3):
            loc = sample["locs"][ex]
            prev = sample["locs"][ex - 1]
            add(prev["q"][1])
            add(prev["cells"][prev["win"]][sample["fk"][1]])
            for tok in prev["out_digits"]:
                add(tok)
        pos_tensor = torch.tensor(positions, device=tokens.device)
        bag = {}

        def grab(store):
            def hook(tensor, hook, store=store):
                layer = int(hook.name.split(".")[1])
                bag.setdefault(store, {})[layer] = tensor[0, pos_tensor].detach().to(torch.float16).cpu()
                return tensor
            return hook

        hooks = []
        for layer in range(LAYER):
            hooks.append((f"blocks.{layer}.attn.hook_z", grab("z")))
            hooks.append((f"blocks.{layer}.hook_mlp_out", grab("mlp")))
        hooks.append(("blocks.0.hook_resid_pre", grab("resid")))
        hooks.append((f"blocks.{LAYER}.hook_resid_pre", grab("resid")))
        hooks.append((f"blocks.{LAYER}.ln1.hook_scale", grab("scale")))
        hooks.append((f"blocks.{LAYER}.attn.hook_q", grab("q")))
        hooks.append((f"blocks.{LAYER}.attn.hook_k", grab("k")))
        hooks.append((f"blocks.{LAYER}.attn.hook_rot_q", grab("rq")))
        hooks.append((f"blocks.{LAYER}.attn.hook_rot_k", grab("rk")))

        def pattern_45(pattern, hook):
            pat = pattern[0]
            bag["rows"] = {
                (head, item["q"]): pat[head, item["q"], :].detach().float().cpu()
                for head in HEADS
                for item in spec
            }
            return pattern

        hooks.append((f"blocks.{LAYER}.attn.hook_pattern", pattern_45))

        def pattern_all(pattern, hook):
            layer = int(hook.name.split(".")[1])
            if layer >= LAYER:
                return pattern
            rowpat = pattern[0]
            sl = slice(layer * n_heads, (layer + 1) * n_heads)
            for item in spec:
                if item["ex"] == 0:
                    continue
                prev = sample["locs"][item["ex"] - 1]
                k = sample["fk"][1]
                q_row = rowpat[:, item["q"], :]
                cell_row = rowpat[:, item["hit"], :]
                src["q_k"][sl] += q_row[:, [item["hit"]]].sum(-1).detach().float().cpu().numpy()
                src["q_prev"][sl] += q_row[:, [prev["q"][1] + shift]].sum(-1).detach().float().cpu().numpy()
                src["cell_k"][sl] += cell_row[:, [prev["cells"][prev["win"]][k] + shift]].sum(-1).detach().float().cpu().numpy()
                src["cell_out"][sl] += cell_row[:, [t + shift for t in prev["out_digits"]]].sum(-1).detach().float().cpu().numpy()
                src["cell_q"][sl] += cell_row[:, [prev["q"][1] + shift]].sum(-1).detach().float().cpu().numpy()
            return pattern

        hooks += [(f"blocks.{layer}.attn.hook_pattern", pattern_all) for layer in range(LAYER)]
        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=hooks)
        head_out = {}
        for layer, z_cpu in bag["z"].items():
            head_out[layer] = project(layer, z_cpu)
        ln_w = model.blocks[LAYER].ln1.w.detach().float().cpu()
        scales = bag["scale"][LAYER].float()
        n_k = bag["k"][LAYER].shape[1]
        kv_of = {h: h if n_k == n_heads else h * n_k // n_heads for h in HEADS}
        if len(set(kv_of.values())) != 1:
            raise RuntimeError(f"these heads do not share one KV head: {kv_of}")
        if "ready" not in mats:
            x = bag["resid"][LAYER][spec[0]["q_col"]].float()
            sc = scales[spec[0]["q_col"]].view(-1)[0].clamp_min(1e-6)
            ref_in = x / sc * ln_w
            for head in HEADS:
                bq = attn.b_Q[head].detach().float().cpu()
                mats[("wq", head)], cos_q = right_matrix(
                    dequant(attn.W_Q).float().cpu(), n_heads, d_head, d_model, head,
                    ref_in, bag["q"][LAYER][spec[0]["q_col"], head].float(), bq,
                )
                log(f"align q ({LAYER},{head}) {cos_q:.4f}")
                if cos_q < 0.99:
                    raise RuntimeError(f"Q alignment {(LAYER, head)} {cos_q:.4f}")
            for kv in sorted(set(kv_of.values())):
                wk = dequant(attn._W_K).float().cpu()
                bk = attn._b_K[kv].detach().float().cpu()
                mats[("wk", kv)], cos_k = right_matrix(
                    wk, n_k, d_head, d_model, kv,
                    ref_in, bag["k"][LAYER][spec[0]["q_col"], kv].float(), bk,
                )
                log(f"align k kv {kv} {cos_k:.4f} shape {tuple(wk.shape)}")
                if cos_k < 0.99:
                    raise RuntimeError(f"K alignment kv {kv} {cos_k:.4f}")
            mats["ready"] = True

        def pre_q(resid, col, head):
            sc = scales[col].view(-1)[0].clamp_min(1e-6)
            return (resid / sc) * ln_w @ mats[("wq", head)] + attn.b_Q[head].detach().float().cpu()

        def pre_k(resid, col, kv):
            sc = scales[col].view(-1)[0].clamp_min(1e-6)
            return (resid / sc) * ln_w @ mats[("wk", kv)] + attn._b_K[kv].detach().float().cpu()

        comp_cache = {}

        def components(col):
            if col not in comp_cache:
                vecs = [bag["resid"][0][col].float()]
                tags = ["emb"]
                for layer in range(LAYER):
                    block = head_out[layer][col].float()
                    for h in range(n_heads):
                        vecs.append(block[h])
                        tags.append(("h", layer, h))
                    vecs.append(bias_cpu[layer])
                    tags.append(("o", layer))
                    vecs.append(bag["mlp"][layer][col].float())
                    tags.append(("m", layer))
                comp_cache[col] = (tags, torch.stack(vecs))
            return comp_cache[col]

        def dot_into(grad, col, acc_h, acc_m, acc_e, ex_i, head):
            tags, mat_ = components(col)
            values = mat_ @ grad
            for value, tag in zip(values.tolist(), tags):
                if tag == "emb":
                    acc_e[head][ex_i] += value
                elif tag[0] == "h":
                    acc_h[head][ex_i, tag[1], tag[2]] += value
                elif tag[0] == "m":
                    acc_m[head][ex_i, tag[1]] += value

        if si == 0:
            col = spec[0]["q_col"]
            recon = bag["resid"][0][col].float().clone()
            for layer in range(LAYER):
                recon = recon + head_out[layer][col].float().sum(0) + bias_cpu[layer] + bag["mlp"][layer][col].float()
            true_r = bag["resid"][LAYER][col].float()
            rel = float((recon - true_r).norm() / true_r.norm().clamp_min(1e-6))
            log(f"resid_rel {rel:.4f}")
            if rel > 0.05:
                raise RuntimeError(f"resid reconstruction {rel:.4f}")

        checked = mats.get("checked", False)
        for item in spec:
            ex_i = {0: 0, 1: 1, 3: 2}[item["ex"]]
            counts[ex_i] += 1
            cols = [item["hit_col"], *item["oth_col"]]
            poss = [item["hit"], *item["others"]]
            # 四个头里 8–15 共用一个 KV 头，key 只算一次。
            by_kv = {}
            for head in HEADS:
                kv = kv_of[head]
                if kv not in by_kv:
                    rot_k = bag["rk"][LAYER][:, kv].float()
                    by_kv[kv] = (rot_k[item["hit_col"]], rot_k[item["oth_col"]].mean(0))
            leaves = None
            ks = None
            for head in HEADS:
                kv = kv_of[head]
                k_hit_v, k_oth_v = by_kv[kv]
                rot_q = bag["rq"][LAYER][item["q_col"], head].float()
                true = torch.dot(rot_q, k_hit_v - k_oth_v) / attn.attn_scale
                gap_true[head][ex_i] += float(true)
                leaf_q = bag["resid"][LAYER][item["q_col"]].float().detach().clone().requires_grad_(True)
                q_vec = rope_vec(attn, rms_vec(attn.q_norm, pre_q(leaf_q, item["q_col"], head)), item["q"])
                gap = torch.dot(q_vec, (k_hit_v - k_oth_v).detach()) / attn.attn_scale
                grad_q, = torch.autograd.grad(gap, leaf_q)
                gap_q[head][ex_i] += float(gap.detach())
                dot_into(grad_q.detach(), item["q_col"], q_acc, q_mlp, q_emb, ex_i, head)
                if leaves is None:
                    leaves = [bag["resid"][LAYER][c].float().detach().clone().requires_grad_(True) for c in cols]
                    ks = [
                        rope_vec(attn, rms_vec(attn.k_norm, pre_k(leaf, col, kv)), pos)
                        for leaf, col, pos in zip(leaves, cols, poss)
                    ]
                gapk = torch.dot(rot_q.detach(), ks[0] - torch.stack(ks[1:]).mean(0)) / attn.attn_scale
                grads_k = torch.autograd.grad(gapk, leaves, retain_graph=True)
                gap_k[head][ex_i] += float(gapk.detach())
                dot_into(grads_k[0].detach(), cols[0], k_hit, k_mlp, k_emb, ex_i, head)
                for grad, col in zip(grads_k[1:], cols[1:]):
                    dot_into(grad.detach(), col, k_oth, k_oth_mlp, k_oth_emb, ex_i, head)
                attn_row = bag["rows"][(head, item["q"])]
                weights = [float(attn_row[p]) for p in poss]
                pat[head]["k"][ex_i] += weights[0]
                pat[head]["same"][ex_i] += sum(weights[1:])
                if item["prev_q"] is not None:
                    pat[head]["prev"][ex_i] += float(attn_row[item["prev_q"]])
                if not checked and head == HEADS[0]:
                    cos_rq = float(torch.dot(q_vec.detach(), rot_q) / (q_vec.detach().norm() * rot_q.norm()).clamp_min(1e-6))
                    cos_rk = float(torch.dot(ks[0].detach(), k_hit_v) / (ks[0].detach().norm() * k_hit_v.norm()).clamp_min(1e-6))
                    log(f"rope q {cos_rq:.4f} k {cos_rk:.4f} kv {kv_of}")
                    if min(cos_rq, cos_rk) < 0.99:
                        raise RuntimeError(f"rope mismatch q {cos_rq:.4f} k {cos_rk:.4f}")
                    checked = True
                    mats["checked"] = True
        del tokens, head_out, bag, comp_cache
        log(f"task {si + 1}/{len(prepared)} {sample['task_id']} {gpu_mem()}")

    n_src = max(int(counts[1] + counts[2]), 1)
    for key in src:
        src[key] /= n_src
    write(np, counts, q_acc, k_hit, k_oth, q_mlp, k_mlp, k_oth_mlp, q_emb, k_emb, k_oth_emb,
          gap_true, gap_q, gap_k, pat, src, n_heads)
    log(f"wrote {REPORT}")


def write(np, counts, q_acc, k_hit, k_oth, q_mlp, k_mlp, k_oth_mlp, q_emb, k_emb, k_oth_emb,
          gap_true, gap_q, gap_k, pat, src, n_heads):
    def top_heads(arr, n=8):
        flat = arr.reshape(-1)
        order = np.argsort(-np.abs(flat))
        return [(int(i) // n_heads, int(i) % n_heads, float(flat[i])) for i in order[:n]]

    def ann_q(layer, head):
        i = layer * n_heads + head
        return f"在query末格看K {src['q_k'][i]:.2f}，看上一例query末格 {src['q_prev'][i]:.2f}"

    def ann_c(layer, head):
        i = layer * n_heads + head
        return (
            f"在K格看上一例K {src['cell_k'][i]:.2f}，"
            f"看output {src['cell_out'][i]:.2f}，"
            f"看上一例query {src['cell_q'][i]:.2f}"
        )

    lines = [
        "# 第45层四个 K 头的 Q、K",
        "",
        "头是 (45,11)、(45,8)、(45,13)、(45,9)。分数差是 K 格减去其余同色格的平均。",
        "正梯度表示这个部件把注意力推向 K 格。梯度穿过 QK-norm 和 RoPE，缩放固定在前向当时的值。",
        "「在看什么」一列是示例2和问题的平均。Q 段量在 query 末格，K 段量在正确候选的 K 格。",
        "",
    ]
    names = ("示例1", "示例2", "问题")

    def block(title, acc, mlp, emb, note, ann):
        lines.append(f"### {title}")
        lines.append("")
        lines.append(note)
        lines.append("")
        lines.append("| 例子 | 部件 | 梯度 | 这个头在看什么 |")
        lines.append("| --- | --- | --- | --- |")
        for ex_i, name in enumerate(names):
            n = counts[ex_i]
            if n <= 0:
                continue
            lines.append(f"| {name} | 嵌入 | {emb[ex_i] / n:.3f} | |")
            for layer, head, value in top_heads(acc[ex_i] / n):
                lines.append(f"| {name} | ({layer},{head}) | {value:.3f} | {ann(layer, head)} |")
            for layer in np.argsort(-np.abs(mlp[ex_i]))[:3]:
                lines.append(f"| {name} | 第{int(layer)}层 MLP | {mlp[ex_i, layer] / n:.3f} | |")
        lines.append("")

    for head in HEADS:
        lines.append(f"## ({LAYER},{head})")
        lines.append("")
        for ex_i, name in enumerate(names):
            n = counts[ex_i]
            if n <= 0:
                continue
            prev = ""
            if ex_i > 0:
                prev = f"，看上一例query末格 {pat[head]['prev'][ex_i] / n:.3f}"
            lines.append(
                f"{name}：注意力在 K 格 {pat[head]['k'][ex_i] / n:.3f}，其余同色格 {pat[head]['same'][ex_i] / n:.3f}{prev}。"
                f"分数差真实 {gap_true[head][ex_i] / n:.3f}，从 Q 重算 {gap_q[head][ex_i] / n:.3f}，从 K 重算 {gap_k[head][ex_i] / n:.3f}。"
            )
        lines.append("")
        block("Q：谁把 query 末格写成会指向 K", q_acc[head], q_mlp[head], q_emb[head],
              "部件写在 query 末格。", ann_q)
        block("K：谁把 K 格的 key 写成对得上", k_hit[head], k_mlp[head], k_emb[head],
              "部件写在 K 格。", ann_c)
        block("K 的另一半：谁把其余同色格推开", k_oth[head], k_oth_mlp[head], k_oth_emb[head],
              "部件写在其余同色格。正数表示削弱那些格子的 key。注意力列仍是这些头在正确候选 K 格上的行为。", ann_c)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
