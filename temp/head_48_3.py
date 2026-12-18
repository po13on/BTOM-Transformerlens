#!/usr/bin/env python3
"""(48,3) 的 Q、K、V 归因。

Q、K 解释它为什么把注意力放在 K 格：分数差是 K 格减去其余同色格。
V 解释它一旦看向这些格子，输出向量是从哪些更早的头拷来的。
"""
from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

os.environ["QLAST_GPU"] = os.environ.get("QLAST_GPU", "1")
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["QLAST_GPU"]
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))

from chain_qkv import dequant, prepare, rope_vec, shift_of  # noqa: E402

LAYER = 48
HEAD = 3
EXS = (0, 1, 3)
NAMES = {0: "示例1", 1: "示例2", 3: "问题"}
LOG = ROOT / "temp/head_48_3.log"
REPORT = ROOT / "temp/head_48_3_report.md"


def log(msg: str):
    from datetime import datetime, timedelta, timezone

    line = f"[{datetime.now(timezone(timedelta(hours=8))).strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def rms_vec(module, vec):
    import torch

    if module is None:
        return vec.float()
    weight = module.w.detach().to(device=vec.device, dtype=torch.float32)
    vec = vec.float()
    return vec / torch.sqrt(vec.pow(2).mean() + float(module.eps)) * weight


def right_matrix(weight, n_group, d_head, d_model, group, ref_in, ref_out, bias):
    """挑一种布局，使 ref_in @ M + bias 对齐 ref_out。返回 [d_model, d_head]。"""
    import torch

    opts = []
    if weight.ndim == 2 and tuple(weight.shape) == (n_group * d_head, d_model):
        opts.append(weight.view(n_group, d_head, d_model))
    if weight.ndim == 2 and tuple(weight.shape) == (d_model, n_group * d_head):
        opts.append(weight.t().contiguous().view(n_group, d_head, d_model))
    if tuple(weight.shape) == (n_group, d_head, d_model):
        opts.append(weight)
    if tuple(weight.shape) == (n_group, d_model, d_head):
        opts.append(weight.permute(0, 2, 1).contiguous())
    best, pick = -1.0, None
    for opt in opts:
        mat = opt[group]
        pred = ref_in @ (mat.t() if mat.shape[0] == d_head else mat)
        if bias is not None:
            pred = pred + bias
        denom = pred.norm().clamp_min(1e-6) * ref_out.norm().clamp_min(1e-6)
        score = float(torch.dot(pred.float(), ref_out.float()) / denom)
        if score > best:
            best = score
            pick = mat.t().contiguous() if mat.shape[0] == d_head else mat.contiguous()
    return pick, best


def main():
    import numpy as np
    import torch

    from run_followup import gpu_mem
    from run_scat_targeted_attr import STATUS_PATH, load_model

    import atexit

    LOG.write_text("", encoding="utf-8")
    status_backup = STATUS_PATH.read_text(encoding="utf-8") if STATUS_PATH.exists() else None

    def restore_status():
        if status_backup is not None:
            STATUS_PATH.write_text(status_backup, encoding="utf-8")

    atexit.register(restore_status)
    log("head_48_3 start")
    model, tokenizer = load_model()
    prepared = prepare(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    d_head = model.cfg.d_head
    d_model = model.cfg.d_model
    attn = model.blocks[LAYER].attn
    log(f"loaded {gpu_mem()} qk_norm {bool(attn.cfg.use_qk_norm)}")

    q_acc = np.zeros((3, n_layers, n_heads))
    k_hit = np.zeros((3, n_layers, n_heads))
    k_oth = np.zeros((3, n_layers, n_heads))
    v_hit = np.zeros((3, n_layers, n_heads))
    v_oth = np.zeros((3, n_layers, n_heads))
    q_mlp = np.zeros((3, n_layers))
    k_mlp = np.zeros((3, n_layers))
    k_oth_mlp = np.zeros((3, n_layers))
    v_mlp = np.zeros((3, n_layers))
    v_oth_mlp = np.zeros((3, n_layers))
    q_emb = np.zeros(3)
    k_emb = np.zeros(3)
    k_oth_emb = np.zeros(3)
    v_emb = np.zeros(3)
    v_oth_emb = np.zeros(3)
    gap_true = np.zeros(3)
    gap_q = np.zeros(3)
    gap_k = np.zeros(3)
    pat = {key: np.zeros(3) for key in ("k", "same", "prev_q", "cover", "v_hit", "v_oth")}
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
            spec.append({
                "ex": ex,
                "q": loc["q"][1] + shift,
                "hit": hit + shift,
                "others": [t + shift for t in others],
                "q_col": add(loc["q"][1]),
                "hit_col": add(hit),
                "oth_col": [add(t) for t in others],
            })
        if not spec:
            log(f"skip empty {sample['task_id']}")
            continue
        # 给 V 和格子侧的注释补上来源 token。只对示例2和问题有上一例。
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
        hooks.append((f"blocks.{LAYER}.attn.hook_v", grab("v")))
        hooks.append((f"blocks.{LAYER}.attn.hook_z", grab("z")))
        hooks.append((f"blocks.{LAYER}.attn.hook_rot_q", grab("rq")))
        hooks.append((f"blocks.{LAYER}.attn.hook_rot_k", grab("rk")))

        def pattern_48(pattern, hook):
            pat = pattern[0]
            bag["rows"] = {item["q"]: pat[HEAD, item["q"], :].detach().float().cpu() for item in spec}
            return pattern

        hooks.append((f"blocks.{LAYER}.attn.hook_pattern", pattern_48))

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
                groups = {
                    "q_k": [item["hit"]],
                    "q_prev": [prev["q"][1] + shift],
                    "cell_k": [prev["cells"][prev["win"]][k] + shift],
                    "cell_out": [t + shift for t in prev["out_digits"]],
                    "cell_q": [prev["q"][1] + shift],
                }
                q_row = rowpat[:, item["q"], :]
                cell_row = rowpat[:, item["hit"], :]
                src["q_k"][sl] += q_row[:, groups["q_k"]].sum(-1).detach().float().cpu().numpy()
                src["q_prev"][sl] += q_row[:, groups["q_prev"]].sum(-1).detach().float().cpu().numpy()
                src["cell_k"][sl] += cell_row[:, groups["cell_k"]].sum(-1).detach().float().cpu().numpy()
                src["cell_out"][sl] += cell_row[:, groups["cell_out"]].sum(-1).detach().float().cpu().numpy()
                src["cell_q"][sl] += cell_row[:, groups["cell_q"]].sum(-1).detach().float().cpu().numpy()
            return pattern

        hooks += [(f"blocks.{layer}.attn.hook_pattern", pattern_all) for layer in range(LAYER)]
        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=hooks)
        head_out = {}
        for layer, z_cpu in bag["z"].items():
            if layer >= LAYER:
                continue
            head_out[layer] = project(layer, z_cpu).half()
        ln_w = model.blocks[LAYER].ln1.w.detach().float().cpu()
        scales = bag["scale"][LAYER].float()
        n_k = bag["k"][LAYER].shape[1]
        kv = HEAD if n_k == n_heads else HEAD * n_k // n_heads
        if "wq" not in mats:
            x = bag["resid"][LAYER][spec[0]["q_col"]].float()
            sc = scales[spec[0]["q_col"]].view(-1)[0].clamp_min(1e-6)
            ref_in = x / sc * ln_w
            bq = attn.b_Q[HEAD].detach().float().cpu()
            mats["wq"], cos_q = right_matrix(
                dequant(attn.W_Q).float().cpu(), n_heads, d_head, d_model, HEAD,
                ref_in, bag["q"][LAYER][spec[0]["q_col"], HEAD].float(), bq,
            )
            wk = dequant(attn._W_K).float().cpu()
            wv = dequant(attn._W_V).float().cpu()
            log(f"WK {tuple(wk.shape)} WV {tuple(wv.shape)} bK {tuple(attn._b_K.shape)}")
            bk = attn._b_K[kv].detach().float().cpu()
            mats["wk"], cos_k = right_matrix(
                wk, n_k, d_head, d_model, kv,
                ref_in, bag["k"][LAYER][spec[0]["q_col"], kv].float(), bk,
            )
            bv = attn._b_V[kv].detach().float().cpu()
            mats["wv"], cos_v = right_matrix(
                wv, n_k, d_head, d_model, kv,
                ref_in, bag["v"][LAYER][spec[0]["q_col"], kv].float(), bv,
            )
            if LAYER not in wo_cache:
                weight = dequant(attn.W_O).float().cpu()
                wo_cache[LAYER] = weight.t().contiguous().view(n_heads, d_head, d_model)
            mats["wo"] = wo_cache[LAYER][HEAD]
            log(f"align q {cos_q:.4f} k {cos_k:.4f} v {cos_v:.4f} kv_head {kv} n_k {n_k} wo {tuple(mats['wo'].shape)}")
            if min(cos_q, cos_k, cos_v) < 0.9:
                raise RuntimeError("QKV weight alignment failed")

        def pre_q(resid, col):
            sc = scales[col].view(-1)[0].clamp_min(1e-6)
            return (resid / sc) * ln_w @ mats["wq"] + attn.b_Q[HEAD].detach().float().cpu()

        def pre_k(resid, col):
            sc = scales[col].view(-1)[0].clamp_min(1e-6)
            return (resid / sc) * ln_w @ mats["wk"] + attn._b_K[kv].detach().float().cpu()

        def pre_v(resid, col):
            sc = scales[col].view(-1)[0].clamp_min(1e-6)
            return (resid / sc) * ln_w @ mats["wv"] + attn._b_V[kv].detach().float().cpu()

        def pieces(col):
            out = [("emb", bag["resid"][0][col].float())]
            for layer in range(LAYER):
                for h in range(n_heads):
                    out.append((("h", layer, h), head_out[layer][col, h].float()))
                out.append((("o", layer), bias_cpu[layer]))
                out.append((("m", layer), bag["mlp"][layer][col].float()))
            return out

        def dot_into(grad, col, acc_h, acc_m, acc_e, ex_i):
            for key, vec in pieces(col):
                value = float(torch.dot(grad, vec))
                if key == "emb":
                    acc_e[ex_i] += value
                elif key[0] == "h":
                    acc_h[ex_i, key[1], key[2]] += value
                elif key[0] == "m":
                    acc_m[ex_i, key[1]] += value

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

        for item in spec:
            ex_i = {0: 0, 1: 1, 3: 2}[item["ex"]]
            counts[ex_i] += 1
            q_pos, hit_pos = item["q"], item["hit"]
            cols = [item["hit_col"], *item["oth_col"]]
            poss = [hit_pos, *item["others"]]
            rot_q = bag["rq"][LAYER][item["q_col"], HEAD].float()
            rot_k = bag["rk"][LAYER][:, kv].float()
            k_hit_v = rot_k[item["hit_col"]]
            k_oth_v = rot_k[item["oth_col"]].mean(0)
            true = torch.dot(rot_q, k_hit_v - k_oth_v) / attn.attn_scale
            gap_true[ex_i] += float(true)

            leaf_q = bag["resid"][LAYER][item["q_col"]].float().detach().clone().requires_grad_(True)
            q_vec = rope_vec(attn, rms_vec(attn.q_norm, pre_q(leaf_q, item["q_col"])), q_pos)
            gap = torch.dot(q_vec, (k_hit_v - k_oth_v).detach()) / attn.attn_scale
            grad_q, = torch.autograd.grad(gap, leaf_q)
            gap_q[ex_i] += float(gap.detach())
            dot_into(grad_q.detach(), item["q_col"], q_acc, q_mlp, q_emb, ex_i)

            leaves = [bag["resid"][LAYER][c].float().detach().clone().requires_grad_(True) for c in cols]
            ks = []
            for leaf, col, pos in zip(leaves, cols, poss):
                ks.append(rope_vec(attn, rms_vec(attn.k_norm, pre_k(leaf, col)), pos))
            gapk = torch.dot(rot_q.detach(), ks[0] - torch.stack(ks[1:]).mean(0)) / attn.attn_scale
            grads_k = torch.autograd.grad(gapk, leaves)
            gap_k[ex_i] += float(gapk.detach())
            dot_into(grads_k[0].detach(), cols[0], k_hit, k_mlp, k_emb, ex_i)
            for grad, col in zip(grads_k[1:], cols[1:]):
                dot_into(grad.detach(), col, k_oth, k_oth_mlp, k_oth_emb, ex_i)

            attn_row = bag["rows"][item["q"]]
            weights = [float(attn_row[p]) for p in poss]
            if not mats.get("checked"):
                cos_rq = float(torch.dot(q_vec.detach(), rot_q) / (q_vec.detach().norm() * rot_q.norm()).clamp_min(1e-6))
                cos_rk = float(torch.dot(ks[0].detach(), k_hit_v) / (ks[0].detach().norm() * k_hit_v.norm()).clamp_min(1e-6))
                v_hat = pre_v(bag["resid"][LAYER][cols[0]].float(), cols[0])
                v_true = bag["v"][LAYER][cols[0], kv].float()
                cos_vv = float(torch.dot(v_hat, v_true) / (v_hat.norm() * v_true.norm()).clamp_min(1e-6))
                log(f"rope q {cos_rq:.4f} k {cos_rk:.4f} v {cos_vv:.4f} first_k {weights[0]:.3f}")
                mats["checked"] = True
                if min(cos_rq, cos_rk, cos_vv) < 0.99:
                    raise RuntimeError(f"path mismatch q {cos_rq:.4f} k {cos_rk:.4f} v {cos_vv:.4f}")
            pat["k"][ex_i] += weights[0]
            pat["same"][ex_i] += sum(weights[1:])
            pat["cover"][ex_i] += sum(weights)
            v_leaves = [bag["resid"][LAYER][c].float().detach().clone().requires_grad_(True) for c in cols]
            vs = [pre_v(leaf, col) for leaf, col in zip(v_leaves, cols)]
            mixed = sum(w * v for w, v in zip(weights, vs))
            out = mixed @ mats["wo"]
            actual = bag["z"][LAYER][item["q_col"], HEAD].float() @ mats["wo"]
            direction = actual.detach()
            direction = direction / direction.norm().clamp_min(1e-6)
            score = torch.dot(out, direction)
            grads_v = torch.autograd.grad(score, v_leaves)
            dot_into(grads_v[0].detach(), cols[0], v_hit, v_mlp, v_emb, ex_i)
            for grad, col in zip(grads_v[1:], cols[1:]):
                dot_into(grad.detach(), col, v_oth, v_oth_mlp, v_oth_emb, ex_i)
            # 位置各自对输出方向的贡献，用注意力权重乘该位置的值。
            hit_piece = (weights[0] * vs[0].detach()) @ mats["wo"]
            oth_piece = sum(w * v.detach() for w, v in zip(weights[1:], vs[1:])) @ mats["wo"]
            pat["v_hit"][ex_i] += float(torch.dot(hit_piece, direction))
            pat["v_oth"][ex_i] += float(torch.dot(oth_piece, direction))
        del tokens, head_out, bag
        log(f"task {si + 1}/{len(prepared)} {sample['task_id']} {gpu_mem()}")

    n_src = max(int(counts[1] + counts[2]), 1)
    for key in src:
        src[key] /= n_src
    try:
        write(np, counts, q_acc, k_hit, k_oth, v_hit, v_oth, q_mlp, k_mlp, k_oth_mlp, v_mlp, v_oth_mlp,
              q_emb, k_emb, k_oth_emb, v_emb, v_oth_emb, gap_true, gap_q, gap_k, pat, src, n_heads)
        log(f"wrote {REPORT}")
    finally:
        if status_backup is not None:
            STATUS_PATH.write_text(status_backup, encoding="utf-8")


def pattern_row(stored, head, q_col):
    """兼容 [pos, head, key] 和 [head, query, key] 两种切法。"""
    if stored.dim() == 2:
        return stored[head].float()
    if stored.shape[0] > stored.shape[1]:
        return stored[q_col, head].float()
    return stored[head, q_col].float()


def attn_bias(layer):
    raise AssertionError("replaced inside main")


def write(np, counts, q_acc, k_hit, k_oth, v_hit, v_oth, q_mlp, k_mlp, k_oth_mlp, v_mlp, v_oth_mlp,
          q_emb, k_emb, k_oth_emb, v_emb, v_oth_emb, gap_true, gap_q, gap_k, pat, src, n_heads):
    def top_heads(arr, n=8):
        flat = arr.reshape(-1)
        order = np.argsort(-np.abs(flat))
        rows = []
        for index in order[:n]:
            layer, head = divmod(int(index), n_heads)
            rows.append((layer, head, float(flat[index])))
        return rows

    lines = [
        "# (48,3) 的 Q、K、V",
        "",
        "Q 和 K 的数字是「K 格的分数减去其余同色格的平均分数」对残差的梯度。正数表示把注意力推向 K 格。",
        "V 的数字是这个头的输出向量沿它自己方向的梯度。正数表示这个部件构成了它实际写出的内容。",
        "梯度穿过 QK-norm 和 RoPE，残差的缩放固定在前向当时的值。",
        "",
    ]
    for ex_i, name in enumerate(("示例1", "示例2", "问题")):
        n = counts[ex_i]
        if n <= 0:
            continue
        lines.append(
            f"{name}：{int(n)} 题。注意力在 K 格 {pat['k'][ex_i] / n:.3f}，其余同色格 {pat['same'][ex_i] / n:.3f}，"
            f"这两处合计 {pat['cover'][ex_i] / n:.3f}。"
        )
        lines.append(
            f"分数差：真实 {gap_true[ex_i] / n:.3f}，从 Q 重算 {gap_q[ex_i] / n:.3f}，从 K 重算 {gap_k[ex_i] / n:.3f}。"
        )
        lines.append(
            f"输出方向上，K 格的值贡献 {pat['v_hit'][ex_i] / n:.3f}，其余同色格 {pat['v_oth'][ex_i] / n:.3f}。"
        )
        lines.append("")

    def block(title, acc, mlp, emb, counts, note, ann):
        lines.append(f"## {title}")
        lines.append("")
        lines.append(note)
        lines.append("")
        lines.append("| 例子 | 部件 | 梯度 | 这个头在看什么 |")
        lines.append("| --- | --- | --- | --- |")
        for ex_i, name in enumerate(("示例1", "示例2", "问题")):
            n = counts[ex_i]
            if n <= 0:
                continue
            lines.append(f"| {name} | 嵌入 | {emb[ex_i] / n:.3f} | |")
            for layer, head, value in top_heads(acc[ex_i] / n):
                lines.append(f"| {name} | ({layer},{head}) | {value:.3f} | {ann(layer, head)} |")
            mlp_order = np.argsort(-np.abs(mlp[ex_i]))[:3]
            for layer in mlp_order:
                lines.append(f"| {name} | 第{int(layer)}层 MLP | {mlp[ex_i, layer] / n:.3f} | |")
        lines.append("")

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

    block("Q：谁把 query 末格写成会指向 K", q_acc, q_mlp, q_emb, counts,
          "部件都写在 query 末格。后两列是这些头自己在 query 末格上的注意力，示例2和问题平均。", ann_q)
    block("K：谁把 K 格的 key 写成对得上", k_hit, k_mlp, k_emb, counts,
          "这里只计写在 K 格上的部件。正数表示它把 K 格的 key 推向当前 query。", ann_c)
    block("K 的另一半：谁把其余同色格推开", k_oth, k_oth_mlp, k_oth_emb, counts,
          "写在其余同色格上。正数表示削弱那些格子的 key，从而相对抬高 K 格。", ann_c)
    block("V：谁写成了 (48,3) 从 K 格带走的内容", v_hit, v_mlp, v_emb, counts,
          "部件写在 K 格。正数表示它进入了 (48,3) 实际输出的方向。", ann_c)
    block("V：其余同色格带走的内容", v_oth, v_oth_mlp, v_oth_emb, counts,
          "部件写在其余同色格，按 (48,3) 分到那些格子上的注意力加权。", ann_c)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
