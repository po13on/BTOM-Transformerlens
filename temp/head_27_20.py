#!/usr/bin/env python3
"""(27,20) 的 Q、K、V 归因。

这个头在示例2的第 K 格上看上一例的 output。
分数差是 output 数字的平均分减去上一例 27 个候选格的平均分。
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

LAYER = 27
HEAD = 20
EXS = (1, 2, 3)
NAMES = ("示例2", "示例3", "问题")
LOG = ROOT / "temp/head_27_20.log"
REPORT = ROOT / "temp/head_27_20_report.md"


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
    log("head_27_20 start")
    model, tokenizer = load_model()
    prepared = prepare(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    d_head = model.cfg.d_head
    d_model = model.cfg.d_model
    attn = model.blocks[LAYER].attn
    flat_n = n_layers * n_heads
    log(f"loaded {gpu_mem()} qk_norm {bool(attn.cfg.use_qk_norm)}")

    q_acc = np.zeros((3, n_layers, n_heads))
    k_out = np.zeros((3, n_layers, n_heads))
    k_grid = np.zeros((3, n_layers, n_heads))
    v_out = np.zeros((3, n_layers, n_heads))
    v_grid = np.zeros((3, n_layers, n_heads))
    q_mlp = np.zeros((3, n_layers))
    k_mlp = np.zeros((3, n_layers))
    k_grid_mlp = np.zeros((3, n_layers))
    v_mlp = np.zeros((3, n_layers))
    v_grid_mlp = np.zeros((3, n_layers))
    q_emb = np.zeros(3)
    k_emb = np.zeros(3)
    k_grid_emb = np.zeros(3)
    v_emb = np.zeros(3)
    v_grid_emb = np.zeros(3)
    gap_true = np.zeros(3)
    gap_q = np.zeros(3)
    gap_k = np.zeros(3)
    pat = {key: np.zeros(3) for key in ("out", "grid", "v_out", "v_grid")}
    src_q = {key: np.zeros((3, flat_n)) for key in ("out", "k", "query")}
    src_out = {key: np.zeros((3, flat_n)) for key in ("query", "win", "colon")}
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

        k_index = sample["fk"][1]
        for ex_i, ex in enumerate(EXS):
            loc = sample["locs"][ex]
            prev = sample["locs"][ex - 1]
            q = loc["cells"][loc["win"]][k_index]
            output = list(prev["out_digits"])
            grid = [tok for group in prev["cells"] for tok in group]
            if not output or not grid:
                continue
            spec.append({
                "ex_i": ex_i,
                "q": q + shift,
                "output": [t + shift for t in output],
                "grid": [t + shift for t in grid],
                "q_col": add(q),
                "out_col": [add(t) for t in output],
                "grid_col": [add(t) for t in grid],
                "prev_k": prev["cells"][prev["win"]][k_index] + shift,
                "prev_q": prev["q"][1] + shift,
                "win": [t + shift for t in prev["cells"][prev["win"]]],
                "colon": prev["colon"] + shift,
            })
        if not spec:
            log(f"skip empty {sample['task_id']}")
            continue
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

        def pattern_here(pattern, hook):
            pat = pattern[0]
            bag["rows"] = {item["q"]: pat[HEAD, item["q"]].detach().float().cpu() for item in spec}
            return pattern

        hooks.append((f"blocks.{LAYER}.attn.hook_pattern", pattern_here))

        def pattern_src(pattern, hook, spec=spec):
            layer = int(hook.name.split(".")[1])
            if layer >= LAYER:
                return pattern
            pat = pattern[0]
            sl = slice(layer * n_heads, (layer + 1) * n_heads)
            for item in spec:
                row = pat[:, item["q"], :]
                src_q["out"][item["ex_i"], sl] += row[:, item["output"]].sum(-1).detach().float().cpu().numpy()
                src_q["k"][item["ex_i"], sl] += row[:, item["prev_k"]].detach().float().cpu().numpy()
                src_q["query"][item["ex_i"], sl] += row[:, item["prev_q"]].detach().float().cpu().numpy()
                at_out = pat[:, item["output"], :].mean(1)
                src_out["query"][item["ex_i"], sl] += at_out[:, item["prev_q"]].detach().float().cpu().numpy()
                src_out["win"][item["ex_i"], sl] += at_out[:, item["win"]].sum(-1).detach().float().cpu().numpy()
                src_out["colon"][item["ex_i"], sl] += at_out[:, item["colon"]].detach().float().cpu().numpy()
            return pattern

        hooks += [(f"blocks.{layer}.attn.hook_pattern", pattern_src) for layer in range(LAYER)]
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
            log(f"align q {cos_q:.4f} k {cos_k:.4f} v {cos_v:.4f} kv {kv}")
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
            ex_i = item["ex_i"]
            counts[ex_i] += 1
            rot_q = bag["rq"][LAYER][item["q_col"], HEAD].float()
            rot_k = bag["rk"][LAYER][:, kv].float()
            k_pos = rot_k[item["out_col"]].mean(0)
            k_neg = rot_k[item["grid_col"]].mean(0)
            true = torch.dot(rot_q, k_pos - k_neg) / attn.attn_scale
            gap_true[ex_i] += float(true)

            leaf_q = bag["resid"][LAYER][item["q_col"]].float().detach().clone().requires_grad_(True)
            q_vec = rope_vec(attn, rms_vec(attn.q_norm, pre_q(leaf_q, item["q_col"])), item["q"])
            gap = torch.dot(q_vec, (k_pos - k_neg).detach()) / attn.attn_scale
            grad_q, = torch.autograd.grad(gap, leaf_q)
            gap_q[ex_i] += float(gap.detach())
            dot_into(grad_q.detach(), item["q_col"], q_acc, q_mlp, q_emb, ex_i)

            out_leaves = [bag["resid"][LAYER][c].float().detach().clone().requires_grad_(True) for c in item["out_col"]]
            grid_leaves = [bag["resid"][LAYER][c].float().detach().clone().requires_grad_(True) for c in item["grid_col"]]
            ks_out = [
                rope_vec(attn, rms_vec(attn.k_norm, pre_k(leaf, col)), pos)
                for leaf, col, pos in zip(out_leaves, item["out_col"], item["output"])
            ]
            ks_grid = [
                rope_vec(attn, rms_vec(attn.k_norm, pre_k(leaf, col)), pos)
                for leaf, col, pos in zip(grid_leaves, item["grid_col"], item["grid"])
            ]
            gapk = torch.dot(rot_q.detach(), torch.stack(ks_out).mean(0) - torch.stack(ks_grid).mean(0)) / attn.attn_scale
            grads_k = torch.autograd.grad(gapk, out_leaves + grid_leaves)
            gap_k[ex_i] += float(gapk.detach())
            n_out = len(out_leaves)
            for grad, col in zip(grads_k[:n_out], item["out_col"]):
                dot_into(grad.detach(), col, k_out, k_mlp, k_emb, ex_i)
            for grad, col in zip(grads_k[n_out:], item["grid_col"]):
                dot_into(grad.detach(), col, k_grid, k_grid_mlp, k_grid_emb, ex_i)

            attn_row = bag["rows"][item["q"]]
            w_out = [float(attn_row[p]) for p in item["output"]]
            w_grid = [float(attn_row[p]) for p in item["grid"]]
            if not mats.get("checked"):
                cos_rq = float(torch.dot(q_vec.detach(), rot_q) / (q_vec.detach().norm() * rot_q.norm()).clamp_min(1e-6))
                cos_rk = float(torch.dot(ks_out[0].detach(), rot_k[item["out_col"][0]]) / (ks_out[0].detach().norm() * rot_k[item["out_col"][0]].norm()).clamp_min(1e-6))
                v_hat = pre_v(bag["resid"][LAYER][item["out_col"][0]].float(), item["out_col"][0])
                v_true = bag["v"][LAYER][item["out_col"][0], kv].float()
                cos_vv = float(torch.dot(v_hat, v_true) / (v_hat.norm() * v_true.norm()).clamp_min(1e-6))
                log(f"rope q {cos_rq:.4f} k {cos_rk:.4f} v {cos_vv:.4f} out_attn {sum(w_out):.3f}")
                mats["checked"] = True
                if min(cos_rq, cos_rk, cos_vv) < 0.99:
                    raise RuntimeError(f"path mismatch q {cos_rq:.4f} k {cos_rk:.4f} v {cos_vv:.4f}")
            pat["out"][ex_i] += sum(w_out)
            pat["grid"][ex_i] += sum(w_grid)

            v_out_leaves = [bag["resid"][LAYER][c].float().detach().clone().requires_grad_(True) for c in item["out_col"]]
            v_grid_leaves = [bag["resid"][LAYER][c].float().detach().clone().requires_grad_(True) for c in item["grid_col"]]
            vs_out = [pre_v(leaf, col) for leaf, col in zip(v_out_leaves, item["out_col"])]
            vs_grid = [pre_v(leaf, col) for leaf, col in zip(v_grid_leaves, item["grid_col"])]
            mixed = sum(w * v for w, v in zip(w_out, vs_out)) + sum(w * v for w, v in zip(w_grid, vs_grid))
            actual = bag["z"][LAYER][item["q_col"], HEAD].float() @ mats["wo"]
            direction = actual.detach()
            direction = direction / direction.norm().clamp_min(1e-6)
            score = torch.dot(mixed @ mats["wo"], direction)
            grads_v = torch.autograd.grad(score, v_out_leaves + v_grid_leaves)
            for grad, col in zip(grads_v[:n_out], item["out_col"]):
                dot_into(grad.detach(), col, v_out, v_mlp, v_emb, ex_i)
            for grad, col in zip(grads_v[n_out:], item["grid_col"]):
                dot_into(grad.detach(), col, v_grid, v_grid_mlp, v_grid_emb, ex_i)
            out_piece = sum(w * v.detach() for w, v in zip(w_out, vs_out)) @ mats["wo"]
            grid_piece = sum(w * v.detach() for w, v in zip(w_grid, vs_grid)) @ mats["wo"]
            pat["v_out"][ex_i] += float(torch.dot(out_piece, direction))
            pat["v_grid"][ex_i] += float(torch.dot(grid_piece, direction))
        del tokens, head_out, bag
        log(f"task {si + 1}/{len(prepared)} {sample['task_id']} {gpu_mem()}")

    for key in src_q:
        src_q[key] /= counts[:, None].clip(min=1)
    for key in src_out:
        src_out[key] /= counts[:, None].clip(min=1)
    write(
        np, counts, q_acc, k_out, k_grid, v_out, v_grid,
        q_mlp, k_mlp, k_grid_mlp, v_mlp, v_grid_mlp,
        q_emb, k_emb, k_grid_emb, v_emb, v_grid_emb,
        gap_true, gap_q, gap_k, pat, src_q, src_out, n_heads,
    )
    log(f"wrote {REPORT}")


def write(np, counts, q_acc, k_out, k_grid, v_out, v_grid, q_mlp, k_mlp, k_grid_mlp, v_mlp, v_grid_mlp,
          q_emb, k_emb, k_grid_emb, v_emb, v_grid_emb, gap_true, gap_q, gap_k, pat, src_q, src_out, n_heads):
    def top_heads(arr, n=8):
        flat = arr.reshape(-1)
        order = np.argsort(-np.abs(flat))
        rows = []
        for index in order[:n]:
            layer, head = divmod(int(index), n_heads)
            rows.append((layer, head, float(flat[index])))
        return rows

    lines = [
        "# (27,20) 的 Q、K、V",
        "",
        "接收位置是正确候选的第 K 格。分数差是上一例 output 数字的平均分，减去上一例 27 个候选格的平均分。",
        "Q、K 的正数表示把这个分数差推高，也就是让第 K 格更偏向 output。",
        "V 的正数表示这个部件进入了 (27,20) 实际写出的方向。V 不决定注意力落在哪。",
        "梯度穿过 QK-norm 和 RoPE，残差缩放固定在前向当时的值。",
        "",
    ]
    for ex_i, name in enumerate(NAMES):
        n = counts[ex_i]
        lines.append(
            f"{name}：{int(n)} 题。注意力在 output {pat['out'][ex_i] / n:.3f}，在上一例 27 格 {pat['grid'][ex_i] / n:.3f}。"
        )
        lines.append(
            f"分数差：真实 {gap_true[ex_i] / n:.3f}，从 Q 重算 {gap_q[ex_i] / n:.3f}，从 K 重算 {gap_k[ex_i] / n:.3f}。"
        )
        lines.append(
            f"输出方向上，output 的值贡献 {pat['v_out'][ex_i] / n:.3f}，27 格的值贡献 {pat['v_grid'][ex_i] / n:.3f}。"
        )
        lines.append("")

    def block(title, acc, mlp, emb, note, ann):
        lines.append(f"## {title}")
        lines.append("")
        lines.append(note)
        lines.append("")
        lines.append("| 例子 | 部件 | 梯度 | 这个头在看什么 |")
        lines.append("| --- | --- | --- | --- |")
        for ex_i, name in enumerate(NAMES):
            n = counts[ex_i]
            lines.append(f"| {name} | 嵌入 | {emb[ex_i] / n:.3f} | |")
            for layer, head, value in top_heads(acc[ex_i] / n):
                lines.append(f"| {name} | ({layer},{head}) | {value:.3f} | {ann(ex_i, layer, head)} |")
            order = np.argsort(-np.abs(mlp[ex_i]))[:3]
            for layer in order:
                lines.append(f"| {name} | 第{int(layer)}层 MLP | {mlp[ex_i, layer] / n:.3f} | |")
        lines.append("")

    def ann_q(ex_i, layer, head):
        i = layer * n_heads + head
        return (
            f"在第K格看output {src_q['out'][ex_i, i]:.2f}，"
            f"看上一例K {src_q['k'][ex_i, i]:.2f}，"
            f"看上一例query {src_q['query'][ex_i, i]:.2f}"
        )

    def ann_out(ex_i, layer, head):
        i = layer * n_heads + head
        return (
            f"在output上看query {src_out['query'][ex_i, i]:.2f}，"
            f"看正确候选 {src_out['win'][ex_i, i]:.2f}，"
            f"看冒号 {src_out['colon'][ex_i, i]:.2f}"
        )

    block(
        "Q：谁把第 K 格写成会指向 output",
        q_acc, q_mlp, q_emb,
        "部件都写在第 K 格上。后一列是这些头自己在第 K 格上的注意力。",
        ann_q,
    )
    block(
        "K：谁把 output 的 key 写成对得上",
        k_out, k_mlp, k_emb,
        "部件写在上一例的 output 数字上。正数表示抬高这些数字的 key。",
        ann_out,
    )
    block(
        "K 的另一半：谁把上一例 27 格推开",
        k_grid, k_grid_mlp, k_grid_emb,
        "部件写在上一例的 27 个候选格上。正数表示压低这些格子的 key。这一列没有单独标注意力，因为这些格子写 key 时还看不见 output。",
        lambda ex_i, layer, head: "",
    )
    block(
        "V：谁写成了从 output 带走的内容",
        v_out, v_mlp, v_emb,
        "部件写在 output 数字上，按 (27,20) 分到这些数字上的注意力加权。",
        ann_out,
    )
    block(
        "V：从上一例 27 格带走的内容",
        v_grid, v_grid_mlp, v_grid_emb,
        "部件写在上一例 27 格上，按分到这些格子上的注意力加权。",
        lambda ex_i, layer, head: "",
    )
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
