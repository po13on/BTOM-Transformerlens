#!/usr/bin/env python3
"""归纳头 (42,48)、(42,51)、(41,14) 的 Q、K 归因。

这些头在后一个 query 末格上看上一例的 query 末格。
K 归因拆的就是上一例 query 末格的 key：写进这个 key 的头，当时自己在看什么。
另外做末格减首格的差，用来分开「两个 query 格都有的内容」和「只有末格才对得上的部分」。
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

TARGETS = ((42, 48), (42, 51), (41, 14))
LAYERS = (41, 42)
EXS = (1, 2, 3)
NAMES = ("示例2", "示例3", "问题")
LOG = ROOT / "temp/head_42_qk.log"
REPORT = ROOT / "temp/head_42_qk_report.md"
SRC_KEYS = (
    "same", "win", "same1", "kcell", "prevq", "prevout",
    "f_same", "f_win", "f_same1", "f_kcell",
    "q_prev", "q_first", "q_same", "q_k",
)


def log(msg: str):
    from datetime import datetime, timedelta, timezone

    line = f"[{datetime.now(timezone(timedelta(hours=8))).strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def same_tokens(loc, which):
    digit = loc["digits"][which]
    tokens, win = [], []
    for gi, (group, grid) in enumerate(zip(loc["cells"], loc["grids"])):
        for tok, val in zip(group, grid):
            if val == digit:
                tokens.append(int(tok))
                if gi == loc["win"]:
                    win.append(int(tok))
    return tokens, win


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
    log("head_42_qk start")
    model, tokenizer = load_model()
    prepared = prepare(tokenizer)
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    d_head = model.cfg.d_head
    d_model = model.cfg.d_model
    log(f"loaded {gpu_mem()}")

    def cube():
        return {h: np.zeros((3, n_layers, n_heads)) for h in TARGETS}

    def mat():
        return {h: np.zeros((3, n_layers)) for h in TARGETS}

    def vec():
        return {h: np.zeros(3) for h in TARGETS}

    kinds = ("q_abs", "q_diff", "k_last", "k_first", "kd_last", "kd_first")
    acc = {kind: cube() for kind in kinds}
    mlp = {kind: mat() for kind in kinds}
    emb = {kind: vec() for kind in kinds}
    gap_true = {key: vec() for key in ("abs", "diff")}
    gap_hat = {key: vec() for key in ("q_abs", "q_diff", "k_abs", "k_diff")}
    beh = {h: {key: np.zeros(3) for key in ("last", "first", "kcell", "same", "same1")} for h in TARGETS}
    src = {key: np.zeros((3, LAYERS[-1] * n_heads)) for key in SRC_KEYS}
    counts = np.zeros(3)
    mats = {}
    wo_cache = {}
    bias_cpu = [model.blocks[layer].attn.b_O.detach().float().cpu() for layer in range(LAYERS[-1])]
    by_layer = {}
    for layer, head in TARGETS:
        by_layer.setdefault(layer, []).append(head)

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
        pos_of, positions = {}, []

        def add(tok):
            tok = int(tok) + shift
            if tok not in pos_of:
                pos_of[tok] = len(positions)
                positions.append(tok)
            return pos_of[tok]

        def shifted(toks):
            return [int(t) + shift for t in toks]

        for ex_i, ex in enumerate(EXS):
            cur, prev = sample["locs"][ex], sample["locs"][ex - 1]
            if cur["q"][1] == prev["q"][1] or prev["q"][0] == prev["q"][1]:
                continue
            same, win = same_tokens(prev, 1)
            same1, _ = same_tokens(prev, 0)
            cur_same, _ = same_tokens(cur, 1)
            k = sample["fk"][1]
            older_q, older_out = [], []
            if ex - 1 > 0:
                older = sample["locs"][ex - 2]
                older_q = [older["q"][1]]
                older_out = list(older["out_digits"])
            spec.append({
                "ex_i": ex_i,
                "q": cur["q"][1] + shift,
                "k": prev["q"][1] + shift,
                "kf": prev["q"][0] + shift,
                "q_col": add(cur["q"][1]),
                "k_col": add(prev["q"][1]),
                "kf_col": add(prev["q"][0]),
                "k_same": shifted(same),
                "k_win": shifted(win),
                "k_same1": shifted(same1),
                "k_kcells": shifted(group[k] for group in prev["cells"]),
                "k_prevq": shifted(older_q),
                "k_prevout": shifted(older_out),
                "q_prev": prev["q"][1] + shift,
                "q_first": prev["q"][0] + shift,
                "q_same": shifted(cur_same),
                "q_k": cur["cells"][cur["win"]][k] + shift,
                "kcell": prev["cells"][prev["win"]][k] + shift,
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

        hooks = [(f"blocks.{layer}.attn.hook_z", grab("z")) for layer in range(LAYERS[-1])]
        hooks += [(f"blocks.{layer}.hook_mlp_out", grab("mlp")) for layer in range(LAYERS[-1])]
        hooks.append(("blocks.0.hook_resid_pre", grab("resid")))
        for layer in LAYERS:
            hooks.append((f"blocks.{layer}.hook_resid_pre", grab("resid")))
            hooks.append((f"blocks.{layer}.ln1.hook_scale", grab("scale")))
            hooks.append((f"blocks.{layer}.attn.hook_q", grab("q")))
            hooks.append((f"blocks.{layer}.attn.hook_k", grab("k")))
            hooks.append((f"blocks.{layer}.attn.hook_rot_q", grab("rq")))
            hooks.append((f"blocks.{layer}.attn.hook_rot_k", grab("rk")))

        def on_pattern(pattern, hook):
            layer = int(hook.name.split(".")[1])
            pat = pattern[0]
            if layer in by_layer:
                for head in by_layer[layer]:
                    for item in spec:
                        bag.setdefault("rows", {})[(layer, head, item["q"])] = pat[head, item["q"], :].detach().float().cpu()
            if layer >= LAYERS[-1]:
                return pattern
            sl = slice(layer * n_heads, (layer + 1) * n_heads)
            for item in spec:
                row_k = pat[:, item["k"], :]
                row_f = pat[:, item["kf"], :]
                row_q = pat[:, item["q"], :]

                def take(row, toks):
                    if not toks:
                        return None
                    return row[:, toks].sum(-1).detach().float().cpu().numpy()

                pairs = (
                    ("same", row_k, item["k_same"]),
                    ("win", row_k, item["k_win"]),
                    ("same1", row_k, item["k_same1"]),
                    ("kcell", row_k, item["k_kcells"]),
                    ("prevq", row_k, item["k_prevq"]),
                    ("prevout", row_k, item["k_prevout"]),
                    ("f_same", row_f, item["k_same"]),
                    ("f_win", row_f, item["k_win"]),
                    ("f_same1", row_f, item["k_same1"]),
                    ("f_kcell", row_f, item["k_kcells"]),
                    ("q_prev", row_q, [item["q_prev"]]),
                    ("q_first", row_q, [item["q_first"]]),
                    ("q_same", row_q, item["q_same"]),
                    ("q_k", row_q, [item["q_k"]]),
                )
                for key, row, toks in pairs:
                    got = take(row, toks)
                    if got is not None:
                        src[key][item["ex_i"], sl] += got
            return pattern

        hooks += [(f"blocks.{layer}.attn.hook_pattern", on_pattern) for layer in range(LAYERS[-1] + 1)]
        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=hooks)
        head_out = {layer: project(layer, z_cpu) for layer, z_cpu in bag["z"].items()}
        ln_w = {layer: model.blocks[layer].ln1.w.detach().float().cpu() for layer in LAYERS}
        scales = {layer: bag["scale"][layer].float() for layer in LAYERS}

        def scale_at(layer, col):
            sc = scales[layer][col]
            return sc.reshape(-1)[0].clamp_min(1e-6)

        if "ready" not in mats:
            for layer in LAYERS:
                attn = model.blocks[layer].attn
                n_k = bag["k"][layer].shape[1]
                ref_col = spec[0]["q_col"]
                ref_in = bag["resid"][layer][ref_col].float() / scale_at(layer, ref_col) * ln_w[layer]
                wq = dequant(attn.W_Q).float().cpu()
                wk = dequant(attn._W_K).float().cpu()
                for head in by_layer[layer]:
                    kv = head if n_k == n_heads else head * n_k // n_heads
                    mats[("kv", layer, head)] = kv
                    bq = attn.b_Q[head].detach().float().cpu()
                    mats[("wq", layer, head)], cos_q = right_matrix(
                        wq, n_heads, d_head, d_model, head, ref_in,
                        bag["q"][layer][ref_col, head].float(), bq,
                    )
                    if ("wk", layer, kv) not in mats:
                        bk = attn._b_K[kv].detach().float().cpu()
                        mats[("wk", layer, kv)], cos_k = right_matrix(
                            wk, n_k, d_head, d_model, kv, ref_in,
                            bag["k"][layer][ref_col, kv].float(), bk,
                        )
                        log(f"align k L{layer} kv {kv} {cos_k:.4f}")
                        if cos_k < 0.99:
                            raise RuntimeError(f"K alignment L{layer} kv {kv} {cos_k:.4f}")
                    log(f"align q ({layer},{head}) {cos_q:.4f} kv {kv}")
                    if cos_q < 0.99:
                        raise RuntimeError(f"Q alignment {(layer, head)} {cos_q:.4f}")
            mats["ready"] = True
            for layer in LAYERS:
                col = spec[0]["q_col"]
                recon = bag["resid"][0][col].float().clone()
                for src_layer in range(layer):
                    recon = recon + head_out[src_layer][col].sum(0) + bias_cpu[src_layer] + bag["mlp"][src_layer][col].float()
                true_r = bag["resid"][layer][col].float()
                rel = float((recon - true_r).norm() / true_r.norm().clamp_min(1e-6))
                log(f"resid_rel L{layer} {rel:.4f}")
                if rel > 0.05:
                    raise RuntimeError(f"resid reconstruction L{layer} {rel:.4f}")

        def pre_q(resid, layer, col, head):
            attn = model.blocks[layer].attn
            return (resid / scale_at(layer, col)) * ln_w[layer] @ mats[("wq", layer, head)] + attn.b_Q[head].detach().float().cpu()

        def pre_k(resid, layer, col, kv):
            attn = model.blocks[layer].attn
            return (resid / scale_at(layer, col)) * ln_w[layer] @ mats[("wk", layer, kv)] + attn._b_K[kv].detach().float().cpu()

        comp_cache = {}

        def components(upto, col):
            key = (upto, col)
            if key not in comp_cache:
                vecs = [bag["resid"][0][col].float()]
                tags = ["emb"]
                for src_layer in range(upto):
                    block = head_out[src_layer][col].float()
                    for h in range(n_heads):
                        vecs.append(block[h])
                        tags.append(("h", src_layer, h))
                    vecs.append(bias_cpu[src_layer])
                    tags.append(("o", src_layer))
                    vecs.append(bag["mlp"][src_layer][col].float())
                    tags.append(("m", src_layer))
                comp_cache[key] = (tags, torch.stack(vecs))
            return comp_cache[key]

        def dot_into(grad, upto, col, kind, ex_i, target):
            tags, mat_ = components(upto, col)
            values = mat_ @ grad
            for value, tag in zip(values.tolist(), tags):
                if tag == "emb":
                    emb[kind][target][ex_i] += value
                elif tag[0] == "h":
                    acc[kind][target][ex_i, tag[1], tag[2]] += value
                elif tag[0] == "m":
                    mlp[kind][target][ex_i, tag[1]] += value

        checked = mats.get("checked", False)
        for item in spec:
            ex_i = item["ex_i"]
            counts[ex_i] += 1
            for layer, heads in by_layer.items():
                attn = model.blocks[layer].attn
                for head in heads:
                    target = (layer, head)
                    kv = mats[("kv", layer, head)]
                    rot_q = bag["rq"][layer][item["q_col"], head].float()
                    rot_k = bag["rk"][layer][:, kv].float()
                    k_last, k_first = rot_k[item["k_col"]], rot_k[item["kf_col"]]
                    true_abs = torch.dot(rot_q, k_last) / attn.attn_scale
                    true_diff = torch.dot(rot_q, k_last - k_first) / attn.attn_scale
                    gap_true["abs"][target][ex_i] += float(true_abs)
                    gap_true["diff"][target][ex_i] += float(true_diff)

                    leaf_q = bag["resid"][layer][item["q_col"]].float().detach().clone().requires_grad_(True)
                    q_vec = rope_vec(attn, rms_vec(attn.q_norm, pre_q(leaf_q, layer, item["q_col"], head)), item["q"])
                    s_abs = torch.dot(q_vec, k_last.detach()) / attn.attn_scale
                    s_diff = torch.dot(q_vec, (k_last - k_first).detach()) / attn.attn_scale
                    g_abs, = torch.autograd.grad(s_abs, leaf_q, retain_graph=True)
                    g_diff, = torch.autograd.grad(s_diff, leaf_q)
                    gap_hat["q_abs"][target][ex_i] += float(s_abs.detach())
                    gap_hat["q_diff"][target][ex_i] += float(s_diff.detach())
                    dot_into(g_abs.detach(), layer, item["q_col"], "q_abs", ex_i, target)
                    dot_into(g_diff.detach(), layer, item["q_col"], "q_diff", ex_i, target)

                    leaf_l = bag["resid"][layer][item["k_col"]].float().detach().clone().requires_grad_(True)
                    leaf_f = bag["resid"][layer][item["kf_col"]].float().detach().clone().requires_grad_(True)
                    kl = rope_vec(attn, rms_vec(attn.k_norm, pre_k(leaf_l, layer, item["k_col"], kv)), item["k"])
                    kf = rope_vec(attn, rms_vec(attn.k_norm, pre_k(leaf_f, layer, item["kf_col"], kv)), item["kf"])
                    sk = torch.dot(rot_q.detach(), kl) / attn.attn_scale
                    sd = torch.dot(rot_q.detach(), kl - kf) / attn.attn_scale
                    gk, = torch.autograd.grad(sk, leaf_l, retain_graph=True)
                    gdl, gdf = torch.autograd.grad(sd, (leaf_l, leaf_f))
                    gap_hat["k_abs"][target][ex_i] += float(sk.detach())
                    gap_hat["k_diff"][target][ex_i] += float(sd.detach())
                    dot_into(gk.detach(), layer, item["k_col"], "k_last", ex_i, target)
                    dot_into(gdl.detach(), layer, item["k_col"], "kd_last", ex_i, target)
                    dot_into(gdf.detach(), layer, item["kf_col"], "kd_first", ex_i, target)
                    # 上一例 query 首格自身的 key 组成，用来和末格对照。
                    leaf_f2 = bag["resid"][layer][item["kf_col"]].float().detach().clone().requires_grad_(True)
                    kf2 = rope_vec(attn, rms_vec(attn.k_norm, pre_k(leaf_f2, layer, item["kf_col"], kv)), item["kf"])
                    sf = torch.dot(rot_q.detach(), kf2) / attn.attn_scale
                    gf, = torch.autograd.grad(sf, leaf_f2)
                    dot_into(gf.detach(), layer, item["kf_col"], "k_first", ex_i, target)

                    row = bag["rows"][(layer, head, item["q"])]
                    beh[target]["last"][ex_i] += float(row[item["k"]])
                    beh[target]["first"][ex_i] += float(row[item["kf"]])
                    beh[target]["kcell"][ex_i] += float(row[item["kcell"]])
                    if item["k_same"]:
                        beh[target]["same"][ex_i] += float(row[item["k_same"]].sum())
                    if item["k_same1"]:
                        beh[target]["same1"][ex_i] += float(row[item["k_same1"]].sum())
                    if not checked:
                        cos_q = float(torch.dot(q_vec.detach(), rot_q) / (q_vec.detach().norm() * rot_q.norm()).clamp_min(1e-6))
                        cos_k = float(torch.dot(kl.detach(), k_last) / (kl.detach().norm() * k_last.norm()).clamp_min(1e-6))
                        log(f"rope ({layer},{head}) q {cos_q:.4f} k {cos_k:.4f} attn_last {float(row[item['k']]):.3f}")
                        if min(cos_q, cos_k) < 0.99:
                            raise RuntimeError(f"rope mismatch {(layer, head)} q {cos_q:.4f} k {cos_k:.4f}")
                        if abs(float(s_abs.detach()) - float(true_abs)) > 0.05:
                            raise RuntimeError(f"score mismatch {(layer, head)}")
                        checked = True
                        mats["checked"] = True
        del tokens, head_out, bag, comp_cache
        log(f"task {si + 1}/{len(prepared)} {sample['task_id']} {gpu_mem()}")

    for key in src:
        for ex_i in range(3):
            if counts[ex_i] > 0:
                src[key][ex_i] /= counts[ex_i]
    write(np, counts, acc, mlp, emb, gap_true, gap_hat, beh, src, n_heads)
    log(f"wrote {REPORT}")


def write(np, counts, acc, mlp, emb, gap_true, gap_hat, beh, src, n_heads):
    def top_heads(arr, n=8):
        flat = arr.reshape(-1)
        order = np.argsort(-np.abs(flat))
        return [(int(i) // n_heads, int(i) % n_heads, float(flat[i])) for i in order[:n]]

    def ann_q(layer, head, ex_i):
        i = layer * n_heads + head
        return (
            f"在当前query末格看上一例query末格 {src['q_prev'][ex_i, i]:.2f}，"
            f"看上一例query首格 {src['q_first'][ex_i, i]:.2f}，"
            f"看同色格 {src['q_same'][ex_i, i]:.2f}，"
            f"看K格 {src['q_k'][ex_i, i]:.2f}"
        )

    def ann_at(layer, head, ex_i, prefix, same_key, win_key, same1_key, k_key):
        i = layer * n_heads + head
        same = src[same_key][ex_i, i]
        share = src[win_key][ex_i, i] / same if same > 1e-6 else 0.0
        extra = ""
        if prefix.startswith("末格"):
            extra = f"，看再上一例query {src['prevq'][ex_i, i]:.2f}，看output {src['prevout'][ex_i, i]:.2f}"
        return (
            f"在上一例query{prefix}看同色格 {same:.2f}（正确候选 {share:.2f}），"
            f"看首格颜色 {src[same1_key][ex_i, i]:.2f}，"
            f"看K位 {src[k_key][ex_i, i]:.2f}{extra}"
        )

    def ann_k(layer, head, ex_i):
        return ann_at(layer, head, ex_i, "末格", "same", "win", "same1", "kcell")

    def ann_f(layer, head, ex_i):
        return ann_at(layer, head, ex_i, "首格", "f_same", "f_win", "f_same1", "f_kcell")

    lines = [
        "# 归纳头的 Q、K",
        "",
        "头是 (42,48)、(42,51)、(41,14)。绝对分数是当前 query 末格的 Q 与上一例 query 末格的 K 的点积。",
        "差值是上一例 query 末格减去上一例 query 首格。正梯度表示这个部件把匹配推向末格。",
        "K 段的「在看什么」量在上一例 query 末格。示例2的上一例是示例1，没有再上一例。",
        "",
    ]

    def block(title, kind, target, note, ann):
        lines.append(f"### {title}")
        lines.append("")
        lines.append(note)
        lines.append("")
        lines.append("| 例子 | 部件 | 梯度 | 这个头在看什么 |")
        lines.append("| --- | --- | --- | --- |")
        for ex_i, name in enumerate(NAMES):
            n = counts[ex_i]
            if n <= 0:
                continue
            lines.append(f"| {name} | 嵌入 | {emb[kind][target][ex_i] / n:.3f} | |")
            for layer, head, value in top_heads(acc[kind][target][ex_i] / n):
                lines.append(f"| {name} | ({layer},{head}) | {value:.3f} | {ann(layer, head, ex_i)} |")
            for layer in np.argsort(-np.abs(mlp[kind][target][ex_i]))[:3]:
                lines.append(f"| {name} | 第{int(layer)}层 MLP | {mlp[kind][target][ex_i, layer] / n:.3f} | |")
        lines.append("")

    for target in TARGETS:
        lines.append(f"## {target}")
        lines.append("")
        for ex_i, name in enumerate(NAMES):
            n = counts[ex_i]
            if n <= 0:
                continue
            lines.append(
                f"{name}：看上一例query末格 {beh[target]['last'][ex_i] / n:.3f}，"
                f"看上一例query首格 {beh[target]['first'][ex_i] / n:.3f}，"
                f"看上一例K格 {beh[target]['kcell'][ex_i] / n:.3f}，"
                f"看上一例末格同色 {beh[target]['same'][ex_i] / n:.3f}，"
                f"看上一例首格同色 {beh[target]['same1'][ex_i] / n:.3f}。"
            )
            lines.append(
                f"绝对分数真实 {gap_true['abs'][target][ex_i] / n:.3f}，"
                f"从 Q 重算 {gap_hat['q_abs'][target][ex_i] / n:.3f}，"
                f"从 K 重算 {gap_hat['k_abs'][target][ex_i] / n:.3f}。"
                f"末格减首格真实 {gap_true['diff'][target][ex_i] / n:.3f}，"
                f"从 Q 重算 {gap_hat['q_diff'][target][ex_i] / n:.3f}，"
                f"从 K 重算 {gap_hat['k_diff'][target][ex_i] / n:.3f}。"
            )
        lines.append("")
        block("Q：谁让当前 query 对上上一例 query 末格", "q_abs", target,
              "部件写在当前 query 末格。分数是绝对点积。", ann_q)
        block("Q：谁让末格比首格更对得上", "q_diff", target,
              "部件写在当前 query 末格。分数是末格减首格。", ann_q)
        block("K：上一例 query 末格的 key 由谁写成", "k_last", target,
              "部件写在上一例 query 末格。这是当前 Q 从这个 key 里读到的方向。", ann_k)
        block("K 对照：上一例 query 首格的 key 由谁写成", "k_first", target,
              "部件写在上一例 query 首格，仍然点当前 query 的 Q。和末格对照，可以看出哪些内容是两个格子共有的。", ann_f)
        block("K 差值：谁让末格比首格更对得上", "kd_last", target,
              "部件写在上一例 query 末格。正数是末格独有的、把匹配拉向末格的部分。", ann_k)
        block("K 差值的另一半：谁把首格推开", "kd_first", target,
              "部件写在上一例 query 首格。正数表示削弱首格的 key。", ann_f)
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
