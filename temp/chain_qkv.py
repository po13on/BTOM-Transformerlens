#!/usr/bin/env python3
"""方格任务两条链路：冒号如何选中正确候选，以及 query 末格如何定到 K。

干净前向里记录每个关键位置全部头的注意力，并对冒号头、K 头做 Q/K 直接效应。
随后做三类干预，看这些分数是否真的会掉：
- 去掉冒号上「在看 query」的头
- 擦掉冒号位置上更早层的全部注意力
- 擦掉 query 末格上更早层的全部注意力
- 擦掉三张候选里下标 K 那一格的全部注意力，同时把 query 末格的 z 还原成干净值
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from collections import Counter
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("QLAST_GPU", "4")
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))
TEMP = ROOT / "temp"
LOG_PATH = TEMP / "chain_qkv.log"
REPORT_PATH = TEMP / "chain_qkv_report.md"
STATUS_PATH = ROOT / "attribution_status.md"

CORE = [
    "move_to_match_0000", "move_to_match_0001", "move_to_match_0009", "move_to_match_0011",
    "move_to_match_0014", "move_to_match_0018", "move_to_match_0022", "move_to_match_0024",
    "move_to_match_0027", "move_to_match_0028", "move_to_match_0050", "move_to_match_0051",
    "move_to_match_0053", "move_to_match_0055", "move_to_match_0058",
]
COLON_HEADS = ((58, 60), (54, 22), (52, 51), (52, 36), (51, 6), (49, 57))
K_HEADS = ((48, 3), (45, 8), (45, 11), (45, 13), (45, 14))
SITES = (
    "ex1_q1", "ex1_qL", "ex2_qL", "ex3_qL", "test_qL",
    "ex1_colon", "ex2_colon", "ex3_colon",
    "ex1_out", "ex2_out", "ex3_out",
    "ex2_Kcell", "ex3_Kcell", "test_Kcell",
    "ex2_Klose", "ex3_Klose", "test_Klose",
)
ARGMAX_SITES = ("ex1_qL", "ex1_colon", "ex1_out", "ex2_qL", "ex2_Kcell", "test_qL", "ex1_q1")


def log(msg: str):
    from datetime import datetime, timedelta, timezone

    line = f"[{datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def flat(grid):
    return [int(v) for row in grid for v in row]


def unique_winner(cands, gold):
    from export_mtm_csv import find_output_subgrid

    names = [name for name, grid in zip("ABC", cands) if len(find_output_subgrid(grid, gold)) == 1]
    return names[0] if len(names) == 1 else None


def digit_toks(tokenizer, prompt, start, end):
    from export_mtm_csv import _DIGIT_RE, _char_to_tok

    out = []
    for match in _DIGIT_RE.finditer(prompt[start:end]):
        out.append(_char_to_tok(tokenizer, prompt, start + match.start()))
    return out


def nines(tokenizer, prompt, abs0, section):
    from export_mtm_csv import _cand_cell_tok

    out = []
    for name in "ABC":
        cells = []
        for index in range(9):
            tok = _cand_cell_tok(tokenizer, prompt, abs0, section, name, index // 3, index % 3)
            if tok is None:
                return None
            cells.append(int(tok))
        out.append(cells)
    return out


def locate_one(tokenizer, prompt, ex, which, ids):
    from export_mtm_csv import _first_last_digit_tok, _query_output_char_spans, _section_starts, split_canvas

    starts = _section_starts(prompt)
    if which == "Test":
        a = starts.get("Test", -1)
        b = prompt.find("\nOutput:", a) if a >= 0 else -1
        nxt = None
    else:
        a = starts.get(which, -1)
        nxt = {1: 2, 2: 3, 3: "Test"}[which]
        b = starts.get(nxt, -1)
    if a < 0 or b <= a:
        return None
    section = prompt[a:b]
    cands, query = split_canvas(ex["input"])
    winner = unique_winner(cands, ex["output"]) if cands is not None else None
    if winner is None or not query:
        return None
    qspan, ospan = _query_output_char_spans(section, a)
    cells = nines(tokenizer, prompt, a, section)
    if not qspan or cells is None:
        return None
    qfirst, qlast = _first_last_digit_tok(tokenizer, prompt, qspan[0], qspan[1])
    if qfirst is None or any(tok >= qfirst for group in cells for tok in group):
        return None
    query_flat = flat(query)
    grids = [flat(grid) for grid in cands]
    win_i = "ABC".index(winner)
    if tokenizer.decode([ids[qfirst]]).strip() != str(query_flat[0]):
        return None
    if tokenizer.decode([ids[qlast]]).strip() != str(query_flat[-1]):
        return None
    for group, grid in zip(cells, grids):
        for tok, digit in zip(group, grid):
            if tokenizer.decode([ids[tok]]).strip() != str(digit):
                return None
    q_digits = digit_toks(tokenizer, prompt, qspan[0], qspan[1])
    loc = {
        "which": which,
        "q": (int(qfirst), int(qlast)),
        "q_digits": [int(t) for t in q_digits],
        "cells": cells,
        "grids": grids,
        "win": win_i,
        "digits": (query_flat[0], query_flat[-1]),
        "colon": None,
        "out0": None,
        "out_digits": [],
        "output_word": None,
    }
    if which != "Test":
        if not ospan:
            return None
        ofirst, olast = _first_last_digit_tok(tokenizer, prompt, ospan[0], ospan[1])
        if ofirst is None or ofirst - 1 < 0:
            return None
        if tokenizer.decode([ids[ofirst - 1]]) != ":\n":
            return None
        loc["colon"] = int(ofirst - 1)
        loc["out0"] = int(ofirst)
        loc["out_digits"] = [int(t) for t in digit_toks(tokenizer, prompt, ospan[0], ospan[1])]
        loc["olast"] = int(olast)
        if tokenizer.decode([ids[ofirst - 2]]) == "Output":
            loc["output_word"] = int(ofirst - 2)
    return loc


def prepare(tokenizer):
    from export_mtm_csv import chat_kwargs
    from run_followup import build_prompt

    ck = chat_kwargs(tokenizer)
    challenges = json.loads((ROOT / "data/scat_targeted/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/scat_targeted/test_solutions.json").read_text())
    prepared = []
    for tid in CORE:
        task = json.loads(json.dumps(challenges[tid]))
        gold = solutions[tid][0]
        prompt = build_prompt(task, tokenizer, ck)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        pieces = [
            (task["train"][0], 1),
            (task["train"][1], 2),
            (task["train"][2], 3),
            ({"input": task["test"][0]["input"], "output": gold}, "Test"),
        ]
        locs = []
        ok = True
        for ex, which in pieces:
            loc = locate_one(tokenizer, prompt, ex, which, ids)
            if loc is None:
                ok = False
                break
            locs.append(loc)
        if not ok:
            log(f"skip locate {tid}")
            continue
        shared = []
        good = True
        for pos in (0, 1):
            sets = []
            for loc in locs:
                digit = loc["digits"][pos]
                sets.append({i for i, val in enumerate(loc["grids"][loc["win"]]) if val == digit})
            inter = set.intersection(*sets)
            if len(inter) != 1:
                good = False
                break
            shared.append(inter.pop())
        if not good:
            log(f"skip shared {tid}")
            continue
        prepared.append({"task_id": tid, "prompt": prompt, "ids": ids, "locs": locs, "fk": shared})
        log(f"keep {len(prepared)} {tid} F={shared[0]} K={shared[1]} colon={tokenizer.decode([ids[locs[0]['colon']]])!r}")
    return prepared


def shift_of(tokens, n_encode):
    return 1 if int(tokens.shape[1]) == n_encode + 1 else 0


def add_pos(pos_of, positions, tok):
    tok = int(tok)
    if tok not in pos_of:
        pos_of[tok] = len(positions)
        positions.append(tok)


def build_columns(sample, shift):
    """Q/K 分解要用到的 token 列。"""
    pos_of = {}
    positions = []
    ex1, ex2 = sample["locs"][0], sample["locs"][1]
    for tok in (ex1["colon"], ex2["q"][1], ex1["out0"], ex2["q"][0]):
        add_pos(pos_of, positions, tok + shift)
    for loc in (ex1, ex2):
        for group in loc["cells"]:
            for tok in group:
                add_pos(pos_of, positions, tok + shift)
    return positions, pos_of


def label_map(sample, shift, site, ids):
    """给 argmax 落到的 token 起一个角色名。后写的更具体。"""
    name = {"ex1_qL": 0, "ex1_q1": 0, "ex1_colon": 0, "ex1_out": 0, "ex2_qL": 1, "ex2_Kcell": 1, "test_qL": 3}[site]
    loc = sample["locs"][name]
    prev = sample["locs"][name - 1] if name else None
    k = sample["fk"][1]
    lab = {}

    def put(toks, text):
        for tok in toks:
            if tok is None:
                continue
            lab[int(tok) + shift] = text

    if prev is not None:
        put([tok for group in prev["cells"] for tok in group], "上一例候选格")
        put(prev["cells"][prev["win"]], "上一例正确候选")
        put([prev["cells"][prev["win"]][k]], "上一例K格")
        put(prev["q_digits"], "上一例query")
        put([prev["q"][0]], "上一例query首格")
        put([prev["q"][1]], "上一例query末格")
        put(prev["out_digits"], "上一例output格")
        put([prev["colon"]], "上一例冒号")
        put([prev["output_word"]], "上一例Output词")
        if prev.get("olast") is not None:
            gap = range(prev["olast"] + 1, loc["cells"][0][0])
            put(gap, "上一例和本例之间")
    put([tok for group in loc["cells"] for tok in group], "本例候选格")
    digit = loc["digits"][1]
    same = [
        tok
        for group, grid in zip(loc["cells"], loc["grids"])
        for tok, val in zip(group, grid)
        if val == digit
    ]
    put(same, "本例同色格")
    put(loc["cells"][loc["win"]], "本例正确候选")
    put([loc["cells"][loc["win"]][k]], "本例K格")
    put(loc["q_digits"], "本例query")
    put([loc["q"][0]], "本例query首格")
    put([loc["q"][1]], "本例query末格")
    if loc["colon"] is not None:
        put([loc["colon"]], "本例冒号")
        put(loc["out_digits"], "本例output格")
    qpos = {
        "ex1_qL": loc["q"][1],
        "ex1_q1": loc["q"][0],
        "ex1_colon": loc["colon"],
        "ex1_out": loc["out0"],
        "ex2_qL": loc["q"][1],
        "ex2_Kcell": loc["cells"][loc["win"]][k],
        "test_qL": loc["q"][1],
    }[site]
    put([qpos], "自身")
    return lab, qpos + shift


def site_query(sample, shift, site):
    """这个 site 的 query 位置，以及要汇总的若干 key 组。组内是未 shift 的 token。"""
    fk = sample["fk"]
    k = fk[1]
    spec = {
        "ex1_qL": (0, "qL"),
        "ex2_qL": (1, "qL"),
        "ex3_qL": (2, "qL"),
        "test_qL": (3, "qL"),
        "ex1_colon": (0, "colon"),
        "ex2_colon": (1, "colon"),
        "ex3_colon": (2, "colon"),
        "ex1_out": (0, "out"),
        "ex2_out": (1, "out"),
        "ex3_out": (2, "out"),
        "ex2_Kcell": (1, "Kcell"),
        "ex3_Kcell": (2, "Kcell"),
        "test_Kcell": (3, "Kcell"),
        "ex2_Klose": (1, "Klose"),
        "ex3_Klose": (2, "Klose"),
        "test_Klose": (3, "Klose"),
        "ex1_q1": (0, "q1"),
    }[site]
    ex_i, kind = spec
    loc = sample["locs"][ex_i]
    prev = sample["locs"][ex_i - 1] if ex_i else None
    if kind == "qL":
        qpos = loc["q"][1]
    elif kind == "q1":
        qpos = loc["q"][0]
    elif kind == "colon":
        qpos = loc["colon"]
    elif kind == "out":
        qpos = loc["out0"]
    elif kind == "Kcell":
        qpos = loc["cells"][loc["win"]][k]
    else:
        qpos = None
    groups = {}
    cells = loc["cells"]
    win = cells[loc["win"]]
    digit = loc["digits"][1]
    same = [
        tok
        for group, grid in zip(cells, loc["grids"])
        for tok, val in zip(group, grid)
        if val == digit and tok != win[k]
    ]
    groups["K"] = [win[k]]
    groups["same_other"] = same
    groups["winner"] = list(win)
    groups["other"] = [tok for i, group in enumerate(cells) if i != loc["win"] for tok in group]
    groups["query"] = list(loc["q_digits"])
    groups["qfirst"] = [loc["q"][0]]
    groups["qlast"] = [loc["q"][1]]
    if loc["colon"] is not None:
        groups["colon"] = [loc["colon"]]
    if prev is not None:
        groups["prev_qlast"] = [prev["q"][1]]
        groups["prev_qfirst"] = [prev["q"][0]]
        groups["prev_K"] = [prev["cells"][prev["win"]][k]]
        groups["prev_colon"] = [prev["colon"]]
        groups["prev_out"] = list(prev["out_digits"])
        groups["prev_winner"] = list(prev["cells"][prev["win"]])
    if kind == "Klose":
        loser_pos = [cells[i][k] for i in range(3) if i != loc["win"]]
        return loser_pos, groups, True
    return qpos, groups, False


def dequant(param):
    import bitsandbytes.functional as bnbF

    if hasattr(param, "quant_state"):
        return bnbF.dequantize_4bit(param.data, param.quant_state).float()
    return param.detach().float()


def candidate_layouts(weight, n_heads, d_head, d_model):
    opts = []
    if weight.ndim == 2 and tuple(weight.shape) == (n_heads * d_head, d_model):
        opts.append(weight.view(n_heads, d_head, d_model))
    if weight.ndim == 2 and tuple(weight.shape) == (d_model, n_heads * d_head):
        opts.append(weight.t().contiguous().view(n_heads, d_head, d_model))
    if tuple(weight.shape) == (n_heads, d_head, d_model):
        opts.append(weight)
    if tuple(weight.shape) == (n_heads, d_model, d_head):
        opts.append(weight.permute(0, 2, 1).contiguous())
    return opts


def qk_norm_vec(attn, vec):
    """Qwen3 在旋转之前对每个头的 Q 做 RMSNorm。"""
    import torch

    if not getattr(attn.cfg, "use_qk_norm", False) or attn.q_norm is None:
        return vec.float()
    weight = attn.q_norm.w.detach().to(device=vec.device, dtype=torch.float32)
    eps = float(attn.q_norm.eps)
    vec = vec.float()
    scale = torch.sqrt(vec.pow(2).mean() + eps)
    return vec / scale * weight


def rope_vec(attn, vec, pos):
    """和 Attention.apply_rotary 同一套旋转，只作用在一个位置上。"""
    import torch

    dim = int(attn.cfg.rotary_dim)
    vec = vec.float()
    rot = vec[:dim]
    rest = vec[dim:]
    if attn.cfg.rotary_adjacent_pairs:
        flipped = torch.stack((-rot[1::2], rot[::2]), dim=-1).reshape(-1)
    else:
        half = dim // 2
        flipped = torch.cat((-rot[half:], rot[:half]), 0)
    cos = attn.rotary_cos[pos].to(device=vec.device, dtype=torch.float32).reshape(-1)
    sin = attn.rotary_sin[pos].to(device=vec.device, dtype=torch.float32).reshape(-1)
    turned = rot * cos + flipped * sin
    if rest.numel():
        return torch.cat((turned, rest), 0)
    return turned


def main():
    import numpy as np
    import torch

    from run_followup import gpu_mem
    from run_scat_targeted_attr import load_model

    LOG_PATH.write_text("", encoding="utf-8")
    status_backup = STATUS_PATH.read_text(encoding="utf-8") if STATUS_PATH.exists() else None
    log("chain_qkv start")
    locate_only = "--locate" in sys.argv
    if locate_only:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            "/data0/modelscope/qwen3/models/Qwen/Qwen3-32B",
            local_files_only=True,
            trust_remote_code=True,
            use_fast=False,
        )
        prepared = prepare(tokenizer)
        log(f"located {len(prepared)}")
        if prepared:
            sample = prepared[0]
            ids = sample["ids"]
            loc = sample["locs"][0]
            window = range(loc["q"][1] - 2, loc["out0"] + 3)
            log("ex1 window " + " ".join(f"{i}:{tokenizer.decode([ids[i]])!r}" for i in window))
            log(f"K cell ex1 {sample['locs'][0]['cells'][sample['locs'][0]['win']][sample['fk'][1]]}")
        return

    model, tokenizer = load_model()
    model.tokenizer = tokenizer
    prepared = prepare(tokenizer)
    if len(prepared) < 8:
        raise SystemExit(f"too few tasks {len(prepared)}")
    n_heads = model.cfg.n_heads
    n_layers = model.cfg.n_layers
    n_total = n_layers * n_heads
    d_head = model.cfg.d_head
    d_model = model.cfg.d_model
    log(f"loaded {gpu_mem()} layers={n_layers} heads={n_heads} d_head={d_head} d_model={d_model} softcap={model.cfg.attn_scores_soft_cap}")

    modes = ("clean", "readers", "wipe_colon", "wipe_query", "wipe_kcell")
    buckets = (
        "K", "same_other", "winner", "other", "query", "qfirst", "qlast",
        "colon", "prev_qlast", "prev_qfirst", "prev_K", "prev_colon", "prev_out", "prev_winner",
    )
    acc = {key: np.zeros(n_total) for key in ((m, s, b) for m in modes for s in SITES for b in buckets)}
    cnt = {key: 0 for key in ((m, s) for m in modes for s in SITES)}
    emer_sum, emer_mass, emer_n = {}, {}, {}
    arg_idx = {site: [] for site in ARGMAX_SITES}
    arg_val = {site: [] for site in ARGMAX_SITES}
    arg_maps = {site: [] for site in ARGMAX_SITES}
    saved_z = []
    contrib_q = np.zeros((6, n_layers, n_heads))
    contrib_mlp = np.zeros((6, n_layers))
    contrib_embed = np.zeros(6)
    contrib_bias = np.zeros(6)
    contrib_obias = np.zeros((6, n_layers))
    gap_true = np.zeros(6)
    gap_recon = np.zeros(6)
    gap_n = np.zeros(6)
    decomp_notes = []
    layout = {"name": None}
    decomp_on = {"ok": True}

    targets_spec = [
        ("ex1冒号", 0, (58, 60), "grid"),
        ("ex1冒号", 0, (54, 22), "grid"),
        ("ex1冒号", 0, (52, 51), "grid"),
        ("ex2末格", 1, (48, 3), "same"),
        ("ex2末格", 1, (45, 8), "same"),
        ("ex2末格", 1, (45, 11), "same"),
    ]

    wo_cache = {}

    def project(layer, z_slice, attn_true, b_o):
        zf = z_slice.float()
        if layer in wo_cache:
            opt = wo_cache[layer].to(device=zf.device, dtype=torch.float32)
            return torch.einsum("phd,hdm->phm", zf, opt).half().cpu()
        weight = dequant(model.blocks[layer].attn.W_O)
        opts = candidate_layouts(weight, n_heads, d_head, d_model)
        if not opts:
            raise RuntimeError(f"W_O shape {tuple(weight.shape)}")
        best, best_err, best_opt = None, None, None
        for opt in opts:
            out = torch.einsum("phd,hdm->phm", zf, opt)
            err = (out.sum(1) + b_o.float() - attn_true.float()).norm() / attn_true.float().norm().clamp_min(1e-6)
            if best_err is None or float(err) < best_err:
                best, best_err, best_opt = out, float(err), opt
        if layout["name"] is None:
            layout["name"] = tuple(best_opt.shape)
            log(f"W_O layout {tuple(best_opt.shape)} recon_err {best_err:.4f} raw {tuple(weight.shape)}")
        if best_err > 0.25:
            decomp_on["ok"] = False
            decomp_notes.append(f"layer {layer} head-out recon {best_err:.3f}")
        wo_cache[layer] = best_opt.detach().half().cpu()
        return best.half().cpu()

    def run_mode(mode, reader_heads, k_min, colon_min):
        for si, sample in enumerate(prepared):
            ids = sample["ids"]
            n_encode = len(ids)
            tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
            shift = shift_of(tokens, n_encode)
            positions, pos_of = build_columns(sample, shift)
            if max(positions) >= int(tokens.shape[1]):
                raise RuntimeError(f"{sample['task_id']} pos {max(positions)} seq {int(tokens.shape[1])}")
            pos_tensor = torch.tensor(positions, device=tokens.device)
            bag = {"head": {}, "mlp": {}, "attn": {}, "resid": {}, "scale": {}, "norm": {}, "rotq": {}, "rotk": {}, "hookq": {}}
            z_keep = {}

            def pattern_hook(pattern, hook, sample=sample, shift=shift, ids=ids):
                layer = int(hook.name.split(".")[1])
                pat = pattern[0] if pattern.dim() == 4 else pattern
                sl = slice(layer * n_heads, (layer + 1) * n_heads)
                if mode == "clean" and layer == 0 and si == 0:
                    bag["pat_shape"] = tuple(pat.shape)
                for site in SITES:
                    qpos, groups, multi = site_query(sample, shift, site)
                    rows = []
                    if multi:
                        for tok in qpos:
                            rows.append(pat[:, tok + shift, :])
                        row = torch.stack(rows, 0).mean(0)
                        cnt_key_add = 1
                    else:
                        if qpos is None:
                            continue
                        row = pat[:, qpos + shift, :]
                        cnt_key_add = 1
                    if layer == 0:
                        cnt[(mode, site)] += cnt_key_add
                    for bucket, toks in groups.items():
                        idx = [t + shift for t in toks if t + shift < row.shape[-1]]
                        if not idx:
                            continue
                        picked = row[:, idx].detach().float().sum(-1).cpu().numpy()
                        acc[(mode, site, bucket)][sl] += picked
                    if mode == "clean" and site in ARGMAX_SITES and not multi:
                        vals, idxs = row[:, : qpos + shift + 1].max(dim=-1)
                        if layer == 0:
                            arg_idx[site].append(np.zeros(n_total, dtype=np.int32))
                            arg_val[site].append(np.zeros(n_total, dtype=np.float32))
                            lab, _ = label_map(sample, shift, site, ids)
                            arg_maps[site].append(lab)
                        arg_idx[site][-1][sl] = idxs.detach().cpu().numpy()
                        arg_val[site][-1][sl] = vals.detach().float().cpu().numpy()
                if mode == "clean":
                    loc = sample["locs"][0]
                    win = [t + shift for t in loc["cells"][loc["win"]]]
                    other = [t + shift for i, group in enumerate(loc["cells"]) if i != loc["win"] for t in group]
                    for tok in range(loc["q"][0], loc["out0"] + 1):
                        role = None
                        if tok == loc["q"][0]:
                            role = "query第1格"
                        elif tok == loc["q"][1]:
                            role = "query末格"
                        elif tok in loc["q_digits"]:
                            role = "query中间格"
                        elif tok == loc["colon"]:
                            role = "冒号"
                        elif tok == loc["out0"]:
                            role = "output第1格"
                        elif tok == loc["output_word"]:
                            role = "Output词"
                        else:
                            role = "间隔" + json.dumps(tokenizer.decode([ids[tok]]), ensure_ascii=False)
                        row = pat[:, tok + shift, :]
                        mass = row[:, win + other].sum(-1)
                        share = row[:, win].sum(-1) / mass.clamp_min(1e-8)
                        emer_sum.setdefault(role, np.zeros(n_total))
                        emer_mass.setdefault(role, np.zeros(n_total))
                        emer_n.setdefault(role, 0)
                        emer_sum[role][sl] += share.detach().float().cpu().numpy()
                        emer_mass[role][sl] += mass.detach().float().cpu().numpy()
                        if layer == 0:
                            emer_n[role] += 1
                return pattern

            def z_hook(z, hook):
                layer = int(hook.name.split(".")[1])
                if mode == "clean":
                    z_keep[layer] = []
                    for loc_i, loc in enumerate(sample["locs"][1:]):
                        z_keep[layer].append(z[0, loc["q"][1] + shift].detach().to(torch.float16).cpu())
                    if decomp_on["ok"] and layer < 58:
                        attn_name = f"blocks.{layer}.hook_attn_out"
                        # attn_out 还没写进 bag。改到 attn hook 里投影。
                        bag.setdefault("z", {})[layer] = z[0, pos_tensor].detach().to(torch.float16).cpu()
                elif mode == "readers":
                    for head in reader_heads.get(layer, ()):
                        for loc in sample["locs"][:3]:
                            z[:, loc["colon"] + shift, head, :] = 0
                elif mode == "wipe_colon":
                    if layer < colon_min:
                        for loc in sample["locs"][:3]:
                            z[:, loc["colon"] + shift, :, :] = 0
                elif mode == "wipe_query":
                    if layer < k_min:
                        for loc in sample["locs"][1:]:
                            z[:, loc["q"][1] + shift, :, :] = 0
                elif mode == "wipe_kcell":
                    k = sample["fk"][1]
                    for loc in sample["locs"][1:]:
                        for group_i, group in enumerate(loc["cells"]):
                            z[:, group[k] + shift, :, :] = 0
                    if layer in saved_z[si]:
                        for loc_i, loc in enumerate(sample["locs"][1:]):
                            z[:, loc["q"][1] + shift, :, :] = saved_z[si][layer][loc_i].to(z.device, dtype=z.dtype)
                return z

            def grab(dest, name):
                def hook(tensor, hook, dest=dest):
                    layer = int(hook.name.split(".")[1])
                    if tensor.dim() == 4:
                        dest[layer] = tensor[0, pos_tensor].detach().to(torch.float16).cpu()
                    else:
                        dest[layer] = tensor[0, pos_tensor].detach().to(torch.float16).cpu()
                    return tensor

                return hook

            hooks = [(f"blocks.{layer}.attn.hook_pattern", pattern_hook) for layer in range(n_layers)]
            hooks += [(f"blocks.{layer}.attn.hook_z", z_hook) for layer in range(n_layers)]
            if mode == "clean" and decomp_on["ok"]:
                hooks += [(f"blocks.{layer}.hook_attn_out", grab(bag["attn"], "attn")) for layer in range(58)]
                hooks += [(f"blocks.{layer}.hook_mlp_out", grab(bag["mlp"], "mlp")) for layer in range(58)]
                hooks.append(("blocks.0.hook_resid_pre", grab(bag["resid"], "resid0")))
                for layer, _head in {(lh, hd) for _, _, (lh, hd), _ in targets_spec}:
                    hooks.append((f"blocks.{layer}.hook_resid_pre", grab(bag["resid"], str(layer))))
                    hooks.append((f"blocks.{layer}.ln1.hook_scale", grab(bag["scale"], str(layer))))
                    hooks.append((f"blocks.{layer}.ln1.hook_normalized", grab(bag["norm"], str(layer))))
                    hooks.append((f"blocks.{layer}.attn.hook_rot_q", grab(bag["rotq"], str(layer))))
                    hooks.append((f"blocks.{layer}.attn.hook_rot_k", grab(bag["rotk"], str(layer))))
                    hooks.append((f"blocks.{layer}.attn.hook_q", grab(bag["hookq"], str(layer))))
            with torch.no_grad():
                model.run_with_hooks(tokens, fwd_hooks=hooks)
            if mode == "clean":
                saved_z.append(z_keep)
                if decomp_on["ok"]:
                    try:
                        attribute_sample(model, sample, shift, positions, pos_of, bag, si)
                    except Exception:
                        decomp_on["ok"] = False
                        decomp_notes.append(traceback.format_exc().splitlines()[-1])
                        log("decomp failed " + decomp_notes[-1])
            del tokens
            log(f"{mode} {si + 1}/{len(prepared)} {sample['task_id']} {gpu_mem()}")

    def attribute_sample(model, sample, shift, positions, pos_of, bag, si):
        import torch

        # 先把 z 投成每个头的输出，并核对加总是否等于 attn_out。
        head_out = {}
        for layer, z_cpu in bag.get("z", {}).items():
            if layer not in bag["attn"]:
                continue
            z_gpu = z_cpu.to(model.cfg.device, dtype=torch.float16)
            attn_true = bag["attn"][layer].to(model.cfg.device)
            b_o = model.blocks[layer].attn.b_O.detach().float()
            head_out[layer] = project(layer, z_gpu, attn_true, b_o)
            del z_gpu
        if si == 0:
            check_reconstruction(model, sample, shift, positions, pos_of, bag, head_out)

        for ti, (tag, ex_i, (layer, head), kind) in enumerate(targets_spec):
            if layer not in bag["rotq"] or not decomp_on["ok"]:
                continue
            loc = sample["locs"][ex_i]
            q_tok = (loc["colon"] if tag.startswith("ex1") else loc["q"][1]) + shift
            q_col = pos_of[q_tok]
            if kind == "grid":
                win = [pos_of[t + shift] for t in loc["cells"][loc["win"]]]
                lose = [pos_of[t + shift] for i, group in enumerate(loc["cells"]) if i != loc["win"] for t in group]
            else:
                digit = loc["digits"][1]
                k = sample["fk"][1]
                hit = loc["cells"][loc["win"]][k]
                lose_toks = [
                    tok
                    for group, grid in zip(loc["cells"], loc["grids"])
                    for tok, val in zip(group, grid)
                    if val == digit and tok != hit
                ]
                if not lose_toks:
                    continue
                win = [pos_of[hit + shift]]
                lose = [pos_of[t + shift] for t in lose_toks]
            rot_q = bag["rotq"][layer][q_col, head].float()
            # K 按组共享。64 个 query 头对应 8 个 key 头时，连续的 query 头共用一把 key。
            k_heads = bag["rotk"][layer].shape[1]
            kv_head = head if k_heads == n_heads else head * k_heads // n_heads
            rot_k = bag["rotk"][layer][:, kv_head].float()
            k_diff = rot_k[win].mean(0) - rot_k[lose].mean(0)
            scale = bag["scale"][layer][q_col].float().view(-1)[0].clamp_min(1e-6)
            ln_w = model.blocks[layer].ln1.w.detach().float().cpu()
            normed = bag["norm"][layer][q_col].float()
            bq = model.blocks[layer].attn.b_Q[head].detach().float().cpu()
            wq = weight_head(
                model.blocks[layer].attn.W_Q,
                head,
                ref_in=normed * ln_w,
                ref_q=bag["hookq"][layer][q_col, head].float(),
                bias=bq,
            )
            attn = model.blocks[layer].attn
            true_gap = torch.dot(rot_q, k_diff) / attn.attn_scale
            gap_true[ti] += float(true_gap)
            gap_n[ti] += 1
            # 在真实残差上对「QK-norm + RoPE + 与正确格的分差」求梯度。
            # 残差 LN 的缩放用前向当时的值，不再跟着变。
            resid_true = bag["resid"][layer][q_col].float()
            leaf = resid_true.detach().clone().requires_grad_(True)
            pre = (leaf / scale) * ln_w @ wq + bq
            turned = rope_vec(attn, qk_norm_vec(attn, pre), q_tok)
            gap = torch.dot(turned, k_diff) / attn.attn_scale
            grad, = torch.autograd.grad(gap, leaf)
            grad = grad.detach()
            gap_recon[ti] += float(gap.detach())
            if si == 0 and ti == 0:
                log(f"gap true {float(true_gap):.4f} recomputed {float(gap.detach()):.4f}")
            pieces = [("embed", bag["resid"][0][q_col].float())]
            for src in range(layer):
                if src not in head_out:
                    continue
                for h in range(n_heads):
                    pieces.append((("h", src, h), head_out[src][q_col, h].float()))
                pieces.append((("o", src), model.blocks[src].attn.b_O.detach().float().cpu()))
                if src in bag["mlp"]:
                    pieces.append((("m", src), bag["mlp"][src][q_col].float()))
            for key, vector in pieces:
                value = float(torch.dot(grad, vector.float()))
                if key == "embed":
                    contrib_embed[ti] += value
                elif key[0] == "h":
                    contrib_q[ti, key[1], key[2]] += value
                elif key[0] == "o":
                    contrib_obias[ti, key[1]] += value
                else:
                    contrib_mlp[ti, key[1]] += value

    wq_layout = {}

    def weight_head(param, head, ref_in=None, ref_q=None, bias=None):
        """返回 [d_model, d_head]，使归一化输入右乘它得到该头的 q。"""
        import torch

        pid = id(param)
        weight = dequant(param).float().cpu()
        opts = candidate_layouts(weight, n_heads, d_head, d_model)
        if not opts:
            raise RuntimeError(f"weight shape {tuple(weight.shape)}")
        if pid not in wq_layout:
            if ref_in is None or ref_q is None:
                wq_layout[pid] = 0
            else:
                best, pick = -1.0, 0
                for oi, opt in enumerate(opts):
                    mat = opt[head]
                    pred = ref_in @ (mat.t() if mat.shape[0] == d_head else mat)
                    if bias is not None:
                        pred = pred + bias
                    denom = pred.norm().clamp_min(1e-6) * ref_q.norm().clamp_min(1e-6)
                    score = float(torch.dot(pred.float(), ref_q.float()) / denom)
                    if score > best:
                        best, pick = score, oi
                wq_layout[pid] = pick
                log(f"W_Q layout {pick} cos {best:.4f} raw {tuple(weight.shape)}")
                if best < 0.9:
                    decomp_on["ok"] = False
        mat = opts[wq_layout[pid]][head]
        if mat.shape == (d_head, d_model):
            return mat.t().contiguous()
        return mat.contiguous()

    def check_reconstruction(model, sample, shift, positions, pos_of, bag, head_out):
        import torch

        layer, head = 58, 60
        q_tok = sample["locs"][0]["colon"] + shift
        q_col = pos_of[q_tok]
        resid = bag["resid"][0][q_col].float()
        for src in range(layer):
            if src in head_out:
                resid = resid + head_out[src][q_col].float().sum(0)
                resid = resid + model.blocks[src].attn.b_O.detach().float().cpu()
            if src in bag["mlp"]:
                resid = resid + bag["mlp"][src][q_col].float()
        true = bag["resid"][layer][q_col].float()
        rel = float((resid - true).norm() / true.norm().clamp_min(1e-6))
        scale = bag["scale"][layer][q_col].float().view(-1)[0].clamp_min(1e-6)
        ln_w = model.blocks[layer].ln1.w.detach().float().cpu()
        bq = model.blocks[layer].attn.b_Q[head].detach().float().cpu()
        normed = bag["norm"][layer][q_col].float()
        wq = weight_head(
            model.blocks[layer].attn.W_Q, head, ref_in=normed * ln_w, ref_q=bag["hookq"][layer][q_col, head].float(), bias=bq,
        )
        pred = (resid / scale) * ln_w @ wq + bq
        hookq = bag["hookq"][layer][q_col, head].float()
        cos = float(torch.dot(pred, hookq) / pred.norm().clamp_min(1e-6) / hookq.norm().clamp_min(1e-6))
        attn = model.blocks[layer].attn
        turned = rope_vec(attn, qk_norm_vec(attn, hookq), q_tok)
        hook_rot = bag["rotq"][layer][q_col, head].float()
        rope_cos = float(torch.dot(turned, hook_rot) / turned.norm().clamp_min(1e-6) / hook_rot.norm().clamp_min(1e-6))
        log(
            f"recon resid_rel {rel:.4f} q_cos {cos:.4f} rope_cos {rope_cos:.4f} "
            f"qk_norm {bool(attn.cfg.use_qk_norm)} scale {float(scale):.4f}"
        )
        decomp_notes.append(f"resid_rel={rel:.4f} q_cos={cos:.4f} rope_cos={rope_cos:.4f}")
        if rel > 0.25 or cos < 0.9 or rope_cos < 0.9:
            decomp_on["ok"] = False

    # 先只跑干净前向。干预要等选头结果。
    run_mode("clean", {}, 45, 49)

    def mean(mode, site, bucket):
        # cnt 只在第 0 层加一次，就是题数。每一层的头写在自己的下标段里。
        n = cnt[(mode, site)]
        if n <= 0:
            return np.zeros(n_total)
        return acc[(mode, site, bucket)] / n

    colon_share = mean("clean", "ex1_colon", "winner") / (
        mean("clean", "ex1_colon", "winner") + mean("clean", "ex1_colon", "other")
    ).clip(1e-8)
    colon_mass = mean("clean", "ex1_colon", "winner") + mean("clean", "ex1_colon", "other")
    strong_colon = np.flatnonzero((colon_share >= 0.45) & (colon_mass >= 0.15))
    colon_min = int(strong_colon.min() // n_heads) if len(strong_colon) else 49
    query_at_colon = mean("clean", "ex1_colon", "query")
    reader_idx = np.flatnonzero((query_at_colon >= 0.25) & (colon_share < 0.45))
    reader_heads = {}
    for index in reader_idx:
        reader_heads.setdefault(int(index) // n_heads, []).append(int(index) % n_heads)
    k_score = mean("clean", "ex2_qL", "K")
    k_other = mean("clean", "ex2_qL", "same_other")
    strong_k = np.flatnonzero((k_score >= 0.25) & (k_score > k_other))
    k_min = int(strong_k.min() // n_heads) if len(strong_k) else 45
    probe = 58 * n_heads + 60
    log(
        f"colon_min {colon_min} strong {len(strong_colon)} readers {len(reader_idx)} "
        f"k_min {k_min} strongK {len(strong_k)} "
        f"probe58.60 win {mean('clean','ex1_colon','winner')[probe]:.3f} "
        f"query {mean('clean','ex1_colon','query')[probe]:.3f}"
    )
    if mean("clean", "ex1_colon", "winner")[probe] > 1.01:
        raise RuntimeError("attention mass exceeded 1; accumulator is being divided wrong")

    for mode in ("readers", "wipe_colon", "wipe_query", "wipe_kcell"):
        run_mode(mode, reader_heads, k_min, colon_min)

    write_report(
        np, mean, prepared, n_heads, n_layers, colon_share, colon_mass, strong_colon,
        reader_idx, k_score, k_other, strong_k, colon_min, k_min, emer_sum, emer_mass, emer_n,
        arg_idx, arg_val, arg_maps, contrib_q, contrib_mlp, contrib_embed, contrib_bias,
        contrib_obias, gap_true, gap_recon, gap_n, decomp_notes, decomp_on["ok"],
    )
    if status_backup is not None:
        STATUS_PATH.write_text(status_backup, encoding="utf-8")
    log("chain_qkv done")


def layer_curve(np, values, n_heads, cut):
    lines = []
    for layer in range(values.shape[0] // n_heads):
        sl = values[layer * n_heads:(layer + 1) * n_heads]
        best = float(sl.max())
        if best < cut:
            continue
        head = int(sl.argmax())
        lines.append(f"({layer},{head}) {best:.3f}")
    return lines


def write_report(
    np, mean, prepared, n_heads, n_layers, colon_share, colon_mass, strong_colon,
    reader_idx, k_score, k_other, strong_k, colon_min, k_min, emer_sum, emer_mass, emer_n,
    arg_idx, arg_val, arg_maps, contrib_q, contrib_mlp, contrib_embed, contrib_bias,
    contrib_obias, gap_true, gap_recon, gap_n, decomp_notes, decomp_ok,
):
    def head_name(index):
        return f"({int(index) // n_heads},{int(index) % n_heads})"

    lines = [
        f"# 方格链路测量，{len(prepared)} 题",
        "",
        f"冒号上正确候选份额 ≥ 0.45 且候选总注意力 ≥ 0.15 的头：{len(strong_colon)} 个，最早层 {colon_min}。",
        f"这些头之外、冒号上看 query ≥ 0.25 的头：{len(reader_idx)} 个。",
        f"示例2 query 末格上看 K ≥ 0.25 且高于其余同色格的头：{len(strong_k)} 个，最早层 {k_min}。",
        f"Q 分解可用：{decomp_ok}。核对：{'; '.join(decomp_notes[:6])}",
        "",
        "## 示例1：从 query 到 output 第1格，正确候选份额",
        "",
        "份额 = 正确候选 9 格 / 三张候选 27 格。只统计 27 格总注意力 ≥ 0.15 的头。",
        "",
    ]
    order = ["query第1格", "query中间格", "query末格", "间隔\"\\n\\n\"", "Output词", "冒号", "output第1格"]
    # 间隔的实际键可能带引号转义，按 emer_n 的键排序，已知角色优先。
    roles = [role for role in order if role in emer_n]
    roles += [role for role in emer_n if role not in roles]
    lines.append("| 位置 | 题数 | 达标头数 | 达标头的平均份额 | 最高头 | 最高份额 | 该头的27格总注意力 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for role in roles:
        n = emer_n[role]
        share = emer_sum[role] / n
        mass = emer_mass[role] / n
        keep = mass >= 0.15
        if not np.any(keep):
            lines.append(f"| {role} | {n} | 0 | — | — | — | — |")
            continue
        best = int(np.argmax(np.where(keep, share, -1)))
        lines.append(
            f"| {role} | {n} | {int(keep.sum())} | {share[keep].mean():.3f} | {head_name(best)} | {share[best]:.3f} | {mass[best]:.3f} |"
        )
    lines += ["", "## 冒号上，按层看两类头", ""]
    lines.append("看 query 的最大值：")
    lines.append(" ".join(layer_curve(np, mean("clean", "ex1_colon", "query"), n_heads, 0.25)[:24]))
    lines.append("")
    lines.append("正确候选 9 格的最大值：")
    lines.append(" ".join(layer_curve(np, mean("clean", "ex1_colon", "winner"), n_heads, 0.25)[:24]))
    lines += ["", "已知冒号头在示例1：", ""]
    lines.append("| 头 | query | query首格 | query末格 | 正确9格 | 其余18格 | 份额 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for layer, head in COLON_HEADS:
        index = layer * n_heads + head
        win = mean("clean", "ex1_colon", "winner")[index]
        other = mean("clean", "ex1_colon", "other")[index]
        lines.append(
            f"| ({layer},{head}) | {mean('clean','ex1_colon','query')[index]:.3f} | "
            f"{mean('clean','ex1_colon','qfirst')[index]:.3f} | {mean('clean','ex1_colon','qlast')[index]:.3f} | "
            f"{win:.3f} | {other:.3f} | {win / max(win + other, 1e-8):.3f} |"
        )
    lines += ["", "## 干预之后，冒号和 output 第1格", ""]
    lines.append("| 头 | 干净份额 | 去掉看query的头 | 擦掉更早层 | output干净 | output去掉看query的头 | output擦掉更早层 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")

    def share_of(mode, site, index):
        win = mean(mode, site, "winner")[index]
        other = mean(mode, site, "other")[index]
        return win / max(win + other, 1e-8), win

    for layer, head in COLON_HEADS:
        index = layer * n_heads + head
        a, _ = share_of("clean", "ex1_colon", index)
        b, _ = share_of("readers", "ex1_colon", index)
        c, _ = share_of("wipe_colon", "ex1_colon", index)
        d, dw = share_of("clean", "ex1_out", index)
        e, _ = share_of("readers", "ex1_out", index)
        f, _ = share_of("wipe_colon", "ex1_out", index)
        lines.append(f"| ({layer},{head}) | {a:.3f} | {b:.3f} | {c:.3f} | {d:.3f} ({dw:.3f}) | {e:.3f} | {f:.3f} |")
    late_colon = [int(i) for i in strong_colon if int(i) // n_heads >= colon_min]
    if late_colon:
        def group_share(mode, site, indexes):
            vals = [share_of(mode, site, index)[0] for index in indexes]
            return float(np.mean(vals))

        lines.append(
            f"| 最早层及以后的达标头平均 | {group_share('clean','ex1_colon',late_colon):.3f} | "
            f"{group_share('readers','ex1_colon',late_colon):.3f} | "
            f"{group_share('wipe_colon','ex1_colon',late_colon):.3f} |  |  |  |"
        )
    lines += ["", "## 示例2起，query 末格怎么定到 K", ""]
    lines.append("K 是末格数字在赢家上的共同下标。same_other 是三张候选里其余同色格之和。")
    lines.append("")
    lines.append("| 位置 | 头 | K | 其余同色 | 上一例query末格 | 上一例K格 | 上一例冒号 | 上一例output |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for site, title in (("ex1_qL", "示例1"), ("ex2_qL", "示例2"), ("ex3_qL", "示例3"), ("test_qL", "问题")):
        for layer, head in K_HEADS:
            index = layer * n_heads + head
            lines.append(
                f"| {title} | ({layer},{head}) | {mean('clean', site, 'K')[index]:.3f} | "
                f"{mean('clean', site, 'same_other')[index]:.3f} | {mean('clean', site, 'prev_qlast')[index]:.3f} | "
                f"{mean('clean', site, 'prev_K')[index]:.3f} | {mean('clean', site, 'prev_colon')[index]:.3f} | "
                f"{mean('clean', site, 'prev_out')[index]:.3f} |"
            )
    lines += ["", "示例2 query 末格，按层：先是 K，再是上一例 query 末格。", ""]
    lines.append("K： " + " ".join(layer_curve(np, k_score, n_heads, 0.2)[:20]))
    lines.append("上一例末格： " + " ".join(layer_curve(np, mean("clean", "ex2_qL", "prev_qlast"), n_heads, 0.2)[:20]))
    lines += ["", "## K 所在的那一格，自己回头看上一例", ""]
    lines.append("位置是示例2赢家的第 K 格，发生在本例 query 之前。")
    lines.append("")
    for bucket, title in (
        ("prev_K", "上一例K格"),
        ("prev_qlast", "上一例query末格"),
        ("prev_colon", "上一例冒号"),
        ("prev_out", "上一例output"),
        ("prev_winner", "上一例正确候选9格"),
    ):
        text = " ".join(layer_curve(np, mean("clean", "ex2_Kcell", bucket), n_heads, 0.15)[:12])
        lines.append(f"{title} ≥ 0.15： {text or '没有'}")
    lines.append("另外两张候选的同一下标，看上一例K格： " + " ".join(
        layer_curve(np, mean("clean", "ex2_Klose", "prev_K"), n_heads, 0.15)[:8]
    ))
    lines += ["", "## 干预之后的 K", ""]
    lines.append("| 头 | 示例2干净 | 擦掉query上更早层 | 擦掉K格并还原query | 示例3干净 | 问题干净 | 问题擦query | 问题擦K格 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for layer, head in K_HEADS:
        index = layer * n_heads + head
        lines.append(
            f"| ({layer},{head}) | {mean('clean','ex2_qL','K')[index]:.3f} | "
            f"{mean('wipe_query','ex2_qL','K')[index]:.3f} | {mean('wipe_kcell','ex2_qL','K')[index]:.3f} | "
            f"{mean('clean','ex3_qL','K')[index]:.3f} | {mean('clean','test_qL','K')[index]:.3f} | "
            f"{mean('wipe_query','test_qL','K')[index]:.3f} | {mean('wipe_kcell','test_qL','K')[index]:.3f} |"
        )
    lines += ["", "## 突出的关注", ""]
    lines.append("每个头在该位置的最大注意力落在哪一类 token。只列平均最大值 ≥ 0.35、且多数题落在同一类的前若干个头。")
    for site in ARGMAX_SITES:
        if not arg_val[site]:
            continue
        vals = np.stack(arg_val[site])
        mean_top = vals.mean(0)
        order_h = np.argsort(-mean_top)
        shown = 0
        rows = []
        for index in order_h:
            if mean_top[index] < 0.35 or shown >= 8:
                break
            labels = [arg_maps[site][t].get(int(arg_idx[site][t][index]), "其他") for t in range(len(arg_maps[site]))]
            common, times = Counter(labels).most_common(1)[0]
            if times < len(labels) * 0.6:
                continue
            rows.append(f"{head_name(index)} {mean_top[index]:.3f} → {common}（{times}/{len(labels)}）")
            shown += 1
        lines.append("")
        lines.append(f"{site}： " + ("； ".join(rows) if rows else "没有稳定高于 0.35 的头"))
    lines += ["", "## Q 的直接效应", ""]
    lines.append("数字是目标头的 QK 分差对残差的梯度，再点乘这个部件。梯度穿过 QK-norm 和 RoPE，残差 LN 的缩放固定在前向当时的值。正数表示加大这个部件会把分数推向正确格。因为中间有归一化，各项相加不等于分差本身。")
    tags = ["冒号(58,60)", "冒号(54,22)", "冒号(52,51)", "末格(48,3)", "末格(45,8)", "末格(45,11)"]
    if decomp_ok:
        for ti, tag in enumerate(tags):
            n = gap_n[ti]
            if n <= 0:
                lines.append(f"{tag}：没有可用的题")
                continue
            lines.append(
                f"{tag}：真实分差 {gap_true[ti] / n:.3f}，从残差重算 {gap_recon[ti] / n:.3f}，"
                f"嵌入的梯度投影 {contrib_embed[ti] / n:.3f}"
            )
            scores = contrib_q[ti] / n
            flat = scores.reshape(-1)
            top = np.argsort(-flat)[:8]
            bits = []
            for index in top:
                if flat[index] <= 0:
                    break
                layer, head = divmod(int(index), n_heads)
                bits.append(f"({layer},{head}) {flat[index]:.3f}")
            lines.append("头： " + "； ".join(bits))
            mlp_top = np.argsort(-contrib_mlp[ti])[:3]
            lines.append("MLP： " + "； ".join(
                f"L{int(layer)} {contrib_mlp[ti, layer] / n:.3f}" for layer in mlp_top if contrib_mlp[ti, layer] > 0
            ))
    else:
        lines.append("分解没有通过重构核对，上面的干预仍然有效，这里不列不可靠的部件名次。")
    lines.append("")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"wrote {REPORT_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log(traceback.format_exc())
        raise
