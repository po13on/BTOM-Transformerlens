#!/usr/bin/env python3
"""散点数据上，冒号是否也看正确候选，以及这些头和 move-to-match 是否同一批。

散点的规则是：query 的每个数字对应赢家 3×3 里一个固定位置，这些位置在三个例子里相同。
答案格子是另外几格，不连成块，所以不用子块定位。
只改示例 1 的 query，换成另一张候选在同样位置上的数字。
"""
from __future__ import annotations

import copy
import itertools
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("DUAL_GPU", "1")
os.environ.setdefault("MODELSCOPE_CACHE", "/data0/modelscope/AI-ModelScope")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))

MERGED = Path("/data0/hushengchun/qwen3-32b-lora-dual_scat-merged-fp16")
MODEL_DIR = Path("/data0/modelscope/qwen3/models/Qwen/Qwen3-32B")
# move-to-match 上冒号看正确候选 9 格的那批头。
SCAT = (
    (58, 60), (52, 51), (54, 22), (52, 36),
    (51, 6), (52, 48), (49, 57), (55, 37),
)


def flat(grid):
    return [int(v) for row in grid for v in row]


def solve_query(examples):
    """三个例子里，唯一一组位置能让每例恰好一张候选对上 query。"""
    qn = len(examples[0][1])
    if any(len(query) != qn for _, query in examples):
        return None
    found = []
    for qidx in itertools.permutations(range(9), qn):
        winners = []
        ok = True
        for cands, query in examples:
            owners = []
            for name, cand in zip("ABC", cands):
                cells = flat(cand)
                if all(cells[i] == query[t] for t, i in enumerate(qidx)):
                    owners.append(name)
            if len(owners) != 1:
                ok = False
                break
            winners.append(owners[0])
        if ok:
            found.append((qidx, winners))
            if len(found) > 1:
                return None
    if len(found) != 1:
        return None
    return found[0]


def rule_of(task):
    from export_mtm_csv import split_canvas

    examples = []
    for ex in task["train"]:
        cands, query = split_canvas(ex["input"])
        if not cands or not query:
            return None
        examples.append((cands, flat(query)))
    solved = solve_query(examples)
    if solved is None:
        return None
    qidx, winners = solved
    winner = winners[0]
    cands = examples[0][0]
    grids = {name: flat(grid) for name, grid in zip("ABC", cands)}
    if [grids[winner][i] for i in qidx] != examples[0][1]:
        return None
    targets = []
    for name in "ABC":
        if name == winner:
            continue
        digits = [grids[name][i] for i in qidx]
        matched = [other for other, grid in grids.items() if [grid[i] for i in qidx] == digits]
        if matched == [name]:
            targets.append({"name": name, "digits": digits})
    if len(targets) != 2:
        return None
    return {"winner": winner, "qidx": list(qidx), "targets": targets, "query": examples[0][1]}


def rewrite(ex, digits):
    from why_first_output import query_cells

    grid = copy.deepcopy(ex["input"])
    cells = query_cells(grid)
    if len(cells) != len(digits):
        return None
    for (row, col), digit in zip(cells, digits):
        grid[row][col] = int(digit)
    out = copy.deepcopy(ex)
    out["input"] = grid
    return out


def locate_example(tokenizer, prompt):
    from export_mtm_csv import (
        _DIGIT_RE,
        _cand_cell_tok,
        _char_to_tok,
        _query_output_char_spans,
        _section_starts,
    )

    starts = _section_starts(prompt)
    a = starts.get(1, -1)
    if a < 0:
        return None
    section = prompt[a:]
    qspan, ospan = _query_output_char_spans(section, a)
    if not qspan or not ospan:
        return None
    groups = []
    for name in "ABC":
        toks = []
        for index in range(9):
            tok = _cand_cell_tok(tokenizer, prompt, a, section, name, index // 3, index % 3)
            if tok is None:
                return None
            toks.append(int(tok))
        groups.append(toks)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    digits = list(_DIGIT_RE.finditer(prompt[ospan[0]:ospan[1]]))
    if not digits:
        return None
    ans = int(_char_to_tok(tokenizer, prompt, ospan[0] + digits[0].start()))
    prefix_ids = ids[: ans + 1]
    prefix = tokenizer.decode(prefix_ids)
    if tokenizer.encode(prefix, add_special_tokens=False) != prefix_ids:
        prefix = prompt
    if tokenizer.decode([ids[ans - 1]]) != ":\n":
        return None
    return {"prompt": prefix, "groups": groups, "ans": ans}


def pick(pool, n=6):
    groups = {}
    for item in pool:
        groups.setdefault((item["split"], item["winner"]), []).append(item)
    chosen = []
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda item: item["task_id"])
        if len(items) <= n:
            chosen.extend(items)
        else:
            chosen.extend(items[int(i * (len(items) - 1) / (n - 1))] for i in range(n))
    return chosen


def load_dual():
    import gc

    import torch
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not (MERGED / "config.json").exists():
        raise SystemExit(f"merged model missing: {MERGED}")
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR), local_files_only=True, trust_remote_code=True, use_fast=False
    )
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    bnbconfig = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model_base = AutoModelForCausalLM.from_pretrained(
        str(MERGED),
        attn_implementation="eager",
        output_hidden_states=True,
        device_map="auto",
        quantization_config=bnbconfig,
        low_cpu_mem_usage=True,
        torch_dtype=torch.float16,
        local_files_only=True,
        trust_remote_code=True,
    )
    model_base.tokenizer = tokenizer
    tl_name = "/".join(MODEL_DIR.parts[-2:])
    model = HookedTransformer.from_pretrained(
        tl_name,
        hf_model=model_base,
        use_split_qkv_attention=False,
        load_in_4bit=True,
        tokenizer=tokenizer,
        device="cuda",
        device_map="auto",
        move_to_device=True,
        torch_dtype=torch.float16,
        center_writing_weights=False,
        center_unembed=False,
        fold_ln=False,
        fold_value_biases=False,
        trust_remote_code=True,
    )
    del model_base
    gc.collect()
    torch.cuda.empty_cache()
    model.device = model.cfg.device
    model.dtype = model.cfg.dtype
    return model, tokenizer


def main():
    import numpy as np
    import torch

    from run_followup import gpu_mem, log
    from why_first_output import prompt_of
    from export_mtm_csv import chat_kwargs

    log("dual_colon start")
    files = {
        split: json.loads((ROOT / f"data/dual_scat/{split}_challenges.json").read_text())
        for split in ("train", "test")
    }
    pool = []
    for split, data in files.items():
        for tid, task in data.items():
            info = rule_of(task)
            if info is None:
                continue
            pool.append({"split": split, "task_id": tid, **info})
    chosen = pick(pool, n=6)
    log(f"eligible {len(pool)} sample {len(chosen)}")

    model, tokenizer = load_dual()
    model.tokenizer = tokenizer
    ck = chat_kwargs(tokenizer)
    n_layers = model.cfg.n_layers
    n_heads = model.cfg.n_heads
    names = [f"blocks.{layer}.attn.hook_pattern" for layer in range(n_layers)]
    log(f"loaded L={n_layers} H={n_heads} {gpu_mem()}")

    win_sum = np.zeros((n_layers, n_heads))
    lose_sum = np.zeros((n_layers, n_heads))
    hit = np.zeros((n_layers, n_heads))
    tgt_sum = np.zeros((n_layers, n_heads))
    old_sum = np.zeros((n_layers, n_heads))
    tgt_hit = np.zeros((n_layers, n_heads))
    n_orig = 0
    n_redirect = 0
    records = []

    for item in chosen:
        ex = files[item["split"]][item["task_id"]]["train"][0]
        modes = {"orig": ex}
        for target in item["targets"]:
            modes[target["name"]] = rewrite(ex, target["digits"])
        located = {}
        ok = True
        for mode, sample_ex in modes.items():
            if sample_ex is None:
                ok = False
                break
            sample = locate_example(tokenizer, prompt_of(tokenizer, ck, sample_ex))
            if sample is None:
                ok = False
                break
            located[mode] = sample
        if not ok:
            log(f"skip {item['task_id']} locate")
            continue
        if any(sample["groups"] != located["orig"]["groups"] for sample in located.values()):
            log(f"skip {item['task_id']} groups moved")
            continue
        measured = {}
        for mode, sample in located.items():
            tokens = model.to_tokens(sample["prompt"], prepend_bos=False, padding_side="left")
            n_encode = len(tokenizer.encode(sample["prompt"], add_special_tokens=False))
            bos = 1 if int(tokens.shape[1]) == n_encode + 1 else 0
            colon = sample["ans"] - 1 + bos
            groups = [[t + bos for t in g] for g in sample["groups"]]
            bucket = {}

            def keep(layer, bucket=bucket, colon=colon, groups=groups):
                def hook_fn(pattern, hook):
                    pat = pattern[0] if pattern.dim() == 4 else pattern
                    device = pat.device
                    row = pat[:, colon]
                    sums = torch.stack([
                        row.index_select(-1, torch.tensor(groups[k], device=device)).sum(-1)
                        for k in range(3)
                    ])
                    bucket[layer] = sums.detach().float().cpu().numpy()
                    return pattern

                return hook_fn

            with torch.no_grad():
                model.run_with_hooks(tokens, fwd_hooks=[(names[layer], keep(layer)) for layer in range(n_layers)])
            del tokens
            torch.cuda.empty_cache()
            measured[mode] = bucket
        win = "ABC".index(item["winner"])
        n_orig += 1
        for layer in range(n_layers):
            arr = measured["orig"][layer]
            taken = arr[win]
            other = arr.copy()
            other[win] = -1
            lose = other.max(axis=0)
            win_sum[layer] += taken
            lose_sum[layer] += lose
            hit[layer] += (taken >= 0.15) & (taken > lose)
        for target in item["targets"]:
            name = target["name"]
            intended = "ABC".index(name)
            n_redirect += 1
            for layer in range(n_layers):
                arr = measured[name][layer]
                tgt_sum[layer] += arr[intended]
                old_sum[layer] += arr[win]
                top = arr.argmax(axis=0)
                masked = arr.copy()
                masked[top, np.arange(arr.shape[1])] = -1
                second_val = masked.max(axis=0)
                tgt_hit[layer] += (top == intended) & (arr[intended] > second_val)
        scat_mean = []
        for mode in ("orig",) + tuple(t["name"] for t in item["targets"]):
            rows = []
            for layer, head in SCAT:
                rows.append(measured[mode][layer][:, head])
            scat_mean.append((mode, np.mean(rows, axis=0)))
        records.append({
            "split": item["split"],
            "task_id": item["task_id"],
            "winner": item["winner"],
            "scat": {mode: [round(float(x), 4) for x in vec] for mode, vec in scat_mean},
        })
        orig_vec = records[-1]["scat"]["orig"]
        log(f"{item['split']} {item['task_id']} win={item['winner']} scat_orig={orig_vec}")

    def argmax(sums):
        order = sorted(range(3), key=lambda i: sums[i], reverse=True)
        return order[0] if sums[order[0]] > sums[order[1]] else None

    win_mean = win_sum / max(n_orig, 1)
    lose_mean = lose_sum / max(n_orig, 1)
    rate = hit / max(n_orig, 1)
    strong = (win_mean >= 0.30) & (win_mean > lose_mean) & (rate >= 0.50)
    score = np.where(strong, win_mean - lose_mean, 0)
    order = np.argsort(score.reshape(-1))[::-1]
    top = []
    for idx in order:
        if score.reshape(-1)[idx] <= 0:
            break
        layer, head = divmod(int(idx), n_heads)
        top.append((layer, head))
        if len(top) >= 12:
            break
    scat_set = set(SCAT)
    dual_set = {(layer, head) for layer in range(n_layers) for head in range(n_heads) if strong[layer, head]}
    lines = [
        f"样本 {n_orig} 条，改写 {n_redirect} 次。模型是散点微调。",
        f"冒号上看正确候选 9 格、均值 ≥ 0.30 且高于另一张、一半以上例子达标的头：{len(dual_set)} 个。",
        f"和 move-to-match 冒号那 8 个头的重合：{sorted(dual_set & scat_set)}。",
        "",
        "散点上最强的头（正确候选 / 另一张最高，达标比例，query 改写后落在新目标的比例）：",
    ]
    redirect_n = max(n_redirect, 1)
    for layer, head in top:
        lines.append(
            f"  ({layer},{head}) {win_mean[layer, head]:.3f} / {lose_mean[layer, head]:.3f}，"
            f"达标 {rate[layer, head]:.2f}，改写后跟上 {tgt_hit[layer, head] / redirect_n:.2f}，"
            f"改写后新目标 {tgt_sum[layer, head] / redirect_n:.3f}，原赢家 {old_sum[layer, head] / redirect_n:.3f}"
        )
    lines.append("")
    lines.append("move-to-match 那 8 个头在散点冒号上的分数：")
    for layer, head in SCAT:
        lines.append(
            f"  ({layer},{head}) {win_mean[layer, head]:.3f} / {lose_mean[layer, head]:.3f}，"
            f"达标 {rate[layer, head]:.2f}，改写后跟上 {tgt_hit[layer, head] / redirect_n:.2f}"
        )
    # scat 8 头平均，按原赢家和改去的目标
    lines.append("")
    lines.append("这 8 个头的平均，按原来的赢家和 query 改去的目标：")
    buckets = {}
    orig_on_winner = []
    for rec in records:
        sums = rec["scat"]["orig"]
        w = "ABC".index(rec["winner"])
        orig_on_winner.append((sums[w], max(sums[k] for k in range(3) if k != w), argmax(sums) == w))
        for name in "ABC":
            if name == rec["winner"] or name not in rec["scat"]:
                continue
            buckets.setdefault((rec["winner"], name), []).append(rec["scat"][name])
    if orig_on_winner:
        lines.append(
            f"原 query：正确候选 {np.mean([x[0] for x in orig_on_winner]):.3f}，"
            f"另一张 {np.mean([x[1] for x in orig_on_winner]):.3f}，"
            f"最高落在赢家 {sum(x[2] for x in orig_on_winner)}/{len(orig_on_winner)}"
        )
    for win in "ABC":
        for name in "ABC":
            rows = buckets.get((win, name))
            if not rows:
                continue
            arr = np.array(rows)
            got = sum(argmax(row) == "ABC".index(name) for row in rows)
            stay = sum(argmax(row) == "ABC".index(win) for row in rows)
            lines.append(
                f"  原{win}→{name} n={len(rows)} A/B/C={arr.mean(0).round(3).tolist()} "
                f"落在{name} {got}/{len(rows)} 仍在{win} {stay}/{len(rows)}"
            )
    text = "\n".join(lines)
    print(text, flush=True)
    (ROOT / "temp/dual_colon_report.md").write_text(text + "\n", encoding="utf-8")
    log("DONE")


if __name__ == "__main__":
    main()
