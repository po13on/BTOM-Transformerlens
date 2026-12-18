#!/usr/bin/env python3
"""为散点和方格各准备最多 500 条可归因位置。只做 CPU。"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))
N = 500


def flat(grid):
    return [int(v) for row in grid for v in row]


def solve_scatter(items):
    qn, an = len(items[0][1]), len(items[0][2])
    if any(len(q) != qn or len(a) != an for _, q, a in items):
        return None
    found = []
    for qidx in itertools.permutations(range(9), qn):
        winners = []
        packed = []
        ok = True
        for cands, query, answer in items:
            owners = []
            flats = []
            for name, cand in zip("ABC", cands):
                cells = flat(cand)
                flats.append(cells)
                if all(cells[i] == query[t] for t, i in enumerate(qidx)):
                    owners.append(name)
            if len(owners) != 1:
                ok = False
                break
            winners.append(owners[0])
            packed.append((flats["ABC".index(owners[0])], answer))
        if not ok:
            continue
        a_found = []
        qset = set(qidx)
        for aidx in itertools.permutations(range(9), an):
            if qset & set(aidx):
                continue
            if all(all(cells[i] == answer[t] for t, i in enumerate(aidx)) for cells, answer in packed):
                a_found.append(aidx)
                if len(a_found) > 1:
                    break
        if len(a_found) == 1:
            found.append((qidx, a_found[0], winners))
            if len(found) > 1:
                return None
    if len(found) != 1:
        return None
    return found[0]


def solve_grid(items):
    """唯一 query 下标。Output 子块不唯一时，来源记为 None。"""
    from export_mtm_csv import find_output_subgrid

    qn = len(items[0][1])
    if any(len(q) != qn for _, q, _g in items):
        return None
    found = []
    for qidx in itertools.permutations(range(9), qn):
        winners = []
        origins = []
        ok = True
        for cands, query, gold in items:
            owners = []
            for name, cand in zip("ABC", cands):
                cells = flat(cand)
                if all(cells[i] == query[t] for t, i in enumerate(qidx)):
                    owners.append((name, cand))
            if len(owners) != 1:
                ok = False
                break
            name, cand = owners[0]
            hits = find_output_subgrid(cand, gold)
            winners.append(name)
            origins.append(hits[0] if len(hits) == 1 else None)
        if ok:
            found.append((qidx, winners, origins))
            if len(found) > 1:
                return None
    if len(found) != 1:
        return None
    return found[0]


def char_map(fast, prompt):
    enc = fast(prompt, add_special_tokens=False, return_offsets_mapping=True)
    mp = {}
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        for c in range(a, max(a, b)):
            mp[c] = i
    return mp


def cell_tok(mp, prompt, abs0, section, name, index):
    from export_mtm_csv import _grid_cell_char

    marker = f"Candidate {name}:\n"
    c_rel = section.find(marker)
    if c_rel < 0:
        return None
    block_start = abs0 + c_rel + len(marker)
    rel = _grid_cell_char(prompt[block_start:], index // 3, index % 3)
    if rel is None:
        return None
    return mp.get(block_start + rel)


def digit_toks(mp, prompt, start, end):
    from export_mtm_csv import _DIGIT_RE

    return [mp[start + m.start()] for m in _DIGIT_RE.finditer(prompt[start:end]) if start + m.start() in mp]


def locate(fast, prompt, winners, k_index, copy_index, src_index):
    from export_mtm_csv import _query_output_char_spans, _section_starts

    mp = char_map(fast, prompt)
    starts = _section_starts(prompt)
    test_at = starts["Test"]
    bounds = {1: (starts[1], starts[2]), 2: (starts[2], starts[3]), 3: (starts[3], test_at)}
    pos = {}
    for ex, (a, b) in bounds.items():
        section = prompt[a:b]
        cells = {}
        for name in "ABC":
            toks = [cell_tok(mp, prompt, a, section, name, i) for i in range(9)]
            if any(t is None for t in toks):
                return None
            cells[name] = toks
        qspan, ospan = _query_output_char_spans(section, a)
        if not qspan or not ospan:
            return None
        q = digit_toks(mp, prompt, qspan[0], qspan[1])
        o = digit_toks(mp, prompt, ospan[0], ospan[1])
        if not q or not o:
            return None
        w = winners[ex - 1]
        k = cells[w][k_index]
        pos[f"D{ex}K"] = k
        pos[f"D{ex}Other"] = [t for i, t in enumerate(cells[w]) if i != k_index]
        pos[f"D{ex}Loser"] = [cells[name][k_index] for name in "ABC" if name != w]
        pos[f"D{ex}QLast"] = q[-1]
        pos[f"D{ex}Out"] = o
        pos[f"D{ex}Out1"] = o[0]
        pos[f"D{ex}Cells"] = [t for name in "ABC" for t in cells[name]]
        if ex == 1 and src_index is not None:
            pos["D1Src"] = cells[w][src_index]
    # 测试
    section = prompt[test_at:]
    cells = {}
    for name in "ABC":
        toks = [cell_tok(mp, prompt, test_at, section, name, i) for i in range(9)]
        if any(t is None for t in toks):
            return None
        cells[name] = toks
    qspan, _o = _query_output_char_spans(section, test_at)
    if not qspan:
        return None
    q = digit_toks(mp, prompt, qspan[0], qspan[1])
    if not q:
        return None
    w = winners[3]
    k = cells[w][k_index]
    pos["WinK"] = k
    pos["WinOther"] = [t for i, t in enumerate(cells[w]) if i != k_index]
    pos["LoserK"] = [cells[name][k_index] for name in "ABC" if name != w]
    pos["QLast"] = q[-1]
    if copy_index is not None:
        pos["Copy"] = cells[w][copy_index]
    pos["DemoQLast"] = pos["D3QLast"]
    pos["Demo1QLast"] = pos["D1QLast"]
    pos["Demo2QLast"] = pos["D2QLast"]
    pos["DemoOut1"] = pos["D3Out1"]
    pos["Demo1Out1"] = pos["D1Out1"]
    pos["Demo2Out1"] = pos["D2Out1"]
    pos["Demo1Out"] = pos["D1Out"]
    pos["Ex1Cells"] = pos["D1Cells"]
    return pos


def build_rows(kind, challenges, solutions, fast, n):
    from export_mtm_csv import chat_kwargs, split_canvas
    from run_followup import build_prompt

    ck = chat_kwargs(fast)
    kept = []
    seen = 0
    for tid, task in challenges.items():
        if tid not in solutions or len(task.get("train") or []) < 3:
            continue
        seen += 1
        task = json.loads(json.dumps(task))
        golds = []
        items = []
        bad = False
        seq = list(task["train"]) + [task["test"][0]]
        for i, ex in enumerate(seq):
            cands, query = split_canvas(ex["input"])
            if cands is None or not query:
                bad = True
                break
            if i < 3:
                gold = ex.get("output")
            else:
                gold = solutions[tid][0]
            if not gold:
                bad = True
                break
            golds.append(gold)
            items.append((cands, flat(query), flat(gold) if kind == "scatter" else gold))
        if bad:
            continue
        solved = solve_scatter(items) if kind == "scatter" else solve_grid(items)
        if solved is None:
            continue
        if kind == "scatter":
            qidx, aidx, winners = solved
            copy_index = aidx[0]
            src_index = aidx[0]
        else:
            qidx, winners, origins = solved
            copy_index = None if origins[3] is None else origins[3][0] * 3 + origins[3][1]
            src_index = None if origins[0] is None else origins[0][0] * 3 + origins[0][1]
        task["test"][0]["output"] = [[int(v) for v in row] for row in golds[3]]
        prompt = build_prompt(task, fast, ck)
        pos = locate(fast, prompt, winners, qidx[-1], copy_index, src_index)
        if pos is None:
            continue
        kept.append({"task_id": tid, "prompt": prompt, "pos": pos, "k": qidx[-1], "winners": winners})
        print(f"{kind} {len(kept)} {tid} k={qidx[-1]}", flush=True)
        if len(kept) >= n:
            break
    print(f"{kind} scanned {seen} kept {len(kept)}", flush=True)
    return kept


def main():
    from transformers import AutoTokenizer

    kind = sys.argv[1]
    fast = AutoTokenizer.from_pretrained(
        "/data0/modelscope/qwen3/models/Qwen/Qwen3-32B",
        local_files_only=True,
        trust_remote_code=True,
        use_fast=True,
    )
    folder = "dual_scat" if kind == "scatter" else "scat_targeted"
    challenges = json.loads((ROOT / f"data/{folder}/test_challenges.json").read_text())
    solutions = json.loads((ROOT / f"data/{folder}/test_solutions.json").read_text())
    rows = build_rows(kind, challenges, solutions, fast, N)
    path = ROOT / f"temp/batch500_{kind}_prep.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print("wrote", path, len(rows), flush=True)


if __name__ == "__main__":
    main()
