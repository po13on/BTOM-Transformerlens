#!/usr/bin/env python3
"""把 dual_scat 原始 JSON 标成可归因的位置。

每道题有一组固定的 query 编号和一组固定的答案编号（1..9，行优先）。
赢家是唯一一张在这些编号上同时对上 query 和答案的候选。
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "temp"))
OUT = ROOT / "temp" / "dual_scat_adapted.jsonl"
N_KEEP = 20


def split_canvas(grid):
    from export_mtm_csv import split_canvas as split

    return split(grid)


def flat(grid):
    return [int(v) for row in grid for v in row]


def solve(items):
    """items: [(cands, query_flat, answer_flat)]。返回唯一 (qidx, aidx)，否则 None。"""
    qn, an = len(items[0][1]), len(items[0][2])
    if any(len(q) != qn or len(g) != an for _, q, g in items):
        return None
    found = []
    for qidx in itertools.permutations(range(9), qn):
        for aidx in itertools.permutations(range(9), an):
            winners = []
            ok = True
            for cands, query, answer in items:
                owners = []
                for name, cand in zip("ABC", cands):
                    cells = flat(cand)
                    if all(cells[i] == query[t] for t, i in enumerate(qidx)) and all(
                        cells[i] == answer[t] for t, i in enumerate(aidx)
                    ):
                        owners.append(name)
                if len(owners) != 1:
                    ok = False
                    break
                winners.append(owners[0])
            if ok:
                found.append((qidx, aidx, winners))
                if len(found) > 1:
                    return None
    if len(found) != 1:
        return None
    qidx, aidx, winners = found[0]
    if set(qidx) & set(aidx):
        return None
    return qidx, aidx, winners


def main():
    from export_mtm_csv import _cand_cell_tok, _section_starts, chat_kwargs, locate_attribution_spans
    from run_followup import build_prompt
    from transformers import AutoTokenizer

    challenges = json.loads((ROOT / "data/dual_scat/test_challenges.json").read_text())
    solutions = json.loads((ROOT / "data/dual_scat/test_solutions.json").read_text())
    exact = set()
    metrics = json.loads(Path("/data0/hushengchun/qwen3-32b-lora-dual_scat/test_metrics.json").read_text())
    for rec in metrics["records"]:
        if rec.get("exact"):
            exact.add(rec["id"])
    tokenizer = AutoTokenizer.from_pretrained(
        "/data0/modelscope/qwen3/models/Qwen/Qwen3-32B",
        local_files_only=True,
        trust_remote_code=True,
        use_fast=False,
    )
    ck = chat_kwargs(tokenizer)
    kept = []
    n_unique = 0
    for tid, task in challenges.items():
        if tid not in exact or tid not in solutions:
            continue
        task = json.loads(json.dumps(task))
        gold = [[int(v) for v in row] for row in solutions[tid][0]]
        task["test"][0]["output"] = gold
        items = []
        parsed = []
        bad = False
        for ex in list(task["train"]) + [task["test"][0]]:
            cands, query = split_canvas(ex["input"])
            if cands is None or not query or not ex.get("output"):
                bad = True
                break
            qflat, aflat = flat(query), flat(ex["output"])
            items.append((cands, qflat, aflat))
            parsed.append((cands, query, ex["output"]))
        if bad:
            continue
        solved = solve(items)
        if solved is None:
            continue
        n_unique += 1
        qidx, aidx, winners = solved
        prompt = build_prompt(task, tokenizer, ck)
        spans = dict(locate_attribution_spans(prompt, task, tokenizer))
        starts = _section_starts(prompt)
        test_at = starts["Test"]
        bounds = {
            1: (starts[1], starts[2]),
            2: (starts[2], starts[3]),
            3: (starts[3], test_at),
        }
        role = {}

        def cells_of(abs0, section, name):
            out = []
            for index in range(9):
                tok = _cand_cell_tok(tokenizer, prompt, abs0, section, name, index // 3, index % 3)
                if tok is None:
                    return None
                out.append(int(tok))
            return out

        ok = True
        for ex_i, (cands, _query, _output) in enumerate(parsed[:3]):
            a, b = bounds[ex_i + 1]
            section = prompt[a:b]
            cells = cells_of(a, section, winners[ex_i])
            if cells is None:
                ok = False
                break
            k = qidx[-1]
            role[f"D{ex_i+1}K"] = cells[k]
            role[f"D{ex_i+1}Other"] = [cells[i] for i in range(9) if i != k]
            losers = []
            for name in "ABC":
                if name == winners[ex_i]:
                    continue
                tok = _cand_cell_tok(tokenizer, prompt, a, section, name, k // 3, k % 3)
                if tok is not None:
                    losers.append(int(tok))
            role[f"D{ex_i+1}Loser"] = losers
            role[f"D{ex_i+1}Copy"] = cells[aidx[0]]
        test_sec = prompt[test_at:]
        cells = cells_of(test_at, test_sec, winners[3])
        if not ok or cells is None:
            continue
        k = qidx[-1]
        role["WinK"] = cells[k]
        role["WinOther"] = [cells[i] for i in range(9) if i != k]
        role["Copy"] = cells[aidx[0]]
        role["CopyOther"] = [cells[i] for i in aidx[1:]]
        losers = []
        for name in "ABC":
            if name == winners[3]:
                continue
            tok = _cand_cell_tok(tokenizer, prompt, test_at, test_sec, name, k // 3, k % 3)
            if tok is not None:
                losers.append(int(tok))
        role["LoserK"] = losers
        for key in ("QLast", "Demo1QLast", "Demo2QLast", "DemoQLast", "DemoOut1", "Demo1Out1", "Demo2Out1", "Demo3Out1"):
            if isinstance(spans.get(key), int):
                role[key] = int(spans[key])
        need = ("QLast", "Demo1QLast", "Demo2QLast", "DemoQLast", "DemoOut1", "WinK", "Copy", "D1K", "D2K", "D3K")
        if any(key not in role for key in need):
            continue
        # 编号上的数字必须等于 query 末格 / 答案首格
        q_last = items[-1][1][-1]
        a_first = items[-1][2][0]
        winner_grid = parsed[3][0]["ABC".index(winners[3])]
        if int(winner_grid[k // 3][k % 3]) != q_last:
            continue
        if int(winner_grid[aidx[0] // 3][aidx[0] % 3]) != a_first:
            continue
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if tokenizer.decode([ids[role["WinK"]]]).strip() != str(q_last):
            continue
        if tokenizer.decode([ids[role["Copy"]]]).strip() != str(a_first):
            continue
        kept.append(
            {
                "task_id": tid,
                "prompt": prompt,
                "qidx": [i + 1 for i in qidx],
                "aidx": [i + 1 for i in aidx],
                "winners": winners,
                "k": k + 1,
                "copy_index": aidx[0] + 1,
                "answer": solutions[tid][0],
                "roles": role,
            }
        )
        print(f"keep {len(kept)} {tid} q={kept[-1]['qidx']} a={kept[-1]['aidx']} winners={winners}", flush=True)
        if len(kept) >= N_KEEP:
            break
    OUT.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in kept) + "\n", encoding="utf-8")
    print(f"unique_seen {n_unique} wrote {len(kept)} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
