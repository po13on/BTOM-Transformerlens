#!/usr/bin/env python3
"""筛出示例 1 的反例：赢家里从左上角数起的第一格同色格，不是 output 第一格对应的来源格。

只看几何，不加载模型。赢家必须唯一，来源位置也必须唯一，避免「被选中」本身有歧义。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
import sys

sys.path.insert(0, str(ROOT))

from export_mtm_csv import find_output_subgrid, split_canvas


def flat(grid):
    return [int(v) for row in grid for v in row]


def classify(ex):
    cands, query = split_canvas(ex["input"])
    if not cands or not query or not ex.get("output"):
        return None
    digit = int(ex["output"][0][0])
    hits = []
    for name, grid in zip("ABC", cands):
        for origin in find_output_subgrid(grid, ex["output"]):
            hits.append((name, origin, grid))
    if len(hits) != 1:
        return {"kind": "ambiguous", "n_hits": len(hits)}
    name, origin, grid = hits[0]
    src = origin[0] * 3 + origin[1]
    if int(grid[origin[0]][origin[1]]) != digit:
        return {"kind": "origin_mismatch"}
    values = flat(grid)
    first = next((i for i, v in enumerate(values) if v == digit), None)
    if first is None:
        return {"kind": "no_color"}
    n_in_winner = sum(v == digit for v in values)
    n_global = sum(v == digit for cand in cands for v in flat(cand))
    global_first = None
    for k, cand in enumerate(cands):
        for i, v in enumerate(flat(cand)):
            if v == digit:
                global_first = (k, i)
                break
        if global_first is not None:
            break
    return {
        "kind": "counter" if first != src else "same",
        "winner": name,
        "digit": digit,
        "src": src,
        "src_rc": [origin[0], origin[1]],
        "first": first,
        "first_rc": [first // 3, first % 3],
        "n_in_winner": n_in_winner,
        "n_global": n_global,
        "global_first_is_src": global_first == ("ABC".index(name), src),
        "query_shape": [len(query), len(query[0])],
        "out_shape": [len(ex["output"]), len(ex["output"][0])],
    }


def main():
    files = {
        "train": ROOT / "data/scat_targeted/train_challenges.json",
        "test": ROOT / "data/scat_targeted/test_challenges.json",
    }
    rows = []
    summary = {}
    for split, path in files.items():
        data = json.loads(path.read_text())
        counts = Counter()
        for tid, task in data.items():
            got = classify(task["train"][0])
            if got is None:
                counts["unparsed"] += 1
                continue
            counts[got["kind"]] += 1
            if got["kind"] == "counter":
                counts[f"winner_{got['winner']}"] += 1
                rows.append({"split": split, "task_id": tid, **{k: v for k, v in got.items() if k != "kind"}})
        summary[split] = {"n": len(data), **counts}
    out = {"summary": summary, "n": len(rows), "rows": rows}
    path = ROOT / "temp/src_not_first.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"反例 {len(rows)} 条"]
    for split, counts in summary.items():
        lines.append(
            f"{split}: 共 {counts['n']}，反例 {counts.get('counter', 0)}，"
            f"来源就是第一同色格 {counts.get('same', 0)}，"
            f"赢家不唯一 {counts.get('ambiguous', 0)}，"
            f"A/B/C = {counts.get('winner_A', 0)}/{counts.get('winner_B', 0)}/{counts.get('winner_C', 0)}"
        )
    text = "\n".join(lines)
    print(text, flush=True)
    (ROOT / "temp/src_not_first_report.md").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
