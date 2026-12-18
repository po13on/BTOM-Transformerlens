"""裁剪后的注意力热图（移植自 eap/attribute.py 的 _plot_attn）。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from matplotlib import font_manager

_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(_FONT).exists():
    try:
        font_manager.fontManager.addfont(_FONT)
        plt.rcParams["font.family"] = "Noto Sans CJK JP"
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False


def numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def plot_attn(
    attn,
    tokens,
    *,
    ystart=None,
    ystop=None,
    xstart=None,
    xstop=None,
    figsize=(12, 8),
    fontsize=8,
    annot=False,
    title=None,
    out_path: str | Path | None = None,
    mark_q=None,
    mark_k=None,
):
    """seaborn heatmap；token 作轴标签。attn 形状 [q, k]。"""
    ytokens = list(tokens)
    xtokens = list(tokens)
    if not isinstance(attn, torch.Tensor):
        attn = torch.as_tensor(attn)
    attn = attn.detach().float().cpu()

    if ystart is not None:
        ystop = ystop if ystop is not None else attn.size(0)
        attn = attn[ystart:ystop]
        ytokens = ytokens[ystart:ystop]
    if xstart is not None:
        xstop = xstop if xstop is not None else attn.size(1)
        attn = attn[:, xstart:xstop]
        xtokens = xtokens[xstart:xstop]

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        numpy(attn),
        square=False,
        cbar=True,
        annot=annot,
        fmt=".2f",
        xticklabels=xtokens,
        yticklabels=ytokens,
        ax=ax,
        linewidths=0.05,
        linecolor="grey",
    )
    ax.set_xticklabels(ax.get_xmajorticklabels(), fontsize=fontsize, rotation=90)
    ax.set_yticklabels(ax.get_ymajorticklabels(), fontsize=fontsize, rotation=0)
    if title:
        ax.set_title(title, fontsize=max(fontsize + 2, 10))
    # mark_q / mark_k 是裁剪前的绝对下标，画成定义的 query / key
    if mark_q is not None and ystart is not None:
        y_local = int(mark_q) - int(ystart)
        if 0 <= y_local < attn.size(0):
            ax.axhline(y_local + 0.5, color="crimson", linewidth=0.8)
    if mark_k is not None and xstart is not None:
        x_local = int(mark_k) - int(xstart)
        if 0 <= x_local < attn.size(1):
            ax.axvline(x_local + 0.5, color="crimson", linewidth=0.8)
    fig.tight_layout()
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(out_path)
    plt.close(fig)
    return None
