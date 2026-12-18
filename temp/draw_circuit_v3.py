# -*- coding: utf-8 -*-
"""ARC 归因回路图 v3：真实题目 0000 放在图最下方，从对应格子画线连向上方的头组。"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MPath

ROOT = Path("/home/hushengchun/project/BTOM-transformerlens")
OUT = ROOT / "temp"
FONT_DIR = OUT / "fonts"
sys.path.insert(0, str(ROOT))
from seeds.common import show_colored_grid

REG = str(FONT_DIR / "NotoSansCJKsc-Regular.otf")
BOLD = str(FONT_DIR / "NotoSansCJKsc-Bold.otf")
NUM = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
font_manager.fontManager.addfont(REG)
font_manager.fontManager.addfont(BOLD)
def fp(w="regular"): return font_manager.FontProperties(fname=BOLD if w=="bold" else REG)
def fn(): return font_manager.FontProperties(fname=NUM)

RGB = {0:(0,0,0),1:(0,116,217),2:(255,65,54),3:(46,204,64),4:(255,220,0),5:(160,160,160),6:(240,18,190),7:(255,133,27),8:(127,219,255),9:(135,12,37),10:(255,255,255)}
def ink(v):
    r,g,b=RGB[v]; return "white" if 0.299*r+0.587*g+0.114*b<150 else "black"

NAVY="#1F3A5F"; INK="#1A1A1A"; SUB="#4A5560"; PURPLE="#5B2C6F"; ORANGE="#C2410C"; GREEN="#1F7A4D"; RED="#8C1D18"; TEAL="#0F6F8C"

def draw():
    challenges=json.loads((ROOT/"data/scat_targeted/test_challenges.json").read_text())
    task=challenges["move_to_match_0000"]
    # 只画示例3和问题两行
    rows=[
        ("示例 3　赢家 B", task["train"][2]["input"], task["train"][2]["output"], 4, True),
        ("问题", task["test"][0]["input"], None, 8, False),
    ]
    height,gap,width,out_col=3,2,14,15
    total_w=out_col+2
    total_h=height*2+gap
    board=np.full((total_h,total_w),10,dtype=int)
    tops=[0,height+gap]
    for i,(_t,canvas,output,_s,shown) in enumerate(rows):
        board[tops[i]:tops[i]+height,:width]=np.array(canvas,dtype=int)
        if shown:
            out=np.array(output,dtype=int)
            board[tops[i]:tops[i]+out.shape[0],out_col:out_col+out.shape[1]]=out

    # 图尺寸：上方电路 + 下方网格
    W=17.0
    # 电路区 y: 8.5 到 14.5 (高6)
    # 网格区 y: 0 到 8 (高8，total_h=8)
    H=15.0
    fig=plt.figure(figsize=(W,H),dpi=300,facecolor="white")
    ax=fig.add_axes([0,0,1,1])
    ax.set_xlim(0,W)
    ax.set_ylim(0,H)
    ax.axis("off")
    ax.set_facecolor("white")

    # ===== 下方网格 =====
    grid_x0=1.0  # 网格左下角 x
    grid_y0=0.5  # 网格左下角 y
    cell=0.46   # 每格大小
    # 画网格
    for r in range(total_h):
        for c in range(total_w):
            v=int(board[r,c])
            x=grid_x0+c*cell
            y=grid_y0+(total_h-1-r)*cell  # 翻转 y
            rect=Rectangle((x,y),cell,cell,facecolor=np.array(RGB[v])/255,edgecolor="#CCCCCC",linewidth=0.4,zorder=2)
            ax.add_patch(rect)
            if v!=10:
                ax.text(x+cell/2,y+cell/2,str(v),ha="center",va="center",fontsize=7,
                        color=ink(v),fontproperties=fn(),zorder=3)
    # 行标签
    for i,(title,*_r) in enumerate(rows):
        ax.text(grid_x0-0.3, grid_y0+(total_h-1-(tops[i]+1))*cell+cell/2, title,
                ha="right",va="center",fontsize=8,fontproperties=fp("bold"),zorder=5)
    # 列标签
    for text,x in (("A",1.5),("B",5.5),("C",9.5),("query",12.5),("Output",15.5)):
        ax.text(grid_x0+x*cell, grid_y0+total_h*cell+0.15, text,
                ha="center",va="center",fontsize=7.5,fontproperties=fp("regular"),zorder=5)

    # 标记关键格子（用彩色框）
    def cell_center(row, col):
        # row/col in board coordinates (row 0 = top)
        x=grid_x0+col*cell+cell/2
        y=grid_y0+(total_h-1-row)*cell+cell/2
        return x,y
    def cell_box(row, col, color, lw=1.5):
        x=grid_x0+col*cell
        y=grid_y0+(total_h-1-row)*cell
        rect=Rectangle((x,y),cell,cell,fill=False,edgecolor=color,linewidth=lw,zorder=5,clip_on=False)
        ax.add_patch(rect)

    # 示例3: winner B start=4, K=index7=row2col1 → board col=start+1=5, row=top+2=2
    # 上一例query末格: query在col 12,13 row top+2. 末格=col13
    # 上一例Output第一格: out_col=15, row=top+0
    ex3_top=0
    cell_box(ex3_top+2, 13, PURPLE, 1.6)  # 上一例query末格
    cell_box(ex3_top+0, out_col, TEAL, 1.6)  # 上一例Output第一格

    # 问题: winner C start=8, K=index7=row2col1 → board col=start+1=9, row=top+2
    test_top=height+gap
    cell_box(test_top+2, 13, ORANGE, 1.6)  # 本例query末格
    cell_box(test_top+2, 9, GREEN, 1.6)  # 赢家第K格 (C start=8, col=start+1=9)
    # 冒号位置: 在query和Output之间，约 col 14, row test_top+2
    cell_box(test_top+2, 14, RED, 1.4)

    # ===== 上方电路 =====
    # 头组框
    def head_box(cx, cy, w, h, name, heads, color):
        ax.add_patch(FancyBboxPatch((cx-w/2,cy-h/2),w,h,boxstyle="round,pad=0,rounding_size=0.08",
            facecolor="white",edgecolor=color,linewidth=1.1,zorder=3))
        ax.add_patch(Rectangle((cx-w/2,cy-h/2),0.06,h,facecolor=color,edgecolor="none",zorder=4))
        ax.text(cx,cy+0.18,name,ha="center",va="center",fontsize=9,fontproperties=fp("bold"),color=INK,zorder=5)
        ax.text(cx,cy-0.16,heads,ha="center",va="center",fontsize=7.5,fontproperties=fp("regular"),color=SUB,zorder=5)

    def arrow(x1,y1,x2,y2,color=NAVY,lw=0.9):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=8,
            linewidth=lw,color=color,shrinkA=0,shrinkB=0,zorder=5))

    # 头组 y 坐标
    y_ind=13.8; y_copy=12.8; y_ffn=12.0; y_kmatch=11.0; y_lock=10.0; y_colon=9.2
    hw,hh=2.2,0.65
    hxc=8.5  # 头组中心 x

    head_box(hxc-3.5, y_ind, hw, hh, "归纳头", "41.14  42.48  42.51", PURPLE)
    head_box(hxc+3.5, y_copy, hw, hh, "Output 复制头", "27.20", TEAL)
    head_box(hxc-3.5, y_ffn, hw, 0.50, "第 44 层前馈", "梯度投影 0.72", NAVY)
    head_box(hxc+3.5, y_kmatch, hw, hh, "K 匹配头", "45.8  45.9  45.11  45.13", ORANGE)
    head_box(hxc, y_lock, hw, hh, "K 锁定头", "48.3", GREEN)
    head_box(hxc+3.5, y_colon, hw, hh, "冒号偏向头", "58.60", RED)

    # 输出框
    ox=hxc+3.5; oy=10.0; ow=1.6; oh=0.6
    ax.add_patch(FancyBboxPatch((ox-ow/2,oy-oh/2),ow,oh,boxstyle="round,pad=0,rounding_size=0.1",
        facecolor=GREEN,edgecolor=GREEN,linewidth=1.0,zorder=3))
    ax.text(ox,oy,"预测 Output\n第一格",ha="center",va="center",fontsize=8.5,fontproperties=fp("bold"),color="white",zorder=5,linespacing=1.2)

    # 头组之间的箭头
    arrow(hxc-3.5, y_ind-hh/2, hxc-3.5, y_ffn+0.25, PURPLE)  # 归纳头→FFN
    arrow(hxc-3.5, y_ffn-0.25, hxc-3.5, y_kmatch+hh/2, NAVY)  # FFN→K匹配(Q) - wait, K匹配在右侧
    # 归纳头→K匹配头 (Q)
    arrow(hxc-3.5+hw/2, y_ind, hxc+3.5-hw/2, y_kmatch+0.1, PURPLE)
    # K匹配头→K锁定头 (Q)
    arrow(hxc+3.5, y_kmatch-hh/2, hxc+0.1, y_lock+hh/2, ORANGE)
    # K锁定头→输出
    arrow(hxc+hw/2, y_lock, ox-ow/2, oy-0.05, GREEN)
    # Output复制头→输出 (旁路)
    arrow(hxc+3.5+hw/2, y_copy, ox-ow/2, oy+0.1, TEAL, 0.7)
    # 冒号偏向头→输出 (旁路)
    arrow(hxc+3.5+hw/2, y_colon, ox-ow/2, oy-0.12, RED, 0.7)

    # ===== 从网格格子画线到头组 =====
    def line_from_cell(row, col, target_x, target_y, color, label=None):
        sx,sy=cell_center(row,col)
        # 画弯线：从格子向上，到头组
        mid_y=(sy+target_y)/2
        verts=[(sx,sy),(sx,mid_y),(target_x,mid_y),(target_x,target_y)]
        codes=[MPath.MOVETO,MPath.LINETO,MPath.LINETO,MPath.LINETO]
        path=MPath(verts,codes)
        patch=FancyArrowPatch(path=path,arrowstyle="-|>",mutation_scale=7,linewidth=0.8,
            color=color,shrinkA=0,shrinkB=0,zorder=4)
        ax.add_patch(patch)
        if label:
            ax.text((sx+target_x)/2, mid_y+0.12, label, ha="center",va="center",
                fontsize=6.5,fontproperties=fp("regular"),color=color,zorder=6,
                bbox=dict(boxstyle="round,pad=0.06",fc="white",ec="none"))

    # 上一例query末格 → 归纳头 (K/V)
    line_from_cell(ex3_top+2, 13, hxc-3.5, y_ind+hh/2, PURPLE, "K/V")
    # 上一例Output第一格 → Output复制头 (K/V)
    line_from_cell(ex3_top+0, out_col, hxc+3.5, y_copy+hh/2, TEAL, "K/V")
    # 本例query末格 → K匹配头 (Q)
    line_from_cell(test_top+2, 13, hxc+3.5, y_kmatch+hh/2, ORANGE, "Q")
    # 赢家第K格 → K匹配头 (K/V)
    line_from_cell(test_top+2, 9, hxc+3.5, y_kmatch-hh/2, GREEN, "K/V")
    # 冒号位置 → 冒号偏向头 (K/V)
    line_from_cell(test_top+2, 14, hxc+3.5, y_colon+hh/2, RED, "K/V")

    # 虚线回路框
    ax.add_patch(FancyBboxPatch((0.3,8.6),W-0.6,H-8.6-0.2,boxstyle="round,pad=0,rounding_size=0.15",
        facecolor="none",edgecolor=NAVY,linewidth=1.0,linestyle=(0,(4,2)),zorder=1))
    ax.text(0.45,H-0.35,"ARC 数据集归因回路（题目 0000）",fontsize=10,fontproperties=fp("bold"),color=NAVY,ha="left",va="center",zorder=5)

    fig.savefig(OUT/"attribution_circuit.png",dpi=300,facecolor="white",bbox_inches="tight")
    plt.close(fig)
    print("circuit v3 done")

if __name__=="__main__":
    draw()
