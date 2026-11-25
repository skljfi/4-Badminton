"""Compose selected stable player-focus heatmaps into one court image."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from badminton_analysis.visualization.slot_scatter import load_slot_points


COLORS = {'N0': '#ff5d5d', 'N1': '#ffb347', 'F0': '#55c2ff', 'F1': '#c77dff'}
ORDER = ('N0', 'N1', 'F0', 'F1')


def draw_court(ax, width=6.1, length=13.4):
    line, service, back = '#bbbbbb', 1.98, 0.76
    ax.plot([0, width, width, 0, 0], [0, 0, length, length, 0], color=line, lw=2)
    ax.axhline(length / 2, color=line, lw=2, ls='--')
    for y in (length / 2 - service, length / 2 + service, back, length - back):
        ax.axhline(y, color=line, lw=1.5)
    ax.plot([width / 2, width / 2], [0, length / 2 - service], color=line, lw=1.5)
    ax.plot([width / 2, width / 2], [length / 2 + service, length], color=line, lw=1.5)
    ax.set_xlim(0, width)
    ax.set_ylim(length, 0)
    ax.set_aspect('equal')
    ax.tick_params(colors='white')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--detections', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--focuses', nargs='+', required=True, choices=ORDER)
    args = parser.parse_args()

    points = load_slot_points(args.detections)
    present = [slot for slot in ORDER if points.get(slot)]
    available = list(ORDER) if len(present) >= 3 else present
    focus_labels = {slot: f'焦点 {index}' for index, slot in enumerate(available, 1)}

    font_path = ROOT / 'simhei.ttf'
    font = None
    if font_path.is_file():
        fm.fontManager.addfont(str(font_path))
        font = fm.FontProperties(fname=str(font_path))

    fig, ax = plt.subplots(figsize=(8, 13), facecolor='#1a1a1a')
    ax.set_facecolor('#090909')
    draw_court(ax)
    legend = []
    for slot in args.focuses:
        values = points.get(slot, [])
        if not values:
            continue
        color = COLORS[slot]
        if len(values) >= 5:
            cmap = LinearSegmentedColormap.from_list(slot + '_overlay', [(0, 0, 0, 0), color])
            sns.kdeplot(x=[p[1] for p in values], y=[p[2] for p in values], fill=True,
                        levels=12, thresh=0.04, bw_adjust=0.65, cmap=cmap, alpha=0.68,
                        ax=ax, clip=((0, 6.1), (0, 13.4)))
        else:
            ax.scatter([p[1] for p in values], [p[2] for p in values], color=color, s=20)
        legend.append(mpatches.Patch(color=color, label=f'{focus_labels.get(slot, slot)} · {len(values)}帧'))

    ax.set_title('自选焦点叠加热力图', color='white', fontsize=16, fontproperties=font)
    ax.set_xlabel('场地宽度（米）', color='white', fontproperties=font)
    ax.set_ylabel('场地长度（米）', color='white', fontproperties=font)
    if legend:
        ax.legend(handles=legend, loc='upper right', facecolor='#333333', edgecolor='#666666',
                  labelcolor='white', prop=font)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    main()
