# plot_zombies_social_network.py
"""
Publication figure: Zombies social networks, two panels with the same node positions.

  a  Affiliative network  - undirected; edge weight = A->B + B->A affiliative events
  b  Dominance network    - directed, arrow from winner to loser;
                            wins(A over B) = aggression A->B + submission B->A
                            (= agonism + submission.T, the winner/loser sociomatrix
                            convention, same as social_rank_analysis.py)

Edge weights are raw event counts (no correction for observation effort).
Every pair with >= 1 event is drawn; line width and opacity are proportional to
the count (width scaled from 0, so a line twice as wide = twice the events),
with a 0.3-pt floor so single events stay visible.

Identities are pseudonymised: 7124 = Z0 (alpha male), 81G = S1 (recording subject,
marked with a red square), the other eight got Z1-Z8 from a one-time random draw
(numpy default_rng(20261213)); the numbers carry no meaning.

Data: social_data/zombies_social_data/zombies_feature_df_{affiliation,agonism,submission}.xlsx
      (rows = actor, columns = receiver; identical to counts from ZombiesFinalRawData.xlsx)

Outputs (./output next to this file):
  zombies_social_networks.pdf / .png
  zombies_pseudonym_key.csv   (real ID <-> pseudonym; keep out of figures)

Run from src/:
  python -m analyses.social_network.plot_zombies_social_network
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import networkx as nx

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[3]
SRC_DIR = _HERE.parents[2]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# ──────────────────────────────────────────────────────────
# Settings
# ──────────────────────────────────────────────────────────
SOCIAL_DATA_DIR = REPO_ROOT / 'social_data'
GROUP = 'Zombies'

PSEUDONYM = {
    '7124': 'Z0',    # alpha male
    '81G':  'S1',    # recording subject
    '72X':  'Z1', '67G': 'Z2', '110E': 'Z3', '143H': 'Z4',
    '69X':  'Z5', '87J': 'Z6', '151J': 'Z7', '94B':  'Z8',
}
SUBJECT = 'S1'
NODE_ORDER = ['Z0', 'S1'] + [f'Z{i}' for i in range(1, 9)]

# Layout: spring layout on the affiliative network (strongly affiliated pairs end up
# closer), computed once and used for both panels.
LAYOUT_SEED = 7
LAYOUT_K = 1.1          # larger = nodes spread further apart

# Look (node colours from the Best Frans examples)
AFF_NODE_COLOR = 'olive'
DOM_NODE_COLOR = 'sandybrown'
EDGE_COLOR = 'slategray'
SUBJECT_MARK_COLOR = '#d62728'
NODE_SIZE = 420                     # pt^2
SUBJECT_SQUARE_SIZE = 640           # pt^2
EDGE_WIDTH_MAX = 4.0                # pt, for the largest count in that panel
EDGE_WIDTH_MIN = 0.3                # pt, floor so single events stay visible
EDGE_ALPHA_RANGE = (0.2, 0.95)     # weakest -> strongest
ARROW_SIZE = (3, 14)                # arrowhead size for weakest -> strongest edge
CURVE_RAD = 0.12                    # curvature for reciprocal dominance edges

FIG_WIDTH_MM = 180
FIG_HEIGHT_MM = 92
FONT_SIZE = 7
TITLE_SIZE = 8
LABEL_SIZE = 6.5
PANEL_LETTER_SIZE = 10
PNG_DPI = 300

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')


# ──────────────────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────────────────
def load_matrices():
    from analyses.social_rank_analysis import load_group_matrices
    mats = load_group_matrices(GROUP, base_dir=str(SOCIAL_DATA_DIR))
    ids = list(mats['affiliation'].index)
    missing = set(ids) ^ set(PSEUDONYM)
    if missing:
        raise ValueError(f"IDs in data and PSEUDONYM differ: {sorted(missing)}")
    out = {}
    for k, m in mats.items():
        m = m.loc[ids, ids].rename(index=PSEUDONYM, columns=PSEUDONYM)
        out[k] = m.loc[NODE_ORDER, NODE_ORDER].astype(float)
    return out


def build_networks(mats):
    aff = mats['affiliation']
    aff_sym = aff + aff.T                                  # undirected: both directions summed
    wins = mats['agonism'] + mats['submission'].T          # (i, j) = times i dominated j

    G_aff = nx.Graph()
    G_aff.add_nodes_from(NODE_ORDER)
    for i, a in enumerate(NODE_ORDER):
        for b in NODE_ORDER[i + 1:]:
            w = aff_sym.loc[a, b]
            if w > 0:
                G_aff.add_edge(a, b, weight=float(w))

    G_dom = nx.DiGraph()
    G_dom.add_nodes_from(NODE_ORDER)
    for a in NODE_ORDER:
        for b in NODE_ORDER:
            if a != b and wins.loc[a, b] > 0:
                G_dom.add_edge(a, b, weight=float(wins.loc[a, b]))
    return G_aff, G_dom, aff_sym, wins


# ──────────────────────────────────────────────────────────
# Printout
# ──────────────────────────────────────────────────────────
def print_report(mats, aff_sym, wins, G_aff, G_dom):
    pd.set_option('display.width', 200)
    print("\nPseudonym key (real -> figure label):")
    for real, ps in sorted(PSEUDONYM.items(), key=lambda kv: NODE_ORDER.index(kv[1])):
        print(f"  {real:>5s} -> {ps}")

    print("\nEvent totals among the 10 members:")
    for k in ('affiliation', 'agonism', 'submission'):
        print(f"  {k:<12s} {int(mats[k].values.sum()):>5d}")

    n_pairs = len(NODE_ORDER) * (len(NODE_ORDER) - 1) // 2
    print(f"\n[a] Affiliative (undirected, A->B + B->A): {G_aff.number_of_edges()} / {n_pairs} pairs "
          f"with >= 1 event; per-pair count min={aff_sym.values[np.triu_indices(10, 1)].min():.0f} "
          f"median={np.median(aff_sym.values[np.triu_indices(10, 1)]):.0f} "
          f"max={aff_sym.values[np.triu_indices(10, 1)].max():.0f}")
    print(aff_sym.astype(int).to_string())

    print(f"\n[b] Dominance wins (row dominated column = aggression row->col + submission col->row): "
          f"{G_dom.number_of_edges()} directed edges; "
          f"{sum(1 for a, b in G_dom.edges if G_dom.has_edge(b, a)) // 2} pairs with wins in both directions")
    print(wins.astype(int).to_string())
    ds = pd.DataFrame({'wins': wins.sum(axis=1), 'losses': wins.sum(axis=0)}).astype(int)
    print("\nTotal wins / losses per individual (descriptive):")
    print(ds.T.to_string())
    print("\nNote: counts are not corrected for observation effort.")


# ──────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────
def _setup_style():
    preferred = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in preferred if f in available), 'sans-serif')
    matplotlib.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': [family],
        'font.size': FONT_SIZE, 'axes.titlesize': TITLE_SIZE,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    })
    return family


def _edge_style(G, wmax):
    ws = np.array([d['weight'] for _, _, d in G.edges(data=True)])
    widths = np.maximum(EDGE_WIDTH_MIN, EDGE_WIDTH_MAX * ws / wmax)
    lo, hi = EDGE_ALPHA_RANGE
    alphas = lo + (hi - lo) * ws / wmax
    return widths, alphas


def _nice_ticks(wmax):
    """Three round reference counts for the width key."""
    for step in (1, 2, 5, 10, 20, 25, 50, 100):
        if wmax / step <= 4:
            break
    ticks = [t for t in np.arange(step, wmax + 1e-9, step)][-3:]
    return [int(t) for t in ticks] or [int(wmax)]


def draw_panel(ax, G, pos, node_color, directed, title, letter, wmax, key_label):
    # weak edges first so strong ones sit on top
    edges = sorted(G.edges(data=True), key=lambda e: e[2]['weight'])
    H = G.__class__()
    H.add_nodes_from(G.nodes)
    H.add_edges_from(edges)
    widths, alphas = _edge_style(H, wmax)

    for (u, v, d), w, a in zip(H.edges(data=True), widths, alphas):
        kw = dict(edgelist=[(u, v)], width=w, alpha=a, edge_color=EDGE_COLOR, ax=ax,
                  node_size=NODE_SIZE)
        if directed:
            rad = CURVE_RAD if G.has_edge(v, u) else 0.0
            nx.draw_networkx_edges(H, pos, arrows=True, arrowstyle='-|>',
                                   arrowsize=ARROW_SIZE[0] + (ARROW_SIZE[1] - ARROW_SIZE[0])
                                   * d['weight'] / wmax,
                                   connectionstyle=f'arc3,rad={rad}', **kw)
        else:
            nx.draw_networkx_edges(H, pos, **kw)

    nx.draw_networkx_nodes(G, pos, node_size=NODE_SIZE, node_color=node_color,
                           edgecolors='white', linewidths=0.6, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=[SUBJECT], node_shape='s', node_color='none',
                           node_size=SUBJECT_SQUARE_SIZE, edgecolors=SUBJECT_MARK_COLOR,
                           linewidths=1.0, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=LABEL_SIZE, font_color='white',
                            font_weight='bold', font_family=matplotlib.rcParams['font.sans-serif'][0],
                            ax=ax)

    ax.set_title(title, fontsize=TITLE_SIZE, pad=4)
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=PANEL_LETTER_SIZE,
            fontweight='bold', ha='left', va='bottom')
    ax.set_axis_off()
    ax.margins(0.12)

    # width key
    lo, hi = EDGE_ALPHA_RANGE
    handles = [Line2D([0], [0], color=EDGE_COLOR, lw=max(EDGE_WIDTH_MIN, EDGE_WIDTH_MAX * t / wmax),
                      alpha=lo + (hi - lo) * t / wmax, label=f'{t}')
               for t in _nice_ticks(wmax)]
    leg = ax.legend(handles=handles, title=key_label, loc='lower center',
                    bbox_to_anchor=(0.5, -0.16), ncol=len(handles), frameon=False,
                    fontsize=FONT_SIZE, title_fontsize=FONT_SIZE, handlelength=2.2,
                    columnspacing=1.5)
    leg._legend_box.align = 'center'


def make_figure(G_aff, G_dom, pos):
    family = _setup_style()
    mm = 1 / 25.4
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH_MM * mm, FIG_HEIGHT_MM * mm))
    w_aff = max(d['weight'] for *_, d in G_aff.edges(data=True))
    w_dom = max(d['weight'] for *_, d in G_dom.edges(data=True))
    draw_panel(axes[0], G_aff, pos, AFF_NODE_COLOR, False,
               'Affiliative interactions', 'a', w_aff, 'Events per pair')
    draw_panel(axes[1], G_dom, pos, DOM_NODE_COLOR, True,
               'Dominance interactions (winner → loser)', 'b', w_dom, 'Wins per directed pair')

    subj = Line2D([0], [0], marker='s', color='w', markerfacecolor='none',
                  markeredgecolor=SUBJECT_MARK_COLOR, markeredgewidth=1.0, markersize=8,
                  label='Recording subject (S1)')
    fig.legend(handles=[subj], loc='upper right', frameon=False, fontsize=FONT_SIZE,
               bbox_to_anchor=(0.99, 0.99))
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.16, top=0.88, wspace=0.12)
    return fig, family


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"matplotlib {matplotlib.__version__} | networkx {nx.__version__} | pandas {pd.__version__}")
    print(f"Data: {SOCIAL_DATA_DIR / 'zombies_social_data'}")

    mats = load_matrices()
    G_aff, G_dom, aff_sym, wins = build_networks(mats)
    print_report(mats, aff_sym, wins, G_aff, G_dom)

    pos = nx.spring_layout(G_aff, weight='weight', seed=LAYOUT_SEED, k=LAYOUT_K)

    fig, family = make_figure(G_aff, G_dom, pos)
    base = os.path.join(OUTPUT_DIR, 'zombies_social_networks')
    fig.savefig(base + '.pdf')
    fig.savefig(base + '.png', dpi=PNG_DPI)

    key = pd.DataFrame(sorted(PSEUDONYM.items(), key=lambda kv: NODE_ORDER.index(kv[1])),
                       columns=['real_id', 'pseudonym'])
    key.to_csv(os.path.join(OUTPUT_DIR, 'zombies_pseudonym_key.csv'), index=False)

    print(f"\nFont used: {family}")
    print(f"Saved: {base}.pdf")
    print(f"Saved: {base}.png")
    plt.show()


if __name__ == '__main__':
    main()
