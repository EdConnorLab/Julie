# plot_zombies_social_network.py
"""
Publication figure: Zombies social networks, two panels with the same node positions.

  a  Affiliative network  - undirected; weight = A->B + B->A affiliative events
  b  Dominance network    - one arrow per pair, from the individual that won more often;
                            wins(A over B) = aggression A->B + submission B->A
                            (winner/loser sociomatrix = agonism + submission.T, as in
                            social_rank_analysis.py); weight = net wins = wins(A,B) - wins(B,A)

WEIGHTING
  'count' : raw event counts
  'rate'  : events per day on which both individuals were filmed. Every filmed
            individual-day has the same sampling (12 interval samples), so days filmed
            together measure dyadic observation effort. The two juveniles were filmed on
            13 of 42 days; all others on 42.

Only the strongest ties are drawn: pairs at or above the (1 - TOP_FRACTION) quantile of
the non-zero weights in that panel. Line width and opacity are proportional to the weight
(width scaled from 0).

Nodes: shape = sex (circle = male, square = female), colour = dominance rank from
monkeyinfo.csv (dark = rank 1). Recording subject outlined in red.

Identities are pseudonymised: 7124 = Z0 (alpha male), 81G = S1 (recording subject), the
other eight got Z1-Z8 from a one-time random draw (numpy default_rng(20261213)).

Data: social_data/zombies_social_data/zombies_feature_df_{affiliation,agonism,submission}.xlsx
      (rows = actor, columns = receiver) and ZombiesFinalRawData.xlsx (filming days)

Outputs (./output next to this file):
  zombies_social_networks_<weighting>_top<NN>.pdf / .png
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
from matplotlib.colors import to_rgb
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
RAW_FILE = 'zombies_social_data/ZombiesFinalRawData.xlsx'     # relative to social_data/
MONKEY_INFO = SOCIAL_DATA_DIR / 'monkeyinfo.csv'
GROUP = 'Zombies'

WEIGHTING = 'count'          # 'count' | 'rate'
TOP_FRACTION = 0.50          # draw the strongest 50% of pairs in each panel
SHOW_PANEL_TITLES = False    # panel titles off; panel letters (a, b) stay

PSEUDONYM = {
    '7124': 'Z0',    # alpha male
    '81G':  'S1',    # recording subject
    '72X':  'Z1', '67G': 'Z2', '110E': 'Z3', '143H': 'Z4',
    '69X':  'Z5', '87J': 'Z6', '151J': 'Z7', '94B':  'Z8',
}
SUBJECT = 'S1'
NODE_ORDER = ['Z0', 'S1'] + [f'Z{i}' for i in range(1, 9)]

# Layout: spring layout on the full affiliative network (strongly affiliated pairs end
# up closer), computed once and used for both panels.
LAYOUT_SEED = 7
LAYOUT_K = 1.1

# Look
SEX_SHAPE = {'M': 'o', 'F': 's'}
SHAPE_AREA = {'o': 1.0, 's': 0.785}   # equal visual area for circles and squares
RANK_CMAP = 'Blues'
RANK_CMAP_RANGE = (0.30, 0.95)      # light (lowest rank) -> dark (rank 1)
EDGE_COLOR = {'aff': '#4d7f5a', 'dom': '#8c3b3b'}
SUBJECT_MARK_COLOR = '#e31a1c'
NODE_SIZE = 420                     # pt^2
EDGE_WIDTH_MAX = 4.0                # pt, for the largest weight in that panel
EDGE_ALPHA_RANGE = (0.45, 0.95)     # weakest shown -> strongest
ARROW_SIZE = (7, 14)

FIG_WIDTH_MM = 180
FIG_HEIGHT_MM = 100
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
    diff = set(ids) ^ set(PSEUDONYM)
    if diff:
        raise ValueError(f"IDs in data and PSEUDONYM differ: {sorted(diff)}")
    return {k: m.loc[ids, ids].rename(index=PSEUDONYM, columns=PSEUDONYM)
                .loc[NODE_ORDER, NODE_ORDER].astype(float) for k, m in mats.items()}


def load_filming_days():
    """Days on which each pair was filmed together, from the raw focal data."""
    from analyses.data_readers.excel_data_reader import ExcelDataReader
    from analyses.data_readers.social_data_reader import SocialDataReader
    ExcelDataReader.BASE_DIR = str(REPO_ROOT) + '/'      # reader's default path is lab-specific
    sd = SocialDataReader(file_name=RAW_FILE).social_data
    sd = sd[sd['Focal Name'].isin(PSEUDONYM)]
    days = sd.groupby('Focal Name')['VideoDate'].apply(set).rename(index=PSEUDONYM)
    iv = sd[sd['Behavior Abbrev'].str.startswith('I')].groupby(['VideoDate', 'Focal Name']).size()
    D = pd.DataFrame([[len(days[a] & days[b]) for b in NODE_ORDER] for a in NODE_ORDER],
                     index=NODE_ORDER, columns=NODE_ORDER).astype(float)
    return D, days, iv, sd['VideoDate'].nunique()


def load_node_info():
    info = pd.read_csv(MONKEY_INFO)
    info['Name'] = info['Name'].astype(str)
    info = info[info['Name'].isin(PSEUDONYM)].copy()
    info['label'] = info['Name'].map(PSEUDONYM)
    return info.set_index('label').loc[NODE_ORDER, ['Sex', 'Age', 'Rank']]


def build_networks(mats, D):
    aff = mats['affiliation'] + mats['affiliation'].T          # undirected
    wins = mats['agonism'] + mats['submission'].T              # (i, j) = times i dominated j
    if WEIGHTING == 'rate':
        aff, wins = aff / D, wins / D
    elif WEIGHTING != 'count':
        raise ValueError(f"WEIGHTING must be 'count' or 'rate', not {WEIGHTING!r}")
    net = wins - wins.T                                        # > 0: row dominates column

    aff_edges = [(a, b, aff.loc[a, b]) for i, a in enumerate(NODE_ORDER)
                 for b in NODE_ORDER[i + 1:] if aff.loc[a, b] > 0]
    dom_edges = [(a, b, net.loc[a, b]) for a in NODE_ORDER for b in NODE_ORDER
                 if net.loc[a, b] > 0]

    def top(edges):
        w = np.array([e[2] for e in edges])
        thr = np.quantile(w, 1 - TOP_FRACTION)
        return [e for e in edges if e[2] >= thr], thr

    aff_kept, aff_thr = top(aff_edges)
    dom_kept, dom_thr = top(dom_edges)

    G_full = nx.Graph()
    G_full.add_nodes_from(NODE_ORDER)
    G_full.add_weighted_edges_from(aff_edges)
    G_aff = nx.Graph()
    G_aff.add_nodes_from(NODE_ORDER)
    G_aff.add_weighted_edges_from(aff_kept)
    G_dom = nx.DiGraph()
    G_dom.add_nodes_from(NODE_ORDER)
    G_dom.add_weighted_edges_from(dom_kept)
    return dict(G_full=G_full, G_aff=G_aff, G_dom=G_dom, aff=aff, wins=wins, net=net,
                aff_edges=aff_edges, dom_edges=dom_edges, aff_thr=aff_thr, dom_thr=dom_thr)


# ──────────────────────────────────────────────────────────
# Printout
# ──────────────────────────────────────────────────────────
def _fmt(x):
    return f"{x:.0f}" if WEIGHTING == 'count' else f"{x:.2f}"


def print_report(mats, D, days, iv, n_dates, node_info, nets):
    pd.set_option('display.width', 200)
    print("\nPseudonym key (real -> figure label), with monkeyinfo.csv sex / age / rank:")
    inv = {v: k for k, v in PSEUDONYM.items()}
    for lab in NODE_ORDER:
        r = node_info.loc[lab]
        print(f"  {inv[lab]:>5s} -> {lab}   sex={r['Sex']}  age={r['Age']}  rank={r['Rank']:.0f}")

    print(f"\nFilming: {n_dates} video dates. Days filmed as focal animal:")
    print("  " + "  ".join(f"{lab}={len(days[lab])}" for lab in NODE_ORDER))
    print(f"  Interval samples per individual per filmed day: {iv.value_counts().to_dict()} "
          f"(count: n individual-days)")

    print("\nEvent totals among the 10 members (raw counts):")
    for k in ('affiliation', 'agonism', 'submission'):
        print(f"  {k:<12s} {int(mats[k].values.sum()):>5d}")

    unit = 'events' if WEIGHTING == 'count' else 'events per shared filming day'
    print(f"\nWEIGHTING = {WEIGHTING!r} ({unit}); TOP_FRACTION = {TOP_FRACTION}")
    for name, edges, thr, G in (('[a] Affiliative pairs', nets['aff_edges'], nets['aff_thr'], nets['G_aff']),
                                ('[b] Dominance (net wins)', nets['dom_edges'], nets['dom_thr'], nets['G_dom'])):
        w = np.array([e[2] for e in edges])
        print(f"\n{name}: {len(edges)} non-zero; median={_fmt(np.median(w))} max={_fmt(w.max())}; "
              f"cutoff (>= {1 - TOP_FRACTION:.0%} quantile) = {_fmt(thr)} -> {G.number_of_edges()} drawn")
        arrow = '->' if G.is_directed() else '--'
        for u, v, d in sorted(G.edges(data=True), key=lambda e: -e[2]['weight']):
            print(f"    {u} {arrow} {v}: {_fmt(d['weight'])}")

    print("\nDominance wins matrix (row dominated column):")
    print(nets['wins'].round(2 if WEIGHTING == 'rate' else 0).to_string())

    from analyses.social_rank_analysis import davids_score
    ds = davids_score(mats['agonism'] + mats['submission'].T)
    cmp_ = pd.DataFrame({'monkeyinfo_rank': node_info['Rank'].astype(int),
                         'DS_rank_these_data': ds.rank(ascending=False).reindex(NODE_ORDER).astype(int)})
    print("\nRank used for node colour (monkeyinfo.csv) vs David's-score rank from these counts:")
    print(cmp_.T.to_string())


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


def _rank_colors(node_info):
    cmap = plt.get_cmap(RANK_CMAP)
    lo, hi = RANK_CMAP_RANGE
    n = int(node_info['Rank'].max())
    return {lab: cmap(hi - (hi - lo) * (r - 1) / max(n - 1, 1))
            for lab, r in node_info['Rank'].items()}, cmap, n


def _nice_ticks(wmin, wmax):
    for step in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 20, 25, 50, 100):
        if (wmax - 0) / step <= 4:
            break
    ticks = [t for t in np.arange(step, wmax + 1e-9, step) if t >= wmin * 0.999]
    if not ticks:
        ticks = [wmax]
    return ticks[-3:]


def draw_panel(ax, G, pos, colors, node_info, kind, title, letter, key_label):
    edges = sorted(G.edges(data=True), key=lambda e: e[2]['weight'])
    wmax = max(d['weight'] for *_, d in edges)
    lo, hi = EDGE_ALPHA_RANGE
    for u, v, d in edges:
        f = d['weight'] / wmax
        kw = dict(edgelist=[(u, v)], width=EDGE_WIDTH_MAX * f, alpha=lo + (hi - lo) * f,
                  edge_color=EDGE_COLOR[kind], ax=ax, node_size=NODE_SIZE)
        if G.is_directed():
            nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle='-|>',
                                   arrowsize=ARROW_SIZE[0] + (ARROW_SIZE[1] - ARROW_SIZE[0]) * f,
                                   connectionstyle='arc3,rad=0.08', **kw)
        else:
            nx.draw_networkx_edges(G, pos, **kw)

    for sex, shape in SEX_SHAPE.items():
        nodes = [n for n in NODE_ORDER if node_info.loc[n, 'Sex'] == sex]
        nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_shape=shape,
                               node_color=[colors[n] for n in nodes], node_size=NODE_SIZE * SHAPE_AREA[shape],
                               edgecolors='white', linewidths=0.6, ax=ax)
    subj_shape = SEX_SHAPE[node_info.loc[SUBJECT, 'Sex']]
    nx.draw_networkx_nodes(G, pos, nodelist=[SUBJECT], node_shape=subj_shape, node_color='none',
                           node_size=NODE_SIZE * 1.55 * SHAPE_AREA[subj_shape], edgecolors=SUBJECT_MARK_COLOR,
                           linewidths=1.3, ax=ax)
    for n in NODE_ORDER:
        lum = np.dot(to_rgb(colors[n]), [0.299, 0.587, 0.114])
        ax.text(*pos[n], n, ha='center', va='center', fontsize=LABEL_SIZE, fontweight='bold',
                color='white' if lum < 0.55 else 'black', zorder=5)

    if SHOW_PANEL_TITLES:
        ax.set_title(title, fontsize=TITLE_SIZE, pad=4)
    ax.text(-0.02, 1.02, letter, transform=ax.transAxes, fontsize=PANEL_LETTER_SIZE,
            fontweight='bold', ha='left', va='bottom')
    ax.set_axis_off()
    ax.margins(0.12)

    wmin = min(d['weight'] for *_, d in edges)
    handles = [Line2D([0], [0], color=EDGE_COLOR[kind], lw=EDGE_WIDTH_MAX * t / wmax,
                      alpha=lo + (hi - lo) * t / wmax, label=f'{t:g}')
               for t in _nice_ticks(wmin, wmax)]
    ax.legend(handles=handles, title=key_label, loc='lower center', bbox_to_anchor=(0.5, -0.13),
              ncol=len(handles), frameon=False, fontsize=FONT_SIZE, title_fontsize=FONT_SIZE,
              handlelength=2.2, columnspacing=1.5)


def make_figure(nets, pos, node_info):
    family = _setup_style()
    colors, cmap, n_rank = _rank_colors(node_info)
    mm = 1 / 25.4
    fig, axes = plt.subplots(1, 2, figsize=(FIG_WIDTH_MM * mm, FIG_HEIGHT_MM * mm))
    pct = int(round(TOP_FRACTION * 100))
    if WEIGHTING == 'count':
        k_aff, k_dom = 'Events per pair', 'Net wins'
    else:
        k_aff, k_dom = 'Events per filming day', 'Net wins per filming day'
    draw_panel(axes[0], nets['G_aff'], pos, colors, node_info, 'aff',
               f'Affiliative interactions (strongest {pct}% of pairs)', 'a', k_aff)
    draw_panel(axes[1], nets['G_dom'], pos, colors, node_info, 'dom',
               f'Dominance relationships (strongest {pct}%, winner → loser)', 'b', k_dom)

    # shared node legend
    gray = '#9e9e9e'
    handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=gray, markersize=7, label='Male'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=gray, markersize=6.5, label='Female'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='none', markeredgecolor=SUBJECT_MARK_COLOR,
               markeredgewidth=1.3, markersize=8, label='Recording subject'),
    ]
    fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.03, 0.005), ncol=3,
               frameon=False, fontsize=FONT_SIZE, columnspacing=1.5)

    # rank colour key
    lo, hi = RANK_CMAP_RANGE
    cax = fig.add_axes([0.62, 0.035, 0.22, 0.022])
    vals = np.linspace(hi, lo, n_rank)
    cax.imshow(vals[None, :], cmap=cmap, vmin=0, vmax=1, aspect='auto')
    cax.set_yticks([])
    cax.set_xticks([0, n_rank - 1])
    cax.set_xticklabels(['1 (highest)', f'{n_rank}'], fontsize=FONT_SIZE)
    cax.tick_params(length=0, pad=2)
    for s in cax.spines.values():
        s.set_linewidth(0.4)
    cax.set_title('Dominance rank', fontsize=FONT_SIZE, pad=2)

    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.20,
                        top=0.90 if SHOW_PANEL_TITLES else 0.94, wspace=0.12)
    return fig, family


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"matplotlib {matplotlib.__version__} | networkx {nx.__version__} | pandas {pd.__version__}")
    print(f"Data: {SOCIAL_DATA_DIR / 'zombies_social_data'}")

    mats = load_matrices()
    D, days, iv, n_dates = load_filming_days()
    node_info = load_node_info()
    nets = build_networks(mats, D)
    print_report(mats, D, days, iv, n_dates, node_info, nets)

    pos = nx.spring_layout(nets['G_full'], weight='weight', seed=LAYOUT_SEED, k=LAYOUT_K)
    fig, family = make_figure(nets, pos, node_info)
    base = os.path.join(OUTPUT_DIR, f"zombies_social_networks_{WEIGHTING}_top{int(round(TOP_FRACTION * 100))}")
    fig.savefig(base + '.pdf')
    fig.savefig(base + '.png', dpi=PNG_DPI)

    inv = {v: k for k, v in PSEUDONYM.items()}
    pd.DataFrame({'pseudonym': NODE_ORDER, 'real_id': [inv[n] for n in NODE_ORDER]}).to_csv(
        os.path.join(OUTPUT_DIR, 'zombies_pseudonym_key.csv'), index=False)

    print(f"\nFont used: {family}")
    print(f"Saved: {base}.pdf")
    print(f"Saved: {base}.png")
    plt.show()


if __name__ == '__main__':
    main()
