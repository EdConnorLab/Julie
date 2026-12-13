# plot_publication_trajectories.py
"""
Publication figure: group-mean neural state-space trajectories (PC1 vs PC2)
for ER and AMG, side by side.

- Trajectories are computed with the SAME functions and settings as
  run_trajectory_by_condition.py (analysis='group'):
    load_and_filter -> build_matrix_by_condition -> preprocess -> run_pca
    -> compute_trajectories
  i.e. trial-averaged pseudo-population, 50-ms bins over 0-2.0 s from epoch
  start, soft-normalised (range + 5 Hz), mean-centred across groups at each
  time bin, Gaussian smoothing (sigma = 2 bins) after projection.
- Labels: Home / Neighbor / Unfamiliar 1 / Unfamiliar 2 (no group names).
- Colours: warm = familiar (Home, Neighbor), cool = unfamiliar.
- Time: start (0 s) circle, end square, small dots every 0.5 s.
- Equal aspect ratio within each panel, so distances in PC space are not
  distorted. Each region has its own PCA (axes are not comparable across panels).

Outputs (in ./output next to this file):
  trajectories_ER_AMG_group_<win>.pdf / .png
  traj_<region>_group_<win>.npz       cache (reused unless settings change)

Run from src/:
  python -m analyses.population_analysis.state_space.publication.plot_publication_trajectories
"""
import os
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import font_manager
from matplotlib.lines import Line2D

# state_space modules use bare imports (from config import ...), so put that folder on the path
_HERE = Path(__file__).resolve()
STATE_SPACE_DIR = _HERE.parents[1]
SRC_DIR = _HERE.parents[4]
for _p in (str(STATE_SPACE_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ──────────────────────────────────────────────────────────
# Settings (must match run_trajectory_by_condition.py)
# ──────────────────────────────────────────────────────────
REGIONS = ['ER', 'AMG']
REGION_TITLES = {'ER': 'Entorhinal cortex (ER)', 'AMG': 'Amygdala (AMG)'}

ANALYSIS = 'group'
N_COMPONENTS = 6
BIN_WIDTH = 0.050           # s
MIN_EPOCH_DURATION = 2.0    # s; also sets the analysed window 0..2.0 s
MIN_REPS_PER_COND = 5       # per condition per session
MEAN_CENTER = True
SOFT_NORMALIZE = True
SOFTNORM_CONST = 5.0        # Hz (preprocess default)
MONKEY_INFO_PATH = str(_HERE.parents[5] / 'social_data' / 'monkeyinfo.csv')

# Labels and colours
LABEL_OF_GROUP = {
    'Zombies':         'Home',
    'Best Frans':      'Neighbor',
    'Instigators':     'Unfamiliar 1',
    'Stranger Things': 'Unfamiliar 2',
}
LABEL_ORDER = ['Home', 'Neighbor', 'Unfamiliar 1', 'Unfamiliar 2']
LABEL_COLORS = {
    'Home':         '#b2182b',   # dark red
    'Neighbor':     '#ef8a62',   # orange
    'Unfamiliar 1': '#2166ac',   # dark blue
    'Unfamiliar 2': '#67a9cf',   # light blue
}

# Time markers
TIME_TICKS_S = [0.5, 1.0, 1.5]

# Figure
FIG_WIDTH_MM = 180
FIG_HEIGHT_MM = 92
LINE_WIDTH = 1.4
FONT_SIZE = 7
TITLE_SIZE = 8
PANEL_LETTER_SIZE = 10
PNG_DPI = 300
SHOW_VARIANCE_IN_AXIS_LABELS = True

# Diagnostic: also save one figure per region drawn the way run_trajectory_by_condition.py
# draws it (group names, original colours, no equal aspect), to compare with older figures.
SAVE_CHECK_FIGURES = True
ORIGINAL_GROUP_COLORS = {          # TrajectoryConfig.group_colors
    'Stranger Things': '#1f77b4',
    'Best Frans':      '#d62728',
    'Instigators':     '#2ca02c',
    'Zombies':         '#9467bd',
}

RECOMPUTE = False
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
WIN_TAG = f"0-{int(round(MIN_EPOCH_DURATION * 1000))}ms"


# ──────────────────────────────────────────────────────────
# Compute (identical path to run_trajectory_by_condition.py)
# ──────────────────────────────────────────────────────────
def _make_cfg(region):
    from config import TrajectoryConfig
    cfg = TrajectoryConfig(region=region, session=None, trial_averaged=True, peak_align=False,
                           n_components=N_COMPONENTS, bin_width=BIN_WIDTH,
                           min_epoch_duration=MIN_EPOCH_DURATION, analysis=ANALYSIS)
    cfg.validate()
    return cfg


def _signature(cfg):
    d = dict(data_path=str(cfg.data_path), region=cfg.region, analysis=ANALYSIS,
             n_components=N_COMPONENTS, bin_width=BIN_WIDTH,
             min_epoch_duration=MIN_EPOCH_DURATION, min_reps=MIN_REPS_PER_COND,
             mean_center=MEAN_CENTER, soft_normalize=SOFT_NORMALIZE,
             softnorm_const=SOFTNORM_CONST, smoothing_sigma=cfg.smoothing_sigma)
    return json.dumps(d, sort_keys=True)


def compute_region(region):
    from data_loading import load_and_filter
    from binning_by_condition import build_matrix_by_condition
    from analyses.population_analysis.state_space.preprocessing import preprocess
    from pca_runner import run_pca
    from plotting import compute_trajectories
    from run_trajectory_by_condition import build_condition_map

    cfg = _make_cfg(region)
    df = load_and_filter(cfg)
    info_df = pd.read_csv(MONKEY_INFO_PATH)
    condition_map, exclude_groups = build_condition_map(ANALYSIS, info_df)
    if exclude_groups:
        df = df[~df['MonkeyGroup'].isin(exclude_groups)]
    n_sessions_total = int(df['session'].nunique())

    pca_matrix, row_meta_df, info = build_matrix_by_condition(
        df, cfg, condition_map, group_map=None, min_reps=MIN_REPS_PER_COND)
    pca_matrix = preprocess(pca_matrix, info, cfg, softnorm_const=SOFTNORM_CONST,
                            soft_normalize=SOFT_NORMALIZE, mean_center=MEAN_CENTER)
    pca_result = run_pca(pca_matrix, info, cfg)
    _, group_trajs, _ = compute_trajectories(pca_result, row_meta_df, info, cfg)

    kept = sorted({nid.split('__')[0] for nid in info['neuron_ids']})
    sub = df[df['session'].isin(kept) & df['MonkeyName'].astype(str).isin(condition_map)].copy()
    sub['condition'] = sub['MonkeyName'].astype(str).map(condition_map)
    trial_counts = sub.groupby('condition').apply(
        lambda x: x[['session', 'TaskField']].drop_duplicates().shape[0]).to_dict()
    id_counts = sub.groupby('condition')['MonkeyName'].nunique().to_dict()

    groups = list(group_trajs.keys())
    return dict(
        groups=groups,
        trajs=np.stack([group_trajs[g] for g in groups]),          # (n_groups, n_bins, n_comp)
        var=np.asarray(pca_result['var']),
        time_s=np.arange(info['n_bins']) * BIN_WIDTH,               # bin start times
        n_neurons=len(info['neuron_ids']),
        n_sessions_kept=len(kept), n_sessions_total=n_sessions_total,
        trial_counts=[int(trial_counts.get(g, 0)) for g in groups],
        id_counts=[int(id_counts.get(g, 0)) for g in groups],
        smoothing_sigma_bins=float(cfg.smoothing_sigma),
    )


def load_or_compute(region):
    cfg = _make_cfg(region)
    sig = _signature(cfg)
    cache = os.path.join(OUTPUT_DIR, f"traj_{region}_{ANALYSIS}_{WIN_TAG}.npz")
    if not RECOMPUTE and os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if str(z['signature']) == sig:
            print(f"[{region}] Using cached trajectories: {cache}")
            return {k: (z[k].tolist() if k in ('groups', 'trial_counts', 'id_counts') else
                        z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files if k != 'signature'}
        print(f"[{region}] Cache settings differ -> recomputing")
    print(f"\n[{region}] Computing trajectories from spike data ...")
    out = compute_region(region)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.savez(cache, signature=sig, **{k: (np.array(v) if isinstance(v, list) else v)
                                      for k, v in out.items()})
    print(f"[{region}] Saved cache: {cache}")
    return out


# ──────────────────────────────────────────────────────────
# Printout
# ──────────────────────────────────────────────────────────
def print_report(region, d):
    print(f"\n{'=' * 64}\n{region}  |  analysis={ANALYSIS}  window {WIN_TAG}\n{'=' * 64}")
    print(f"Sessions kept: {d['n_sessions_kept']} / {d['n_sessions_total']}   Neurons: {d['n_neurons']}")
    print("Variance explained: " + ", ".join(f"PC{i + 1}={v:.1%}" for i, v in enumerate(d['var'])))
    print(f"PC1+PC2 = {d['var'][:2].sum():.1%} of variance (data after soft-norm + mean-centring)")
    print(f"Time bins: {len(d['time_s'])} x {BIN_WIDTH * 1000:.0f} ms; smoothing sigma = "
          f"{d['smoothing_sigma_bins']:g} bins ({d['smoothing_sigma_bins'] * BIN_WIDTH * 1000:.0f} ms)")
    print(f"  {'group':<16s}{'label':<14s}{'identities':>11s}{'trials':>8s}"
          f"{'mean |PC1-2|':>14s}{'mean |PC1-6|':>14s}")
    for i, g in enumerate(d['groups']):
        tr = d['trajs'][i]
        r2 = np.linalg.norm(tr[:, :2], axis=1).mean()
        r6 = np.linalg.norm(tr, axis=1).mean()
        print(f"  {g:<16s}{LABEL_OF_GROUP.get(g, g):<14s}{d['id_counts'][i]:>11d}"
              f"{d['trial_counts'][i]:>8d}{r2:>14.3f}{r6:>14.3f}")
    print("  (|PC|: mean distance from the across-group mean over time; descriptive only)")
    # Rotation/sign-invariant summary: does not depend on how PCA orients the axes,
    # so it can be compared across spike sorts. Mean over time of the Euclidean distance
    # between two group trajectories in PC1-6; 'rel' = divided by the largest pair.
    labs = [LABEL_OF_GROUP.get(g, g) for g in d['groups']]
    T = np.asarray(d['trajs'])
    D = np.array([[np.linalg.norm(T[i] - T[j], axis=1).mean() for j in range(len(T))]
                  for i in range(len(T))])
    dmax = D.max()
    print("  Between-group distance, PC1-6, mean over time (abs | rel to largest pair):")
    print("    " + " " * 14 + "".join(f"{l:>16s}" for l in labs))
    for i, l in enumerate(labs):
        print(f"    {l:<14s}" + "".join(f"{D[i, j]:>8.3f} | {D[i, j] / dmax:4.2f}" if i != j
                                         else f"{'-':>16s}" for j in range(len(labs))))
    print("  Start / end position in PC1-PC2 (compare with older figures):")
    for i, g in enumerate(d['groups']):
        tr = d['trajs'][i]
        print(f"    {g:<16s} start=({tr[0, 0]:+.3f}, {tr[0, 1]:+.3f})   end=({tr[-1, 0]:+.3f}, {tr[-1, 1]:+.3f})")


def save_check_figure(region, d):
    """Same drawing as plotting.plot_group_mean_2d_mpl (no plt.show), for comparison only."""
    fig, ax = plt.subplots(figsize=(9, 7))
    for i, g in enumerate(d['groups']):
        tr = d['trajs'][i]
        c = ORIGINAL_GROUP_COLORS.get(g, 'gray')
        ax.plot(tr[:, 0], tr[:, 1], color=c, linewidth=2.5, label=str(g))
        ax.scatter(tr[0, 0], tr[0, 1], color=c, s=100, marker='o', edgecolors='black')
        ax.scatter(tr[-1, 0], tr[-1, 1], color=c, s=100, marker='s', edgecolors='black')
    ax.set_xlabel(f"PC1 ({d['var'][0]:.1%})")
    ax.set_ylabel(f"PC2 ({d['var'][1]:.1%})")
    ax.set_title(f"CHECK (original style) [{region}]  {d['n_neurons']} neurons, "
                 f"{d['n_sessions_kept']} sessions")
    ax.legend()
    fig.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"check_original_style_{region}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved check figure: {path}")


# ──────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────
def _setup_style():
    preferred = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in preferred if f in available), 'sans-serif')
    matplotlib.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': [family],
        'font.size': FONT_SIZE, 'axes.titlesize': TITLE_SIZE, 'axes.labelsize': FONT_SIZE,
        'xtick.labelsize': FONT_SIZE, 'ytick.labelsize': FONT_SIZE,
        'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.major.size': 2, 'ytick.major.size': 2,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    })
    return family


def draw_panel(ax, d, title, letter):
    time_s = np.asarray(d['time_s'])
    tick_idx = [int(np.argmin(np.abs(time_s - t))) for t in TIME_TICKS_S]
    by_label = {LABEL_OF_GROUP.get(g, g): i for i, g in enumerate(d['groups'])}

    for lab in LABEL_ORDER:
        if lab not in by_label:
            continue
        tr = d['trajs'][by_label[lab]]
        c = LABEL_COLORS[lab]
        ax.plot(tr[:, 0], tr[:, 1], color=c, lw=LINE_WIDTH, solid_capstyle='round', zorder=2)
        ax.scatter(tr[tick_idx, 0], tr[tick_idx, 1], s=7, color=c, edgecolor='k',
                   linewidth=0.3, zorder=3)
        ax.scatter(tr[0, 0], tr[0, 1], s=22, marker='o', color=c, edgecolor='k',
                   linewidth=0.5, zorder=4)
        ax.scatter(tr[-1, 0], tr[-1, 1], s=22, marker='s', color=c, edgecolor='k',
                   linewidth=0.5, zorder=4)

    var = d['var']
    if SHOW_VARIANCE_IN_AXIS_LABELS:
        ax.set_xlabel(f"PC1 ({var[0]:.1%} var.)")
        ax.set_ylabel(f"PC2 ({var[1]:.1%} var.)")
    else:
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
    ax.set_aspect('equal', adjustable='datalim')
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_title(f"{title}\n{d['n_neurons']} neurons, {d['n_sessions_kept']} sessions",
                 fontsize=TITLE_SIZE, pad=4)
    ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=PANEL_LETTER_SIZE,
            fontweight='bold', ha='left', va='bottom')
    return tick_idx


def make_figure(results):
    family = _setup_style()
    mm = 1 / 25.4
    fig, axes = plt.subplots(1, len(results), figsize=(FIG_WIDTH_MM * mm, FIG_HEIGHT_MM * mm))
    axes = np.atleast_1d(axes)
    for ax, (region, d), letter in zip(axes, results.items(), 'abcdefgh'):
        draw_panel(ax, d, REGION_TITLES.get(region, region), letter)

    handles = [Line2D([0], [0], color=LABEL_COLORS[l], lw=LINE_WIDTH * 1.4, label=l)
               for l in LABEL_ORDER]
    t_str = ', '.join(f"{t:g}" for t in TIME_TICKS_S)
    handles += [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#bdbdbd', markeredgecolor='k',
               markeredgewidth=0.5, markersize=4.5, label='Start (0 s)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#bdbdbd', markeredgecolor='k',
               markeredgewidth=0.3, markersize=2.6, label=f'{t_str} s'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='#bdbdbd', markeredgecolor='k',
               markeredgewidth=0.5, markersize=4.5, label=f'End ({MIN_EPOCH_DURATION:g} s)'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False,
               fontsize=FONT_SIZE, bbox_to_anchor=(0.5, 0.0), handlelength=1.6,
               columnspacing=1.4)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.20, top=0.88, wspace=0.30)
    return fig, family


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"matplotlib {matplotlib.__version__} | numpy {np.__version__} | pandas {pd.__version__}")
    print(f"Settings: analysis={ANALYSIS} n_components={N_COMPONENTS} bin={BIN_WIDTH * 1000:.0f}ms "
          f"window={WIN_TAG} min_reps/cond/session={MIN_REPS_PER_COND} mean_center={MEAN_CENTER} "
          f"soft_normalize={SOFT_NORMALIZE} (const {SOFTNORM_CONST} Hz)")
    print(f"Labels: {LABEL_OF_GROUP}")

    results = {r: load_or_compute(r) for r in REGIONS}
    for r, d in results.items():
        print_report(r, d)
    print(f"\nData path: {_make_cfg(REGIONS[0]).data_path}")

    if SAVE_CHECK_FIGURES:       # drawn before publication styling changes rcParams
        print()
        for r, d in results.items():
            save_check_figure(r, d)

    fig, family = make_figure(results)
    base = os.path.join(OUTPUT_DIR, f"trajectories_{'_'.join(REGIONS)}_{ANALYSIS}_{WIN_TAG}")
    fig.savefig(base + '.pdf')
    fig.savefig(base + '.png', dpi=PNG_DPI)
    print(f"\nFont used: {family}")
    print(f"Saved: {base}.pdf")
    print(f"Saved: {base}.png")
    plt.show()


if __name__ == '__main__':
    main()
