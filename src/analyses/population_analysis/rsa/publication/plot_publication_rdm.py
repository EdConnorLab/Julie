# plot_publication_rdm.py
"""
Publication figure: pseudo-population neural RDMs for ER and AMG, side by side.

- Neural RDM is built with the SAME core functions and filters as
  neural/run_rsa.py (load_and_filter -> filters -> run_rsa_pseudopop),
  so the matrix is identical to the pipeline's.
- Rows/columns are ordered by familiarity gradient: Home > Neighbor > Unfamiliar
  (within a category: by GROUP_ORDER, then by monkey ID).
- No monkey IDs are shown in the figure; axes are labelled by familiarity only.
- Diagonal (self-dissimilarity = 0) is masked (black) so it does not set the colour floor.
  Each panel's colour range = that region's off-diagonal min..max (no clipping).
- Each region has its own colour scale.

Outputs (in ./output next to this file):
  rdm_ER_AMG_<win>.pdf / .png          the figure
  rdm_<region>_<win>.npz               cache of the RDM (reused unless config changes)
  rdm_<region>_<win>_sorted.csv        sorted RDM with monkey IDs (data file, not figure)

Run from the src/ directory (same import convention as run_rsa.py), e.g.
  python -m analyses.population_analysis.rsa.publication.plot_publication_rdm
"""
import os
import json

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import ListedColormap
from matplotlib import font_manager
from mpl_toolkits.axes_grid1 import make_axes_locatable

# ──────────────────────────────────────────────────────────
# Settings
# ──────────────────────────────────────────────────────────
REGIONS = ['ER', 'AMG']
REGION_TITLES = {'ER': 'Entorhinal cortex (ER)', 'AMG': 'Amygdala (AMG)'}
WINDOW = (0.300, 0.500)                 # seconds from stimulus onset

# Must match neural/run_rsa.py (neural pipeline filters)
PIPELINE_KWARGS = dict(
    session=None,                       # pseudo-population
    window=WINDOW,
    min_epoch_duration=1.0,
    min_reps_per_monkey=7,
    neural_metric='correlation',        # 1 - Pearson r
    normalization='soft',               # each neuron / (range across identities + const)
    soft_normalize_const=5.0,           # spikes/s (same as RSAConfig default)
    exclude_groups=[],                  # all groups, incl. Stranger Things
    exclude_identities=[],
    model_factors=[],                   # no model RSA needed for this figure
    partial_out=[],
    n_permutations=0,
    visual_responsiveness_filter=False, # all neurons
    peak_latency_filter=False,
    neuron_id_filter_pkl=None,
    save_plots=False,
)

# Familiarity gradient (relative to the recorded subject)
FAMILIARITY_OF_GROUP = {
    'Zombies':         'Home',
    'Best Frans':      'Neighbor',
    'Instigators':     'Unfamiliar',
    'Stranger Things': 'Unfamiliar',
}
FAMILIARITY_ORDER = ['Home', 'Neighbor', 'Unfamiliar']
GROUP_ORDER = ['Zombies', 'Best Frans', 'Instigators', 'Stranger Things']   # within-category tiebreak
FAMILIARITY_COLORS = {'Home': '#252525', 'Neighbor': '#737373', 'Unfamiliar': '#bdbdbd'}

# Figure
FIG_WIDTH_MM = 180                      # double column
FIG_HEIGHT_MM = 68
HEATMAP_CMAP = 'YlGnBu'                 # light = similar, dark = dissimilar; compare options with preview_colormaps.py
CMAP_RANGE = (0.0, 0.85)                # fraction of the colormap used; drops YlGnBu's near-black end so it
                                        # stays distinct from the black diagonal. (0, 1) = full colormap
DIAGONAL_COLOR = 'black'
SEPARATOR_COLOR = 'black'             # block lines; white is low-contrast on RdYlBu's pale middle
FONT_SIZE = 7
TITLE_SIZE = 8
PANEL_LETTER_SIZE = 10
PNG_DPI = 300

RECOMPUTE = False                       # True = ignore cached .npz and rebuild RDMs

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output')
WIN_TAG = f"{int(WINDOW[0] * 1000)}-{int(WINDOW[1] * 1000)}ms"


# ──────────────────────────────────────────────────────────
# RDM computation (identical path to neural/run_rsa.py)
# ──────────────────────────────────────────────────────────
def _make_cfg(region):
    from analyses.population_analysis.rsa.core.rsa_config import ModelRSAConfig
    cfg = ModelRSAConfig(region=region, **PIPELINE_KWARGS)
    cfg.validate()
    return cfg


def _config_signature(cfg):
    keys = ['data_path', 'region', 'session', 'window', 'min_epoch_duration',
            'min_reps_per_monkey', 'neural_metric', 'normalization',
            'soft_normalize_const', 'exclude_groups', 'exclude_identities',
            'visual_responsiveness_filter', 'peak_latency_filter',
            'neuron_id_filter_pkl']
    return json.dumps({k: getattr(cfg, k, None) for k in keys}, sort_keys=True, default=str)


def compute_region_rdm(region):
    """Run the neural RSA pipeline for one region; return RDM + metadata."""
    from analyses.population_analysis.state_space.data_loading import load_and_filter
    from analyses.population_analysis.rsa.core.visual_responsiveness_filter import filter_visually_responsive
    from analyses.population_analysis.neuron_filters import apply_neuron_filters
    from analyses.population_analysis.rsa.core.rsa_core import run_rsa_pseudopop

    cfg = _make_cfg(region)
    info_df = pd.read_csv(cfg.monkey_info_path)
    df = load_and_filter(cfg)

    if cfg.exclude_groups:
        df = df[~df['MonkeyGroup'].isin(cfg.exclude_groups)].reset_index(drop=True)
    if cfg.exclude_identities:
        df = df[~df['MonkeyName'].isin(cfg.exclude_identities)].reset_index(drop=True)
    df = filter_visually_responsive(df, cfg)
    df = apply_neuron_filters(df, cfg)

    n_sessions_total = int(df['session'].nunique())
    result = run_rsa_pseudopop(df, info_df, cfg)
    kept_sessions = sorted({nid.split('__')[0] for nid in result['neuron_ids']})

    return dict(
        rdm=np.asarray(result['neural_rdm'], dtype=float),
        identities=[str(m) for m in result['identities']],
        n_neurons=int(result['n_neurons']),
        n_sessions_kept=len(kept_sessions),
        n_sessions_total=n_sessions_total,
        signature=_config_signature(cfg),
        monkey_info_path=cfg.monkey_info_path,
    )


def load_or_compute(region):
    cfg = _make_cfg(region)
    sig = _config_signature(cfg)
    cache = os.path.join(OUTPUT_DIR, f"rdm_{region}_{WIN_TAG}.npz")

    if not RECOMPUTE and os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if str(z['signature']) == sig:
            print(f"[{region}] Using cached RDM: {cache}")
            return dict(rdm=z['rdm'], identities=[str(s) for s in z['identities']],
                        n_neurons=int(z['n_neurons']),
                        n_sessions_kept=int(z['n_sessions_kept']),
                        n_sessions_total=int(z['n_sessions_total']),
                        signature=sig, monkey_info_path=cfg.monkey_info_path)
        print(f"[{region}] Cache config differs from current settings -> recomputing")

    print(f"\n[{region}] Computing RDM from spike data ...")
    out = compute_region_rdm(region)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.savez(cache, rdm=out['rdm'], identities=np.array(out['identities']),
             n_neurons=out['n_neurons'], n_sessions_kept=out['n_sessions_kept'],
             n_sessions_total=out['n_sessions_total'], signature=sig)
    print(f"[{region}] Saved cache: {cache}")
    return out


# ──────────────────────────────────────────────────────────
# Labels and ordering
# ──────────────────────────────────────────────────────────
def label_identities(identities, info_df):
    info = info_df.set_index(info_df['Name'].astype(str))
    groups, cats, missing = [], [], []
    for m in identities:
        g = info.loc[m, 'Group Name'] if m in info.index else None
        c = FAMILIARITY_OF_GROUP.get(g)
        if c is None:
            missing.append((m, g))
        groups.append(g)
        cats.append(c)
    if missing:
        raise ValueError(f"No familiarity category for (identity, group): {missing}. "
                         f"Update FAMILIARITY_OF_GROUP.")
    return groups, cats


def familiarity_sort(identities, groups, cats):
    key = lambda i: (FAMILIARITY_ORDER.index(cats[i]),
                     GROUP_ORDER.index(groups[i]) if groups[i] in GROUP_ORDER else 99,
                     identities[i])
    return np.array(sorted(range(len(identities)), key=key))


def category_blocks(cats_sorted):
    """[(category, start_idx, stop_idx_exclusive), ...] in display order."""
    blocks, start = [], 0
    for i in range(1, len(cats_sorted) + 1):
        if i == len(cats_sorted) or cats_sorted[i] != cats_sorted[start]:
            blocks.append((cats_sorted[start], start, i))
            start = i
    return blocks


# ──────────────────────────────────────────────────────────
# Printout (share this)
# ──────────────────────────────────────────────────────────
def print_region_report(region, d, ids_s, groups_s, cats_s, rdm_s, vmin, vmax):
    n = len(ids_s)
    iu = np.triu_indices(n, 1)
    off = rdm_s[iu]
    print(f"\n{'=' * 64}\n{region}  |  window {WIN_TAG}\n{'=' * 64}")
    print(f"Sessions kept: {d['n_sessions_kept']} / {d['n_sessions_total']}")
    print(f"Neurons: {d['n_neurons']}")
    counts = {c: cats_s.count(c) for c in FAMILIARITY_ORDER}
    print(f"Identities: {n}  " + "  ".join(f"{c}={counts[c]}" for c in FAMILIARITY_ORDER))
    print("Display order (top->bottom / left->right):")
    for i, (m, g, c) in enumerate(zip(ids_s, groups_s, cats_s), 1):
        print(f"  {i:>3d}  {c:<11s} {g:<16s} {m}")
    print(f"Off-diagonal 1-r: n_pairs={off.size}  min={off.min():.4f}  "
          f"median={np.median(off):.4f}  max={off.max():.4f}  any_NaN={bool(np.isnan(off).any())}")
    print(f"Colour limits used: [{vmin:.4f}, {vmax:.4f}]")

    # Block means (descriptive only)
    print("Block mean 1-r (mean ± SD, n pairs); within-block excludes diagonal:")
    cats_arr = np.array(cats_s)
    header = f"  {'':<11s}" + "".join(f"{c:>24s}" for c in FAMILIARITY_ORDER)
    print(header)
    for a in FAMILIARITY_ORDER:
        row = f"  {a:<11s}"
        for b in FAMILIARITY_ORDER:
            ia, ib = np.where(cats_arr == a)[0], np.where(cats_arr == b)[0]
            if a == b:
                sub = rdm_s[np.ix_(ia, ia)]
                vals = sub[np.triu_indices(len(ia), 1)]
            else:
                vals = rdm_s[np.ix_(ia, ib)].ravel()
            if vals.size:
                sd = np.std(vals, ddof=1) if vals.size > 1 else np.nan
                cell = f"{np.mean(vals):.4f} ± {sd:.4f} (n={vals.size})"
            else:
                cell = '--'
            row += f"{cell:>24s}"
        print(row)


# ──────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────
def _setup_style():
    preferred = ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in preferred if f in available), 'sans-serif')
    matplotlib.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': [family],
        'font.size': FONT_SIZE,
        'axes.titlesize': TITLE_SIZE,
        'axes.labelsize': FONT_SIZE,
        'xtick.labelsize': FONT_SIZE,
        'ytick.labelsize': FONT_SIZE,
        'axes.linewidth': 0.5,
        'xtick.major.width': 0.5,
        'ytick.major.width': 0.5,
        'xtick.major.size': 2,
        'ytick.major.size': 2,
        'pdf.fonttype': 42,             # editable text in Illustrator
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
    })
    return family


def draw_rdm_panel(fig, ax, rdm_s, cats_s, title, subtitle, panel_letter, cmap_name=None):
    """Heatmap with masked diagonal, familiarity side bars, own colourbar."""
    n = rdm_s.shape[0]
    iu = np.triu_indices(n, 1)
    vmin, vmax = float(np.nanmin(rdm_s[iu])), float(np.nanmax(rdm_s[iu]))

    masked = np.ma.masked_array(rdm_s, mask=np.eye(n, dtype=bool))
    base = plt.get_cmap(cmap_name or HEATMAP_CMAP)
    cmap = ListedColormap(base(np.linspace(CMAP_RANGE[0], CMAP_RANGE[1], 256)),
                          name=f"{base.name}_{CMAP_RANGE[0]:g}-{CMAP_RANGE[1]:g}")
    cmap.set_bad(DIAGONAL_COLOR)

    im = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation='nearest', aspect='equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)

    blocks = category_blocks(cats_s)
    for _, start, _stop in blocks[1:]:
        ax.axhline(start - 0.5, color=SEPARATOR_COLOR, lw=0.8)
        ax.axvline(start - 0.5, color=SEPARATOR_COLOR, lw=0.8)

    # Familiarity bars
    cat_idx = np.array([FAMILIARITY_ORDER.index(c) for c in cats_s])
    bar_cmap = ListedColormap([FAMILIARITY_COLORS[c] for c in FAMILIARITY_ORDER])
    divider = make_axes_locatable(ax)
    ax_left = divider.append_axes('left', size='4%', pad=0.03)
    ax_bot = divider.append_axes('bottom', size='4%', pad=0.03)
    cax = divider.append_axes('right', size='4%', pad=0.10)

    ax_left.imshow(cat_idx[:, None], cmap=bar_cmap, vmin=-0.5, vmax=len(FAMILIARITY_ORDER) - 0.5,
                   aspect='auto', interpolation='nearest')
    ax_bot.imshow(cat_idx[None, :], cmap=bar_cmap, vmin=-0.5, vmax=len(FAMILIARITY_ORDER) - 0.5,
                  aspect='auto', interpolation='nearest')
    for a in (ax_left, ax_bot):
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)

    for cat, start, stop in blocks:
        mid = (start + stop - 1) / 2.0
        ax_left.text(-0.9, mid, cat, ha='right', va='center',
                     transform=ax_left.get_yaxis_transform(), fontsize=FONT_SIZE)
        ax_bot.text(mid, -0.9, cat, ha='center', va='top',
                    transform=ax_bot.get_xaxis_transform(), fontsize=FONT_SIZE)
    # thin separators on the bars too
    for _, start, _stop in blocks[1:]:
        ax_left.axhline(start - 0.5, color='white', lw=0.8)
        ax_bot.axvline(start - 0.5, color='white', lw=0.8)

    cb = fig.colorbar(im, cax=cax)
    cb.set_label('Dissimilarity (1 − Pearson r)', fontsize=FONT_SIZE)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=FONT_SIZE, width=0.5, length=2)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%.2f'))
    cb.ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))

    ax.set_title(f"{title}\n{subtitle}", fontsize=TITLE_SIZE, pad=4)
    ax.text(-0.30, 1.02, panel_letter, transform=ax.transAxes,
            fontsize=PANEL_LETTER_SIZE, fontweight='bold', ha='left', va='bottom')
    return vmin, vmax


def make_figure(panels, cmap_name=None):
    """panels: list of dicts with keys rdm_s, cats_s, title, subtitle."""
    family = _setup_style()
    mm = 1 / 25.4
    fig, axes = plt.subplots(1, len(panels), figsize=(FIG_WIDTH_MM * mm, FIG_HEIGHT_MM * mm))
    axes = np.atleast_1d(axes)
    limits = []
    for ax, p, letter in zip(axes, panels, 'abcdefgh'):
        limits.append(draw_rdm_panel(fig, ax, p['rdm_s'], p['cats_s'],
                                     p['title'], p['subtitle'], letter, cmap_name))
    fig.subplots_adjust(left=0.10, right=0.93, bottom=0.10, top=0.88, wspace=0.55)
    return fig, limits, family


# ──────────────────────────────────────────────────────────
# Data -> sorted panels
# ──────────────────────────────────────────────────────────
def prepare_panels(write_csv=False):
    """Load/compute each region's RDM and sort it Home > Neighbor > Unfamiliar."""
    panels, sorted_data = [], {}
    for region in REGIONS:
        d = load_or_compute(region)
        info_df = pd.read_csv(d['monkey_info_path'])
        groups, cats = label_identities(d['identities'], info_df)
        idx = familiarity_sort(d['identities'], groups, cats)
        ids_s = [d['identities'][i] for i in idx]
        groups_s = [groups[i] for i in idx]
        cats_s = [cats[i] for i in idx]
        rdm_s = d['rdm'][np.ix_(idx, idx)]

        if not np.allclose(rdm_s, rdm_s.T, equal_nan=True):
            print(f"[{region}] WARNING: RDM is not symmetric")
        sorted_data[region] = (d, ids_s, groups_s, cats_s, rdm_s)

        if write_csv:
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            pd.DataFrame(rdm_s, index=ids_s, columns=ids_s).to_csv(
                os.path.join(OUTPUT_DIR, f"rdm_{region}_{WIN_TAG}_sorted.csv"))

        panels.append(dict(
            rdm_s=rdm_s, cats_s=cats_s, title=REGION_TITLES.get(region, region),
            subtitle=f"{d['n_neurons']} neurons, {len(ids_s)} identities"))
    return panels, sorted_data


def check_same_order(sorted_data):
    """True if every region shows the same identities in the same row/column order."""
    orders = {r: sorted_data[r][1] for r in REGIONS}
    ref = orders[REGIONS[0]]
    same = all(o == ref for o in orders.values())
    print(f"\nRow/column order identical across {', '.join(REGIONS)}: {same}")
    if not same:
        for r in REGIONS[1:]:
            a, b = set(ref), set(orders[r])
            print(f"  WARNING: cell (i, j) is NOT the same monkey pair in {REGIONS[0]} and {r}")
            print(f"  Identities only in {REGIONS[0]}: {sorted(a - b) or 'none'}")
            print(f"  Identities only in {r}: {sorted(b - a) or 'none'}")
    return same


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"matplotlib {matplotlib.__version__} | numpy {np.__version__} | pandas {pd.__version__}")
    print(f"Settings: window={WIN_TAG}  " + "  ".join(
        f"{k}={v}" for k, v in PIPELINE_KWARGS.items() if k not in ('window', 'save_plots')))
    print(f"Familiarity map: {FAMILIARITY_OF_GROUP}")
    print(f"Colormap: {HEATMAP_CMAP} (range {CMAP_RANGE})  |  diagonal: {DIAGONAL_COLOR}")

    panels, sorted_data = prepare_panels(write_csv=True)
    fig, limits, family = make_figure(panels)

    for region, (vmin, vmax) in zip(REGIONS, limits):
        d, ids_s, groups_s, cats_s, rdm_s = sorted_data[region]
        print_region_report(region, d, ids_s, groups_s, cats_s, rdm_s, vmin, vmax)

    check_same_order(sorted_data)

    base = os.path.join(OUTPUT_DIR, f"rdm_{'_'.join(REGIONS)}_{WIN_TAG}")
    fig.savefig(base + '.pdf')
    fig.savefig(base + '.png', dpi=PNG_DPI)
    print(f"\nFont used: {family}")
    print(f"Saved: {base}.pdf")
    print(f"Saved: {base}.png")
    plt.show()


if __name__ == '__main__':
    main()
