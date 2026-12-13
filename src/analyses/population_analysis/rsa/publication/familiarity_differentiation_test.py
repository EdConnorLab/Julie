# familiarity_differentiation_test.py
"""
Hypothesis
----------
ER differentiates individuals the subject has no personal relationship with
(Unfamiliar), while AMG differentiates individuals the subject has direct social
experience with (Home).

Operationalisation
------------------
"Differentiates individuals within a category" = mean pairwise neural
dissimilarity (1 - r, off-diagonal) among identities of that category.

  D = mean(Unfamiliar-Unfamiliar pairs) - mean(Home-Home pairs)
      D > 0 : Unfamiliar individuals are more distinct from each other than Home
      D < 0 : Home individuals are more distinct from each other

Predictions:  D_ER > 0,  D_AMG < 0,  and the interaction D_ER - D_AMG > 0.
The interaction is computed on rank-transformed RDMs (off-diagonal values
ranked within region) because 1 - r magnitudes are not comparable across
regions (different neuron counts / noise).

Null and test
-------------
Identity is the unit. Under H0 the group labels are exchangeable across
identities: shuffle group labels across the 33 identities (group sizes fixed),
map groups -> familiarity, recompute the statistic. The SAME shuffle is applied
to ER and AMG (same identities, possibly the same trials). Two-sided p.
Primary family = {D_ER, D_AMG, interaction}; Holm-adjusted p also printed.

Secondary (sensitivity)
-----------------------
D_same: Unfamiliar pairs restricted to same-group pairs (within Instigators +
within Stranger Things), so both sides of the contrast are within-group pairs
like Home-Home.  Leave-one-identity-out: does any single monkey drive the result?

Input: the cached RDMs from plot_publication_rdm.py (identical matrices to the
figure). Output: printout + two diagnostic figures in output/familiarity_test/.

Run from src/:
  python -m analyses.population_analysis.rsa.publication.familiarity_differentiation_test
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import rankdata

from analyses.population_analysis.rsa.publication import plot_publication_rdm as P

N_PERM = 10000
N_PERM_LOO = 2000          # per left-out identity
SEED = 42
OUT_DIR = os.path.join(P.OUTPUT_DIR, 'familiarity_test')

GROUPS = P.GROUP_ORDER                                   # group code = index here
CAT_OF_GROUP = np.array([P.FAMILIARITY_ORDER.index(P.FAMILIARITY_OF_GROUP[g]) for g in GROUPS])
HOME, NEIGHBOR, UNFAM = (P.FAMILIARITY_ORDER.index(c) for c in ('Home', 'Neighbor', 'Unfamiliar'))

STATS = ['D_ER', 'D_AMG', 'Interaction']                 # primary
STATS_SAME = ['D_same_ER', 'D_same_AMG', 'Interaction_same']
EXPECTED_SIGN = {'D_ER': +1, 'D_AMG': -1, 'Interaction': +1,
                 'D_same_ER': +1, 'D_same_AMG': -1, 'Interaction_same': +1}


# ──────────────────────────────────────────────────────────
# Core statistics (vectorised over permutations)
# ──────────────────────────────────────────────────────────
def upper(rdm):
    iu = np.triu_indices(rdm.shape[0], 1)
    return rdm[iu], iu


def rank_upper(v):
    return rankdata(v) / len(v)


def contrasts(v, G, iu):
    """
    v  : (P,) off-diagonal values
    G  : (N, n) group codes per identity, one row per labelling
    Returns D_all (N,), D_same (N,)
    """
    ga, gb = G[:, iu[0]], G[:, iu[1]]
    ca, cb = CAT_OF_GROUP[ga], CAT_OF_GROUP[gb]
    hh = (ca == HOME) & (cb == HOME)
    uu = (ca == UNFAM) & (cb == UNFAM)
    uu_same = uu & (ga == gb)
    m = lambda mask: (mask * v).sum(1) / mask.sum(1)
    return m(uu) - m(hh), m(uu_same) - m(hh)


def all_stats(rdms, G):
    """rdms: dict region -> RDM (same identity order). Returns dict stat -> (N,) array."""
    out = {}
    d_rank = {}
    for r in ('ER', 'AMG'):
        v, iu = upper(rdms[r])
        out[f'D_{r}'], out[f'D_same_{r}'] = contrasts(v, G, iu)
        d_rank[r] = contrasts(rank_upper(v), G, iu)
    out['Interaction'] = d_rank['ER'][0] - d_rank['AMG'][0]
    out['Interaction_same'] = d_rank['ER'][1] - d_rank['AMG'][1]
    return out


def permutation_test(rdms, g_obs, n_perm, seed):
    rng = np.random.default_rng(seed)
    obs = {k: float(v[0]) for k, v in all_stats(rdms, g_obs[None, :]).items()}
    G = np.stack([g_obs[rng.permutation(len(g_obs))] for _ in range(n_perm)])
    null = all_stats(rdms, G)
    pvals = {k: (1 + np.sum(np.abs(null[k]) >= abs(obs[k]))) / (n_perm + 1) for k in obs}
    return obs, null, pvals


def holm(pdict):
    keys = sorted(pdict, key=pdict.get)
    m, out, running = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pdict[k]))
        out[k] = running
    return out


# ──────────────────────────────────────────────────────────
# Printing helpers
# ──────────────────────────────────────────────────────────
def block_table(region, rdm, groups):
    v, iu = upper(rdm)
    ga, gb = groups[iu[0]], groups[iu[1]]
    ca, cb = CAT_OF_GROUP[ga], CAT_OF_GROUP[gb]
    inst, st = GROUPS.index('Instigators'), GROUPS.index('Stranger Things')
    rows = [
        ('Home-Home',                (ca == HOME) & (cb == HOME)),
        ('Neighbor-Neighbor',        (ca == NEIGHBOR) & (cb == NEIGHBOR)),
        ('Unfamiliar-Unfamiliar',    (ca == UNFAM) & (cb == UNFAM)),
        ('  Instigators-Instigators', (ga == inst) & (gb == inst)),
        ('  StrangerTh-StrangerTh',   (ga == st) & (gb == st)),
        ('  Instigators x StrangerTh', ((ga == inst) & (gb == st)) | ((ga == st) & (gb == inst))),
    ]
    print(f"\n  {region} within-block 1-r (raw):")
    for name, mask in rows:
        x = v[mask]
        print(f"    {name:<28s} mean={x.mean():.4f}  SD={x.std(ddof=1):.4f}  n_pairs={x.size}")


def identity_table(ids, cats, rdms):
    print("\nPer-identity mean 1-r to all other identities (z = across the 33 identities, within region):")
    print(f"  {'#':>3s}  {'identity':<8s} {'category':<11s}" +
          "".join(f"{r + ' mean':>11s}{r + ' z':>8s}" for r in ('ER', 'AMG')))
    zs = {}
    for r in ('ER', 'AMG'):
        rdm = rdms[r]
        n = rdm.shape[0]
        row_mean = (rdm.sum(1) - np.diag(rdm)) / (n - 1)
        zs[r] = (row_mean, (row_mean - row_mean.mean()) / row_mean.std(ddof=1))
    for i, (m, c) in enumerate(zip(ids, cats)):
        line = f"  {i + 1:>3d}  {m:<8s} {c:<11s}"
        for r in ('ER', 'AMG'):
            line += f"{zs[r][0][i]:>11.4f}{zs[r][1][i]:>8.2f}"
        print(line)
    return zs


# ──────────────────────────────────────────────────────────
# Figures (diagnostic; separate from the RDM figure)
# ──────────────────────────────────────────────────────────
def plot_nulls(obs, null, pvals, keys, fname, title):
    mm = 1 / 25.4
    fig, axes = plt.subplots(1, len(keys), figsize=(P.FIG_WIDTH_MM * mm, 55 * mm))
    labels = {
        'D_ER': 'ER:  UU − HH  (1 − r)', 'D_AMG': 'AMG:  UU − HH  (1 − r)',
        'Interaction': 'ER − AMG  (Δ mean rank, 0–1 scale)',
        'D_same_ER': 'ER:  UU(same group) − HH', 'D_same_AMG': 'AMG:  UU(same group) − HH',
        'Interaction_same': 'ER − AMG, same-group UU (Δ rank)',
    }
    for ax, k in zip(axes, keys):
        ax.hist(null[k], bins=60, color='#bdbdbd', edgecolor='none')
        ax.axvline(0, color='#636363', lw=0.5, ls=':')
        ax.axvline(obs[k], color='#d7301f', lw=1.2)
        ax.set_xlabel(labels[k])
        ax.set_ylabel('Permutations' if ax is axes[0] else '')
        ax.set_title(f"obs = {obs[k]:+.4f}\np = {pvals[k]:.4f}", fontsize=P.FONT_SIZE)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    fig.suptitle(title, fontsize=P.TITLE_SIZE)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, fname + '.pdf'))
    fig.savefig(os.path.join(OUT_DIR, fname + '.png'), dpi=P.PNG_DPI)
    return fig


def plot_loo(obs, loo_vals, loo_cats, null, fname):
    mm = 1 / 25.4
    fig, axes = plt.subplots(1, len(STATS), figsize=(P.FIG_WIDTH_MM * mm, 55 * mm))
    colors = {'Home': '#252525', 'Neighbor': '#737373', 'Unfamiliar': '#bdbdbd'}
    rng = np.random.default_rng(0)
    for ax, k in zip(axes, STATS):
        lo, hi = np.percentile(null[k], [2.5, 97.5])
        ax.axvspan(lo, hi, color='#f0f0f0', zorder=0, label='null 95%')
        ax.axvline(0, color='#636363', lw=0.5, ls=':')
        ax.axvline(obs[k], color='#d7301f', lw=1.2, label='all identities')
        y = rng.uniform(-0.3, 0.3, len(loo_vals[k]))
        for c in P.FAMILIARITY_ORDER:
            idx = [i for i, cc in enumerate(loo_cats) if cc == c]
            ax.scatter(np.array(loo_vals[k])[idx], y[idx], s=8, color=colors[c],
                       edgecolor='k', linewidth=0.3, label=f'drop {c}', zorder=3)
        ax.set_yticks([])
        ax.set_ylim(-0.6, 0.6)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.set_xlabel(k)
        for s in ('top', 'right', 'left'):
            ax.spines[s].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle('Leave-one-identity-out (each dot = statistic with one identity removed)',
                 fontsize=P.TITLE_SIZE)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles, labels, fontsize=P.FONT_SIZE - 1, frameon=False,
               loc='lower center', ncol=len(labels), bbox_to_anchor=(0.5, 0.0))
    fig.savefig(os.path.join(OUT_DIR, fname + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(OUT_DIR, fname + '.png'), dpi=P.PNG_DPI, bbox_inches='tight')
    return fig


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    P._setup_style()
    _, sorted_data = P.prepare_panels(write_csv=False)
    if not P.check_same_order(sorted_data):
        raise RuntimeError("ER and AMG do not share identical identities/order; test requires it.")

    _, ids, groups_s, cats_s, _ = sorted_data['ER']
    rdms = {r: sorted_data[r][4] for r in ('ER', 'AMG')}
    g_obs = np.array([GROUPS.index(g) for g in groups_s])
    print(f"\nIdentities: {len(ids)}  " + "  ".join(
        f"{g}={int((g_obs == i).sum())}" for i, g in enumerate(GROUPS)))
    print(f"Permutations: {N_PERM} (seed {SEED}); labels shuffled across identities, group sizes fixed; "
          f"same shuffle for ER and AMG; two-sided p")

    for r in ('ER', 'AMG'):
        block_table(r, rdms[r], g_obs)

    obs, null, pvals = permutation_test(rdms, g_obs, N_PERM, SEED)

    def report(keys, title):
        p_holm = holm({k: pvals[k] for k in keys})
        print(f"\n{title}")
        print(f"  {'stat':<18s}{'observed':>10s}{'null mean':>11s}{'null SD':>9s}"
              f"{'null 2.5%':>11s}{'null 97.5%':>11s}{'p':>9s}{'p_Holm':>9s}  direction as predicted?")
        for k in keys:
            lo, hi = np.percentile(null[k], [2.5, 97.5])
            ok = np.sign(obs[k]) == EXPECTED_SIGN[k]
            print(f"  {k:<18s}{obs[k]:>+10.4f}{null[k].mean():>+11.4f}{null[k].std():>9.4f}"
                  f"{lo:>+11.4f}{hi:>+11.4f}{pvals[k]:>9.4f}{p_holm[k]:>9.4f}  {'yes' if ok else 'NO'}")

    report(STATS, "PRIMARY (all Unfamiliar pairs)")
    report(STATS_SAME, "SECONDARY (Unfamiliar restricted to same-group pairs)")

    # Leave-one-identity-out
    print(f"\nLEAVE-ONE-IDENTITY-OUT (primary stats; {N_PERM_LOO} permutations each)")
    print(f"  {'dropped':<8s} {'category':<11s}" + "".join(f"{k:>14s}{'p':>8s}" for k in STATS))
    loo_vals = {k: [] for k in STATS}
    for i in range(len(ids)):
        keep = np.array([j for j in range(len(ids)) if j != i])
        sub = {r: rdms[r][np.ix_(keep, keep)] for r in rdms}
        o, _, p = permutation_test(sub, g_obs[keep], N_PERM_LOO, SEED + i + 1)
        line = f"  {ids[i]:<8s} {cats_s[i]:<11s}"
        for k in STATS:
            loo_vals[k].append(o[k])
            line += f"{o[k]:>+14.4f}{p[k]:>8.4f}"
        print(line)
    for k in STATS:
        vals = np.array(loo_vals[k])
        flips = int(np.sum(np.sign(vals) != np.sign(obs[k])))
        i_max = int(np.argmax(np.abs(vals - obs[k])))
        print(f"  {k:<12s} range [{vals.min():+.4f}, {vals.max():+.4f}]  sign flips: {flips}/{len(vals)}  "
              f"largest change when dropping {ids[i_max]} ({cats_s[i_max]}): {vals[i_max]:+.4f}")

    identity_table(ids, cats_s, rdms)

    plot_nulls(obs, null, pvals, STATS, 'permutation_primary', 'Within-category differentiation: UU − HH')
    plot_nulls(obs, null, pvals, STATS_SAME, 'permutation_same_group', 'Same-group Unfamiliar pairs only')
    plot_loo(obs, loo_vals, cats_s, null, 'leave_one_out')
    print(f"\nFigures saved in: {OUT_DIR}")
    plt.show()


if __name__ == '__main__':
    main()
