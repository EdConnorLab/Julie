# preview_colormaps.py
"""
Render the ER/AMG RDM figure in several colormaps on ONE sheet, to choose
HEATMAP_CMAP in plot_publication_rdm.py. Uses the cached RDMs (.npz) written
by plot_publication_rdm.py, so it is fast after the first run.

Run from src/:
  python -m analyses.population_analysis.rsa.publication.preview_colormaps
Optional: pass colormap names to override the default list, e.g.
  python -m analyses.population_analysis.rsa.publication.preview_colormaps YlOrRd cividis
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

from analyses.population_analysis.rsa.publication import plot_publication_rdm as P

# All built into matplotlib; ends are distinguishable from a black diagonal.
DEFAULT_CMAPS = [
    'viridis',    # current
    'cividis',    # colour-vision-deficiency optimised, blue -> yellow
    'plasma',     # blue-purple -> yellow
    'YlOrRd',     # light yellow (similar) -> dark red (dissimilar)
    'OrRd',       # light -> dark orange-red
    'YlGnBu',     # light yellow -> dark blue
    'Blues',      # single hue, light -> dark blue
    'RdYlBu_r',   # original pipeline map (diverging) for reference
]


def main():
    cmaps = sys.argv[1:] or DEFAULT_CMAPS
    P._setup_style()
    panels, sorted_data = P.prepare_panels(write_csv=False)
    P.check_same_order(sorted_data)

    n_reg = len(panels)
    per_row = 2                                   # colormaps per row
    n_rows = int(np.ceil(len(cmaps) / per_row))
    mm = 1 / 25.4
    fig, axes = plt.subplots(n_rows, per_row * n_reg,
                             figsize=(per_row * P.FIG_WIDTH_MM * mm,
                                      n_rows * P.FIG_HEIGHT_MM * mm),
                             squeeze=False)
    for k, cmap in enumerate(cmaps):
        r, c0 = divmod(k, per_row)
        for j, p in enumerate(panels):
            P.draw_rdm_panel(fig, axes[r, c0 * n_reg + j], p['rdm_s'], p['cats_s'],
                             title=cmap, subtitle=p['title'], panel_letter='',
                             cmap_name=cmap)
    for k in range(len(cmaps), n_rows * per_row):          # hide unused slots
        r, c0 = divmod(k, per_row)
        for j in range(n_reg):
            axes[r, c0 * n_reg + j].set_visible(False)

    fig.subplots_adjust(left=0.06, right=0.96, bottom=0.05, top=0.95,
                        wspace=0.65, hspace=0.45)
    os.makedirs(P.OUTPUT_DIR, exist_ok=True)
    out = os.path.join(P.OUTPUT_DIR, f"colormap_options_{P.WIN_TAG}.png")
    fig.savefig(out, dpi=200)
    print(f"Saved: {out}")
    plt.show()


if __name__ == '__main__':
    main()
