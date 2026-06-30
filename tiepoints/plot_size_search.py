"""
Created on Thu May 29 2026

@author: Teresa Madrid


Heat-maps of tie-point match rate and accuracy over the chip-size x
search-radius grid produced by sweep_size_search.py.

Reads tiepoints_size_search_stats.csv and renders, per location, the
match rate (higher is better) and the residual RMSE in sensor pixels
(lower is better) as annotated grids.
"""

###############################################################################################################################
# IMPORTS
###############################################################################################################################

import csv

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

###############################################################################################################################
# SETTINGS
###############################################################################################################################

STATS_CSV = Path(__file__).parent.parent / 'output' / 'tiepoints_size_search_stats.csv'
OUT_PNG = Path(__file__).parent.parent / 'output' / 'tiepoints_size_search_heatmap.png'

RMSE_VMAX = 2.0   # cap the RMSE colour scale [px]; outliers still annotated


###############################################################################################################################
# SUPPORTING FUNCTIONS
###############################################################################################################################

def load_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def grid(rows, location, value_key, sizes, radii):
    """Build a (len(sizes), len(radii)) array of value_key for one location."""
    g = np.full((len(sizes), len(radii)), np.nan)
    for r in rows:
        if r['location'] != location:
            continue
        i = sizes.index(int(r['chip_size']))
        j = radii.index(int(r['search_radius']))
        g[i, j] = float(r[value_key])
    return g


def draw(ax, data, sizes, radii, title, cmap, vmin, vmax, fmt):
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
    ax.set_xticks(range(len(radii)), [str(r) for r in radii])
    ax.set_yticks(range(len(sizes)), [str(s) for s in sizes])
    ax.set_xlabel('search radius [px]')
    ax.set_ylabel('chip size [px]')
    ax.set_title(title, fontsize=10)
    for i in range(len(sizes)):
        for j in range(len(radii)):
            v = data[i, j]
            if np.isnan(v):
                continue
            # contrast: white text on the dark end of the scale
            shade = (min(v, vmax) - vmin) / (vmax - vmin) if vmax > vmin else 0.5
            colour = 'white' if shade < 0.35 else 'black'
            ax.text(j, i, fmt.format(v), ha='center', va='center',
                    color=colour, fontsize=9)
    return im


###############################################################################################################################
# MAIN
###############################################################################################################################

if __name__ == '__main__':
    if not STATS_CSV.exists():
        raise FileNotFoundError(f'{STATS_CSV} not found — run sweep_size_search.py first.')

    rows = load_rows(STATS_CSV)
    locations = sorted({r['location'] for r in rows}, reverse=True)  # Rome, Osaka
    sizes = sorted({int(r['chip_size']) for r in rows})
    radii = sorted({int(r['search_radius']) for r in rows})

    nloc = len(locations)
    fig, axes = plt.subplots(2, nloc, figsize=(5.2 * nloc, 9))
    if nloc == 1:
        axes = axes.reshape(2, 1)

    for c, loc in enumerate(locations):
        rate = grid(rows, loc, 'match_rate', sizes, radii)
        rmse = grid(rows, loc, 'resid_rmse_px', sizes, radii)

        im_rate = draw(axes[0, c], rate, sizes, radii,
                       f'{loc} — match rate (higher better)',
                       'RdYlGn', 0.0, 1.0, '{:.2f}')
        fig.colorbar(im_rate, ax=axes[0, c], shrink=0.8, label='valid / extracted')

        im_rmse = draw(axes[1, c], rmse, sizes, radii,
                       f'{loc} — residual RMSE [px] (lower better)',
                       'RdYlGn_r', 0.0, RMSE_VMAX, '{:.2f}')
        fig.colorbar(im_rmse, ax=axes[1, c], shrink=0.8,
                     label=f'sensor px (capped at {RMSE_VMAX:g})')

    fig.suptitle('Tie-point quality vs GCP chip size and search radius  (N_GCPS=200)',
                 fontsize=12, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT_PNG, dpi=140)
    plt.close(fig)
    print(f'Saved heat-map: {OUT_PNG}')
