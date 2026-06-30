"""
Created on Thu May 29 2026

@author: Teresa Madrid


Overlay the matched tie points and their search windows on the L1B preview.

Reads the tie-point table written by tiepoints.py and draws, on a reduced-
resolution L1B background:
  - the RPC-predicted search window of every in-footprint GCP (thin box),
  - the matched tie points, coloured by NCC correlation,
  - the GCPs that fell outside the sensor footprint or below threshold.

Run tiepoints.py first (with the same LOCATION) so the CSV exists.
"""

###############################################################################################################################
# IMPORTS
###############################################################################################################################

import csv

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from osgeo import gdal

# Reuse the benchmark settings and helpers so the overlay stays in sync
from tiepoints import (
    LOCATION, GCP_SIZE, SEARCH_RADIUS, REFERENCE_BAND, CONSTANT_HEIGHT,
    CORRELATION_THRESHOLD, SENSOR_PATH, DEM_PATH, DST_PATH, OUTPUT_ROOT,
)

gdal.UseExceptions()

###############################################################################################################################
# SETTINGS
###############################################################################################################################

MAX_DIM = 1600                  # Longest side of the background preview [px]
SHOW_WINDOWS = True             # Draw the search-window boxes
WINDOW_EVERY = 1                # Draw a window for every Nth in-footprint GCP (1 = all)


###############################################################################################################################
# SUPPORTING FUNCTIONS
###############################################################################################################################

def read_grey_preview(path, band, max_dim):
    """Read one band at reduced resolution; return (img, scale)."""
    ds = gdal.Open(path)
    if ds is None:
        raise FileNotFoundError(f'Could not open {path}')
    scale = max(1.0, max(ds.RasterXSize, ds.RasterYSize) / max_dim)
    out_w = int(round(ds.RasterXSize / scale))
    out_h = int(round(ds.RasterYSize / scale))
    arr = ds.GetRasterBand(band).ReadAsArray(buf_xsize=out_w, buf_ysize=out_h).astype(np.float32)
    ds = None
    valid = arr[arr > 0]
    if valid.size:
        lo, hi = np.percentile(valid, [2, 98])
        if hi <= lo:
            hi = lo + 1
        arr = np.clip((arr - lo) / (hi - lo), 0, 1)
    return arr, scale


def load_tiepoints(csv_path):
    """Read the tie-point CSV into a list of dict rows."""
    with open(csv_path) as f:
        return list(csv.DictReader(f))


###############################################################################################################################
# MAIN
###############################################################################################################################

if __name__ == '__main__':
    if not Path(DST_PATH).exists():
        raise FileNotFoundError(
            f'{DST_PATH} not found — run tiepoints.py first for LOCATION={LOCATION}.'
        )

    img, scale = read_grey_preview(SENSOR_PATH, REFERENCE_BAND, MAX_DIM)
    rows = load_tiepoints(DST_PATH)

    # RPC transformer to recover each GCP's predicted sensor location
    sensor_ds = gdal.Open(SENSOR_PATH)
    nrows, ncols = sensor_ds.RasterYSize, sensor_ds.RasterXSize
    if CONSTANT_HEIGHT is not None:
        opts = ['METHOD=RPC', f'RPC_HEIGHT={CONSTANT_HEIGHT}']
    else:
        opts = ['METHOD=RPC', f'RPC_DEM={DEM_PATH}']
    transformer = gdal.Transformer(sensor_ds, None, opts)

    half = GCP_SIZE // 2
    win_half = half + SEARCH_RADIUS
    win_px = 2 * win_half / scale  # search-window side in preview pixels

    valid_x, valid_y, valid_c = [], [], []
    below_x, below_y = [], []          # in-footprint but corr < threshold
    oob_x, oob_y = [], []              # outside sensor footprint
    win_centers = []

    for i, row in enumerate(rows):
        ok, p = transformer.TransformPoint(1, float(row['lon']), float(row['lat']))
        if not ok:
            continue
        pc, pr = p[0], p[1]
        in_fp = (win_half <= pr < nrows - win_half) and (win_half <= pc < ncols - win_half)

        if int(row['valid']) == 1:
            valid_x.append(float(row['sensor_col']) / scale)
            valid_y.append(float(row['sensor_row']) / scale)
            valid_c.append(float(row['correlation']))
            if in_fp:
                win_centers.append((pc / scale, pr / scale))
        elif in_fp:
            below_x.append(pc / scale)
            below_y.append(pr / scale)
            win_centers.append((pc / scale, pr / scale))
        else:
            oob_x.append(min(max(pc, 0), ncols) / scale)
            oob_y.append(min(max(pr, 0), nrows) / scale)

    fig, ax = plt.subplots(figsize=(14, 14 * img.shape[0] / img.shape[1]))
    ax.imshow(img, cmap='gray', interpolation='nearest')

    if SHOW_WINDOWS:
        for j, (cx, cy) in enumerate(win_centers):
            if j % WINDOW_EVERY != 0:
                continue
            ax.add_patch(Rectangle(
                (cx - win_px / 2, cy - win_px / 2), win_px, win_px,
                fill=False, edgecolor='deepskyblue', linewidth=0.4, alpha=0.5,
            ))

    if below_x:
        ax.scatter(below_x, below_y, marker='x', c='orange', s=20,
                   linewidths=0.8, label=f'below threshold ({len(below_x)})')
    if oob_x:
        ax.scatter(oob_x, oob_y, marker='s', c='red', s=8, alpha=0.5,
                   label=f'window clipped at edge ({len(oob_x)})')
    sc = ax.scatter(valid_x, valid_y, c=valid_c, cmap='RdYlGn',
                    vmin=CORRELATION_THRESHOLD, vmax=1.0,
                    s=22, edgecolors='black', linewidths=0.3,
                    label=f'matched ({len(valid_x)})', zorder=5)
    fig.colorbar(sc, ax=ax, label='NCC correlation', shrink=0.6)

    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.set_xlabel('Column')
    ax.set_ylabel('Row')
    ax.set_title(
        f'{LOCATION} L1B — tie points (band {REFERENCE_BAND}, '
        f'{GCP_SIZE}px chips, ±{SEARCH_RADIUS}px search)\n'
        f'matched {len(valid_x)}  |  below threshold {len(below_x)}  |  '
        f'outside footprint {len(oob_x)}'
    )
    ax.legend(loc='lower right', fontsize=8, framealpha=0.9)

    out_path = OUTPUT_ROOT / f'{LOCATION}_tiepoints_overlay.png'
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f'Saved overlay: {out_path}')
