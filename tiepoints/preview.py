"""
Created on Thu May 29 2026

@author: Teresa Madrid


Quick visual previews of the L1B (sensor geometry) and L1C (UTM) images.

Reads the GeoTIFFs at a reduced resolution (GDAL decimates on read, so it
stays light on memory), applies a percentile stretch and writes PNGs that
can be opened directly in the IDE.  Set RGB = True for a 3-band colour
composite, or False for a single-band grey preview of the matching band.
"""

###############################################################################################################################
# IMPORTS
###############################################################################################################################

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from osgeo import gdal
gdal.UseExceptions()

###############################################################################################################################
# SETTINGS
###############################################################################################################################

LOCATION = 'Rome'               # 'Osaka' or 'Rome'
RGB = True                      # True: colour composite from RGB_BANDS; False: grey of GREY_BAND
RGB_BANDS = (1, 2, 3)           # 1-based bands mapped to (R, G, B)
GREY_BAND = 1                   # 1-based band for the grey preview (the matching band)
MAX_DIM = 1400                  # Longest side of each preview in pixels

DATA_ROOT = Path.home() / 'Data' / LOCATION
OUTPUT_ROOT = Path(__file__).parent.parent / 'output' / LOCATION

L1B_PATH = str(DATA_ROOT / f'{LOCATION}_L1B.tif')
L1C_PATH = str(DATA_ROOT / f'{LOCATION}_L1C.tif')


###############################################################################################################################
# SUPPORTING FUNCTIONS
###############################################################################################################################

def read_preview(path, bands, max_dim):
    """Read the given 1-based bands at reduced resolution -> (H, W, n) float32."""
    ds = gdal.Open(path)
    if ds is None:
        raise FileNotFoundError(f'Could not open {path}')
    scale = max(1.0, max(ds.RasterXSize, ds.RasterYSize) / max_dim)
    out_w = int(round(ds.RasterXSize / scale))
    out_h = int(round(ds.RasterYSize / scale))
    layers = []
    for b in bands:
        arr = ds.GetRasterBand(b).ReadAsArray(buf_xsize=out_w, buf_ysize=out_h)
        layers.append(arr.astype(np.float32))
    ds = None
    return np.dstack(layers)


def stretch(img, lo_pct=2, hi_pct=98):
    """Per-band percentile stretch to [0, 1], ignoring zero (nodata) pixels."""
    out = np.zeros_like(img, dtype=np.float32)
    for i in range(img.shape[2]):
        band = img[:, :, i]
        valid = band[band > 0]
        if valid.size == 0:
            continue
        lo, hi = np.percentile(valid, [lo_pct, hi_pct])
        if hi <= lo:
            hi = lo + 1
        out[:, :, i] = np.clip((band - lo) / (hi - lo), 0, 1)
    return out


###############################################################################################################################
# MAIN
###############################################################################################################################

if __name__ == '__main__':
    bands = RGB_BANDS if RGB else (GREY_BAND,)
    cmap = None if RGB else 'gray'
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    l1b = stretch(read_preview(L1B_PATH, bands, MAX_DIM))
    l1c = stretch(read_preview(L1C_PATH, bands, MAX_DIM))
    if not RGB:
        l1b = l1b[:, :, 0]
        l1c = l1c[:, :, 0]

    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    axes[0].imshow(l1b, cmap=cmap)
    axes[0].set_title(f'{LOCATION} L1B — sensor geometry  {l1b.shape[1]}x{l1b.shape[0]}')
    axes[1].imshow(l1c, cmap=cmap)
    axes[1].set_title(f'{LOCATION} L1C — UTM (orthorectified)  {l1c.shape[1]}x{l1c.shape[0]}')
    for ax in axes:
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')

    out_path = OUTPUT_ROOT / f'{LOCATION}_L1B_vs_L1C_preview.png'
    plt.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f'Saved preview: {out_path}')
