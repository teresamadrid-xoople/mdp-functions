"""
Created on Thu May 29 2026

@author: Teresa Madrid


Benchmark the tie-point correlation step used for fine geolocation.

The workflow is two-fold:

  1. GCP EXTRACTION (NOT measured)
     Select meaningful feature points on a UTM-projected reference image
     (the *_L1C.tif product from the ortho module) and cut a square snippet
     (the "GCP chip") around each feature.  Because the source is already
     orthorectified to UTM, the chips are reference patches in map geometry,
     each with a known ground coordinate.

  2. TIE-POINT CORRELATION (measured)
     The GCP chips are matched into the raw sensor-geometry L1B image to
     find the row,column pixel where each feature lands.  L1C (north-up UTM)
     and L1B (sensor geometry) differ by the orthorectification warp
     (rotation + scale), which translation-only NCC cannot absorb, so for
     each GCP we:
       a. predict the nominal L1B pixel from the ground coordinate via the
          L1B RPC model (+ DEM),
       b. estimate the local affine between the two geometries from the RPC
          and warp the UTM chip into sensor geometry,
       c. run normalised cross-correlation against the L1B search window and
          refine the peak to sub-pixel.
     The output is the sensor-geometry row,column of the match for every GCP.
     This is the step the benchmark times.

The number of GCPs (N_GCPS) and the size of each GCP chip (GCP_SIZE) are
configurable in the SETTINGS block so the matching workload can be scaled.


Requirements
-----------
- numpy
- opencv-python (cv2)
- gdal (osgeo)
- Inputs in ~/Data/<LOCATION>: <LOCATION>_L1C.tif (UTM reference),
  <LOCATION>_L1B.tif (sensor geometry, with RPCs), <LOCATION>_COP30.tif (DEM)
"""

###############################################################################################################################
# IMPORTS
###############################################################################################################################

import csv
import json
import os
import time
import resource

from pathlib import Path

import numpy as np
import cv2
from osgeo import gdal, osr
gdal.UseExceptions()  # Enables raising exceptions

# RPC fit: ~39 unknowns per image coordinate, so this many well-distributed
# tie points are needed at minimum to solve a full terrain-dependent RPC.
_RPC_MIN_GCPS = 40
# Ridge term stabilising the denominator least-squares (ill-conditioned otherwise).
_RPC_RIDGE = 1e-6

###############################################################################################################################
# SETTINGS
###############################################################################################################################

# Select data location
LOCATION = 'Rome'               # 'Osaka' or 'Rome'

# Tie-point / GCP workload (the two configurable knobs)
N_GCPS = 500                    # Number of GCPs to match
GCP_SIZE = 64                   # GCP chip size in pixels (square)

# Matching parameters
SEARCH_RADIUS = 160             # Half-width of the L1B search window beyond the chip [px]
CORRELATION_THRESHOLD = 0.6     # Minimum peak NCC for a match to be accepted
SUBPIXEL = True                 # Refine the correlation peak to sub-pixel accuracy
REFERENCE_BAND = 1              # 1-based band used for feature detection and matching
MARGIN = 64                     # Minimum distance of a GCP from the L1C edge [px]
CONSTANT_HEIGHT = None          # Fixed terrain height [m]; None -> use the DEM

# Coarse-geolocation (RPC) error model.  The L1C is orthorectified from the
# L1B RPCs, so the RPC-predicted L1B location of each GCP would otherwise be
# exact and the match unrealistically easy (and fast).  Inject a per-GCP random
# error of the given circular error (CE90, metres) to emulate the real coarse-
# geolocation uncertainty the tie-point step has to recover.  Set CE90 = 0 to
# disable (recovering the original error-free behaviour).
CE90 = 50.0                     # Circular error 90% of the coarse geolocation [m]
SEED = 0                        # RNG seed for the injected error (reproducibility)

# Construct paths
DATA_ROOT = Path.home() / 'Data' / LOCATION             # Inputs live in ~/Data
SCRIPT_DIR = Path(__file__).parent.parent               # mdp-functions root
OUTPUT_ROOT = SCRIPT_DIR / 'output' / LOCATION

# UTM-projected reference image (GCP source)
REF_PATH = str(DATA_ROOT / f'{LOCATION}_L1C.tif')
# Raw sensor-geometry image to locate the tie points in (must have RPCs)
SENSOR_PATH = str(DATA_ROOT / f'{LOCATION}_L1B.tif')
# DEM covering the scene (EPSG:4326)
DEM_PATH = str(DATA_ROOT / f'{LOCATION}_COP30.tif')

# Output table of matched sensor-geometry pixel coordinates
DST_PATH = str(OUTPUT_ROOT / f'{LOCATION}_tiepoints.csv')

# Finite-difference step for the local affine estimation [sensor px]
_AFFINE_DELTA = 10.0


###############################################################################################################################
# SUPPORTING FUNCTIONS
###############################################################################################################################

def read_band(input_path, band):
    """
    Read a single band of a GeoTIFF as a 2-D array.

    band is 1-based (GDAL convention).
    """
    ds = gdal.Open(input_path)
    if ds is None:
        raise FileNotFoundError(f'Could not open {input_path}')
    if band < 1 or band > ds.RasterCount:
        raise ValueError(f'Band {band} out of range (1..{ds.RasterCount})')
    arr = ds.GetRasterBand(band).ReadAsArray()
    ds = None
    return arr


def extract_gcps(ref_band, ref_geotransform, utm_to_lonlat, n_gcps, chip_size, margin):
    """
    Extract GCP chips around salient feature points (NOT part of the benchmark).

    Salient points are detected with the Shi-Tomasi corner detector and
    distributed across row bands so the GCPs cover the full image extent
    rather than clustering on textured areas.  A square chip is cut around
    each selected feature, and its UTM and ground (lon/lat) coordinates are
    recorded for the sensor-model prediction in the matching step.

    Parameters
    ----------
    ref_band : np.ndarray, shape (rows, cols)
        Reference band of the UTM-projected image.
    ref_geotransform : tuple
        GDAL geotransform of the reference image (pixel -> UTM).
    utm_to_lonlat : osr.CoordinateTransformation
        Transform from the reference UTM CRS to WGS84 lon/lat.
    n_gcps : int
        Number of GCPs to produce.
    chip_size : int
        Side length of each square chip in pixels.
    margin : int
        Minimum distance of a GCP centre from the image edge in pixels.

    Returns
    -------
    gcps : dict with keys
        ``rows``  — int array (n,)   GCP centre rows in the reference image
        ``cols``  — int array (n,)   GCP centre cols in the reference image
        ``chips`` — array (n, chip_size, chip_size), same dtype as ref_band
        ``lon``   — float64 array (n,)  ground longitude of each GCP centre
        ``lat``   — float64 array (n,)  ground latitude of each GCP centre
    """
    nrows, ncols = ref_band.shape
    half = chip_size // 2
    eff_margin = max(margin, half)

    r_min, r_max = eff_margin, nrows - eff_margin
    c_min, c_max = eff_margin, ncols - eff_margin
    if r_max <= r_min or c_max <= c_min:
        raise ValueError(
            f'Image too small for margin={margin}, chip_size={chip_size}. '
            f'Valid area is empty.'
        )

    # Normalise to 8-bit for OpenCV feature detection
    band_f = ref_band.astype(np.float32)
    lo, hi = np.percentile(band_f[band_f > 0], [1, 99]) if (band_f > 0).any() else (0, 1)
    if hi <= lo:
        hi = lo + 1
    band_u8 = np.clip((band_f - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)

    mask = np.zeros((nrows, ncols), dtype=np.uint8)
    mask[r_min:r_max, c_min:c_max] = 255

    # Detect many more candidates than needed (OpenCV sorts them by quality)
    max_corners = max(n_gcps * 10, 5000)
    corners = cv2.goodFeaturesToTrack(
        band_u8,
        maxCorners=max_corners,
        qualityLevel=0.005,
        minDistance=chip_size // 2,
        mask=mask,
    )
    if corners is None or len(corners) == 0:
        raise RuntimeError(
            'No corner features detected. The image may be too homogeneous.'
        )

    # corners shape: (N, 1, 2) with (x, y) = (col, row)
    corners = corners.reshape(-1, 2)
    cand_cols = corners[:, 0]
    cand_rows = corners[:, 1]
    quality = np.arange(len(cand_rows), dtype=np.float64)[::-1]  # higher = better

    # --- Enforce row-band distribution for uniform coverage --------------
    valid_height = r_max - r_min
    n_bands = max(1, n_gcps // 5)
    band_height = valid_height / n_bands
    target_per_band = int(np.ceil(n_gcps / n_bands))

    selected_rows, selected_cols = [], []
    for i in range(n_bands):
        band_r0 = r_min + i * band_height
        band_r1 = r_min + (i + 1) * band_height
        in_band = (cand_rows >= band_r0) & (cand_rows < band_r1)
        idxs = np.where(in_band)[0]
        if len(idxs) == 0:
            continue
        order = np.argsort(-quality[idxs])
        pick = idxs[order[:target_per_band]]
        selected_rows.append(cand_rows[pick])
        selected_cols.append(cand_cols[pick])

    if not selected_rows:
        raise RuntimeError('No GCPs could be selected after row-band filtering.')

    sel_rows = np.concatenate(selected_rows)
    sel_cols = np.concatenate(selected_cols)
    if len(sel_rows) > n_gcps:
        sel_rows = sel_rows[:n_gcps]
        sel_cols = sel_cols[:n_gcps]

    sel_rows = np.round(sel_rows).astype(int)
    sel_cols = np.round(sel_cols).astype(int)

    # --- Cut chips and record ground coordinates -------------------------
    n = len(sel_rows)
    chips = np.empty((n, chip_size, chip_size), dtype=ref_band.dtype)
    lons = np.empty(n, dtype=np.float64)
    lats = np.empty(n, dtype=np.float64)
    gt = ref_geotransform
    for k in range(n):
        r, c = sel_rows[k], sel_cols[k]
        chips[k] = ref_band[r - half : r + half, c - half : c + half]
        x = gt[0] + c * gt[1] + r * gt[2]
        y = gt[3] + c * gt[4] + r * gt[5]
        lon, lat, _ = utm_to_lonlat.TransformPoint(x, y)
        lons[k] = lon
        lats[k] = lat

    return {
        'rows': sel_rows,
        'cols': sel_cols,
        'chips': chips,
        'lon': lons,
        'lat': lats,
    }


def _subpixel_peak(corr, r, c):
    """Refine a correlation peak to sub-pixel via separable parabolic fit."""
    h, w = corr.shape
    dr = dc = 0.0
    if 0 < r < h - 1:
        denom = corr[r - 1, c] - 2.0 * corr[r, c] + corr[r + 1, c]
        if abs(denom) > 1e-12:
            dr = np.clip((corr[r - 1, c] - corr[r + 1, c]) / (2.0 * denom), -0.5, 0.5)
    if 0 < c < w - 1:
        denom = corr[r, c - 1] - 2.0 * corr[r, c] + corr[r, c + 1]
        if abs(denom) > 1e-12:
            dc = np.clip((corr[r, c - 1] - corr[r, c + 1]) / (2.0 * denom), -0.5, 0.5)
    return float(r + dr), float(c + dc)


def match_gcps(sensor_band, sensor_ds, gcps, ref_invgeotransform, lonlat_to_utm,
               *, dem_path, constant_height, search_radius, correlation_threshold, subpixel,
               ce90, ref_pixel_area, rng):
    """
    Find every UTM GCP chip in the raw sensor-geometry image (BENCHMARKED).

    For each GCP the chip is warped from UTM into the local sensor geometry
    (using the sensor RPC model) and matched with normalised cross-correlation
    inside a search window centred on the RPC-predicted location.  The result
    is the sensor-geometry row,column of the best match.

    Parameters
    ----------
    sensor_band : np.ndarray, shape (rows, cols)
        Reference band of the raw sensor-geometry image to search.
    sensor_ds : gdal.Dataset
        Open handle to the sensor image (carries the RPC metadata).
    gcps : dict
        Output of :func:`extract_gcps`.
    ref_invgeotransform : tuple
        Inverse geotransform of the reference image (UTM -> pixel).
    lonlat_to_utm : osr.CoordinateTransformation
        Transform from WGS84 lon/lat to the reference UTM CRS.
    dem_path : str
        DEM used by the RPC transformer (ignored if constant_height is set).
    constant_height : float or None
        Fixed terrain height [m]; None to use the DEM.
    search_radius : int
        Half-width of the search window beyond the chip half-width [px].
    correlation_threshold : float
        Minimum peak NCC for a match to be accepted.
    subpixel : bool
        Refine the peak to sub-pixel accuracy.

    Returns
    -------
    matches : dict with keys
        ``matched_rows`` — float64 (n,), sensor row, NaN if invalid
        ``matched_cols`` — float64 (n,), sensor col, NaN if invalid
        ``correlation``  — float64 (n,), peak NCC value
        ``valid``        — bool (n,)
    """
    if constant_height is not None:
        transformer_opts = ['METHOD=RPC', f'RPC_HEIGHT={constant_height}']
    else:
        transformer_opts = ['METHOD=RPC', f'RPC_DEM={dem_path}']
    transformer = gdal.Transformer(sensor_ds, None, transformer_opts)

    igt = ref_invgeotransform
    d = _AFFINE_DELTA

    def sensor_to_ref(col, row):
        """Map a sensor pixel to a reference-image (UTM) pixel via RPC + DEM."""
        ok, pnt = transformer.TransformPoint(0, float(col), float(row))  # -> lon,lat
        if not ok:
            return None
        x, y, _ = lonlat_to_utm.TransformPoint(pnt[0], pnt[1])
        return (igt[0] + x * igt[1] + y * igt[2],
                igt[3] + x * igt[4] + y * igt[5])

    chips = gcps['chips']
    ref_rows = gcps['rows']
    ref_cols = gcps['cols']
    lon = gcps['lon']
    lat = gcps['lat']
    chip_size = chips.shape[1]
    half = chip_size // 2
    n = len(ref_rows)

    nrows, ncols = sensor_band.shape
    sensor_f32 = sensor_band.astype(np.float32)

    matched_rows = np.full(n, np.nan, dtype=np.float64)
    matched_cols = np.full(n, np.nan, dtype=np.float64)
    correlation = np.full(n, np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)

    win_half = half + search_radius
    sigma_per_axis = (ce90 / 2.1460) if ce90 and ce90 > 0 else 0.0  # metres per axis (CE90 = 2.146 sigma)
    n_oob = 0
    injected_px = []  # radial magnitude of the injected error, per GCP [sensor px]

    for k in range(n):
        # RPC-predicted sensor location of the GCP ground point.  Because the
        # L1C was orthorectified from this same RPC model, this prediction is
        # otherwise error-free — which is exactly what the CE90 injection fixes.
        ok, pnt = transformer.TransformPoint(1, float(lon[k]), float(lat[k]))  # ground -> sensor
        if not ok:
            n_oob += 1
            continue
        pc, pr = pnt[0], pnt[1]
        pci, pri = int(round(pc)), int(round(pr))

        # Local affine: sensor pixel -> reference (UTM) pixel, by finite
        # differences.  Used both to warp the chip and to size the CE90 error
        # in sensor pixels (via its determinant and the reference pixel area).
        f0 = sensor_to_ref(pc, pr)
        f1 = sensor_to_ref(pc + d, pr)
        f2 = sensor_to_ref(pc, pr + d)
        if f0 is None or f1 is None or f2 is None:
            n_oob += 1
            continue
        a00 = (f1[0] - f0[0]) / d
        a01 = (f2[0] - f0[0]) / d
        a10 = (f1[1] - f0[1]) / d
        a11 = (f2[1] - f0[1]) / d

        # --- Inject the coarse-geolocation (RPC) error -----------------------
        # CE90 is a ground accuracy [m]; convert it to sensor pixels via the
        # local affine determinant and the reference pixel area, then draw an
        # independent 2-D Gaussian offset for this GCP.  The search window is
        # then centred on the *erroneous* location, so the matcher has to
        # recover the true peak now displaced within the window.
        if sigma_per_axis > 0.0:
            det_a = abs(a00 * a11 - a01 * a10)
            m_per_sensor_px = np.sqrt(ref_pixel_area * det_a) if det_a > 0.0 else 0.0
            sigma_px = sigma_per_axis / m_per_sensor_px if m_per_sensor_px > 0.0 else 0.0
            err_c, err_r = rng.normal(0.0, sigma_px, size=2) if sigma_px > 0.0 else (0.0, 0.0)
            injected_px.append(float(np.hypot(err_c, err_r)))
        else:
            err_c = err_r = 0.0

        wc = pci + int(round(err_c))
        wr = pri + int(round(err_r))
        r0 = wr - win_half
        r1 = wr + win_half
        c0 = wc - win_half
        c1 = wc + win_half
        if r0 < 0 or c0 < 0 or r1 >= nrows or c1 >= ncols:
            n_oob += 1
            continue

        # Compose template(sensor) -> chip(local) affine, built at the true
        # predicted centre (pci, pri); only the search window above carries the
        # injected error.  The template top-left pixel (0, 0) maps to sensor abs
        # (pci-half, pri-half), then via the affine to reference abs, then to
        # chip-local by subtracting the chip origin (ref_cols-half, ref_rows-half).
        bx = f0[0] - a00 * pc - a01 * pr - (ref_cols[k] - half)
        by = f0[1] - a10 * pc - a11 * pr - (ref_rows[k] - half)
        t_c0 = pci - half
        t_r0 = pri - half
        M = np.array([
            [a00, a01, a00 * t_c0 + a01 * t_r0 + bx],
            [a10, a11, a10 * t_c0 + a11 * t_r0 + by],
        ], dtype=np.float64)

        template = cv2.warpAffine(
            chips[k].astype(np.float32), M, (chip_size, chip_size),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        )

        window = sensor_f32[r0:r1, c0:c1]
        result = cv2.matchTemplate(window, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(result)
        correlation[k] = max_val
        if max_val < correlation_threshold:
            continue

        peak_c, peak_r = max_loc  # cv2 returns (x, y)
        if subpixel:
            peak_r_sub, peak_c_sub = _subpixel_peak(result, peak_r, peak_c)
        else:
            peak_r_sub, peak_c_sub = float(peak_r), float(peak_c)

        # Peak -> patch starting at (r0+peak_r, c0+peak_c); centre at +half.
        # r0/c0 carry the injected offset, so the reported coordinate is the
        # true sensor location the matcher recovered.
        matched_rows[k] = r0 + peak_r_sub + half
        matched_cols[k] = c0 + peak_c_sub + half
        valid[k] = True

    if n_oob:
        print(f'  ({n_oob} GCPs skipped — search window would exceed the sensor edge)')

    return {
        'matched_rows': matched_rows,
        'matched_cols': matched_cols,
        'correlation': correlation,
        'valid': valid,
        'injected_px': np.array(injected_px, dtype=np.float64),
    }


def write_tiepoints(output_path, gcps, matches):
    """Write the matched sensor-geometry coordinates for every GCP to a CSV."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(
            ['gcp_id', 'ref_row', 'ref_col', 'lon', 'lat',
             'sensor_row', 'sensor_col', 'correlation', 'valid']
        )
        for k in range(len(gcps['rows'])):
            writer.writerow([
                k,
                int(gcps['rows'][k]),
                int(gcps['cols'][k]),
                f'{gcps["lon"][k]:.7f}',
                f'{gcps["lat"][k]:.7f}',
                f'{matches["matched_rows"][k]:.3f}',
                f'{matches["matched_cols"][k]:.3f}',
                f'{matches["correlation"][k]:.4f}',
                int(matches['valid'][k]),
            ])


def _lonlat_srs():
    """WGS84 lon/lat SRS in traditional (lon, lat) axis order."""
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return srs


# ---------------------------------------------------------------------------
# RPC computation from the tie points (timed separately from the matching)
# ---------------------------------------------------------------------------

def _rpc_basis(P, L, H):
    """20-term cubic monomial basis for normalized (P=lat, L=lon, H=height).

    P, L, H are 1-D arrays of equal length n; returns an (n, 20) design matrix.
    The ordering is a standard RPC cubic (constant, linear, quadratic, cubic).
    """
    ones = np.ones_like(P)
    return np.stack([
        ones, L, P, H,
        L * P, L * H, P * H,
        L * L, P * P, H * H,
        L * P * H,
        L * L * L, L * P * P, L * H * H,
        L * L * P, P * P * P, P * H * H,
        L * L * H, P * P * H, H * H * H,
    ], axis=1)


def _norm(v):
    """Normalize to ~[-1, 1] via midrange offset and half-range scale.

    Returns (normalized, offset, scale).
    """
    lo = float(np.min(v))
    hi = float(np.max(v))
    off = 0.5 * (lo + hi)
    scale = 0.5 * (hi - lo)
    if scale < 1e-12:
        scale = 1.0
    return (v - off) / scale, off, scale


def _solve_rational(phi, target_n, ridge, n_iter):
    """Solve one normalized image coordinate as Num(phi)/Den(phi), with Den[0]=1.

    Linearized algebraic least squares (Num - target*Den_rest = target) with
    ridge regularization and iterative reweighting by 1/Den. Returns
    (num[20], den[20]) with den[0] fixed to 1.
    """
    n = phi.shape[0]
    phi_rest = phi[:, 1:]                 # 19 denominator terms (constant fixed to 1)
    w = np.ones(n)
    num = np.zeros(20)
    den = np.zeros(20)
    den[0] = 1.0
    for _ in range(max(1, n_iter)):
        # Row: [phi (20), -target_n * phi_rest (19)] . [num; den_rest] = target_n
        A = np.hstack([phi, -(target_n[:, None] * phi_rest)])
        b = target_n
        Aw = A * w[:, None]
        bw = b * w
        AtA = Aw.T @ Aw + ridge * np.eye(A.shape[1])
        x = np.linalg.solve(AtA, Aw.T @ bw)
        num = x[:20]
        den = np.concatenate([[1.0], x[20:]])
        den_val = phi @ den
        w = 1.0 / np.maximum(np.abs(den_val), 1e-6)
    return num, den


def fit_rpc(lon, lat, height, row, col, *, ridge=_RPC_RIDGE, n_iter=2):
    """Fit a full terrain-dependent RPC (line & sample) to ground<->image GCPs.

    Returns a dict with the normalization offsets/scales, the four 20-coefficient
    vectors (line/sample numerator & denominator), the GCP count, and the
    forward-evaluation RMSE in pixels (fit quality).
    """
    P, lat_off, lat_scale = _norm(lat)
    L, lon_off, lon_scale = _norm(lon)
    H, h_off, h_scale = _norm(height)
    rn, line_off, line_scale = _norm(row)
    cn, samp_off, samp_scale = _norm(col)

    phi = _rpc_basis(P, L, H)
    line_num, line_den = _solve_rational(phi, rn, ridge, n_iter)
    samp_num, samp_den = _solve_rational(phi, cn, ridge, n_iter)

    # Forward-evaluate the fitted RPC for the pixel-domain RMSE (fit quality).
    line_pred = (phi @ line_num) / (phi @ line_den) * line_scale + line_off
    samp_pred = (phi @ samp_num) / (phi @ samp_den) * samp_scale + samp_off
    rmse_px = float(np.sqrt(np.mean((line_pred - row) ** 2 + (samp_pred - col) ** 2)))

    return {
        'LINE_OFF': line_off, 'LINE_SCALE': line_scale,
        'SAMP_OFF': samp_off, 'SAMP_SCALE': samp_scale,
        'LAT_OFF': lat_off, 'LAT_SCALE': lat_scale,
        'LONG_OFF': lon_off, 'LONG_SCALE': lon_scale,
        'HEIGHT_OFF': h_off, 'HEIGHT_SCALE': h_scale,
        'LINE_NUM_COEFF': line_num.tolist(),
        'LINE_DEN_COEFF': line_den.tolist(),
        'SAMP_NUM_COEFF': samp_num.tolist(),
        'SAMP_DEN_COEFF': samp_den.tolist(),
        'n_gcps': int(len(row)),
        'fit_rmse_px': rmse_px,
    }


def sample_dem_heights(dem_path, lon, lat, constant_height=None):
    """Bilinearly sample terrain heights at ground (lon, lat) from the DEM (EPSG:4326).

    If constant_height is not None, returns it for every point instead (no I/O).
    """
    n = len(lon)
    if constant_height is not None:
        return np.full(n, float(constant_height), dtype=np.float64)
    ds = gdal.Open(dem_path)
    if ds is None:
        raise FileNotFoundError(f'Could not open {dem_path}')
    gt = ds.GetGeoTransform()
    band = ds.GetRasterBand(1).ReadAsArray().astype(np.float64)
    ds = None
    nrows, ncols = band.shape
    inv = gdal.InvGeoTransform(gt)
    fx = inv[0] + lon * inv[1] + lat * inv[2]   # fractional column
    fy = inv[3] + lon * inv[4] + lat * inv[5]   # fractional row
    fx = np.clip(fx, 0.0, ncols - 1.001)
    fy = np.clip(fy, 0.0, nrows - 1.001)
    x0 = np.floor(fx).astype(int)
    y0 = np.floor(fy).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1
    dx = fx - x0
    dy = fy - y0
    return (band[y0, x0] * (1 - dx) * (1 - dy) + band[y0, x1] * dx * (1 - dy)
            + band[y1, x0] * (1 - dx) * dy + band[y1, x1] * dx * dy)


###############################################################################################################################
# MAIN
###############################################################################################################################

if __name__ == '__main__':

    # --- GCP extraction (setup, NOT part of the benchmark) ---------------
    print(f'Reading reference band {REFERENCE_BAND} of {REF_PATH} ...')
    ref_ds = gdal.Open(REF_PATH)
    if ref_ds is None:
        raise FileNotFoundError(f'Could not open {REF_PATH}')
    ref_band = ref_ds.GetRasterBand(REFERENCE_BAND).ReadAsArray()
    ref_gt = ref_ds.GetGeoTransform()
    ref_invgt = gdal.InvGeoTransform(ref_gt)
    ref_srs = osr.SpatialReference()
    ref_srs.ImportFromWkt(ref_ds.GetProjection())
    print(f'  Reference size: {ref_band.shape[1]} x {ref_band.shape[0]} (cols x rows)')

    lonlat_srs = _lonlat_srs()
    utm_to_lonlat = osr.CoordinateTransformation(ref_srs, lonlat_srs)
    lonlat_to_utm = osr.CoordinateTransformation(lonlat_srs, ref_srs)

    print(f'Extracting {N_GCPS} GCPs of size {GCP_SIZE}x{GCP_SIZE} px ...')
    gcps = extract_gcps(ref_band, ref_gt, utm_to_lonlat, N_GCPS, GCP_SIZE, MARGIN)
    n_gcps_actual = len(gcps['rows'])
    print(f'  Extracted {n_gcps_actual} GCPs')

    print(f'Reading sensor band {REFERENCE_BAND} of {SENSOR_PATH} ...')
    sensor_ds = gdal.Open(SENSOR_PATH)
    if sensor_ds is None:
        raise FileNotFoundError(f'Could not open {SENSOR_PATH}')
    sensor_band = sensor_ds.GetRasterBand(REFERENCE_BAND).ReadAsArray()
    print(f'  Sensor size: {sensor_band.shape[1]} x {sensor_band.shape[0]} (cols x rows)')

    # --- Tie-point correlation (benchmarked) -----------------------------
    print(f'Matching {n_gcps_actual} GCPs into sensor geometry '
          f'(search radius {SEARCH_RADIUS} px, CE90 {CE90:.0f} m) ...')
    rng = np.random.default_rng(SEED)
    ref_pixel_area = abs(ref_gt[1] * ref_gt[5] - ref_gt[2] * ref_gt[4])
    start_time = time.perf_counter()
    usage_start = resource.getrusage(resource.RUSAGE_SELF)

    matches = match_gcps(
        sensor_band, sensor_ds, gcps, ref_invgt, lonlat_to_utm,
        dem_path=DEM_PATH,
        constant_height=CONSTANT_HEIGHT,
        search_radius=SEARCH_RADIUS,
        correlation_threshold=CORRELATION_THRESHOLD,
        subpixel=SUBPIXEL,
        ce90=CE90,
        ref_pixel_area=ref_pixel_area,
        rng=rng,
    )

    end_time = time.perf_counter()
    usage_end = resource.getrusage(resource.RUSAGE_SELF)
    match_sec = end_time - start_time

    # --- Write the matched-coordinate table ------------------------------
    write_tiepoints(DST_PATH, gcps, matches)

    # --- RPC computation from the tie points (benchmarked separately) ----
    n_valid = int(matches['valid'].sum())
    rpc = None
    rpc_sec = 0.0
    if n_valid >= _RPC_MIN_GCPS:
        sel = matches['valid']
        lon_v = gcps['lon'][sel]
        lat_v = gcps['lat'][sel]
        row_v = matches['matched_rows'][sel]
        col_v = matches['matched_cols'][sel]
        # DEM height sampling is input prep (I/O); kept out of the timed fit.
        height_v = sample_dem_heights(DEM_PATH, lon_v, lat_v, CONSTANT_HEIGHT)
        print(f'Computing RPC from {n_valid} tie points ...')
        rpc_start = time.perf_counter()
        rpc = fit_rpc(lon_v, lat_v, height_v, row_v, col_v)
        rpc_sec = time.perf_counter() - rpc_start
        rpc_path = os.path.splitext(DST_PATH)[0] + '_rpc.json'
        with open(rpc_path, 'w') as f:
            json.dump(rpc, f, indent=2)
    else:
        print(f'RPC computation skipped: only {n_valid} valid tie points '
              f'(>= {_RPC_MIN_GCPS} required to solve a full RPC).')

    # --- Performance metrics ---------------------------------------------
    peak_mem_gb = usage_end.ru_maxrss / (1024**2)  # assumes kilobytes -> GB
    cpu_time = (usage_end.ru_utime + usage_end.ru_stime) - (usage_start.ru_utime + usage_start.ru_stime)
    cpu_percent = (cpu_time / match_sec) * 100.0 if match_sec > 0 else 0.0
    throughput = n_gcps_actual / match_sec if match_sec > 0 else 0.0
    total_sec = match_sec + rpc_sec

    print()
    print('-----------------------------------------------------------')
    print(f'Tie-point matching complete: {DST_PATH}')
    print(f'GCPs matched: {n_valid}/{n_gcps_actual} valid (size {GCP_SIZE}x{GCP_SIZE} px)')
    inj = matches.get('injected_px')
    if CE90 > 0 and inj is not None and len(inj):
        print(f'Injected coarse-geolocation error: CE90={CE90:.0f} m, seed={SEED} '
              f'(per-GCP random) -> {inj.mean():.1f} px mean, '
              f'{np.percentile(inj, 90):.1f} px p90')
    print(f'Peak memory: {peak_mem_gb:.2f} GB')
    print(f'CPU time used (matching): {cpu_time:.2f} s (approx {cpu_percent:.1f}% CPU utilization)')
    print('--- timing breakdown ---')
    print(f'  Tie-point detection : {match_sec:.2f} s ({throughput:.1f} GCPs/s)')
    if rpc is not None:
        print(f'  RPC computation     : {rpc_sec:.3f} s '
              f'({rpc["n_gcps"]} GCPs, fit RMSE {rpc["fit_rmse_px"]:.2f} px)')
    else:
        print('  RPC computation     : skipped (insufficient tie points)')
    print(f'  TOTAL               : {total_sec:.2f} s')
