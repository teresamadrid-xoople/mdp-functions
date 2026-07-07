"""
Created on Thu May 29 2026

@author: Teresa Madrid


Sweep the tie-point benchmark over locations and GCP counts.

For each (location, N_GCPS) it runs the timed tie-point correlation and
reports both performance and tie-point quality statistics:

  - match rate          : how many requested GCPs end up as accepted matches
  - correlation         : NCC peak distribution of the accepted matches
  - geometric accuracy  : residual of the matched pixel vs the RPC-predicted
                          location (mean / RMSE / P90 / max), in sensor pixels.
                          Because L1C is orthorectified from L1B with the same
                          RPC, the prediction is the ground truth, so this
                          residual is a direct measure of tie-point accuracy.

Results are printed as a table and written to a CSV.
"""

###############################################################################################################################
# IMPORTS
###############################################################################################################################

import sys
import csv
import time

from pathlib import Path

import numpy as np
from osgeo import gdal, osr

# Reuse the benchmark implementation and its parameters
sys.path.insert(0, str(Path(__file__).parent))
import tiepoints as tp

gdal.UseExceptions()

###############################################################################################################################
# SETTINGS
###############################################################################################################################

LOCATIONS = ['Rome', 'Osaka']
GCP_COUNTS = [10, 50, 100, 150, 200]

GCP_SIZE = tp.GCP_SIZE
SEARCH_RADIUS = tp.SEARCH_RADIUS
CORRELATION_THRESHOLD = tp.CORRELATION_THRESHOLD
REFERENCE_BAND = tp.REFERENCE_BAND
MARGIN = tp.MARGIN
CONSTANT_HEIGHT = tp.CONSTANT_HEIGHT
SUBPIXEL = tp.SUBPIXEL
CE90 = tp.CE90                      # injected coarse-geolocation error [m]
SEED = tp.SEED                      # RNG seed for the injected error

OUTPUT_CSV = str(Path(__file__).parent.parent / 'output' / 'tiepoints_benchmark_stats.csv')


###############################################################################################################################
# SUPPORTING FUNCTIONS
###############################################################################################################################

def location_paths(location):
    data_root = Path.home() / 'Data' / location
    return (
        str(data_root / f'{location}_L1C.tif'),
        str(data_root / f'{location}_L1B.tif'),
        str(data_root / f'{location}_COP30.tif'),
    )


def setup_location(location):
    """Open the reference + sensor images and build the coordinate helpers."""
    ref_path, sensor_path, dem_path = location_paths(location)

    ref_ds = gdal.Open(ref_path)
    ref_band = ref_ds.GetRasterBand(REFERENCE_BAND).ReadAsArray()
    ref_gt = ref_ds.GetGeoTransform()
    ref_invgt = gdal.InvGeoTransform(ref_gt)
    ref_srs = osr.SpatialReference()
    ref_srs.ImportFromWkt(ref_ds.GetProjection())

    lonlat_srs = tp._lonlat_srs()
    utm_to_lonlat = osr.CoordinateTransformation(ref_srs, lonlat_srs)
    lonlat_to_utm = osr.CoordinateTransformation(lonlat_srs, ref_srs)

    sensor_ds = gdal.Open(sensor_path)
    sensor_band = sensor_ds.GetRasterBand(REFERENCE_BAND).ReadAsArray()

    if CONSTANT_HEIGHT is not None:
        opts = ['METHOD=RPC', f'RPC_HEIGHT={CONSTANT_HEIGHT}']
    else:
        opts = ['METHOD=RPC', f'RPC_DEM={dem_path}']
    predictor = gdal.Transformer(sensor_ds, None, opts)

    return {
        'ref_band': ref_band, 'ref_gt': ref_gt, 'ref_invgt': ref_invgt,
        'utm_to_lonlat': utm_to_lonlat, 'lonlat_to_utm': lonlat_to_utm,
        'sensor_band': sensor_band, 'sensor_ds': sensor_ds,
        'dem_path': dem_path, 'predictor': predictor,
    }


def residuals_vs_prediction(gcps, matches, predictor):
    """Sensor-pixel residual of each valid match vs its RPC-predicted location."""
    dr, dc = [], []
    for k in range(len(gcps['rows'])):
        if not matches['valid'][k]:
            continue
        ok, p = predictor.TransformPoint(1, float(gcps['lon'][k]), float(gcps['lat'][k]))
        if not ok:
            continue
        dr.append(matches['matched_rows'][k] - p[1])
        dc.append(matches['matched_cols'][k] - p[0])
    return np.array(dr), np.array(dc)


###############################################################################################################################
# MAIN
###############################################################################################################################

if __name__ == '__main__':
    results = []

    for location in LOCATIONS:
        print(f'\n=== {location} ===')
        ctx = setup_location(location)

        header = (f'{"N_req":>6} {"extr":>5} {"valid":>6} {"rate":>6} '
                  f'{"corr_mean":>9} {"corr_med":>8} {"corr_min":>8} '
                  f'{"resid_RMSE":>10} {"resid_P90":>9} {"resid_max":>9} '
                  f'{"time_s":>7} {"GCP/s":>7} {"rpc_ms":>7} {"rpc_rmse":>8}')
        print(header)
        print('-' * len(header))

        for n_req in GCP_COUNTS:
            gcps = tp.extract_gcps(
                ctx['ref_band'], ctx['ref_gt'], ctx['utm_to_lonlat'],
                n_req, GCP_SIZE, MARGIN,
            )
            n_extr = len(gcps['rows'])

            rng = np.random.default_rng(SEED)
            ref_pixel_area = abs(ctx['ref_gt'][1] * ctx['ref_gt'][5]
                                 - ctx['ref_gt'][2] * ctx['ref_gt'][4])
            t0 = time.perf_counter()
            matches = tp.match_gcps(
                ctx['sensor_band'], ctx['sensor_ds'], gcps,
                ctx['ref_invgt'], ctx['lonlat_to_utm'],
                dem_path=ctx['dem_path'], constant_height=CONSTANT_HEIGHT,
                search_radius=SEARCH_RADIUS,
                correlation_threshold=CORRELATION_THRESHOLD,
                subpixel=SUBPIXEL,
                ce90=CE90, ref_pixel_area=ref_pixel_area, rng=rng,
            )
            elapsed = time.perf_counter() - t0

            valid = matches['valid']
            n_valid = int(valid.sum())

            # RPC fit on the valid tie points (timed separately), as in the worker
            rpc_sec = 0.0
            fit_rmse = float('nan')
            if n_valid >= tp._RPC_MIN_GCPS:
                h_v = tp.sample_dem_heights(ctx['dem_path'], gcps['lon'][valid],
                                            gcps['lat'][valid], CONSTANT_HEIGHT)
                t1 = time.perf_counter()
                rpc = tp.fit_rpc(gcps['lon'][valid], gcps['lat'][valid], h_v,
                                 matches['matched_rows'][valid], matches['matched_cols'][valid])
                rpc_sec = time.perf_counter() - t1
                fit_rmse = rpc['fit_rmse_px']
            corr = matches['correlation'][valid]
            dr, dc = residuals_vs_prediction(gcps, matches, ctx['predictor'])
            dist = np.sqrt(dr ** 2 + dc ** 2) if dr.size else np.array([np.nan])

            rate = n_valid / n_extr if n_extr else 0.0
            corr_mean = float(np.mean(corr)) if corr.size else float('nan')
            corr_med = float(np.median(corr)) if corr.size else float('nan')
            corr_min = float(np.min(corr)) if corr.size else float('nan')
            resid_rmse = float(np.sqrt(np.mean(dist ** 2))) if dr.size else float('nan')
            resid_p90 = float(np.percentile(dist, 90)) if dr.size else float('nan')
            resid_max = float(np.max(dist)) if dr.size else float('nan')
            throughput = n_extr / elapsed if elapsed > 0 else 0.0

            print(f'{n_req:>6} {n_extr:>5} {n_valid:>6} {rate:>6.2f} '
                  f'{corr_mean:>9.3f} {corr_med:>8.3f} {corr_min:>8.3f} '
                  f'{resid_rmse:>10.3f} {resid_p90:>9.3f} {resid_max:>9.3f} '
                  f'{elapsed:>7.2f} {throughput:>7.1f} {rpc_sec * 1000:>7.1f} {fit_rmse:>8.3f}')

            results.append({
                'location': location, 'n_requested': n_req, 'n_extracted': n_extr,
                'n_valid': n_valid, 'match_rate': round(rate, 4),
                'corr_mean': round(corr_mean, 4), 'corr_median': round(corr_med, 4),
                'corr_min': round(corr_min, 4),
                'resid_rmse_px': round(resid_rmse, 4),
                'resid_p90_px': round(resid_p90, 4),
                'resid_max_px': round(resid_max, 4),
                'match_s': round(elapsed, 3), 'gcps_per_s': round(throughput, 1),
                'rpc_s': round(rpc_sec, 4),
                'rpc_fit_rmse_px': (round(fit_rmse, 4) if fit_rmse == fit_rmse else None),
                'total_s': round(elapsed + rpc_sec, 3),
            })

    Path(OUTPUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f'\nSaved statistics: {OUTPUT_CSV}')
    print('\nColumns: rate = valid/extracted; corr_* = NCC of accepted matches; '
          'resid_* = matched vs RPC-predicted [sensor px] (accuracy).')
