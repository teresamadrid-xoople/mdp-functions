"""
Created on Thu May 29 2026

@author: Teresa Madrid


Sweep the tie-point benchmark over GCP chip size and search window.

Holds the GCP count fixed and varies the chip size (GCP_SIZES) and the
search radius (SEARCH_RADII), reporting the same tie-point quality and
performance statistics as benchmark_sweep.py for every combination, on
each location.

The search window per GCP is +/- (chip_size//2 + search_radius), so its
side length is 2 * (chip_size//2 + search_radius) pixels.
"""

###############################################################################################################################
# IMPORTS
###############################################################################################################################

import sys
import csv
import time

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import tiepoints as tp
from benchmark_sweep import setup_location, residuals_vs_prediction

###############################################################################################################################
# SETTINGS
###############################################################################################################################

LOCATIONS = ['Rome', 'Osaka']
N_GCPS = 200                        # held fixed across the sweep
GCP_SIZES = [32, 64, 96, 128]       # chip side length [px]
SEARCH_RADII = [32, 64, 128]        # search radius beyond the chip half-width [px]

CORRELATION_THRESHOLD = tp.CORRELATION_THRESHOLD
MARGIN = tp.MARGIN
CONSTANT_HEIGHT = tp.CONSTANT_HEIGHT
SUBPIXEL = tp.SUBPIXEL
CE90 = tp.CE90                      # injected coarse-geolocation error [m]
SEED = tp.SEED                      # RNG seed for the injected error

OUTPUT_CSV = str(Path(__file__).parent.parent / 'output' / 'tiepoints_size_search_stats.csv')


###############################################################################################################################
# MAIN
###############################################################################################################################

if __name__ == '__main__':
    results = []

    for location in LOCATIONS:
        print(f'\n=== {location}  (N_GCPS={N_GCPS}) ===')
        ctx = setup_location(location)

        header = (f'{"chip":>5} {"radius":>6} {"window":>7} {"extr":>5} {"valid":>6} '
                  f'{"rate":>6} {"corr_mean":>9} {"corr_min":>8} '
                  f'{"resid_RMSE":>10} {"resid_max":>9} {"time_s":>7} {"GCP/s":>7} '
                  f'{"rpc_ms":>7} {"rpc_rmse":>8}')
        print(header)
        print('-' * len(header))

        for chip in GCP_SIZES:
            # Margin must clear half a chip; keep GCP set comparable across sizes
            margin = max(MARGIN, chip // 2)
            gcps = tp.extract_gcps(
                ctx['ref_band'], ctx['ref_gt'], ctx['utm_to_lonlat'],
                N_GCPS, chip, margin,
            )
            n_extr = len(gcps['rows'])

            for radius in SEARCH_RADII:
                window = 2 * (chip // 2 + radius)

                rng = np.random.default_rng(SEED)
                ref_pixel_area = abs(ctx['ref_gt'][1] * ctx['ref_gt'][5]
                                     - ctx['ref_gt'][2] * ctx['ref_gt'][4])
                t0 = time.perf_counter()
                matches = tp.match_gcps(
                    ctx['sensor_band'], ctx['sensor_ds'], gcps,
                    ctx['ref_invgt'], ctx['lonlat_to_utm'],
                    dem_path=ctx['dem_path'], constant_height=CONSTANT_HEIGHT,
                    search_radius=radius,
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
                corr_min = float(np.min(corr)) if corr.size else float('nan')
                resid_rmse = float(np.sqrt(np.mean(dist ** 2))) if dr.size else float('nan')
                resid_max = float(np.max(dist)) if dr.size else float('nan')
                throughput = n_extr / elapsed if elapsed > 0 else 0.0

                print(f'{chip:>5} {radius:>6} {window:>7} {n_extr:>5} {n_valid:>6} '
                      f'{rate:>6.2f} {corr_mean:>9.3f} {corr_min:>8.3f} '
                      f'{resid_rmse:>10.3f} {resid_max:>9.3f} {elapsed:>7.2f} {throughput:>7.1f} '
                      f'{rpc_sec * 1000:>7.1f} {fit_rmse:>8.3f}')

                results.append({
                    'location': location, 'n_gcps': N_GCPS, 'chip_size': chip,
                    'search_radius': radius, 'window_px': window,
                    'n_extracted': n_extr, 'n_valid': n_valid,
                    'match_rate': round(rate, 4),
                    'corr_mean': round(corr_mean, 4), 'corr_min': round(corr_min, 4),
                    'resid_rmse_px': round(resid_rmse, 4), 'resid_max_px': round(resid_max, 4),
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
    print('window = search-window side [px] = 2 * (chip//2 + radius); '
          'resid_* = matched vs RPC-predicted [sensor px] (accuracy).')
