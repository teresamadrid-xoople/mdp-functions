'''
Created on Fri Feb  6 19:35:15 2026

@author: Fabio Pacifici


Orthorectify a GeoTIFF with embedded RPCs using a DEM, with pixel size derived from the RPC model at scene center.


Requirements
-----------
- Source image with RPC metadata
- DEM covering the scene

'''
###############################################################################################################################
# IMPORTS 
###############################################################################################################################

import numpy as np
import time
import resource

from pathlib import Path
from osgeo import gdal
gdal.DontUseExceptions() 

###############################################################################################################################
# SETTINGS 
###############################################################################################################################

# Select data location
LOCATION = 'Osaka'              # 'Osaka' or 'Rome'

# Construct paths relative to this script
SCRIPT_DIR = Path(__file__).parent.parent  # Navigate up to mdp-functions root
SRC_ROOT = SCRIPT_DIR / 'input' / LOCATION
DST_ROOT = SCRIPT_DIR / 'output' / LOCATION

# RPC-embedded GeoTIFF
SRC_PATH = str(SRC_ROOT / f'{LOCATION}_L1B.tif')

# DEM covering the scene
DEM_PATH = str(SRC_ROOT / f'{LOCATION}_COP30.tif')

# Output path
DST_PATH = str(DST_ROOT / f'{LOCATION}_L1C.tif')

# Performance settings
EXPLICIT_GSD = (5,5)        # Override collected-GSD: (xRes, yRes); else None
THREADS = 1                     # 1, 4, 'ALL_CPUS'
WARP_MEMORY_MB = 2048           # If the limit is too low, GDAL will divide the output into smaller chunks, increasing processing time due to repeated overhead.
                                # If it is too high, it may cause the system to swap memory to disk, severely degrading performance.

# Expert settings
CONSTANT_HEIGHT = None          # DEM and Height: 0.0 for sea-level scenes; else None to use DEM
RESAMPLING = 'lanczos'          # 'nearest','bilinear','cubic','lanczos'
SRC_NODATA = None               # Set if needed
DST_NODATA = 0                  # Output nodata
ADD_ALPHA = False               # True to add an alpha band
COMPRESS = 'NONE'               # 'NONE','LZW','DEFLATE','ZSTD','LERC','LERC_DEFLATE','LERC_ZSTD','WEBP','JPEG'
BIGTIFF = 'NO'                  # 'YES','NO','IF_NEEDED','IF_SAFER'
FORMAT = 'GTiff'                # Output format: 'GTiff', 'COG', 'VRT', etc.
BUILD_OVERVIEWS = True
    


###############################################################################################################################
# SUPPORTING FUNCTIONS 
###############################################################################################################################

def get_utm_epsg(lon, lat):
    '''
    Calculates the EPSG code for WGS84 / UTM based on longitude and latitude.
    '''
    # UTM zone number
    zone = int(np.floor((lon + 180) / 6) % 60) + 1
    # 326xx for Northern Hemisphere, 327xx for Southern
    if lat >= 0:
        return f'EPSG:326{zone:02d}'
    else:
        return f'EPSG:327{zone:02d}'


def orthorectify(   
                input_path: str,
                dem_path: str,
                output_path: str,
                *,
                resampling: str,
                src_nodata: float,
                dst_nodata: float,
                add_alpha: bool,
                compress: str,
                bigtiff: str,
                format: str,
                warp_memory_mb,
                threads: str,
                build_overviews: bool,
                constant_height: float,
                explicit_tr: tuple[float, float] | None,
                ):
    
    
    # Open dataset to find geographic center for UTM zone calculation
    ds_in = gdal.Open(input_path)
    if ds_in is None:
        raise FileNotFoundError(f'Could not open {input_path}')


    # Use the center of the image to pick the UTM zone
    rpc_md = ds_in.GetMetadata('RPC')
    center_lat = float(rpc_md['LAT_OFF'])
    center_lon = float(rpc_md['LONG_OFF'])
    
    target_srs = get_utm_epsg(center_lon, center_lat)

    if explicit_tr is not None:
        xRes, yRes = explicit_tr
        targetAlignedPixels_opt = True
    else:
        xRes, yRes = (None, None)
        targetAlignedPixels_opt = False


    # Define Warp options
    creation_opts = [
                    'TILED=YES',
                    f'COMPRESS={compress}',
                    f'BIGTIFF={bigtiff}',
                    f'NUM_THREADS={threads}',
                    ]

    if constant_height is not None:
        transformer_opts=[f'RPC_HEIGHT={constant_height}']
    else:
        transformer_opts=[f'RPC_DEM={dem_path}']

    warp_options = gdal.WarpOptions(
        format=format,
        xRes=xRes,
        yRes=yRes,
        targetAlignedPixels=targetAlignedPixels_opt,
        rpc=True,
        dstSRS=target_srs,
        transformerOptions=transformer_opts,
        resampleAlg=resampling,
        creationOptions=creation_opts,
        srcNodata=src_nodata,
        dstNodata=dst_nodata,
        multithread=True,
        warpMemoryLimit=int(warp_memory_mb) * 1024 * 1024,
        dstAlpha=add_alpha,
    )
    gdal.SetConfigOption('GDAL_NUM_THREADS', str(threads))


    # Perform Orthorectification
    # with gdal.quiet_warnings():
    gdal.Warp(output_path, ds_in, options=warp_options)




###############################################################################################################################
# MAIN
###############################################################################################################################

if __name__ == '__main__':
    
    # Start timing and resource usage measurement
    start_time = time.perf_counter()
    usage_start = resource.getrusage(resource.RUSAGE_SELF)  # initial CPU/mem usage
    
    
    
    orthorectify(SRC_PATH,
                 DEM_PATH,
                 DST_PATH,
                 resampling=RESAMPLING,
                 src_nodata=SRC_NODATA,
                 dst_nodata=DST_NODATA,
                 add_alpha=ADD_ALPHA,
                 compress=COMPRESS,
                 bigtiff=BIGTIFF,
                 format=FORMAT,
                 warp_memory_mb=WARP_MEMORY_MB,
                 threads=THREADS,
                 build_overviews=BUILD_OVERVIEWS,
                 constant_height=CONSTANT_HEIGHT,
                 explicit_tr=EXPLICIT_GSD,
                 )
    
    

    # Calculate performance metrics
    end_time = time.perf_counter()
    usage_end = resource.getrusage(resource.RUSAGE_SELF)
    elapsed_sec = end_time - start_time
    # elapsed_min = elapsed_sec / 60.0
    peak_mem_gb = usage_end.ru_maxrss / (1024**2)  # assumes kilobytes -> GB
    # CPU time (user + system)
    cpu_time = (usage_end.ru_utime + usage_end.ru_stime) - (usage_start.ru_utime + usage_start.ru_stime)
    # Approximate CPU utilization percentage over the run:
    cpu_percent = (cpu_time / elapsed_sec) * 100.0 if elapsed_sec > 0 else 0.0

    # Display the performance metrics
    print()
    print('-----------------------------------------------------------')
    print(f'Orthorectification complete: {DST_PATH}')
    print(f'Execution time: {elapsed_sec:.2f} seconds')
    print(f'Peak memory: {peak_mem_gb:.2f} GB')
    print(f'CPU time used: {cpu_time:.2f} s (approx {cpu_percent:.1f}% CPU utilization)')

