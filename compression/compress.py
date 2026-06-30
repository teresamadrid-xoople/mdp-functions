
"""
Created on Tue Feb 20 20:12:16 2026

@author: Fabio Pacifici


Note I: Not all gdal install come with JP2K support. You can try to install it with conda as:
    
    conda install conda-forge::libgdal-jp2openjpeg
    conda install libgdal 



Note II: The CCDSD algorithm uses the libbpe wrapper from https://github.com/oresat/libbpe

    However there is an issue for Python to resolve the bpe module and the internal naming conflict between the package name and the extension module.
    To fix this permanently, you should adjust the package’s structure and import logic, specifically by modifying the bpe/__init__.py as
    
        # bpe/__init__.py
        from importlib import import_module
        # Import the compiled Pybind11 extension (bpe.*.so) and attach it as an attribute of the package
        _ext_module = import_module(__name__ + ".bpe")
        globals()["bpe"] = _ext_module  # make `bpe` an attribute of the package

    Alternatively, you can import bpe like this below

        import bpe             # Import the bpe package
        import importlib       #  Import the importlib package
        importlib.reload(bpe)  # Force reloading to see if it picks up submodules
        from bpe import bpe    # Try importing the submodule or attribute


"""

###############################################################################################################################
# IMPORTS 
###############################################################################################################################

import os
import numpy as np
import time
import resource
import importlib
from pathlib import Path
from osgeo import gdal
gdal.UseExceptions()  # Enables raising exceptions
import bpe
importlib.reload(bpe)

###############################################################################################################################
# SETTINGS 
###############################################################################################################################

# Select data location
LOCATION = 'Osaka'              # 'Osaka' or 'Rome'
compression_method = 'JP2K'    # 'JP2K', 'MRF', or 'CCDSD'
num_threads = 'ALL_CPUS'                 # 1, 4, 'ALL_CPUS'

# Construct paths relative to this script
SCRIPT_DIR = Path(__file__).parent.parent  # Navigate up to mdp-functions root
INPUT_ROOT = SCRIPT_DIR / 'input' / LOCATION
OUTPUT_ROOT = SCRIPT_DIR / 'output' / LOCATION

# Input GeoTIFF
SRC_PATH = str(INPUT_ROOT / f'{LOCATION}_L1B.tif')


###############################################################################################################################
# SUPPORTING FUNCTIONS 
###############################################################################################################################

def reset_destination_path(destination_path):
    # Check if the path exists
    if os.path.exists(destination_path):
        
        # Walk through the directory tree from bottom-up
        # bottomup=False is crucial to delete files before their parent folders
        for root, dirs, files in os.walk(destination_path, topdown=False):
            # 1. Remove all files
            for name in files:
                os.remove(os.path.join(root, name))
            # 2. Remove all sub-directories (now empty)
            for name in dirs:
                os.rmdir(os.path.join(root, name))
        
        # 3. Remove the now-empty target folder
        os.rmdir(destination_path)
    
    # Create the fresh folder
    os.makedirs(destination_path, exist_ok=True)

    
    
def compress_geotiff(input_path, output_path, method, num_threads):
    """
    Compresses a GeoTIFF using selectable multi-threading.
    """
    # Enable global multi-threading if requested
    thread_val = "ALL_CPUS" if num_threads == -1 else str(num_threads)
    gdal.SetConfigOption("GDAL_NUM_THREADS", thread_val)
    
    ds = gdal.Open(input_path)
    if ds is None:
        raise FileNotFoundError(f"Could not open {input_path}")

    options = []
    
    if method == 'JP2K':
        driver = gdal.GetDriverByName('JP2OpenJPEG')
        options = [
                    'QUALITY=25',            # 1-100 (100 is lossless)
                    'REVERSIBLE=YES',        # YES for lossless, NO for lossy
                    'RESOLUTIONS=6',         # Number of resolutions
                    'BLOCKXSIZE=512',        # Tile width
                    'BLOCKYSIZE=512',        # Tile height
                    'PROGRESSION=LRCP',      # Quality layer/Resolution/Component/Position
                    'WRITE_METADATA=YES'     # Include GeoTIFF metadata in JP2
                    ]
        # Create the copy with defined threads
        compressed_ds = driver.CreateCopy(output_path, ds, options=options)
        compressed_ds = None
        
        
    elif method == 'MRF':
        driver = gdal.GetDriverByName('MRF')
        options = [
                    'COMPRESS=LERC',         # Use LERC compression
                    'OPTIONS=LERC_PREC=100', # Max allowable error per pixel (0 for lossless)
                    'BLOCKSIZE=512',         # Internal tile size
                    'INTERLEAVE=PIXEL'       # Band/Pixel/Tiled
                    ]
        # Create the copy with defined threads
        compressed_ds = driver.CreateCopy(output_path, ds, options=options)
        compressed_ds = None
        
        
    elif method == 'CCDSD':
        
        band = ds.GetRasterBand(1)
        org_img = band.ReadAsArray().astype(np.uint16)

        raw_filepath = os.path.join(os.path.dirname(ds.GetDescription()), os.path.splitext(os.path.basename(ds.GetDescription()))[0] + '.raw')
        org_img.tofile(raw_filepath)
        
        
        compressed_filepath = os.path.join(os.path.dirname(ds.GetDescription()), os.path.splitext(os.path.basename(ds.GetDescription()))[0])
        width = org_img.shape[1]
        height = org_img.shape[0]
        bpp = 4.0                       # Desired compression ratio (bits per pixel); default is 0.0 [FLOAT]
        bit_depth = 16                  # Original number of bits of each pixe;  must be <= 16; default is 8
        is_lossless = 1                 # Indicates type of transform, either 1 or 0 (yes or no); default is 1
        is_big_endian = 1               # Indicates byte order of a pixel, either 1 or 0 (yes or no); default is 1
        blocks_per_seg = 512            # Number of blocks in each segment; default is 256
                                        # Required: 16 <= blocks_per_seg <= (max number of blocks of the image)
        bpe.bpe.encode_fullarg(raw_filepath, compressed_filepath, width, height, bpp, bit_depth, blocks_per_seg, is_big_endian, is_lossless)
        
        org_img = None
        os.remove(raw_filepath)
        os.rename(compressed_filepath, output_path)


    print('')
    print('-----------------------------------------------------------')
    print('')
    print(f"Compression complete: {output_path}")

    return ds



def decompress_to_tiff(ds, input_path, output_path, method, num_threads):
    """
    Decompresses to GeoTIFF using multi-threaded compression if requested.
    """
    thread_val = "ALL_CPUS" if num_threads == -1 else str(num_threads)
    gdal.SetConfigOption("GDAL_NUM_THREADS", thread_val)


    if method == 'JP2K' or method == 'MRF':
        src_ds = gdal.Open(input_path)
    
        # GTiff driver specifically supports 'NUM_THREADS' creation option
        creation_options = [
                            'COMPRESS=NONE',     # NONE, LZW, DEFLATE, PACKBITS, JPEG, ZSTD, WEBP, LERC, LERC_DEFLATE, LERC_ZSTD, and LZMA
                            'TILED=YES',         # Enables tiling (internal blocks)
                            'BLOCKXSIZE=256',    # Width of tile
                            'BLOCKYSIZE=256',    # Height of tile
                            f'NUM_THREADS={thread_val}'
                            ]
        translate_options = gdal.TranslateOptions(format='GTiff',
                                                  creationOptions=creation_options)
        gdal.Translate(output_path, src_ds, options=translate_options)
        src_ds = None


        
    elif method == 'CCDSD':
        
        compressed_filepath = os.path.join(os.path.dirname(input_path), os.path.splitext(os.path.basename(input_path))[0])
        os.rename(input_path, compressed_filepath)
        decompressed_filepath = os.path.join(os.path.dirname(compressed_filepath), 'tmp')

        bpe.bpe.decode(compressed_filepath, decompressed_filepath)

        with open(decompressed_filepath, "rb") as f:
            decompressed = f.read()
        decompressed_img = np.frombuffer(decompressed, dtype=np.uint16).reshape(ds.RasterYSize, ds.RasterXSize)
        os.remove(decompressed_filepath)
        os.rename(compressed_filepath, input_path)
        
        # Save back to GeoTIF
        creation_options = [
                            'COMPRESS=NONE',     # NONE, LZW, DEFLATE, PACKBITS, JPEG, ZSTD, WEBP, LERC, LERC_DEFLATE, LERC_ZSTD, and LZMA
                            'TILED=YES',         # Enables tiling (internal blocks)
                            'BLOCKXSIZE=256',    # Width of tile
                            'BLOCKYSIZE=256',    # Height of tile
                            'BIGTIFF=YES',       # Controls BigTIFF usage. Options include YES, NO, IF_NEEDED, and IF_SAFER. Use YES for files over 4GB
                            f'NUM_THREADS={thread_val}'
                            ]
        driver = ds.GetDriver()
        out_ds = driver.Create(output_path, ds.RasterXSize, ds.RasterYSize, 1, ds.GetRasterBand(1).DataType, options=creation_options)
        out_ds.SetGeoTransform(ds.GetGeoTransform())
        out_ds.SetProjection(ds.GetProjection())
        out_ds.GetRasterBand(1).WriteArray(decompressed_img)
        out_ds = None
        
        
    
    
    ds = None
    
    print(f'Decompression complete: {output_path}')




###############################################################################################################################
# MAIN
###############################################################################################################################

if __name__ == '__main__':

    DST_PATH = str(OUTPUT_ROOT / compression_method)
    Path(DST_PATH).mkdir(parents=True, exist_ok=True)

    COMP_DST_PATH = os.path.join(DST_PATH, os.path.splitext(os.path.basename(SRC_PATH))[0] + '_compressed.' + compression_method)
    ds = compress_geotiff(SRC_PATH, COMP_DST_PATH, compression_method, num_threads)
    
    
    # Start timing and resource usage measurement
    start_time = time.perf_counter()
    usage_start = resource.getrusage(resource.RUSAGE_SELF)  # initial CPU/mem usage

    
    # Decompress the image
    DECOMP_DST_PATH = os.path.join(DST_PATH, os.path.splitext(os.path.basename(SRC_PATH))[0] + '_' + compression_method + '_decompressed.tif')
    decompress_to_tiff(ds, COMP_DST_PATH, DECOMP_DST_PATH, compression_method, num_threads)
    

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
    print('')
    print(f'Execution time: {elapsed_sec:.2f} seconds')
    print(f'Peak memory: {peak_mem_gb:.2f} GB')
    print(f'CPU time used: {cpu_time:.2f} seconds (approx {cpu_percent:.1f}% CPU utilization)')
    if compression_method == 'CCDSD' and num_threads == 'ALL_CPUS':
        print('    **** WARNING: CCDSD does not have any multithreading capability ****')


