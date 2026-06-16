#%% #import necessary libraries
import os
import sys
import glob
import pickle

import joblib
import spectral
from spectral import settings
# import spectral.io.envi as envi
# spectral.settings.envi_support_nonlowercase_params = False
settings.envi_support_nonlowercase_params = True

import time
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import classification_report, balanced_accuracy_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

import cv2
from scipy.signal import savgol_filter
import math
import random
from sklearn.mixture import GaussianMixture
   

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap
from skimage.segmentation import find_boundaries
from collections import Counter

#%% Developed functions for data extraction and processing
def process_hdr_files_and_store(folder):
    images = {}  # Dictionary to store images
    try:
        folder_path = Path(folder)
        if not folder_path.is_dir():
            print(f"Error: Folder '{folder}' not found.")
            return {}  # Return empty dictionary

        for subfolder_path in folder_path.iterdir():
            if subfolder_path.is_dir():
                subfolder_name = subfolder_path.name
                for hdr_file in subfolder_path.glob("*.hdr"):
                    try:
                        img = spectral.open_image(str(hdr_file))
                        images[subfolder_name] = img  # Store the image
                        print(f"Loaded image from {subfolder_name}")
                    except Exception as e:
                        print(f"Error opening or processing {hdr_file}: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")
        return {}  

    return images  

def get_bounds(x_lb,x_ub, y_lb, y_ub):
    row_bds = (y_lb, y_ub) 
    col_bds = (x_lb, x_ub) 
    return row_bds, col_bds

def process_subregion(image,
    x_lb, x_ub, y_lb, y_ub,
    bands_for_gray=[29, 19, 190],
    window_size=7,
    poly_order=2,
    blur_ksize=(5,5),
    otsu_thresh_offset=0,   
    morph_kernel_size=3,
    morph_dilate_iter=1,
    morph_erode_iter=3,
    display_plot = True
):

    # 1) Read hyperspectral subregion
    row_bds, col_bds = get_bounds(x_lb, x_ub, y_lb, y_ub)
    cube = image.read_subregion(row_bds, col_bds)
    cube = np.nan_to_num(cube, nan=0.0)

    # 2) Savitzky-Golay smoothing along the last axis (bands)
    smoothed_cube = savgol_filter(
        cube, window_length=window_size, polyorder=poly_order, axis=-1
    )

    # 3) Convert selected bands to a single grayscale image
    #    Option A: treat bands_for_gray as [Rband, Gband, Bband], then average
    #    Option B: pick just one band (e.g. band_for_gray=[40]).
    #    Below, we do "R,G,B" and then convert to grayscale.
    if len(bands_for_gray) == 1:
        # Just take that one band, scale to 8-bit
        single_band = smoothed_cube[:,:,bands_for_gray[0]]
        gray_img = to_8bit(single_band)
    else:
        # 3-band approach => treat them as RGB, then convert to grayscale
        R = smoothed_cube[:,:,bands_for_gray[0]]
        G = smoothed_cube[:,:,bands_for_gray[1]]
        B = smoothed_cube[:,:,bands_for_gray[2]]

        rgb = np.stack([R, G, B], axis=-1)  # shape (rows, cols, 3)
        rgb_8u = to_8bit(rgb)               # scale the 3 channels to 8-bit
        gray_img = cv2.cvtColor(rgb_8u, cv2.COLOR_BGR2GRAY)

    # 4) Blur + Otsu threshold
    blurred = cv2.GaussianBlur(gray_img, blur_ksize, 0)
    otsu_val, otsu_mask = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    # optional offset to raise or lower threshold
    thresh_val = min(max(otsu_val + otsu_thresh_offset, 0), 255)
    _, final_mask = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

    # 5) Morphological operations
    kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)
    # dilation
    for _ in range(morph_dilate_iter):
        final_mask = cv2.dilate(final_mask, kernel, iterations=1)
    # erosion
    for _ in range(morph_erode_iter):
        final_mask = cv2.erode(final_mask, kernel, iterations=1)

    # 6) Connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        final_mask, connectivity=8
    )
    centers = [(int(cx), int(cy)) for (cx, cy) in centroids[1:]]  
    
    if display_plot:
        plt.figure()
        plt.subplot(1,3,1)
        plt.imshow(gray_img, cmap='gray')
        plt.title("Grayscale from Cube")

        plt.subplot(1,3,2)
        plt.imshow(final_mask, cmap='gray')
        plt.title("Final Binary Mask")

        plt.subplot(1,3,3)
        plt.imshow(final_mask, cmap='gray')
        for (cx, cy) in centers:
            plt.plot(cx, cy, 'rx', markersize=7, markeredgewidth=1)
        plt.title(f"Blobs (num_labels={num_labels})")
        plt.show()

    return final_mask, centers, stats, labels, num_labels, cube


def to_8bit(arr):
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max == arr_min:
        # Avoid division by zero
        return np.zeros_like(arr, dtype=np.uint8)
    scaled = (arr - arr_min) / (arr_max - arr_min)
    scaled_8u = (scaled * 255).astype(np.uint8)
    return scaled_8u


def extract_valid_spectra_center_clusters(
    im_3d, 
    centers, 
    stats, 
    min_area, 
    do_plot=True
):
    """
    1) Filters out cluster centers if the cluster's area < min_area.
    2) Extracts 1D spectra from `im_3d` at those valid center coordinates.
    3) Plots them if do_plot=True.
    
    Args:
        im_3d (np.ndarray): shape (rows, cols, bands)
        centers (list of (cx, cy)): output from connectedComponentsWithStats
        stats (np.ndarray): shape (num_labels, 5), includes area in the 5th column
        min_area (int): area threshold
        do_plot (bool): if True, display a plot of the valid spectra
    Returns:
        valid_data (list of np.ndarray): each is 1D array (bands,) 
                                         containing the center pixel's spectrum
        valid_centers (list): (cx, cy) centers that meet area >= min_area
    """
    valid_data = []
    valid_centers = []
    valid_labels = []
    
    for label_idx in range(1, stats.shape[0]):
        area = stats[label_idx, cv2.CC_STAT_AREA]
        if area >= min_area:
            # Retrieve that label's center
            (cx, cy) = centers[label_idx - 1]  
            spectrum = im_3d[cy, cx, :]  
            
            valid_data.append(spectrum)
            valid_centers.append((cx, cy))
            valid_labels.append(label_idx)
    
    if do_plot and len(valid_data) > 0:
        plt.figure(figsize=(7, 5))
        for i, spec in enumerate(valid_data):
            cx, cy = valid_centers[i]
            plt.plot(spec, label=f"Center {i}: (x={cx}, y={cy})")
        plt.xlabel("Band Index")
        plt.ylabel("Intensity")
        plt.title(f"Spectra at Large Clusters (min_area={min_area})")
        plt.legend()
        plt.show()
    
    return valid_data, valid_centers, valid_labels


def valid_mean_spectra_clusters(im_3d, labels, stats, min_area):
    """
    For each connected component with area >= min_area:
      - Create a mask for that cluster
      - Extract all pixel spectra in that cluster
      - Compute the mean spectrum
    Returns:
      cluster_means: list of 1D np.ndarray (the average spectrum per cluster)
      valid_labels: list of label indices that were >= min_area
    """
    cluster_means = []
    valid_labels = []
    
    num_labels = stats.shape[0]
    for label_idx in range(1, num_labels):
        area = stats[label_idx, cv2.CC_STAT_AREA]
        if area >= min_area:
            valid_labels.append(label_idx)
    
    for label_idx in valid_labels:
        mask_2d = (labels == label_idx)
        
        pixel_spectra = im_3d[mask_2d, :]
        
        # Mean along the pixel axis => shape (bands,)
        mean_spec = pixel_spectra.mean(axis=0)
        cluster_means.append(mean_spec)
    
    return cluster_means, valid_labels

        
def plot_region(image, x_lb, x_ub, y_lb, y_ub,figsize=(5,5)):
    row_bds, col_bds = get_bounds(x_lb,x_ub, y_lb, y_ub)
    im = image.read_subregion(row_bds,col_bds)
    im = np.nan_to_num(im, nan=0.0)

    plt.figure(figsize=figsize)
    plt.imshow(im[:,:,40])
    plt.show()
    
def _choose_random_labels_spread(valid_labels, stats, n):
    """
    Example helper function to pick 'n' labels in a simple random manner.
    You can make this more sophisticated to enforce spatial spread.
    """
    # For now, just random sample them if more than n
    if len(valid_labels) > n:
        return random.sample(valid_labels, n)
    else:
        return valid_labels
    
def process_hyperspectral_subregion(
    image,
    x_lb,
    x_ub,
    y_lb,
    y_ub,
    window_size=7,
    poly_order=2,
    bands_for_gray=[29, 19, 190],
    blur_ksize=(5,5),
    otsu_thresh_offset=0.0,
    morph_kernel_size=1,
    morph_dilate_iter=1,
    morph_erode_iter=1,
    display_plot=False
):
    """
    Reads a subregion from the hyperspectral image, smooths and converts to grayscale,
    thresholds it, and computes connected components.

    Parameters
    ----------
    image : (object with .read_subregion) or np.ndarray
        Hyperspectral image object or data with shape (rows, cols, bands).
        Must support .read_subregion(row_bds, col_bds) if 'image' is an object.
    x_lb, x_ub, y_lb, y_ub : int
        Bounds for row (x) and column (y). Used by get_bounds or direct slicing.
    window_size : int
        Savitzky-Golay window length for smoothing.
    poly_order : int
        Savitzky-Golay polynomial order.
    bands_for_gray : list
        Either one band [b], or three bands [r, g, b] for generating the grayscale image.
    blur_ksize : tuple
        Kernel size for Gaussian blur in thresholding (e.g., (5,5)).
    otsu_thresh_offset : float
        Offset to add to Otsu's threshold (can be positive or negative).
    morph_kernel_size : int
        Size of the kernel (square) for morphological dilations and erosions.
    morph_dilate_iter : int
        Number of dilation iterations.
    morph_erode_iter : int
        Number of erosion iterations.
    display_plot : bool
        If True, display three plots:
          - The grayscale image
          - The final binary mask
          - The final mask with blob centroids overlaid

    Returns
    -------
    smoothed_cube : np.ndarray
        The subregion's hyperspectral cube, shape (rows_sub, cols_sub, bands).
        After applying Savitzky-Golay smoothing along the spectral axis.
    gray_img : np.ndarray
        The 2D grayscale image (uint8) derived from the subregion.
    final_mask : np.ndarray
        The final 2D binary mask (0 or 255) after thresholding and morphological ops.
    labels : np.ndarray
        2D connected component labels (same shape as final_mask).
    stats : np.ndarray
        Connected component stats from cv2.connectedComponentsWithStats.
    centroids : np.ndarray
        Array of centroids from cv2.connectedComponentsWithStats.

    Notes
    -----
    - Requires the helper functions:
         get_bounds(x_lb, x_ub, y_lb, y_ub) -> (row_bds, col_bds)
         to_8bit(data) -> convert float or 16-bit data to 8-bit range
       If you do not have these, you need to define or adapt them.
    - If 'image' is not an object supporting .read_subregion, you can directly slice
      from a NumPy array instead of using get_bounds.
    """

    # 1) Subregion extraction
    row_bds, col_bds = get_bounds(x_lb, x_ub, y_lb, y_ub)
    cube = image.read_subregion(row_bds, col_bds)  # If image is an object
    cube = np.nan_to_num(cube, nan=0.0)            # Replace any NaN with 0

    # 2) Spectral smoothing using Savitzky-Golay
    smoothed_cube = savgol_filter(
        cube, window_length=window_size, polyorder=poly_order, axis=-1
    )

    # 3) Convert to grayscale for blob detection
    if len(bands_for_gray) == 1:
        # Single-band approach
        single_band = smoothed_cube[:, :, bands_for_gray[0]]
        gray_img = to_8bit(single_band)
    else:
        # 3-band approach => treat them as RGB, then convert to grayscale
        R = smoothed_cube[:, :, bands_for_gray[0]]
        G = smoothed_cube[:, :, bands_for_gray[1]]
        B = smoothed_cube[:, :, bands_for_gray[2]]

        rgb = np.stack([R, G, B], axis=-1)  # shape (rows, cols, 3)
        rgb_8u = to_8bit(rgb)               # scale to 8-bit
        gray_img = cv2.cvtColor(rgb_8u, cv2.COLOR_BGR2GRAY)

    # 4) Thresholding (Otsu + optional offset)
    blurred = cv2.GaussianBlur(gray_img, blur_ksize, 0)
    otsu_val, _ = cv2.threshold(
        blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    thresh_val = min(max(otsu_val + otsu_thresh_offset, 0.0), 255)
    _, final_mask = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

    # 5) Morphological operations
    kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)
    for _ in range(morph_dilate_iter):
        final_mask = cv2.dilate(final_mask, kernel, iterations=1)
    for _ in range(morph_erode_iter):
        final_mask = cv2.erode(final_mask, kernel, iterations=1)

    # 6) Connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        final_mask, connectivity=8
    )

    # 7) display the results
    if display_plot:
        centers = [(int(cx), int(cy)) for (cx, cy) in centroids[1:]]

        plt.figure()
        plt.imshow(gray_img, cmap='gray')
        plt.title("Grayscale from Cube")

        plt.figure()
        plt.imshow(final_mask, cmap='gray')
        plt.title("Final Binary Mask")

        plt.figure()
        plt.imshow(final_mask, cmap='gray')
        for (cx, cy) in centers:
            plt.plot(cx, cy, 'rx', markersize=7, markeredgewidth=1)
        plt.title(f"Blobs (num_labels={num_labels})")
        plt.show()

    return smoothed_cube, gray_img, final_mask, labels, stats, centroids


def expand_spectra_in_blobs(
    smoothed_cube,
    labels,
    stats,
    n=10,
    x=50,
    p=20,
    q=200,
    variance_threshold=100,
    plot_results=True
):
    """
    Perform region expansion for up to 'n' blobs in the image, based on a
    'variance_threshold' logic where we keep pixels if their MSE from the current
    mean is above the threshold.

    Parameters
    ----------
    smoothed_cube : np.ndarray
        3D array (rows, cols, bands). The spectrally-smoothed hyperspectral data.
    labels : np.ndarray
        2D array (rows, cols), containing the connected component label for each pixel.
        Typically from `cv2.connectedComponentsWithStats(..., connectivity=8)`.
    stats : np.ndarray
        Output of `cv2.connectedComponentsWithStats`, shape (num_labels, 5).
        stats[i] = [x_min, y_min, width, height, area].
    n : int
        Number of blobs to process (maximum).
    x : int
        Minimum area threshold for a blob to be considered valid.
    p : int
        Minimum number of pixels to start the spectra bank (and also the minimum
        final region size).
    q : int
        Maximum number of pixels in the region after expansion.
    variance_threshold : float
        The MSE threshold logic: "If MSE > variance_threshold, add the pixel."
        (Based on your snippet. You could invert this if needed.)
    max_attempts : int
        Not heavily used in this snippet, but you could use it to retry expansions
        if you want. Here it's a placeholder for potential expansions.
    plot_results : bool
        If True, plot the mean and variance spectra for each final blob.

    Returns
    -------
    results : list of dict
        Each dict includes:
         - 'label_idx': int, the blob label index
         - 'region_pixels': list of (row, col) in the final region
         - 'mean_spectrum': 1D np.array (bands,)
         - 'var_spectrum': 1D np.array (bands,)
         - 'final_region_size': int, the number of pixels in the final region
    """
    # 1) Filter out small blobs by area >= x
    valid_labels = []
    for label_idx in range(1, stats.shape[0]):  # label 0 is background
        area = stats[label_idx, 4]
        if area >= x:
            valid_labels.append(label_idx)

    # If fewer valid blobs than n, reduce n
    if len(valid_labels) < n:
        print(f"Warning: Only {len(valid_labels)} feasible blobs (area>= {x}), reducing n to {len(valid_labels)}")
        n = len(valid_labels)

    # 2) Pick up to n labels from our valid set
    chosen_labels = _choose_random_labels_spread(valid_labels, stats, n)
    print("Chosen labels:", chosen_labels)

    # Prepare to store final results for each label
    results = []

    # For each chosen label, do the region expansion
    for label_idx in chosen_labels:
        print("\nProcessing blob label:", label_idx)
        blob_pixels = np.where(labels == label_idx)
        blob_pixels = list(zip(blob_pixels[0], blob_pixels[1]))  # (row, col) pairs
        blob_size = len(blob_pixels)
        print(f"  Blob size = {blob_size} pixels")

        # If the blob is smaller than p, skip it
        if blob_size < p:
            print(f"  Blob too small (< {p}), skipping.")
            continue

        # 2a) Randomly select p pixels from this blob
        initial_pixels = random.sample(blob_pixels, p)
        region_pixels = list(initial_pixels)

        # We'll store the spectra in a list to keep appending
        initial_spectra = [smoothed_cube[r, c, :] for (r, c) in initial_pixels]
        current_spectra = list(initial_spectra)

        # 2b) Visit every other pixel in the blob
        leftover_pixels = [px for px in blob_pixels if px not in region_pixels]
        print(f"  Checking {len(leftover_pixels)} leftover pixels in blob...")

        for (r, c) in leftover_pixels:
            # Stop if we reach q
            if len(region_pixels) >= q:
                print("  Reached maximum region size q. Stopping expansion.")
                break

            px_spectrum = smoothed_cube[r, c, :]

            # Compute the mean of current_spectra
            mean_spectrum = np.mean(current_spectra, axis=0)
            diff = px_spectrum - mean_spectrum
            mse = np.mean(diff**2)

            # "If MSE > variance_threshold, add it" (from your snippet)
            if mse > variance_threshold:
                region_pixels.append((r, c))
                current_spectra.append(px_spectrum)

        # 2c) Now we see how many pixels we ended up with
        final_region_size = len(region_pixels)
        if final_region_size < p:
            print(f"  Region expansion ended up with only {final_region_size} pixels (< {p}). Skipping.")
            continue

        # 2d) Compute mean & variance
        spectra_stack = np.array(current_spectra)  # shape => (m, bands)
        mean_spectrum = np.mean(spectra_stack, axis=0)
        var_spectrum = np.var(spectra_stack, axis=0)

        # 2e) Store the result
        result_dict = {
            'label_idx': label_idx,
            'region_pixels': region_pixels,
            'mean_spectrum': mean_spectrum,
            'spectra': spectra_stack,
            'var_spectrum': var_spectrum,
            'final_region_size': final_region_size
        }
        results.append(result_dict)
        print(f"  Final region size: {final_region_size}")
        print("  (Mean/Var spectra computed)")

    # Part 3: plot the results
    print("\n=== RESULTS SUMMARY ===")
    for i, res in enumerate(results):
        print(f"[{i+1}] Label {res['label_idx']} => Region size: {res['final_region_size']}")
        # If you want more prints here, uncomment below
        # print("    Mean spectrum (first 5 bands):", res['mean_spectrum'][:5])
        # print("    Var  spectrum (first 5 bands):",  res['var_spectrum'][:5])

    if plot_results:
        for i, res in enumerate(results):
            plt.figure()
            plt.plot(res['mean_spectrum'], label="Mean Spectrum")
            plt.plot(res['var_spectrum'], label="Variance Spectrum")
            plt.title(f"Label {res['label_idx']} (Region size = {res['final_region_size']})")
            plt.legend()
            plt.show()

    return results



def apply_mask_and_extract_spectra(hyperspectral_cube, mask, wavelengths = None, group_name = 'material'):
    """
    Applies a 2D mask to a 3D hyperspectral cube and returns a 2D array 
    of extracted spectra.

    Parameters
    ----------
    hyperspectral_cube : np.ndarray
        3D array of shape (rows, cols, bands).
    mask : np.ndarray
        2D array of shape (rows, cols). Can be boolean (True/False) 
        or binary (0 or 255). All non-zero values will be treated 
        as "active" pixels.

    Returns
    -------
    extracted_spectra : np.ndarray
        2D array of shape (num_active_pixels, bands). Each row corresponds 
        to the full spectral signature for one active pixel.
    """

    # Ensure mask is boolean: treat any non-zero as active
    mask_bool = mask != 0

    # Extract the row, col indices where mask is "True"
    active_indices = np.argwhere(mask_bool)
    # active_indices will be an N×2 array of [row, col] pairs for active pixels

    # Use advanced indexing to extract all bands for these active pixels
    # active_indices[:, 0] = rows of active pixels
    # active_indices[:, 1] = cols of active pixels
    extracted_spectra = hyperspectral_cube[active_indices[:, 0], 
                                           active_indices[:, 1], :]
    df = pd.DataFrame(extracted_spectra, columns=wavelengths)
    df.insert(loc=0,column='Group', value=group_name)
    # df.head()
    # print(len(df))

    return df


def dynamic_k_for_area(area, alpha=0.2, k_min=1, k_max=None):
    """
    Example formula for determining how many clusters to use
    given the area of a connected component.
    """
    k = int(math.floor(alpha * math.sqrt(area)))
    k = max(k_min, k)
    if k_max is not None:
        k = min(k, k_max)
    return k

def get_dis_spectra_gmm(
    smoothed_cube,
    labels,
    stats,
    n=10,
    x=50,
    p=20,
    q=200,
    variance_threshold=100,
    alpha=0.2,  # scaling factor for dynamic_k_for_area => k ~ alpha*sqrt(area)
    k_min=2,
    k_max=None,
    plot_results=False,
    display_cluster_map=True,
    print_summary=True
):
    """
    Uses GaussianMixture instead of KMeans for 
    clustering each label's pixel coordinates. Then expands each cluster based on
    variance_threshold.

    Parameters
    ----------
    smoothed_cube : np.ndarray
        (rows, cols, bands) array of hyperspectral data.
    labels : np.ndarray
        2D label array from e.g. cv2.connectedComponentsWithStats(...).
    stats : np.ndarray
        Stats from connectedComponentsWithStats. stats[i,4] is area of label i.
    n : int
        Max number of labels to process.
    x : int
        Minimum area threshold for a label to be considered valid.
    p : int
        Number of initial pixels to pick near cluster center.
    q : int
        Maximum region size for expansion step.
    variance_threshold : float
        MSE threshold to include a pixel in the expanded region.
    alpha : float
        Scaling factor for dynamic_k_for_area => approximate number of clusters.
    k_min, k_max : int
        Bounds for the number of mixture components in GMM.
    plot_results : bool
        If True, plots final expanded clusters.
    display_cluster_map : bool
        If True, build a "cluster map" of all label pixels by GMM cluster ID
        and show it with visualize_cluster_map.
    print_summary : bool
        If True, prints out debugging info about cluster sizes and final expansions.

    Returns
    -------
    results : dict
        results[label_idx] = {
            'k': number_of_components,
            'clusters': {
                cluster_i: {
                    'center': (mean_row, mean_col),
                    'region_pixels': list of (row, col),
                    'spectra_stack': np.ndarray (region_size, bands),
                    'mean_spectrum': 1D array,
                    'var_spectrum': 1D array
                },
                ...
            }
        }
    """

    # 1) Filter out small blobs by area >= x
    valid_labels = []
    for label_idx in range(1, stats.shape[0]):  # label 0 is background
        area = stats[label_idx, 4]
        if area >= x:
            valid_labels.append(label_idx)

    # If fewer valid blobs than n, reduce n
    if len(valid_labels) < n:
        print(f"Warning: Only {len(valid_labels)} feasible blobs (area>= {x}). Reducing n to {len(valid_labels)}.")
        n = len(valid_labels)

    rows, cols = labels.shape
    # Collect all pixel coords once
    all_coords = np.column_stack(np.where(labels >= 0))  # shape (N,2)

    results = {}
    # k_no = 0

    # 2) Main loop for each valid label
    for label_idx in valid_labels:
        area = stats[label_idx, 4]
        # Decide how many GMM components to use
        k = dynamic_k_for_area(area, alpha=alpha, k_min=k_min, k_max=k_max)

        # Extract pixel coords for this label
        label_coords = all_coords[labels[all_coords[:,0], all_coords[:,1]] == label_idx]
        num_pixels = label_coords.shape[0]
        if num_pixels == 0:
            continue

        # If k > number of pixels, clamp it
        k = min(k, num_pixels)
        # k_no += k

        # 2a) Fit GMM for this label
        if num_pixels > 1 and k > 1:
            gmm = GaussianMixture(n_components=k, random_state=0)
            gmm.fit(label_coords)
            cluster_labels = gmm.predict(label_coords)  # each pixel's cluster ID
            cluster_centers = gmm.means_                # shape (k, 2)
        else:
            # If there's only 1 pixel or k=1, "fake" a single cluster
            k = 1
            cluster_labels = np.zeros(num_pixels, dtype=int)
            cluster_centers = np.mean(label_coords, axis=0, keepdims=True)

        label_result = {'k': k, 'clusters': {}}

        # 2b) For each mixture component, do your "expansion" step
        for cluster_i in range(k):
            # The coords belonging to this cluster
            cluster_coords = label_coords[cluster_labels == cluster_i]
            if cluster_coords.shape[0] == 0:
                continue

            # GMM center
            centroid = cluster_centers[cluster_i]  # (row_mean, col_mean)

            # Pick p initial pixels near the centroid
            if cluster_coords.shape[0] <= p:
                initial_pixels = cluster_coords
            else:
                dist2 = np.sum((cluster_coords - centroid)**2, axis=1)
                idx_sort = np.argsort(dist2)  # ascending distance
                initial_pixels = cluster_coords[idx_sort[:p]]

            region_pixels = list(map(tuple, initial_pixels))  # e.g. [(r, c), ...]
            region_spectra = [smoothed_cube[r, c, :] for (r, c) in region_pixels]

            # leftover coords (exclude initial)
            leftover_mask = ~np.isin(cluster_coords, initial_pixels).all(axis=1)
            leftover = cluster_coords[leftover_mask]
            leftover = list(map(tuple, leftover))

            # Expand region if MSE vs current mean > variance_threshold
            for (r, c) in leftover:
                if len(region_pixels) >= q:
                    # Reached max region size
                    break
                px_spectrum = smoothed_cube[r, c, :]
                current_mean = np.mean(region_spectra, axis=0)
                diff = px_spectrum - current_mean
                mse = np.mean(diff**2)
                if mse > variance_threshold:
                    region_pixels.append((r, c))
                    region_spectra.append(px_spectrum)

            final_size = len(region_pixels)
            if final_size == 0:
                continue

            if print_summary:
                print(f"Label {label_idx}, cluster {cluster_i}, final region size = {final_size}")

            # Summaries
            spectra_stack = np.array(region_spectra)
            mean_spectrum = np.mean(spectra_stack, axis=0)
            var_spectrum  = np.var(spectra_stack, axis=0)

            label_result['clusters'][cluster_i] = {
                'center': tuple(centroid),
                'region_pixels': region_pixels,
                'spectra_stack': spectra_stack,
                'mean_spectrum': mean_spectrum,
                'var_spectrum': var_spectrum,
            }

        results[label_idx] = label_result

    # 3) Print summary
    # print(k_no)
    if print_summary:
        print("\n=== RESULTS SUMMARY ===")
        for i, (lbl, label_data) in enumerate(results.items(), start=1):
            k_used = label_data['k']
            print(f"[{i}] Label {lbl}, k={k_used}")
            for c_i, c_data in label_data['clusters'].items():
                r_size = len(c_data['region_pixels'])
                print(f"   cluster {c_i}: region size = {r_size}")

    # 4) Build a cluster map for all label pixels 
    if display_cluster_map:
        cluster_map = build_cluster_map_from_gmm(
            labels=labels,
            stats=stats,
            smoothed_cube=smoothed_cube,
            valid_labels=valid_labels,
            alpha=alpha,
            k_min=k_min,
            k_max=k_max
        )
        visualize_cluster_map(cluster_map, base_image=None)  # same function as before

    # 5) Plot expansions
    if plot_results:
        # Show expanded clusters with random colors
        cluster_map_expanded = build_cluster_map(results, shape=(labels.shape[0], labels.shape[1]))
        visualize_filled_clusters(cluster_map_expanded, base_image=None)

        # Plot mean & variance spectra
        for lbl, label_data in results.items():
            for cluster_i, cinfo in label_data['clusters'].items():
                plt.figure()
                plt.plot(cinfo['mean_spectrum'], label='Mean Spectrum')
                plt.plot(cinfo['var_spectrum'], label='Variance Spectrum')
                plt.title(f"Label {lbl}, cluster {cluster_i}, size={len(cinfo['region_pixels'])}")
                plt.legend()
                plt.show()

    return results


def build_cluster_map_from_gmm(labels, stats, smoothed_cube, valid_labels, alpha=0.2, k_min=1, k_max=None):
    """
    Build a 2D array (cluster_map) in which each pixel of every valid label is 
    assigned a unique integer, based on the GMM cluster ID.

    1) For each label in valid_labels:
       - Decide how many GMM components to use => k
       - Fit GMM on all pixel coords in that label
       - For each cluster c in [0..k-1], assign a new region_id

    2) cluster_map[r, c] = region_id (>=1)
       0 if pixel is outside the valid labels.

    Parameters
    ----------
    labels : np.ndarray
        2D array from connectedComponentsWithStats.
    stats : np.ndarray
        Output from cv2.connectedComponentsWithStats.
    smoothed_cube : np.ndarray
        (rows, cols, bands) hyperspectral data (only used to find shape, doesn't do expansions).
    valid_labels : list of int
        The label indices we consider.
    alpha : float
        Used by dynamic_k_for_area => approximate # of clusters.
    k_min, k_max : int
        Bounds for # of GMM components.
    
    Returns
    -------
    cluster_map : np.ndarray (int), same shape as labels
        Each region = unique ID. 0 => not in any valid label or cluster.
    """
 
    rows, cols = labels.shape
    cluster_map = np.zeros((rows, cols), dtype=int)

    all_coords = np.column_stack(np.where(labels >= 0))  # shape (N, 2)
    region_id = 0

    for label_idx in valid_labels:
        area = stats[label_idx, 4]
        k = dynamic_k_for_area(area, alpha=alpha, k_min=k_min, k_max=k_max)

        # Gather coords for this label
        label_coords = all_coords[labels[all_coords[:,0], all_coords[:,1]] == label_idx]
        num_pixels = label_coords.shape[0]
        if num_pixels < 1:
            continue

        k = min(k, num_pixels)

        # Fit GMM
        if num_pixels > 1 and k > 1:
            gmm = GaussianMixture(n_components=k, random_state=0)
            gmm.fit(label_coords)
            cluster_labels = gmm.predict(label_coords)
        else:
            # Single cluster
            k = 1
            cluster_labels = np.zeros(num_pixels, dtype=int)

        # For each cluster c in 0..k-1, assign a unique region_id
        for c in range(k):
            region_id += 1
            c_coords = label_coords[cluster_labels == c]
            for (r, cc) in c_coords:
                cluster_map[r, cc] = region_id

    return cluster_map


def visualize_filled_clusters(cluster_map, base_image=None):
    """
    Show each local region (cluster) in a distinct color.

    cluster_map : 2D np.ndarray of int, shape (rows, cols)
        0 => background; 1..max => different local clusters.
    base_image : 2D or 3D array (optional)
        If provided, we can overlay boundaries on top of a grayscale or RGB image.
        If None, we'll just show the labeled regions directly.
    """

    # Make a discrete colormap with one color per integer label
    # If region IDs go from 1..N, we need N+1 entries (entry 0 for background).
    max_id = cluster_map.max()
    # For a “random” set of distinct colors:
    rand_colors = np.random.rand(max_id+1, 3)
    rand_colors[0] = [0, 0, 0]  # background = black (or any color you like)
    discrete_cmap = ListedColormap(rand_colors)

    if base_image is None:
        # (A) Just show the cluster map with distinct colors
        plt.figure(figsize=(6, 8))
        plt.imshow(cluster_map, cmap=discrete_cmap, interpolation='nearest')
        plt.title("Colored Local Regions")
        plt.axis('on')
        plt.show()
    else:
        # (B) Overlay boundaries on top of a base image
        #     1. show the base image
        plt.figure(figsize=(6, 8))
        if base_image.ndim == 2:
            plt.imshow(base_image, cmap='gray')
        else:
            plt.imshow(base_image)  # assume RGB

        #     2. find region boundaries
        boundaries = find_boundaries(cluster_map, connectivity=1)
        #     3. overlay in color (e.g. red) with some alpha
        plt.imshow(boundaries, cmap='hot', alpha=0.7)  
        # or you could use a colormap with alpha to see them as lines

        plt.title("Local Regions with Boundaries")
        plt.axis('on')
        plt.show()


def build_cluster_map(results, shape):
    """
    Build a 2D label array where each local cluster has a unique integer ID.
    'results' is the output of your multi-level expansion or k-means pipeline.
    shape is (rows, cols).

    Returns
    -------
    cluster_map : np.ndarray of shape (rows, cols), dtype=int
        0 means background; 1..N are different local clusters.
    """
    cluster_map = np.zeros(shape, dtype=int)
    region_id = 0

    for label_idx, label_data in results.items():
        for cluster_i, cdata in label_data['clusters'].items():
            region_id += 1
            for (r, c) in cdata['region_pixels']:
                cluster_map[r, c] = region_id

    return cluster_map


def build_cluster_map_from_kmeans(labels, stats, smoothed_cube, valid_labels, alpha=0.2, k_min=1, k_max=None):
    """
    For each valid label:
      - Collect all pixel coords (label_coords).
      - Compute k = some function of area (like alpha * sqrt(area)).
      - Run KMeans on all label_coords -> cluster_labels
      - Write the cluster assignments to 'cluster_map' so every pixel is assigned a unique ID.

    Returns
    -------
    cluster_map : 2D np.ndarray, same shape as labels
      Each pixel in valid labels is assigned an integer ID identifying (label_idx, cluster).
      0 is background or invalid label.
    """
    rows, cols = labels.shape
    cluster_map = np.zeros((rows, cols), dtype=int)

    region_id = 0  # unique ID that increments for each cluster in each label

    # Precompute all coords just once
    all_coords = np.column_stack(np.where(labels >= 0))  # shape (N, 2)

    for label_idx in valid_labels:
        # 1) gather coords for this label
        label_coords = all_coords[labels[all_coords[:,0], all_coords[:,1]] == label_idx]
        if label_coords.shape[0] < 1:
            continue

        # 2) compute area => pick number of clusters
        area = stats[label_idx, 4]
        k = int(np.floor(alpha * np.sqrt(area)))
        k = max(k_min, k)
        if k_max is not None:
            k = min(k, k_max)
        k = min(k, label_coords.shape[0])  # can't exceed number of pixels

        # 3) run KMeans on all label coords
        if label_coords.shape[0] == 1 or k <= 1:
            # trivial case: only 1 cluster for entire region
            cluster_labels = np.zeros(label_coords.shape[0], dtype=int)
            k = 1
        else:
            kmeans = KMeans(n_clusters=k, random_state=0)
            kmeans.fit(label_coords)
            cluster_labels = kmeans.labels_

        # 4) assign each cluster a unique region_id
        #    we have k clusters in this label, so do one region_id per cluster
        for c in range(k):
            region_id += 1
            # find the pixels that belong to cluster c
            c_idx = (cluster_labels == c)
            c_coords = label_coords[c_idx]
            # fill cluster_map with region_id
            for (r, co) in c_coords:
                cluster_map[r, co] = region_id

    return cluster_map


def visualize_cluster_map(cluster_map, base_image=None):
    """
    Show each cluster as a distinct color fill. 
    If base_image is provided, we can overlay boundaries, etc.
    """

    max_label = cluster_map.max()
    # random colors for each ID
    colors = np.random.rand(max_label+1, 3)
    colors[0] = [0,0,0]  # background or "unlabeled" as black
    cmap = ListedColormap(colors)

    plt.figure(figsize=(6, 8))

    if base_image is None:
        # Show cluster map alone
        plt.imshow(cluster_map, cmap=cmap, interpolation='nearest')
        plt.title("Colored Local Regions")
    else:
        # You can overlay or do label2rgb approach if desired
        # For example:
        from skimage.color import label2rgb
        overlay = label2rgb(cluster_map, image=base_image, bg_label=0, alpha=0.4, colors=colors[1:])
        plt.imshow(overlay)
        plt.title("Overlay: Full KMeans Regions on Base Image")

    plt.axis('on')
    plt.show()
    


def create_material_label_cluster_dataframe(results, wavelengths, material):
    """
    Create a DataFrame with one row per cluster, storing the mean and variance
    spectra for that cluster.

    Parameters
    ----------
    results : dict
        The dictionary returned by get_dis_spectra_gmm().
        Example structure:
           results[label_idx] = {
               'k': <number_of_clusters>,
               'clusters': {
                   cluster_i: {
                       'center': (mean_row, mean_col),
                       'region_pixels': [...],
                       'spectra_stack': np.ndarray,
                       'mean_spectrum': np.ndarray,
                       'var_spectrum': np.ndarray
                   },
                   ...
               }
           }
    wavelengths : list or np.ndarray
        List of wavelength values (same length as the spectral axis).
    material : str
        Name or identifier for the material.

    Returns
    -------
    df : pd.DataFrame
        Columns:
          - 'material'
          - 'label_idx'
          - 'cluster_i'
          - Each wavelength as a column, storing the mean spectral value
          - Each wavelength prefixed with "var_", storing the variance
    """
    rows = []

    for label_idx, label_data in results.items():
        k = label_data.get('k', 0)
        clusters = label_data.get('clusters', {})
        for cluster_i, cinfo in clusters.items():
            mean_spectrum = cinfo['mean_spectrum']
            var_spectrum = cinfo['var_spectrum']

            # Base dictionary for this cluster
            row_data = {
                'material': material,
                'label_idx': label_idx,
                'cluster_i': cluster_i,
                'k': k
            }

            # Insert mean spectrum columns
            for i, wl in enumerate(wavelengths):
                row_data[wl] = mean_spectrum[i]

            # Insert variance spectrum columns
            for i, wl in enumerate(wavelengths):
                row_data[f"var_{wl}"] = var_spectrum[i]

            rows.append(row_data)

    df = pd.DataFrame(rows)
    return df


def create_material_label_spectra_dataframe(results, wavelengths, material):
    """
    Create a DataFrame with one row per pixel's spectrum in each cluster.

    Parameters
    ----------
    results : dict
        Dictionary returned by get_dis_spectra_gmm().
    wavelengths : list or np.ndarray
        List of wavelength values (same length as the spectral axis).
    material : str
        Name or identifier for the material.

    Returns
    -------
    df : pd.DataFrame
        Columns:
          - 'material'
          - 'label_idx'
          - 'cluster_i'
          - Each wavelength as a column, storing the pixel-level spectral value
    """
    rows = []

    for label_idx, label_data in results.items():
        clusters = label_data.get('clusters', {})
        for cluster_i, cinfo in clusters.items():
            spectra_stack = cinfo.get('spectra_stack', None)

            # Make sure we have valid spectra
            if spectra_stack is None or len(spectra_stack) == 0:
                continue

            # Each row in spectra_stack is a single pixel's spectrum
            for spec in spectra_stack:
                row_data = {
                    'material': material,
                    'label_idx': label_idx,
                    'cluster_i': cluster_i
                }
                # Insert spectral values for each wavelength
                for i, wl in enumerate(wavelengths):
                    row_data[wl] = spec[i]

                rows.append(row_data)

    df = pd.DataFrame(rows)
    return df

def get_modal_prediction_per_label(
    df_preds,
    label_col="label",
    prediction_col="predicted_label",
    modal_col="modal_predicted_label"
):
    """
    Computes the most frequent (mode) predicted label for each label in df_preds.
    Returns a DataFrame with one row per label: [label, modal_predicted_label].

    Parameters
    ----------
    df_preds : pd.DataFrame
        Must contain columns: [label_col, prediction_col].
        Typically the output of predict_mlp_on_high_var_pixels.
    label_col : str
        Name of the column representing the original label or group.
    prediction_col : str
        Column containing the model's predicted labels for each row.
    modal_col : str
        The name of the column where the most common predicted label will be stored.

    Returns
    -------
    df_mode : pd.DataFrame
        Has two columns: [label_col, modal_col].
        Each row is one unique label from df_preds, with its most common
        predicted label.
    """

    # Group by label, find the predicted_label that occurs most frequently
    # For ties, .agg(lambda x: x.value_counts().index[0]) picks the first
    df_mode = (
        df_preds.groupby(label_col)[prediction_col]
        .agg(lambda x: x.value_counts().index[0])
        .reset_index(name=modal_col)
    )

    return df_mode


def pick_high_variance_pixels(
    smoothed_cube,
    labels,
    stats,
    p=20,
    x=50,
    wavelengths=None,
    print_summary=True
):
    """
    For each valid label (with area >= x), picks up to p pixels whose spectra
    have the highest variance along the spectral axis. Returns a single DataFrame
    where the first column is 'label' and the remaining columns are from 'wavelengths'.

    Parameters
    ----------
    smoothed_cube : np.ndarray
        (rows, cols, bands) array of hyperspectral data.
    labels : np.ndarray
        2D label array from e.g. cv2.connectedComponentsWithStats(...).
    stats : np.ndarray
        Stats from connectedComponentsWithStats. stats[i, 4] is area of label i.
    p : int
        Number of pixels to pick per label (based on highest spectral variance).
    x : int
        Minimum area threshold for a label to be considered valid.
    wavelengths : list or array, optional
        List of wavelength values (e.g., [900, 910, 920, ...]) matching the spectral axis.
        If None, will generate generic column names: band_0, band_1, ...
    print_summary : bool
        If True, prints out how many pixels were chosen for each label.

    Returns
    -------
    df : pd.DataFrame
        DataFrame of shape (N_rows, 1 + num_bands). Columns:
          - 'label'
          - one column per wavelength in the exact order of 'wavelengths'
        Each row corresponds to one chosen pixel with high variance for that label.
    """

    if wavelengths is None:
        # Default to band_0, band_1, ...
        num_bands = smoothed_cube.shape[2]
        wavelengths = [f"band_{i}" for i in range(num_bands)]
    else:
        # Ensure it's a list (in case it's a NumPy array)
        wavelengths = list(wavelengths)
    
    # We'll store all spectra in these lists
    all_labels = []      # will hold label for each chosen pixel
    all_spectra = []     # will hold the spectral row (numpy array) for each chosen pixel
    
    # 1) Identify valid labels: area >= x
    valid_labels = []
    for label_idx in range(1, stats.shape[0]):  # label 0 is background
        area = stats[label_idx, 4]
        if area >= x:
            valid_labels.append(label_idx)

    # 2) Gather all (row, col) coords of labeled pixels
    all_coords = np.column_stack(np.where(labels >= 0))  # shape (N, 2)

    # 3) For each valid label, pick top p pixels with highest spectral variance
    for label_idx in valid_labels:
        label_coords = all_coords[labels[all_coords[:, 0], all_coords[:, 1]] == label_idx]
        num_pixels = label_coords.shape[0]
        if num_pixels == 0:
            continue

        # Compute variance across the spectral axis for each pixel
        variances = np.empty(num_pixels, dtype=np.float32)
        for i, (r, c) in enumerate(label_coords):
            spectrum = smoothed_cube[r, c, :]  # shape (bands,)
            variances[i] = np.var(spectrum)

        # Sort indices by variance descending, pick top p
        idx_sort = np.argsort(-variances)  # negative => descending sort
        top_indices = idx_sort[:p] if num_pixels >= p else idx_sort

        # Collect the chosen pixels' data
        chosen_count = len(top_indices)
        for idx_chosen in top_indices:
            r, c = label_coords[idx_chosen]
            spectrum = smoothed_cube[r, c, :]
            all_labels.append(label_idx)
            all_spectra.append(spectrum)  # shape (bands,)

        if print_summary:
            print(f"Label {label_idx}: total pixels={num_pixels}, selected={chosen_count}")

    # 4) Build one DataFrame
    # Convert all_spectra to a 2D array => (n_selected, bands)
    all_spectra_arr = np.array(all_spectra, dtype=np.float32)
    
    # Create DataFrame with spectral columns
    df = pd.DataFrame(all_spectra_arr, columns=wavelengths)
    
    # Insert the label column at the front
    df.insert(loc=0, column='label', value=all_labels)

    return df


def repeat_procedure_for_z_times_MLP_raw_only(
    z,
    n,
    y_lb,
    y_ub,
    material_names,
    loaded_images,
    wavelengths17,
    mlp_model,
    scaler,
    label_encoder,
    device,
    mlp_preds,
    true_labels
):
    for i in range(z):
        material = material_names[n]
        main = loaded_images.get(material)

        try:
            smoothed_cube, _, _, labels, stats, _ = process_hyperspectral_subregion(
                image=main,
                x_lb=32,
                x_ub=295,
                y_lb=y_lb,
                y_ub=y_ub,
                window_size=7,
                poly_order=2,
                bands_for_gray=[29, 19, 190],
                blur_ksize=(5, 5),
                otsu_thresh_offset=0.0,
                morph_kernel_size=1,
                morph_dilate_iter=1,
                morph_erode_iter=1,
                display_plot=False
            )
        except ValueError as e:
            print(f"[Iteration {i+1}] ValueError: {e}. Skipping.")
            y_lb += 200
            y_ub += 200
            continue

        if smoothed_cube.size == 0 or stats.shape[0] < 2:
            print(f"[Iteration {i+1}] Empty region or no valid labels.")
            y_lb += 200
            y_ub += 200
            continue

        # Pick high-variance pixels
        ad = pick_high_variance_pixels(
            smoothed_cube, labels, stats, p=20, x=50, wavelengths=wavelengths17, print_summary=False
        )

        if ad.empty:
            print(f"[Iteration {i+1}] No high-variance pixels found.")
            y_lb += 200
            y_ub += 200
            continue

        # Predict with CNN2D on raw spectra
        df_preds = []
        for _, row in ad.iterrows():
            label = row["label"]
            spectrum = row.drop("label").values.reshape(1, -1)
            scaled = scaler.transform(spectrum)  # shape (1, 208)
            X_deriv1 = savgol_filter(scaled, window_length=7, polyorder=2, deriv=1)
            X_p = standard_normal_variate(X_deriv1)
            
            
            # Predict
            pred_label = mlp_model.predict(X_p)[0]
            decoded_label = label_encoder.inverse_transform([pred_label])[0]

            df_preds.append((label, decoded_label))

        # Aggregate modal prediction per label
        df_preds = pd.DataFrame(df_preds, columns=["label", "predicted_label"])
        df_mode = get_modal_prediction_per_label(df_preds)

        # Append results
        mlp_preds.extend(df_mode["modal_predicted_label"].tolist())
        true_labels.extend([material] * len(df_mode))

        print(f"[Iteration {i+1}] Added {len(df_mode)} predictions.")
        y_lb += 200
        y_ub += 200

    print("Finished MLP Raw Spectra pipeline.")
# %% Get image files
NIR1700 = "D:/INL Project/NIR17"
NIR17 = process_hdr_files_and_store(NIR1700)

NIR2200 = "D:/INL Project/NIR22"
NIR22 = process_hdr_files_and_store(NIR2200)

# %% Wavelengths for 17-band and 22-band cameras
loaded_data = np.load('wavelength_data17.npz')
wavelengths17 = loaded_data['wavelength']

loaded_data = np.load('wavelength_data22.npz')
wavelengths22 = loaded_data['wavelength']

# %% material locations
material_names = ['amazon_film', 'brown_paper', 'brown_pckg_papr', 'bubble_wrap', 'cardboard', 'foam', 'glossy', 'grocery', 'hdpe', 'metal', 'misc', 'newspaper', 'other', 'other_film', 'over_pkg', 'paper', 'pp', 'thick_film', 'tissue_paper', 'transparent', 'trash', 'wood']

#material region location for NIR17, avoiding the spectraton plate
material_specs_17 = [
    {'n': 0, 'no': 0, 'material': 'amazon_film', 'y_lb': 3200, 'y_up': 6500},
    {'n': 1, 'no': 0, 'material': 'brown_paper', 'y_lb': 3000, 'y_up': 8000},
    {'n': 2, 'no': 0, 'material': 'brown_pckg_papr', 'y_lb': 3500, 'y_up': 8000},
    {'n': 3, 'no': 0, 'material': 'bubble_wrap', 'y_lb': 3000, 'y_up': 6000},
    {'n': 4, 'no': 0, 'material': 'cardboard', 'y_lb': 3000, 'y_up': 6000},
    {'n': 4, 'no': 1, 'material': 'cardboard', 'y_lb': 6500, 'y_up': 8000},
    {'n': 5, 'no': 0, 'material': 'foam', 'y_lb': 4000, 'y_up': 8000},
    {'n': 6, 'no': 0, 'material': 'glossy', 'y_lb': 4000, 'y_up': 6000},
    {'n': 6, 'no': 1, 'material': 'glossy', 'y_lb': 6500, 'y_up': 8000},
    {'n': 7, 'no': 0, 'material': 'grocery', 'y_lb': 4000, 'y_up': 8000},
    {'n': 8, 'no': 0, 'material': 'hdpe', 'y_lb': 4000, 'y_up': 6000},
    {'n': 8, 'no': 1, 'material': 'hdpe', 'y_lb': 6800, 'y_up': 8000},
    {'n': 9, 'no': 0, 'material': 'metal', 'y_lb': 4100, 'y_up': 8000},
    {'n': 10, 'no': 0, 'material': 'misc', 'y_lb': 2000, 'y_up': 3500},
    {'n': 10, 'no': 1, 'material': 'misc', 'y_lb': 4000, 'y_up': 5300},
    {'n': 10, 'no': 2, 'material': 'misc', 'y_lb': 5800, 'y_up': 7100},
    {'n': 10, 'no': 3, 'material': 'misc', 'y_lb': 7500, 'y_up': 9000},
    {'n': 11, 'no': 0, 'material': 'newspaper', 'y_lb': 5400, 'y_up': 10000},
    {'n': 12, 'no': 0, 'material': 'other', 'y_lb': 2800, 'y_up': 7000},
    {'n': 12, 'no': 1, 'material': 'other', 'y_lb': 7400, 'y_up': 10000},
    {'n': 13, 'no': 0, 'material': 'other_film', 'y_lb': 2800, 'y_up': 7700},
    {'n': 13, 'no': 1, 'material': 'other_film', 'y_lb': 8000, 'y_up': 10000},
    {'n': 14, 'no': 0, 'material': 'over_pkg', 'y_lb': 2800, 'y_up': 8100},
    {'n': 15, 'no': 0, 'material': 'paper', 'y_lb': 2500, 'y_up': 7500},
    {'n': 15, 'no': 1, 'material': 'paper', 'y_lb': 8000, 'y_up': 10000},
    {'n': 16, 'no': 0, 'material': 'pp', 'y_lb': 4200, 'y_up': 5200},
    {'n': 17, 'no': 0, 'material': 'thick_film', 'y_lb': 3000, 'y_up': 10000},
    {'n': 18, 'no': 0, 'material': 'tissue_paper', 'y_lb': 2600, 'y_up': 6400},
    {'n': 18, 'no': 1, 'material': 'tissue_paper', 'y_lb': 6900, 'y_up': 10000},
    {'n': 19, 'no': 0, 'material': 'transparent', 'y_lb': 2500, 'y_up': 6300},
    {'n': 19, 'no': 1, 'material': 'transparent', 'y_lb': 6800, 'y_up': 10000},
    {'n': 20, 'no': 0, 'material': 'trash', 'y_lb': 3300, 'y_up': 9100},
    {'n': 21, 'no': 0, 'material': 'wood', 'y_lb': 2900, 'y_up': 6000}
]

#material region location for NIR22, avoiding the spectraton plate
material_specs_22 = [
    {'n': 0, 'no': 0, 'material': 'amazon_film', 'y_lb': 2950, 'y_up': 5800},
    {'n': 0, 'no': 1, 'material': 'amazon_film', 'y_lb': 6000, 'y_up': 8600},
    {'n': 1, 'no': 0, 'material': 'brown_paper', 'y_lb': 2600, 'y_up': 3300},
    {'n': 1, 'no': 1, 'material': 'brown_paper', 'y_lb': 3600, 'y_up': 8600},
    {'n': 2, 'no': 0, 'material': 'brown_pckg_papr', 'y_lb': 3800, 'y_up': 9500},
    {'n': 3, 'no': 0, 'material': 'bubble_wrap', 'y_lb': 2850, 'y_up': 6100},
    {'n': 3, 'no': 1, 'material': 'bubble_wrap', 'y_lb': 6500, 'y_up': 8500},
    {'n': 4, 'no': 0, 'material': 'cardboard', 'y_lb': 3700, 'y_up': 6300},
    {'n': 4, 'no': 1, 'material': 'cardboard', 'y_lb': 6850, 'y_up': 10000},
    {'n': 5, 'no': 0, 'material': 'foam', 'y_lb': 3800, 'y_up': 10000},
    {'n': 6, 'no': 0, 'material': 'glossy', 'y_lb': 3000, 'y_up': 5300},
    {'n': 6, 'no': 1, 'material': 'glossy', 'y_lb': 5500, 'y_up': 10000},
    {'n': 7, 'no': 0, 'material': 'grocery', 'y_lb': 3000, 'y_up': 7600},
    {'n': 7, 'no': 1, 'material': 'grocery', 'y_lb': 8000, 'y_up': 12000},
    {'n': 8, 'no': 0, 'material': 'hdpe', 'y_lb': 2300, 'y_up': 5000},
    {'n': 8, 'no': 1, 'material': 'hdpe', 'y_lb': 7400, 'y_up': 8500},
    {'n': 9, 'no': 0, 'material': 'metal', 'y_lb': 4300, 'y_up': 9000},
    {'n': 10, 'no': 0, 'material': 'misc', 'y_lb': 2600, 'y_up': 4800},
    {'n': 10, 'no': 1, 'material': 'misc', 'y_lb': 5200, 'y_up': 10000},
    {'n': 11, 'no': 0, 'material': 'newspaper', 'y_lb': 5500, 'y_up': 10000},
    {'n': 12, 'no': 0, 'material': 'other', 'y_lb': 3000, 'y_up': 8500},
    {'n': 13, 'no': 0, 'material': 'other_film', 'y_lb': 3000, 'y_up': 7900},
    {'n': 14, 'no': 0, 'material': 'over_pkg', 'y_lb': 3000, 'y_up': 8200},
    {'n': 15, 'no': 0, 'material': 'paper', 'y_lb': 2500, 'y_up': 6800},
    {'n': 16, 'no': 0, 'material': 'pp', 'y_lb': 3750, 'y_up': 6300},
    {'n': 17, 'no': 0, 'material': 'thick_film', 'y_lb': 3000, 'y_up': 9800},
    {'n': 18, 'no': 0, 'material': 'tissue_paper', 'y_lb': 2500, 'y_up': 5700},
    {'n': 18, 'no': 1, 'material': 'tissue_paper', 'y_lb': 6000, 'y_up': 10000},
    {'n': 19, 'no': 0, 'material': 'transparent', 'y_lb': 2500, 'y_up': 5600},
    {'n': 19, 'no': 1, 'material': 'transparent', 'y_lb': 6000, 'y_up': 10000},
    {'n': 20, 'no': 0, 'material': 'trash', 'y_lb': 2500, 'y_up': 3300},
    {'n': 20, 'no': 1, 'material': 'trash', 'y_lb': 3500, 'y_up': 9300},
    {'n': 21, 'no': 0, 'material': 'wood', 'y_lb': 2700, 'y_up': 5500}
]
#%%
# #%% Expanded form for data
# material_specs_17_train = [
#     # amazon_film (3200 - 6500)
#     {'n': 0, 'no': 0, 'material': 'amazon_film', 'y_lb': 3200, 'y_up': 3700},
#     {'n': 0, 'no': 1, 'material': 'amazon_film', 'y_lb': 3700, 'y_up': 4200},
#     {'n': 0, 'no': 2, 'material': 'amazon_film', 'y_lb': 4200, 'y_up': 4700},
#     {'n': 0, 'no': 3, 'material': 'amazon_film', 'y_lb': 4700, 'y_up': 5200},
#     {'n': 0, 'no': 4, 'material': 'amazon_film', 'y_lb': 5200, 'y_up': 5700},
#     {'n': 0, 'no': 5, 'material': 'amazon_film', 'y_lb': 5700, 'y_up': 6200},
#     {'n': 0, 'no': 6, 'material': 'amazon_film', 'y_lb': 6200, 'y_up': 6500},

#     # brown_paper (3000 - 8000)
#     {'n': 1, 'no': 0, 'material': 'brown_paper', 'y_lb': 3000, 'y_up': 3500},
#     {'n': 1, 'no': 1, 'material': 'brown_paper', 'y_lb': 3500, 'y_up': 4000},
#     {'n': 1, 'no': 2, 'material': 'brown_paper', 'y_lb': 4000, 'y_up': 4500},
#     {'n': 1, 'no': 3, 'material': 'brown_paper', 'y_lb': 4500, 'y_up': 5000},
#     {'n': 1, 'no': 4, 'material': 'brown_paper', 'y_lb': 5000, 'y_up': 5500},
#     {'n': 1, 'no': 5, 'material': 'brown_paper', 'y_lb': 5500, 'y_up': 6000},
#     {'n': 1, 'no': 6, 'material': 'brown_paper', 'y_lb': 6000, 'y_up': 6500},
#     {'n': 1, 'no': 7, 'material': 'brown_paper', 'y_lb': 6500, 'y_up': 7000},
#     {'n': 1, 'no': 8, 'material': 'brown_paper', 'y_lb': 7000, 'y_up': 7500},
#     {'n': 1, 'no': 9, 'material': 'brown_paper', 'y_lb': 7500, 'y_up': 8000},

#     # brown_pckg_papr (3500 - 8000)
#     {'n': 2, 'no': 0, 'material': 'brown_pckg_papr', 'y_lb': 3500, 'y_up': 4000},
#     {'n': 2, 'no': 1, 'material': 'brown_pckg_papr', 'y_lb': 4000, 'y_up': 4500},
#     {'n': 2, 'no': 2, 'material': 'brown_pckg_papr', 'y_lb': 4500, 'y_up': 5000},
#     {'n': 2, 'no': 3, 'material': 'brown_pckg_papr', 'y_lb': 5000, 'y_up': 5500},
#     {'n': 2, 'no': 4, 'material': 'brown_pckg_papr', 'y_lb': 5500, 'y_up': 6000},
#     {'n': 2, 'no': 5, 'material': 'brown_pckg_papr', 'y_lb': 6000, 'y_up': 6500},
#     {'n': 2, 'no': 6, 'material': 'brown_pckg_papr', 'y_lb': 6500, 'y_up': 7000},
#     {'n': 2, 'no': 7, 'material': 'brown_pckg_papr', 'y_lb': 7000, 'y_up': 7500},
#     {'n': 2, 'no': 8, 'material': 'brown_pckg_papr', 'y_lb': 7500, 'y_up': 8000},

#     # bubble_wrap (3000 - 6000)
#     {'n': 3, 'no': 0, 'material': 'bubble_wrap', 'y_lb': 3000, 'y_up': 3500},
#     {'n': 3, 'no': 1, 'material': 'bubble_wrap', 'y_lb': 3500, 'y_up': 4000},
#     {'n': 3, 'no': 2, 'material': 'bubble_wrap', 'y_lb': 4000, 'y_up': 4500},
#     {'n': 3, 'no': 3, 'material': 'bubble_wrap', 'y_lb': 4500, 'y_up': 5000},
#     {'n': 3, 'no': 4, 'material': 'bubble_wrap', 'y_lb': 5000, 'y_up': 5500},
#     {'n': 3, 'no': 5, 'material': 'bubble_wrap', 'y_lb': 5500, 'y_up': 6000},

#     # cardboard (8000 - 11800)
#     {'n': 4, 'no': 0, 'material': 'cardboard', 'y_lb': 8000, 'y_up': 8500},
#     {'n': 4, 'no': 1, 'material': 'cardboard', 'y_lb': 8500, 'y_up': 9000},
#     {'n': 4, 'no': 2, 'material': 'cardboard', 'y_lb': 9000, 'y_up': 9500},
#     {'n': 4, 'no': 3, 'material': 'cardboard', 'y_lb': 9500, 'y_up': 10000},
#     {'n': 4, 'no': 4, 'material': 'cardboard', 'y_lb': 10000, 'y_up': 10500},
#     {'n': 4, 'no': 5, 'material': 'cardboard', 'y_lb': 10500, 'y_up': 11000},
#     {'n': 4, 'no': 6, 'material': 'cardboard', 'y_lb': 11000, 'y_up': 11500},
#     {'n': 4, 'no': 7, 'material': 'cardboard', 'y_lb': 11500, 'y_up': 11800},

#     # foam (4000 - 8000)
#     {'n': 5, 'no': 0, 'material': 'foam', 'y_lb': 4000, 'y_up': 4500},
#     {'n': 5, 'no': 1, 'material': 'foam', 'y_lb': 4500, 'y_up': 5000},
#     {'n': 5, 'no': 2, 'material': 'foam', 'y_lb': 5000, 'y_up': 5500},
#     {'n': 5, 'no': 3, 'material': 'foam', 'y_lb': 5500, 'y_up': 6000},
#     {'n': 5, 'no': 4, 'material': 'foam', 'y_lb': 6000, 'y_up': 6500},
#     {'n': 5, 'no': 5, 'material': 'foam', 'y_lb': 6500, 'y_up': 7000},
#     {'n': 5, 'no': 6, 'material': 'foam', 'y_lb': 7000, 'y_up': 7500},
#     {'n': 5, 'no': 7, 'material': 'foam', 'y_lb': 7500, 'y_up': 8000},

#     # glossy (5500 - 8000)
#     {'n': 6, 'no': 0, 'material': 'glossy', 'y_lb': 5500, 'y_up': 6000},
#     {'n': 6, 'no': 1, 'material': 'glossy', 'y_lb': 6000, 'y_up': 6500},
#     {'n': 6, 'no': 2, 'material': 'glossy', 'y_lb': 6500, 'y_up': 7000},
#     {'n': 6, 'no': 3, 'material': 'glossy', 'y_lb': 7000, 'y_up': 7500},
#     {'n': 6, 'no': 4, 'material': 'glossy', 'y_lb': 7500, 'y_up': 8000},

#     # grocery (4000 - 8000)
#     {'n': 7, 'no': 0, 'material': 'grocery', 'y_lb': 4000, 'y_up': 4500},
#     {'n': 7, 'no': 1, 'material': 'grocery', 'y_lb': 4500, 'y_up': 5000},
#     {'n': 7, 'no': 2, 'material': 'grocery', 'y_lb': 5000, 'y_up': 5500},
#     {'n': 7, 'no': 3, 'material': 'grocery', 'y_lb': 5500, 'y_up': 6000},
#     {'n': 7, 'no': 4, 'material': 'grocery', 'y_lb': 6000, 'y_up': 6500},
#     {'n': 7, 'no': 5, 'material': 'grocery', 'y_lb': 6500, 'y_up': 7000},
#     {'n': 7, 'no': 6, 'material': 'grocery', 'y_lb': 7000, 'y_up': 7500},
#     {'n': 7, 'no': 7, 'material': 'grocery', 'y_lb': 7500, 'y_up': 8000},

#     # hdpe (2000 - 5000)
#     {'n': 8, 'no': 0, 'material': 'hdpe', 'y_lb': 2000, 'y_up': 2500},
#     {'n': 8, 'no': 1, 'material': 'hdpe', 'y_lb': 2500, 'y_up': 3000},
#     {'n': 8, 'no': 2, 'material': 'hdpe', 'y_lb': 3000, 'y_up': 3500},
#     {'n': 8, 'no': 3, 'material': 'hdpe', 'y_lb': 3500, 'y_up': 4000},
#     {'n': 8, 'no': 4, 'material': 'hdpe', 'y_lb': 4000, 'y_up': 4500},
#     {'n': 8, 'no': 5, 'material': 'hdpe', 'y_lb': 4500, 'y_up': 5000},

#     # metal (4100 - 8000)
#     {'n': 9, 'no': 0, 'material': 'metal', 'y_lb': 4100, 'y_up': 4600},
#     {'n': 9, 'no': 1, 'material': 'metal', 'y_lb': 4600, 'y_up': 5100},
#     {'n': 9, 'no': 2, 'material': 'metal', 'y_lb': 5100, 'y_up': 5600},
#     {'n': 9, 'no': 3, 'material': 'metal', 'y_lb': 5600, 'y_up': 6100},
#     {'n': 9, 'no': 4, 'material': 'metal', 'y_lb': 6100, 'y_up': 6600},
#     {'n': 9, 'no': 5, 'material': 'metal', 'y_lb': 6600, 'y_up': 7100},
#     {'n': 9, 'no': 6, 'material': 'metal', 'y_lb': 7100, 'y_up': 7600},
#     {'n': 9, 'no': 7, 'material': 'metal', 'y_lb': 7600, 'y_up': 8000},

#     # misc (Manual splits based on n=10 entries)
#     {'n': 10, 'no': 0, 'material': 'misc', 'y_lb': 1900, 'y_up': 2400},
#     {'n': 10, 'no': 1, 'material': 'misc', 'y_lb': 2400, 'y_up': 2900},
#     {'n': 10, 'no': 2, 'material': 'misc', 'y_lb': 2900, 'y_up': 3400},
#     {'n': 10, 'no': 3, 'material': 'misc', 'y_lb': 3400, 'y_up': 3500},
#     {'n': 10, 'no': 4, 'material': 'misc', 'y_lb': 5800, 'y_up': 6300},
#     {'n': 10, 'no': 5, 'material': 'misc', 'y_lb': 6300, 'y_up': 6800},
#     {'n': 10, 'no': 6, 'material': 'misc', 'y_lb': 6800, 'y_up': 7100},
#     {'n': 10, 'no': 7, 'material': 'misc', 'y_lb': 7500, 'y_up': 8000},
#     {'n': 10, 'no': 8, 'material': 'misc', 'y_lb': 8000, 'y_up': 8500},
#     {'n': 10, 'no': 9, 'material': 'misc', 'y_lb': 8500, 'y_up': 9000},

#     # newspaper (5400 - 8000)
#     {'n': 11, 'no': 0, 'material': 'newspaper', 'y_lb': 5400, 'y_up': 5900},
#     {'n': 11, 'no': 1, 'material': 'newspaper', 'y_lb': 5900, 'y_up': 6400},
#     {'n': 11, 'no': 2, 'material': 'newspaper', 'y_lb': 6400, 'y_up': 6900},
#     {'n': 11, 'no': 3, 'material': 'newspaper', 'y_lb': 6900, 'y_up': 7400},
#     {'n': 11, 'no': 4, 'material': 'newspaper', 'y_lb': 7400, 'y_up': 7900},
#     {'n': 11, 'no': 5, 'material': 'newspaper', 'y_lb': 7900, 'y_up': 8000},

#     # other (2800 - 7000)
#     {'n': 12, 'no': 0, 'material': 'other', 'y_lb': 2800, 'y_up': 3300},
#     {'n': 12, 'no': 1, 'material': 'other', 'y_lb': 3300, 'y_up': 3800},
#     {'n': 12, 'no': 2, 'material': 'other', 'y_lb': 3800, 'y_up': 4300},
#     {'n': 12, 'no': 3, 'material': 'other', 'y_lb': 4300, 'y_up': 4800},
#     {'n': 12, 'no': 4, 'material': 'other', 'y_lb': 4800, 'y_up': 5300},
#     {'n': 12, 'no': 5, 'material': 'other', 'y_lb': 5300, 'y_up': 5800},
#     {'n': 12, 'no': 6, 'material': 'other', 'y_lb': 5800, 'y_up': 6300},
#     {'n': 12, 'no': 7, 'material': 'other', 'y_lb': 6300, 'y_up': 6800},
#     {'n': 12, 'no': 8, 'material': 'other', 'y_lb': 6800, 'y_up': 7000},

#     # other_film (2800 - 7700)
#     {'n': 13, 'no': 0, 'material': 'other_film', 'y_lb': 2800, 'y_up': 3300},
#     {'n': 13, 'no': 1, 'material': 'other_film', 'y_lb': 3300, 'y_up': 3800},
#     {'n': 13, 'no': 2, 'material': 'other_film', 'y_lb': 3800, 'y_up': 4300},
#     {'n': 13, 'no': 3, 'material': 'other_film', 'y_lb': 4300, 'y_up': 4800},
#     {'n': 13, 'no': 4, 'material': 'other_film', 'y_lb': 4800, 'y_up': 5300},
#     {'n': 13, 'no': 5, 'material': 'other_film', 'y_lb': 5300, 'y_up': 5800},
#     {'n': 13, 'no': 6, 'material': 'other_film', 'y_lb': 5800, 'y_up': 6300},
#     {'n': 13, 'no': 7, 'material': 'other_film', 'y_lb': 6300, 'y_up': 6800},
#     {'n': 13, 'no': 8, 'material': 'other_film', 'y_lb': 6800, 'y_up': 7300},
#     {'n': 13, 'no': 9, 'material': 'other_film', 'y_lb': 7300, 'y_up': 7700},

#     # over_pkg (2800 - 5000)
#     {'n': 14, 'no': 0, 'material': 'over_pkg', 'y_lb': 2800, 'y_up': 3300},
#     {'n': 14, 'no': 1, 'material': 'over_pkg', 'y_lb': 3300, 'y_up': 3800},
#     {'n': 14, 'no': 2, 'material': 'over_pkg', 'y_lb': 3800, 'y_up': 4300},
#     {'n': 14, 'no': 3, 'material': 'over_pkg', 'y_lb': 4300, 'y_up': 4800},
#     {'n': 14, 'no': 4, 'material': 'over_pkg', 'y_lb': 4800, 'y_up': 5000},

#     # paper (2500 - 7500)
#     {'n': 15, 'no': 0, 'material': 'paper', 'y_lb': 2500, 'y_up': 3000},
#     {'n': 15, 'no': 1, 'material': 'paper', 'y_lb': 3000, 'y_up': 3500},
#     {'n': 15, 'no': 2, 'material': 'paper', 'y_lb': 3500, 'y_up': 4000},
#     {'n': 15, 'no': 3, 'material': 'paper', 'y_lb': 4000, 'y_up': 4500},
#     {'n': 15, 'no': 4, 'material': 'paper', 'y_lb': 4500, 'y_up': 5000},
#     {'n': 15, 'no': 5, 'material': 'paper', 'y_lb': 5000, 'y_up': 5500},
#     {'n': 15, 'no': 6, 'material': 'paper', 'y_lb': 5500, 'y_up': 6000},
#     {'n': 15, 'no': 7, 'material': 'paper', 'y_lb': 6000, 'y_up': 6500},
#     {'n': 15, 'no': 8, 'material': 'paper', 'y_lb': 6500, 'y_up': 7000},
#     {'n': 15, 'no': 9, 'material': 'paper', 'y_lb': 7000, 'y_up': 7500},

#     # pp (4050 - 6000)
#     {'n': 16, 'no': 0, 'material': 'pp', 'y_lb': 4050, 'y_up': 4550},
#     {'n': 16, 'no': 1, 'material': 'pp', 'y_lb': 4550, 'y_up': 5050},
#     {'n': 16, 'no': 2, 'material': 'pp', 'y_lb': 5050, 'y_up': 5550},
#     {'n': 16, 'no': 3, 'material': 'pp', 'y_lb': 5550, 'y_up': 6000},

#     # thick_film (3000 - 7000)
#     {'n': 17, 'no': 0, 'material': 'thick_film', 'y_lb': 3000, 'y_up': 3500},
#     {'n': 17, 'no': 1, 'material': 'thick_film', 'y_lb': 3500, 'y_up': 4000},
#     {'n': 17, 'no': 2, 'material': 'thick_film', 'y_lb': 4000, 'y_up': 4500},
#     {'n': 17, 'no': 3, 'material': 'thick_film', 'y_lb': 4500, 'y_up': 5000},
#     {'n': 17, 'no': 4, 'material': 'thick_film', 'y_lb': 5000, 'y_up': 5500},
#     {'n': 17, 'no': 5, 'material': 'thick_film', 'y_lb': 5500, 'y_up': 6000},
#     {'n': 17, 'no': 6, 'material': 'thick_film', 'y_lb': 6000, 'y_up': 6500},
#     {'n': 17, 'no': 7, 'material': 'thick_film', 'y_lb': 6500, 'y_up': 7000},

#     # tissue_paper (2600 - 6400)
#     {'n': 18, 'no': 0, 'material': 'tissue_paper', 'y_lb': 2600, 'y_up': 3100},
#     {'n': 18, 'no': 1, 'material': 'tissue_paper', 'y_lb': 3100, 'y_up': 3600},
#     {'n': 18, 'no': 2, 'material': 'tissue_paper', 'y_lb': 3600, 'y_up': 4100},
#     {'n': 18, 'no': 3, 'material': 'tissue_paper', 'y_lb': 4100, 'y_up': 4600},
#     {'n': 18, 'no': 4, 'material': 'tissue_paper', 'y_lb': 4600, 'y_up': 5100},
#     {'n': 18, 'no': 5, 'material': 'tissue_paper', 'y_lb': 5100, 'y_up': 5600},
#     {'n': 18, 'no': 6, 'material': 'tissue_paper', 'y_lb': 5600, 'y_up': 6100},
#     {'n': 18, 'no': 7, 'material': 'tissue_paper', 'y_lb': 6100, 'y_up': 6400},

#     # transparent (2500 - 6300)
#     {'n': 19, 'no': 0, 'material': 'transparent', 'y_lb': 2500, 'y_up': 3000},
#     {'n': 19, 'no': 1, 'material': 'transparent', 'y_lb': 3000, 'y_up': 3500},
#     {'n': 19, 'no': 2, 'material': 'transparent', 'y_lb': 3500, 'y_up': 4000},
#     {'n': 19, 'no': 3, 'material': 'transparent', 'y_lb': 4000, 'y_up': 4500},
#     {'n': 19, 'no': 4, 'material': 'transparent', 'y_lb': 4500, 'y_up': 5000},
#     {'n': 19, 'no': 5, 'material': 'transparent', 'y_lb': 5000, 'y_up': 5500},
#     {'n': 19, 'no': 6, 'material': 'transparent', 'y_lb': 5500, 'y_up': 6000},
#     {'n': 19, 'no': 7, 'material': 'transparent', 'y_lb': 6000, 'y_up': 6300},

#     # trash (3300 - 7000)
#     {'n': 20, 'no': 0, 'material': 'trash', 'y_lb': 3300, 'y_up': 3800},
#     {'n': 20, 'no': 1, 'material': 'trash', 'y_lb': 3800, 'y_up': 4300},
#     {'n': 20, 'no': 2, 'material': 'trash', 'y_lb': 4300, 'y_up': 4800},
#     {'n': 20, 'no': 3, 'material': 'trash', 'y_lb': 4800, 'y_up': 5300},
#     {'n': 20, 'no': 4, 'material': 'trash', 'y_lb': 5300, 'y_up': 5800},
#     {'n': 20, 'no': 5, 'material': 'trash', 'y_lb': 5800, 'y_up': 6300},
#     {'n': 20, 'no': 6, 'material': 'trash', 'y_lb': 6300, 'y_up': 6800},
#     {'n': 20, 'no': 7, 'material': 'trash', 'y_lb': 6800, 'y_up': 7000},

#     # wood (2900 - 4400)
#     {'n': 21, 'no': 0, 'material': 'wood', 'y_lb': 2900, 'y_up': 3400},
#     {'n': 21, 'no': 1, 'material': 'wood', 'y_lb': 3400, 'y_up': 3900},
#     {'n': 21, 'no': 2, 'material': 'wood', 'y_lb': 3900, 'y_up': 4400}
# ]

# #valid
# material_specs_17_valid = [
#     # amazon_film (16500 - 19000)
#     {'n': 0, 'no': 0, 'material': 'amazon_film', 'y_lb': 16500, 'y_up': 17000},
#     {'n': 0, 'no': 1, 'material': 'amazon_film', 'y_lb': 17000, 'y_up': 17500},
#     {'n': 0, 'no': 2, 'material': 'amazon_film', 'y_lb': 17500, 'y_up': 18000},
#     {'n': 0, 'no': 3, 'material': 'amazon_film', 'y_lb': 18000, 'y_up': 18500},
#     {'n': 0, 'no': 4, 'material': 'amazon_film', 'y_lb': 18500, 'y_up': 19000},
    
#     # brown_paper (10000 - 14000)
#     {'n': 1, 'no': 0, 'material': 'brown_paper', 'y_lb': 10000, 'y_up': 10500},
#     {'n': 1, 'no': 1, 'material': 'brown_paper', 'y_lb': 10500, 'y_up': 11000},
#     {'n': 1, 'no': 2, 'material': 'brown_paper', 'y_lb': 11000, 'y_up': 11500},
#     {'n': 1, 'no': 3, 'material': 'brown_paper', 'y_lb': 11500, 'y_up': 12000},
#     {'n': 1, 'no': 4, 'material': 'brown_paper', 'y_lb': 12000, 'y_up': 12500},
#     {'n': 1, 'no': 5, 'material': 'brown_paper', 'y_lb': 12500, 'y_up': 13000},
#     {'n': 1, 'no': 6, 'material': 'brown_paper', 'y_lb': 13000, 'y_up': 13500},
#     {'n': 1, 'no': 7, 'material': 'brown_paper', 'y_lb': 13500, 'y_up': 14000},

#     # brown_pckg_papr (8000 - 8700)
#     {'n': 2, 'no': 0, 'material': 'brown_pckg_papr', 'y_lb': 8000, 'y_up': 8500},
#     {'n': 2, 'no': 1, 'material': 'brown_pckg_papr', 'y_lb': 8500, 'y_up': 8700},

#     # bubble_wrap (7200 - 8200)
#     {'n': 3, 'no': 0, 'material': 'bubble_wrap', 'y_lb': 7200, 'y_up': 7700},
#     {'n': 3, 'no': 1, 'material': 'bubble_wrap', 'y_lb': 7700, 'y_up': 8200},

#     # cardboard (3000 - 6000)
#     {'n': 4, 'no': 0, 'material': 'cardboard', 'y_lb': 3000, 'y_up': 3500},
#     {'n': 4, 'no': 1, 'material': 'cardboard', 'y_lb': 3500, 'y_up': 4000},
#     {'n': 4, 'no': 2, 'material': 'cardboard', 'y_lb': 4000, 'y_up': 4500},
#     {'n': 4, 'no': 3, 'material': 'cardboard', 'y_lb': 4500, 'y_up': 5000},
#     {'n': 4, 'no': 4, 'material': 'cardboard', 'y_lb': 5000, 'y_up': 5500},
#     {'n': 4, 'no': 5, 'material': 'cardboard', 'y_lb': 5500, 'y_up': 6000},

#     # foam (9000 - 10000)
#     {'n': 5, 'no': 0, 'material': 'foam', 'y_lb': 9000, 'y_up': 9500},
#     {'n': 5, 'no': 1, 'material': 'foam', 'y_lb': 9500, 'y_up': 10000},

#     # glossy (8000 - 9000)
#     {'n': 6, 'no': 0, 'material': 'glossy', 'y_lb': 8000, 'y_up': 8500},
#     {'n': 6, 'no': 1, 'material': 'glossy', 'y_lb': 8500, 'y_up': 9000},

#     # grocery (9000 - 10000)
#     {'n': 7, 'no': 0, 'material': 'grocery', 'y_lb': 9000, 'y_up': 9500},
#     {'n': 7, 'no': 1, 'material': 'grocery', 'y_lb': 9500, 'y_up': 10000},

#     # hdpe (7200 - 7600)
#     {'n': 8, 'no': 0, 'material': 'hdpe', 'y_lb': 7200, 'y_up': 7600},

#     # metal (8000 - 10500)
#     {'n': 9, 'no': 0, 'material': 'metal', 'y_lb': 8000, 'y_up': 8500},
#     {'n': 9, 'no': 1, 'material': 'metal', 'y_lb': 8500, 'y_up': 9000},
#     {'n': 9, 'no': 2, 'material': 'metal', 'y_lb': 9000, 'y_up': 9500},
#     {'n': 9, 'no': 3, 'material': 'metal', 'y_lb': 9500, 'y_up': 10000},
#     {'n': 9, 'no': 4, 'material': 'metal', 'y_lb': 10000, 'y_up': 10500},

#     # misc (4000 - 5300)
#     {'n': 10, 'no': 0, 'material': 'misc', 'y_lb': 4000, 'y_up': 4500},
#     {'n': 10, 'no': 1, 'material': 'misc', 'y_lb': 4500, 'y_up': 5000},
#     {'n': 10, 'no': 2, 'material': 'misc', 'y_lb': 5000, 'y_up': 5300},

#     # newspaper (8000 - 9000)
#     {'n': 11, 'no': 0, 'material': 'newspaper', 'y_lb': 8000, 'y_up': 8500},
#     {'n': 11, 'no': 1, 'material': 'newspaper', 'y_lb': 8500, 'y_up': 9000},

#     # other (7400 - 8400)
#     {'n': 12, 'no': 0, 'material': 'other', 'y_lb': 7400, 'y_up': 7900},
#     {'n': 12, 'no': 1, 'material': 'other', 'y_lb': 7900, 'y_up': 8400},

#     # other_film (10000 - 12000)
#     {'n': 13, 'no': 0, 'material': 'other_film', 'y_lb': 10000, 'y_up': 10500},
#     {'n': 13, 'no': 1, 'material': 'other_film', 'y_lb': 10500, 'y_up': 11000},
#     {'n': 13, 'no': 2, 'material': 'other_film', 'y_lb': 11000, 'y_up': 11500},
#     {'n': 13, 'no': 3, 'material': 'other_film', 'y_lb': 11500, 'y_up': 12000},

#     # over_pkg (5000 - 6500)
#     {'n': 14, 'no': 0, 'material': 'over_pkg', 'y_lb': 5000, 'y_up': 5500},
#     {'n': 14, 'no': 1, 'material': 'over_pkg', 'y_lb': 5500, 'y_up': 6000},
#     {'n': 14, 'no': 2, 'material': 'over_pkg', 'y_lb': 6000, 'y_up': 6500},

#     # paper (8000 - 10000)
#     {'n': 15, 'no': 0, 'material': 'paper', 'y_lb': 8000, 'y_up': 8500},
#     {'n': 15, 'no': 1, 'material': 'paper', 'y_lb': 8500, 'y_up': 9000},
#     {'n': 15, 'no': 2, 'material': 'paper', 'y_lb': 9000, 'y_up': 9500},
#     {'n': 15, 'no': 3, 'material': 'paper', 'y_lb': 9500, 'y_up': 10000},

#     # pp (6000 - 6400)
#     {'n': 16, 'no': 0, 'material': 'pp', 'y_lb': 6000, 'y_up': 6400},

#     # thick_film (7000 - 8500)
#     {'n': 17, 'no': 0, 'material': 'thick_film', 'y_lb': 7000, 'y_up': 7500},
#     {'n': 17, 'no': 1, 'material': 'thick_film', 'y_lb': 7500, 'y_up': 8000},
#     {'n': 17, 'no': 2, 'material': 'thick_film', 'y_lb': 8000, 'y_up': 8500},

#     # tissue_paper (6900 - 8000)
#     {'n': 18, 'no': 0, 'material': 'tissue_paper', 'y_lb': 6900, 'y_up': 7400},
#     {'n': 18, 'no': 1, 'material': 'tissue_paper', 'y_lb': 7400, 'y_up': 7900},
#     {'n': 18, 'no': 2, 'material': 'tissue_paper', 'y_lb': 7900, 'y_up': 8000},

#     # transparent (8500 - 10000)
#     {'n': 19, 'no': 0, 'material': 'transparent', 'y_lb': 8500, 'y_up': 9000},
#     {'n': 19, 'no': 1, 'material': 'transparent', 'y_lb': 9000, 'y_up': 9500},
#     {'n': 19, 'no': 2, 'material': 'transparent', 'y_lb': 9500, 'y_up': 10000},

#     # trash (8000 - 9000)
#     {'n': 20, 'no': 0, 'material': 'trash', 'y_lb': 8000, 'y_up': 8500},
#     {'n': 20, 'no': 1, 'material': 'trash', 'y_lb': 8500, 'y_up': 9000},

#     # wood (5200 - 6000)
#     {'n': 21, 'no': 0, 'material': 'wood', 'y_lb': 5200, 'y_up': 5700},
#     {'n': 21, 'no': 1, 'material': 'wood', 'y_lb': 5700, 'y_up': 6000}
# ]

# #test
# material_specs_17_test = [
#     # amazon_film (6800 - 8500)
#     {'n': 0, 'no': 0, 'material': 'amazon_film', 'y_lb': 6800, 'y_up': 7300},
#     {'n': 0, 'no': 1, 'material': 'amazon_film', 'y_lb': 7300, 'y_up': 7800},
#     {'n': 0, 'no': 2, 'material': 'amazon_film', 'y_lb': 7800, 'y_up': 8300},
#     {'n': 0, 'no': 3, 'material': 'amazon_film', 'y_lb': 8300, 'y_up': 8500},

#     # brown_paper (15000 - 18000)
#     {'n': 1, 'no': 0, 'material': 'brown_paper', 'y_lb': 15000, 'y_up': 15500},
#     {'n': 1, 'no': 1, 'material': 'brown_paper', 'y_lb': 15500, 'y_up': 16000},
#     {'n': 1, 'no': 2, 'material': 'brown_paper', 'y_lb': 16000, 'y_up': 16500},
#     {'n': 1, 'no': 3, 'material': 'brown_paper', 'y_lb': 16500, 'y_up': 17000},
#     {'n': 1, 'no': 4, 'material': 'brown_paper', 'y_lb': 17000, 'y_up': 17500},
#     {'n': 1, 'no': 5, 'material': 'brown_paper', 'y_lb': 17500, 'y_up': 18000},

#     # brown_pckg_papr (8700 - 9500)
#     {'n': 2, 'no': 0, 'material': 'brown_pckg_papr', 'y_lb': 8700, 'y_up': 9200},
#     {'n': 2, 'no': 1, 'material': 'brown_pckg_papr', 'y_lb': 9200, 'y_up': 9500},

#     # bubble_wrap (6200 - 6500)
#     {'n': 3, 'no': 0, 'material': 'bubble_wrap', 'y_lb': 6200, 'y_up': 6500},

#     # cardboard (6500 - 8000)
#     {'n': 4, 'no': 0, 'material': 'cardboard', 'y_lb': 6500, 'y_up': 7000},
#     {'n': 4, 'no': 1, 'material': 'cardboard', 'y_lb': 7000, 'y_up': 7500},
#     {'n': 4, 'no': 2, 'material': 'cardboard', 'y_lb': 7500, 'y_up': 8000},

#     # foam (10000 - 11000)
#     {'n': 5, 'no': 0, 'material': 'foam', 'y_lb': 10000, 'y_up': 10500},
#     {'n': 5, 'no': 1, 'material': 'foam', 'y_lb': 10500, 'y_up': 11000},

#     # glossy (9000 - 10000)
#     {'n': 6, 'no': 0, 'material': 'glossy', 'y_lb': 9000, 'y_up': 9500},
#     {'n': 6, 'no': 1, 'material': 'glossy', 'y_lb': 9500, 'y_up': 10000},

#     # grocery (10000 - 11500)
#     {'n': 7, 'no': 0, 'material': 'grocery', 'y_lb': 10000, 'y_up': 10500},
#     {'n': 7, 'no': 1, 'material': 'grocery', 'y_lb': 10500, 'y_up': 11000},
#     {'n': 7, 'no': 2, 'material': 'grocery', 'y_lb': 11000, 'y_up': 11500},

#     # hdpe (7600 - 8000)
#     {'n': 8, 'no': 0, 'material': 'hdpe', 'y_lb': 7600, 'y_up': 8000},

#     # metal (11000 - 13000)
#     {'n': 9, 'no': 0, 'material': 'metal', 'y_lb': 11000, 'y_up': 11500},
#     {'n': 9, 'no': 1, 'material': 'metal', 'y_lb': 11500, 'y_up': 12000},
#     {'n': 9, 'no': 2, 'material': 'metal', 'y_lb': 12000, 'y_up': 12500},
#     {'n': 9, 'no': 3, 'material': 'metal', 'y_lb': 12500, 'y_up': 13000},

#     # misc (800 - 1700)
#     {'n': 10, 'no': 0, 'material': 'misc', 'y_lb': 800, 'y_up': 1300},
#     {'n': 10, 'no': 1, 'material': 'misc', 'y_lb': 1300, 'y_up': 1700},

#     # newspaper (9000 - 11500)
#     {'n': 11, 'no': 0, 'material': 'newspaper', 'y_lb': 9000, 'y_up': 9500},
#     {'n': 11, 'no': 1, 'material': 'newspaper', 'y_lb': 9500, 'y_up': 10000},
#     {'n': 11, 'no': 2, 'material': 'newspaper', 'y_lb': 10000, 'y_up': 10500},
#     {'n': 11, 'no': 3, 'material': 'newspaper', 'y_lb': 10500, 'y_up': 11000},
#     {'n': 11, 'no': 4, 'material': 'newspaper', 'y_lb': 11000, 'y_up': 11500},

#     # other (8500 - 10500)
#     {'n': 12, 'no': 0, 'material': 'other', 'y_lb': 8500, 'y_up': 9000},
#     {'n': 12, 'no': 1, 'material': 'other', 'y_lb': 9000, 'y_up': 9500},
#     {'n': 12, 'no': 2, 'material': 'other', 'y_lb': 9500, 'y_up': 10000},
#     {'n': 12, 'no': 3, 'material': 'other', 'y_lb': 10000, 'y_up': 10500},

#     # other_film (8000 - 10000)
#     {'n': 13, 'no': 0, 'material': 'other_film', 'y_lb': 8000, 'y_up': 8500},
#     {'n': 13, 'no': 1, 'material': 'other_film', 'y_lb': 8500, 'y_up': 9000},
#     {'n': 13, 'no': 2, 'material': 'other_film', 'y_lb': 9000, 'y_up': 9500},
#     {'n': 13, 'no': 3, 'material': 'other_film', 'y_lb': 9500, 'y_up': 10000},

#     # over_pkg (6500 - 8000)
#     {'n': 14, 'no': 0, 'material': 'over_pkg', 'y_lb': 6500, 'y_up': 7000},
#     {'n': 14, 'no': 1, 'material': 'over_pkg', 'y_lb': 7000, 'y_up': 7500},
#     {'n': 14, 'no': 2, 'material': 'over_pkg', 'y_lb': 7500, 'y_up': 8000},

#     # paper (10000 - 12000)
#     {'n': 15, 'no': 0, 'material': 'paper', 'y_lb': 10000, 'y_up': 10500},
#     {'n': 15, 'no': 1, 'material': 'paper', 'y_lb': 10500, 'y_up': 11000},
#     {'n': 15, 'no': 2, 'material': 'paper', 'y_lb': 11000, 'y_up': 11500},
#     {'n': 15, 'no': 3, 'material': 'paper', 'y_lb': 11500, 'y_up': 12000},

#     # pp (6400 - 7100)
#     {'n': 16, 'no': 0, 'material': 'pp', 'y_lb': 6400, 'y_up': 6900},
#     {'n': 16, 'no': 1, 'material': 'pp', 'y_lb': 6900, 'y_up': 7100},

#     # thick_film (8500 - 11000)
#     {'n': 17, 'no': 0, 'material': 'thick_film', 'y_lb': 8500, 'y_up': 9000},
#     {'n': 17, 'no': 1, 'material': 'thick_film', 'y_lb': 9000, 'y_up': 9500},
#     {'n': 17, 'no': 2, 'material': 'thick_film', 'y_lb': 9500, 'y_up': 10000},
#     {'n': 17, 'no': 3, 'material': 'thick_film', 'y_lb': 10000, 'y_up': 10500},
#     {'n': 17, 'no': 4, 'material': 'thick_film', 'y_lb': 10500, 'y_up': 11000},

#     # tissue_paper (8000 - 10000)
#     {'n': 18, 'no': 0, 'material': 'tissue_paper', 'y_lb': 8000, 'y_up': 8500},
#     {'n': 18, 'no': 1, 'material': 'tissue_paper', 'y_lb': 8500, 'y_up': 9000},
#     {'n': 18, 'no': 2, 'material': 'tissue_paper', 'y_lb': 9000, 'y_up': 9500},
#     {'n': 18, 'no': 3, 'material': 'tissue_paper', 'y_lb': 9500, 'y_up': 10000},

#     # transparent (6900 - 8500)
#     {'n': 19, 'no': 0, 'material': 'transparent', 'y_lb': 6900, 'y_up': 7400},
#     {'n': 19, 'no': 1, 'material': 'transparent', 'y_lb': 7400, 'y_up': 7900},
#     {'n': 19, 'no': 2, 'material': 'transparent', 'y_lb': 7900, 'y_up': 8400},
#     {'n': 19, 'no': 3, 'material': 'transparent', 'y_lb': 8400, 'y_up': 8500},
    
#     # trash (7000 - 8000)
#     {'n': 20, 'no': 0, 'material': 'trash', 'y_lb': 7000, 'y_up': 7500},
#     {'n': 20, 'no': 1, 'material': 'trash', 'y_lb': 7500, 'y_up': 8000},
    
#     # wood (4400 - 5200)
#     {'n': 21, 'no': 0, 'material': 'wood', 'y_lb': 4400, 'y_up': 4900},
#     {'n': 21, 'no': 1, 'material': 'wood', 'y_lb': 4900, 'y_up': 5200}
# ]
# # %% Automate data extraction - this only gives true spectra
# time_start = time.time()
# y_length = 0

# # for entry in material_specs_17_train:
# # for entry in material_specs_17_valid:
# for entry in material_specs_17_test:
#     n = entry['n']
#     no = entry['no']
#     material = entry['material']#.strip("'")  # remove quotes if needed
#     y_lb = entry['y_lb']
#     y_up = entry['y_up']

#     print(f"Processing: {material} [{no}]")
    
#     main = NIR17.get(material)

#     smoothed_cube, gray_img, final_mask, labels, stats, centroids = process_hyperspectral_subregion(
#         image=main,                 
#         x_lb=32,
#         x_ub=295,
#         y_lb=y_lb,
#         y_ub=y_up,
#         window_size=7,
#         poly_order=2,
#         bands_for_gray=[29,19,190],
#         blur_ksize=(5,5),
#         otsu_thresh_offset=0.0,
#         morph_kernel_size=1,
#         morph_dilate_iter=1,
#         morph_erode_iter=1,
#         display_plot=False
#     )
#     # plt.imshow(final_mask, cmap='gray')


#     im = get_dis_spectra_gmm(
#         smoothed_cube,
#         labels,
#         stats,
#         n=10,
#         x=100,
#         p=20, #20
#         q=50, #50
#         variance_threshold=500, #100
#         alpha=0.2, #tune
#         k_min=2,
#         k_max=None,
#         plot_results=False,
#         display_cluster_map=False,
#         print_summary=False    
#     )

#     df2 = create_material_label_spectra_dataframe(im, wavelengths17, material)
#     unique_id = str(n) + '_' + str(no) + '_' + df2['label_idx'].astype(str) # Create unique blob ID for data training partitioning
#     df2.insert(1, 'unique_blob_id', unique_id)# Insert it at index 1 (the 2nd column)
    
#     # output_folder1 = "D:/INL Project/Python_scripts/For_Paper/ClassNMSW/data_3/train"
#     # output_folder1 = "D:/INL Project/Python_scripts/For_Paper/ClassNMSW/data_3/valid"
#     output_folder1 = "D:/INL Project/Python_scripts/For_Paper/ClassNMSW/data_3/test"
#     output_path1 = os.path.join(output_folder1, f"{material}_{no}_spectra.csv")
#     df2.to_csv(output_path1, index=False)
    
#     y_length += (y_up - y_lb)

# time_end = time.time()
# elapsed_time = time_end - time_start
# print(f"Total processing time: {elapsed_time:.2f} seconds")
# print(f"Total y_length processed: {y_length}")
# average_time_per_1000_y = (elapsed_time / y_length) * 1000
# print(f"Average time per 1000 y-units: {average_time_per_1000_y:.2f} seconds")

# # %%
#%% plot regions for data extraction
# Spatial cropping
x_lb = 32 #32
x_ub = 160#95 #295
y_lb = 2700#3100#2750
y_ub = 5500#3800#4600#6500

# boundaries from image
row_bds = (y_lb, y_ub)
col_bds = (x_lb, x_ub) 

#load image
n = 21 #to change material
material = material_names[n]
main = NIR22.get(material)
print(main)

# plot region
plot_region(main, x_lb, x_ub, y_lb, y_ub, figsize=(10,10))

# %% Unexpanded form
material_specs_22_train = [
    {'n': 0, 'no': 0, 'material': 'amazon_film', 'y_lb': 2950, 'y_up': 5800},
    {'n': 1, 'no': 0, 'material': 'brown_paper', 'y_lb': 5000, 'y_up': 8600},
    {'n': 2, 'no': 0, 'material': 'brown_pckg_paper', 'y_lb': 3800, 'y_up': 5800},
    {'n': 3, 'no': 0, 'material': 'bubble_wrap', 'y_lb': 2900, 'y_up': 5100},
    {'n': 4, 'no': 0, 'material': 'cardboard', 'y_lb': 3700, 'y_up': 6300},
    {'n': 5, 'no': 0, 'material': 'foam', 'y_lb': 3800, 'y_up': 6800},
    {'n': 6, 'no': 0, 'material': 'glossy', 'y_lb': 3000, 'y_up': 5300},
    {'n': 7, 'no': 0, 'material': 'grocery', 'y_lb': 3000, 'y_up': 6000},
    {'n': 8, 'no': 0, 'material': 'hdpe', 'y_lb': 2300, 'y_up': 4000},
    {'n': 9, 'no': 0, 'material': 'metal', 'y_lb': 4300, 'y_up': 6300},
    {'n': 10, 'no': 0, 'material': 'misc', 'y_lb': 2600, 'y_up': 4800},
    {'n': 11, 'no': 0, 'material': 'newspaper', 'y_lb': 5500, 'y_up': 7500},
    {'n': 12, 'no': 0, 'material': 'other', 'y_lb': 3000, 'y_up': 5000},
    {'n': 13, 'no': 0, 'material': 'other_film', 'y_lb': 3000, 'y_up': 5000},
    {'n': 14, 'no': 0, 'material': 'over_pkg', 'y_lb': 3000, 'y_up': 5000},
    {'n': 15, 'no': 0, 'material': 'paper', 'y_lb': 2500, 'y_up': 5500},
    {'n': 16, 'no': 0, 'material': 'pp', 'y_lb': 3700, 'y_up': 5000},
    {'n': 17, 'no': 0, 'material': 'thick_film', 'y_lb': 3000, 'y_up': 5000},
    {'n': 18, 'no': 0, 'material': 'tissue_paper', 'y_lb': 2500, 'y_up': 5700},
    {'n': 19, 'no': 0, 'material': 'transparent', 'y_lb': 2500, 'y_up': 5600},
    {'n': 20, 'no': 0, 'material': 'trash', 'y_lb': 3500, 'y_up': 6500},
    {'n': 21, 'no': 0, 'material': 'wood', 'y_lb': 2700, 'y_up': 3700}
]

material_specs_22_valid = [
    {'n': 0, 'no': 0, 'material': 'amazon_film', 'y_lb': 6000, 'y_up': 7500},
    {'n': 1, 'no': 0, 'material': 'brown_paper', 'y_lb': 9100, 'y_up': 10100},
    {'n': 2, 'no': 0, 'material': 'brown_pckg_paper', 'y_lb': 7800, 'y_up': 8800},
    {'n': 3, 'no': 0, 'material': 'bubble_wrap', 'y_lb': 6500, 'y_up': 7500},
    {'n': 4, 'no': 0, 'material': 'cardboard', 'y_lb': 7000, 'y_up': 8000},
    {'n': 5, 'no': 0, 'material': 'foam', 'y_lb': 6800, 'y_up': 7800},
    {'n': 6, 'no': 0, 'material': 'glossy', 'y_lb': 5500, 'y_up': 7500},
    {'n': 7, 'no': 0, 'material': 'grocery', 'y_lb': 6000, 'y_up': 7600},
    {'n': 8, 'no': 0, 'material': 'hdpe', 'y_lb': 7400, 'y_up': 8000},
    {'n': 9, 'no': 0, 'material': 'metal', 'y_lb': 6300, 'y_up': 7300},
    {'n': 10, 'no': 0, 'material': 'misc', 'y_lb': 5200, 'y_up': 6200},
    {'n': 11, 'no': 0, 'material': 'newspaper', 'y_lb': 7500, 'y_up': 8500},
    {'n': 12, 'no': 0, 'material': 'other', 'y_lb': 5000, 'y_up': 6000},
    {'n': 13, 'no': 0, 'material': 'other_film', 'y_lb': 5000, 'y_up': 6000},
    {'n': 14, 'no': 0, 'material': 'over_pkg', 'y_lb': 5000, 'y_up': 6000},
    {'n': 15, 'no': 0, 'material': 'paper', 'y_lb': 5500, 'y_up': 6000},
    {'n': 16, 'no': 0, 'material': 'pp', 'y_lb': 5000, 'y_up': 5500},
    {'n': 17, 'no': 0, 'material': 'thick_film', 'y_lb': 5000, 'y_up': 6500},
    {'n': 18, 'no': 0, 'material': 'tissue_paper', 'y_lb': 6000, 'y_up': 8000},
    {'n': 19, 'no': 0, 'material': 'transparent', 'y_lb': 6000, 'y_up': 8000},
    {'n': 20, 'no': 0, 'material': 'trash', 'y_lb': 2500, 'y_up': 3300},
    {'n': 21, 'no': 0, 'material': 'wood', 'y_lb': 3700, 'y_up': 4300}
]

material_specs_22_test = [
    {'n': 0, 'no': 0, 'material': 'amazon_film', 'y_lb': 26000, 'y_up': 27500},
    {'n': 1, 'no': 0, 'material': 'brown_paper', 'y_lb': 10100, 'y_up': 12100},
    {'n': 2, 'no': 0, 'material': 'brown_pckg_paper', 'y_lb': 6800, 'y_up': 7800},
    {'n': 3, 'no': 0, 'material': 'bubble_wrap', 'y_lb': 5100, 'y_up': 6100},
    {'n': 4, 'no': 0, 'material': 'cardboard', 'y_lb': 8000, 'y_up': 9000},
    {'n': 5, 'no': 0, 'material': 'foam', 'y_lb': 7800, 'y_up': 9800},
    {'n': 6, 'no': 0, 'material': 'glossy', 'y_lb': 7500, 'y_up': 9500},
    {'n': 7, 'no': 0, 'material': 'grocery', 'y_lb': 8000, 'y_up': 9600},
    {'n': 8, 'no': 0, 'material': 'hdpe', 'y_lb': 4000, 'y_up': 5000},
    {'n': 9, 'no': 0, 'material': 'metal', 'y_lb': 7300, 'y_up': 8300},
    {'n': 10, 'no': 0, 'material': 'misc', 'y_lb': 6200, 'y_up': 8200},
    {'n': 11, 'no': 0, 'material': 'newspaper', 'y_lb': 8500, 'y_up': 10000},
    {'n': 12, 'no': 0, 'material': 'other', 'y_lb': 6000, 'y_up': 7500},
    {'n': 13, 'no': 0, 'material': 'other_film', 'y_lb': 6000, 'y_up': 7900},
    {'n': 14, 'no': 0, 'material': 'over_pkg', 'y_lb': 6000, 'y_up': 8000},
    {'n': 15, 'no': 0, 'material': 'paper', 'y_lb': 6000, 'y_up': 6800},
    {'n': 16, 'no': 0, 'material': 'pp', 'y_lb': 5500, 'y_up': 6000},
    {'n': 17, 'no': 0, 'material': 'thick_film', 'y_lb': 6500, 'y_up': 8000},
    {'n': 18, 'no': 0, 'material': 'tissue_paper', 'y_lb': 8000, 'y_up': 10000},
    {'n': 19, 'no': 0, 'material': 'transparent', 'y_lb': 8000, 'y_up': 10000},
    {'n': 20, 'no': 0, 'material': 'trash', 'y_lb': 6500, 'y_up': 8500},
    {'n': 21, 'no': 0, 'material': 'wood', 'y_lb': 4300, 'y_up': 5500}
]

#%% Expanded form
material_names = ['amazon_film', 'brown_paper', 'brown_pckg_papr', 'bubble_wrap', 'cardboard', 'foam', 'glossy', 'grocery', 'hdpe', 'metal', 'misc', 'newspaper', 'other', 'other_film', 'over_pkg', 'paper', 'pp', 'thick_film', 'tissue_paper', 'transparent', 'trash', 'wood']

material_specs_22_train = [
    # amazon_film (2950 - 5800)
    {'n': 0, 'no': 0, 'material': 'amazon_film', 'y_lb': 2950, 'y_up': 3450},
    {'n': 0, 'no': 1, 'material': 'amazon_film', 'y_lb': 3450, 'y_up': 3950},
    {'n': 0, 'no': 2, 'material': 'amazon_film', 'y_lb': 3950, 'y_up': 4450},
    {'n': 0, 'no': 3, 'material': 'amazon_film', 'y_lb': 4450, 'y_up': 4950},
    {'n': 0, 'no': 4, 'material': 'amazon_film', 'y_lb': 4950, 'y_up': 5450},
    {'n': 0, 'no': 5, 'material': 'amazon_film', 'y_lb': 5450, 'y_up': 5800},

    # brown_paper (5000 - 8600)
    {'n': 1, 'no': 0, 'material': 'brown_paper', 'y_lb': 5000, 'y_up': 5500},
    {'n': 1, 'no': 1, 'material': 'brown_paper', 'y_lb': 5500, 'y_up': 6000},
    {'n': 1, 'no': 2, 'material': 'brown_paper', 'y_lb': 6000, 'y_up': 6500},
    {'n': 1, 'no': 3, 'material': 'brown_paper', 'y_lb': 6500, 'y_up': 7000},
    {'n': 1, 'no': 4, 'material': 'brown_paper', 'y_lb': 7000, 'y_up': 7500},
    {'n': 1, 'no': 5, 'material': 'brown_paper', 'y_lb': 7500, 'y_up': 8000},
    {'n': 1, 'no': 6, 'material': 'brown_paper', 'y_lb': 8000, 'y_up': 8500},
    {'n': 1, 'no': 7, 'material': 'brown_paper', 'y_lb': 8500, 'y_up': 8600},

    # brown_pckg_papr (3800 - 5800)
    {'n': 2, 'no': 0, 'material': 'brown_pckg_papr', 'y_lb': 3800, 'y_up': 4300},
    {'n': 2, 'no': 1, 'material': 'brown_pckg_papr', 'y_lb': 4300, 'y_up': 4800},
    {'n': 2, 'no': 2, 'material': 'brown_pckg_papr', 'y_lb': 4800, 'y_up': 5300},
    {'n': 2, 'no': 3, 'material': 'brown_pckg_papr', 'y_lb': 5300, 'y_up': 5800},

    # bubble_wrap (2900 - 5100)
    {'n': 3, 'no': 0, 'material': 'bubble_wrap', 'y_lb': 2900, 'y_up': 3400},
    {'n': 3, 'no': 1, 'material': 'bubble_wrap', 'y_lb': 3400, 'y_up': 3900},
    {'n': 3, 'no': 2, 'material': 'bubble_wrap', 'y_lb': 3900, 'y_up': 4400},
    {'n': 3, 'no': 3, 'material': 'bubble_wrap', 'y_lb': 4400, 'y_up': 4900},
    {'n': 3, 'no': 4, 'material': 'bubble_wrap', 'y_lb': 4900, 'y_up': 5100},

    # cardboard (3700 - 6300)
    {'n': 4, 'no': 0, 'material': 'cardboard', 'y_lb': 3700, 'y_up': 4200},
    {'n': 4, 'no': 1, 'material': 'cardboard', 'y_lb': 4200, 'y_up': 4700},
    {'n': 4, 'no': 2, 'material': 'cardboard', 'y_lb': 4700, 'y_up': 5200},
    {'n': 4, 'no': 3, 'material': 'cardboard', 'y_lb': 5200, 'y_up': 5700},
    {'n': 4, 'no': 4, 'material': 'cardboard', 'y_lb': 5700, 'y_up': 6200},
    {'n': 4, 'no': 5, 'material': 'cardboard', 'y_lb': 6200, 'y_up': 6300},

    # foam (3800 - 6800)
    {'n': 5, 'no': 0, 'material': 'foam', 'y_lb': 3800, 'y_up': 4300},
    {'n': 5, 'no': 1, 'material': 'foam', 'y_lb': 4300, 'y_up': 4800},
    {'n': 5, 'no': 2, 'material': 'foam', 'y_lb': 4800, 'y_up': 5300},
    {'n': 5, 'no': 3, 'material': 'foam', 'y_lb': 5300, 'y_up': 5800},
    {'n': 5, 'no': 4, 'material': 'foam', 'y_lb': 5800, 'y_up': 6300},
    {'n': 5, 'no': 5, 'material': 'foam', 'y_lb': 6300, 'y_up': 6800},

    # glossy (3000 - 5300)
    {'n': 6, 'no': 0, 'material': 'glossy', 'y_lb': 3000, 'y_up': 3500},
    {'n': 6, 'no': 1, 'material': 'glossy', 'y_lb': 3500, 'y_up': 4000},
    {'n': 6, 'no': 2, 'material': 'glossy', 'y_lb': 4000, 'y_up': 4500},
    {'n': 6, 'no': 3, 'material': 'glossy', 'y_lb': 4500, 'y_up': 5000},
    {'n': 6, 'no': 4, 'material': 'glossy', 'y_lb': 5000, 'y_up': 5300},

    # grocery (3000 - 6000)
    {'n': 7, 'no': 0, 'material': 'grocery', 'y_lb': 3000, 'y_up': 3500},
    {'n': 7, 'no': 1, 'material': 'grocery', 'y_lb': 3500, 'y_up': 4000},
    {'n': 7, 'no': 2, 'material': 'grocery', 'y_lb': 4000, 'y_up': 4500},
    {'n': 7, 'no': 3, 'material': 'grocery', 'y_lb': 4500, 'y_up': 5000},
    {'n': 7, 'no': 4, 'material': 'grocery', 'y_lb': 5000, 'y_up': 5500},
    {'n': 7, 'no': 5, 'material': 'grocery', 'y_lb': 5500, 'y_up': 6000},

    # hdpe (2300 - 4000)
    {'n': 8, 'no': 0, 'material': 'hdpe', 'y_lb': 2300, 'y_up': 2800},
    {'n': 8, 'no': 1, 'material': 'hdpe', 'y_lb': 2800, 'y_up': 3300},
    {'n': 8, 'no': 2, 'material': 'hdpe', 'y_lb': 3300, 'y_up': 3800},
    {'n': 8, 'no': 3, 'material': 'hdpe', 'y_lb': 3800, 'y_up': 4000},

    # metal (4300 - 6300)
    {'n': 9, 'no': 0, 'material': 'metal', 'y_lb': 4300, 'y_up': 4800},
    {'n': 9, 'no': 1, 'material': 'metal', 'y_lb': 4800, 'y_up': 5300},
    {'n': 9, 'no': 2, 'material': 'metal', 'y_lb': 5100, 'y_up': 5800},
    {'n': 9, 'no': 3, 'material': 'metal', 'y_lb': 5800, 'y_up': 6300},

    # misc (2600 - 4800)
    {'n': 10, 'no': 0, 'material': 'misc', 'y_lb': 2600, 'y_up': 3100},
    {'n': 10, 'no': 1, 'material': 'misc', 'y_lb': 3100, 'y_up': 3600},
    {'n': 10, 'no': 2, 'material': 'misc', 'y_lb': 3600, 'y_up': 4100},
    {'n': 10, 'no': 3, 'material': 'misc', 'y_lb': 4100, 'y_up': 4600},
    {'n': 10, 'no': 4, 'material': 'misc', 'y_lb': 4600, 'y_up': 4800},

    # newspaper (5500 - 7500)
    {'n': 11, 'no': 0, 'material': 'newspaper', 'y_lb': 5500, 'y_up': 6000},
    {'n': 11, 'no': 1, 'material': 'newspaper', 'y_lb': 6000, 'y_up': 6500},
    {'n': 11, 'no': 2, 'material': 'newspaper', 'y_lb': 6500, 'y_up': 7000},
    {'n': 11, 'no': 3, 'material': 'newspaper', 'y_lb': 7000, 'y_up': 7500},

    # other (3000 - 5000)
    {'n': 12, 'no': 0, 'material': 'other', 'y_lb': 3000, 'y_up': 3500},
    {'n': 12, 'no': 1, 'material': 'other', 'y_lb': 3500, 'y_up': 4000},
    {'n': 12, 'no': 2, 'material': 'other', 'y_lb': 4000, 'y_up': 4500},
    {'n': 12, 'no': 3, 'material': 'other', 'y_lb': 4500, 'y_up': 5000},

    # other_film (3000 - 5000)
    {'n': 13, 'no': 0, 'material': 'other_film', 'y_lb': 3000, 'y_up': 3500},
    {'n': 13, 'no': 1, 'material': 'other_film', 'y_lb': 3500, 'y_up': 4000},
    {'n': 13, 'no': 2, 'material': 'other_film', 'y_lb': 4000, 'y_up': 4500},
    {'n': 13, 'no': 3, 'material': 'other_film', 'y_lb': 4500, 'y_up': 5000},

    # over_pkg (3000 - 5000)
    {'n': 14, 'no': 0, 'material': 'over_pkg', 'y_lb': 3000, 'y_up': 3500},
    {'n': 14, 'no': 1, 'material': 'over_pkg', 'y_lb': 3500, 'y_up': 4000},
    {'n': 14, 'no': 2, 'material': 'over_pkg', 'y_lb': 4000, 'y_up': 4500},
    {'n': 14, 'no': 3, 'material': 'over_pkg', 'y_lb': 4500, 'y_up': 5000},

    # paper (2500 - 5500)
    {'n': 15, 'no': 0, 'material': 'paper', 'y_lb': 2500, 'y_up': 3000},
    {'n': 15, 'no': 1, 'material': 'paper', 'y_lb': 3000, 'y_up': 3500},
    {'n': 15, 'no': 2, 'material': 'paper', 'y_lb': 3500, 'y_up': 4000},
    {'n': 15, 'no': 3, 'material': 'paper', 'y_lb': 4000, 'y_up': 4500},
    {'n': 15, 'no': 4, 'material': 'paper', 'y_lb': 4500, 'y_up': 5000},
    {'n': 15, 'no': 5, 'material': 'paper', 'y_lb': 5000, 'y_up': 5500},

    # pp (3700 - 5000)
    {'n': 16, 'no': 0, 'material': 'pp', 'y_lb': 3700, 'y_up': 4200},
    {'n': 16, 'no': 1, 'material': 'pp', 'y_lb': 4200, 'y_up': 4700},
    {'n': 16, 'no': 2, 'material': 'pp', 'y_lb': 4700, 'y_up': 5000},

    # thick_film (3000 - 5000)
    {'n': 17, 'no': 0, 'material': 'thick_film', 'y_lb': 3000, 'y_up': 3500},
    {'n': 17, 'no': 1, 'material': 'thick_film', 'y_lb': 3500, 'y_up': 4000},
    {'n': 17, 'no': 2, 'material': 'thick_film', 'y_lb': 4000, 'y_up': 4500},
    {'n': 17, 'no': 3, 'material': 'thick_film', 'y_lb': 4500, 'y_up': 5000},

    # tissue_paper (2500 - 5700)
    {'n': 18, 'no': 0, 'material': 'tissue_paper', 'y_lb': 2500, 'y_up': 3000},
    {'n': 18, 'no': 1, 'material': 'tissue_paper', 'y_lb': 3000, 'y_up': 3500},
    {'n': 18, 'no': 2, 'material': 'tissue_paper', 'y_lb': 3500, 'y_up': 4000},
    {'n': 18, 'no': 3, 'material': 'tissue_paper', 'y_lb': 4000, 'y_up': 4500},
    {'n': 18, 'no': 4, 'material': 'tissue_paper', 'y_lb': 4500, 'y_up': 5000},
    {'n': 18, 'no': 5, 'material': 'tissue_paper', 'y_lb': 5000, 'y_up': 5500},
    {'n': 18, 'no': 6, 'material': 'tissue_paper', 'y_lb': 5500, 'y_up': 5700},

    # transparent (2500 - 5600)
    {'n': 19, 'no': 0, 'material': 'transparent', 'y_lb': 2500, 'y_up': 3000},
    {'n': 19, 'no': 1, 'material': 'transparent', 'y_lb': 3000, 'y_up': 3500},
    {'n': 19, 'no': 2, 'material': 'transparent', 'y_lb': 3500, 'y_up': 4000},
    {'n': 19, 'no': 3, 'material': 'transparent', 'y_lb': 4000, 'y_up': 4500},
    {'n': 19, 'no': 4, 'material': 'transparent', 'y_lb': 4500, 'y_up': 5000},
    {'n': 19, 'no': 5, 'material': 'transparent', 'y_lb': 5000, 'y_up': 5500},
    {'n': 19, 'no': 6, 'material': 'transparent', 'y_lb': 5500, 'y_up': 5600},

    # trash (3500 - 6500)
    {'n': 20, 'no': 0, 'material': 'trash', 'y_lb': 3500, 'y_up': 4000},
    {'n': 20, 'no': 1, 'material': 'trash', 'y_lb': 4000, 'y_up': 4500},
    {'n': 20, 'no': 2, 'material': 'trash', 'y_lb': 4500, 'y_up': 5000},
    {'n': 20, 'no': 3, 'material': 'trash', 'y_lb': 5000, 'y_up': 5500},
    {'n': 20, 'no': 4, 'material': 'trash', 'y_lb': 5500, 'y_up': 6000},
    {'n': 20, 'no': 5, 'material': 'trash', 'y_lb': 6000, 'y_up': 6500},

    # wood (2700 - 3700)
    {'n': 21, 'no': 0, 'material': 'wood', 'y_lb': 2700, 'y_up': 3200},
    {'n': 21, 'no': 1, 'material': 'wood', 'y_lb': 3200, 'y_up': 3700}
]

material_specs_22_valid = [
    # amazon_film (6000 - 7500)
    {'n': 0, 'no': 0, 'material': 'amazon_film', 'y_lb': 6000, 'y_up': 6500},
    {'n': 0, 'no': 1, 'material': 'amazon_film', 'y_lb': 6500, 'y_up': 7000},
    {'n': 0, 'no': 2, 'material': 'amazon_film', 'y_lb': 7000, 'y_up': 7500},

    # brown_paper (9100 - 10100)
    {'n': 1, 'no': 0, 'material': 'brown_paper', 'y_lb': 9100, 'y_up': 9600},
    {'n': 1, 'no': 1, 'material': 'brown_paper', 'y_lb': 9600, 'y_up': 10100},

    # brown_pckg_papr (7800 - 8800)
    {'n': 2, 'no': 0, 'material': 'brown_pckg_papr', 'y_lb': 7800, 'y_up': 8300},
    {'n': 2, 'no': 1, 'material': 'brown_pckg_papr', 'y_lb': 8300, 'y_up': 8800},

    # bubble_wrap (6500 - 7500)
    {'n': 3, 'no': 0, 'material': 'bubble_wrap', 'y_lb': 6500, 'y_up': 7000},
    {'n': 3, 'no': 1, 'material': 'bubble_wrap', 'y_lb': 7000, 'y_up': 7500},

    # cardboard (7000 - 8000)
    {'n': 4, 'no': 0, 'material': 'cardboard', 'y_lb': 7000, 'y_up': 7500},
    {'n': 4, 'no': 1, 'material': 'cardboard', 'y_lb': 7500, 'y_up': 8000},

    # foam (6800 - 7800)
    {'n': 5, 'no': 0, 'material': 'foam', 'y_lb': 6800, 'y_up': 7300},
    {'n': 5, 'no': 1, 'material': 'foam', 'y_lb': 7300, 'y_up': 7800},

    # glossy (5500 - 7500)
    {'n': 6, 'no': 0, 'material': 'glossy', 'y_lb': 5500, 'y_up': 6000},
    {'n': 6, 'no': 1, 'material': 'glossy', 'y_lb': 6000, 'y_up': 6500},
    {'n': 6, 'no': 2, 'material': 'glossy', 'y_lb': 6500, 'y_up': 7000},
    {'n': 6, 'no': 3, 'material': 'glossy', 'y_lb': 7000, 'y_up': 7500},

    # grocery (6000 - 7600)
    {'n': 7, 'no': 0, 'material': 'grocery', 'y_lb': 6000, 'y_up': 6500},
    {'n': 7, 'no': 1, 'material': 'grocery', 'y_lb': 6500, 'y_up': 7000},
    {'n': 7, 'no': 2, 'material': 'grocery', 'y_lb': 7000, 'y_up': 7600},

    # hdpe (7400 - 8000)
    {'n': 8, 'no': 0, 'material': 'hdpe', 'y_lb': 7400, 'y_up': 7900},
    {'n': 8, 'no': 1, 'material': 'hdpe', 'y_lb': 7900, 'y_up': 8000},

    # metal (6300 - 7300)
    {'n': 9, 'no': 0, 'material': 'metal', 'y_lb': 6300, 'y_up': 6800},
    {'n': 9, 'no': 1, 'material': 'metal', 'y_lb': 6800, 'y_up': 7300},

    # misc (5200 - 6200)
    {'n': 10, 'no': 0, 'material': 'misc', 'y_lb': 5200, 'y_up': 5700},
    {'n': 10, 'no': 1, 'material': 'misc', 'y_lb': 5700, 'y_up': 6200},

    # newspaper (7500 - 8500)
    {'n': 11, 'no': 0, 'material': 'newspaper', 'y_lb': 7500, 'y_up': 8000},
    {'n': 11, 'no': 1, 'material': 'newspaper', 'y_lb': 8000, 'y_up': 8500},

    # other (5000 - 6000)
    {'n': 12, 'no': 0, 'material': 'other', 'y_lb': 5000, 'y_up': 5500},
    {'n': 12, 'no': 1, 'material': 'other', 'y_lb': 5500, 'y_up': 6000},

    # other_film (5000 - 6000)
    {'n': 13, 'no': 0, 'material': 'other_film', 'y_lb': 5000, 'y_up': 5500},
    {'n': 13, 'no': 1, 'material': 'other_film', 'y_lb': 5500, 'y_up': 6000},

    # over_pkg (5000 - 6000)
    {'n': 14, 'no': 0, 'material': 'over_pkg', 'y_lb': 5000, 'y_up': 5500},
    {'n': 14, 'no': 1, 'material': 'over_pkg', 'y_lb': 5500, 'y_up': 6000},

    # paper (5500 - 6000)
    {'n': 15, 'no': 0, 'material': 'paper', 'y_lb': 5500, 'y_up': 6000},

    # pp (5000 - 5500)
    {'n': 16, 'no': 0, 'material': 'pp', 'y_lb': 5000, 'y_up': 5500},

    # thick_film (5000 - 6500)
    {'n': 17, 'no': 0, 'material': 'thick_film', 'y_lb': 5000, 'y_up': 5500},
    {'n': 17, 'no': 1, 'material': 'thick_film', 'y_lb': 5500, 'y_up': 6000},
    {'n': 17, 'no': 2, 'material': 'thick_film', 'y_lb': 6000, 'y_up': 6500},

    # tissue_paper (6000 - 8000)
    {'n': 18, 'no': 0, 'material': 'tissue_paper', 'y_lb': 6000, 'y_up': 6500},
    {'n': 18, 'no': 1, 'material': 'tissue_paper', 'y_lb': 6500, 'y_up': 7000},
    {'n': 18, 'no': 2, 'material': 'tissue_paper', 'y_lb': 7000, 'y_up': 7500},
    {'n': 18, 'no': 3, 'material': 'tissue_paper', 'y_lb': 7500, 'y_up': 8000},

    # transparent (6000 - 8000)
    {'n': 19, 'no': 0, 'material': 'transparent', 'y_lb': 6000, 'y_up': 6500},
    {'n': 19, 'no': 1, 'material': 'transparent', 'y_lb': 6500, 'y_up': 7000},
    {'n': 19, 'no': 2, 'material': 'transparent', 'y_lb': 7000, 'y_up': 7500},
    {'n': 19, 'no': 3, 'material': 'transparent', 'y_lb': 7500, 'y_up': 8000},

    # trash (2500 - 3300)
    {'n': 20, 'no': 0, 'material': 'trash', 'y_lb': 2500, 'y_up': 3000},
    {'n': 20, 'no': 1, 'material': 'trash', 'y_lb': 3000, 'y_up': 3300},

    # wood (3700 - 4300)
    {'n': 21, 'no': 0, 'material': 'wood', 'y_lb': 3700, 'y_up': 4200},
    {'n': 21, 'no': 1, 'material': 'wood', 'y_lb': 4200, 'y_up': 4300}
]

material_specs_22_test = [
    # amazon_film (26000 - 27500)
    {'n': 0, 'no': 0, 'material': 'amazon_film', 'y_lb': 26000, 'y_up': 26500},
    {'n': 0, 'no': 1, 'material': 'amazon_film', 'y_lb': 26500, 'y_up': 27000},
    {'n': 0, 'no': 2, 'material': 'amazon_film', 'y_lb': 27000, 'y_up': 27500},

    # brown_paper (10100 - 12100)
    {'n': 1, 'no': 0, 'material': 'brown_paper', 'y_lb': 10100, 'y_up': 10600},
    {'n': 1, 'no': 1, 'material': 'brown_paper', 'y_lb': 10600, 'y_up': 11100},
    {'n': 1, 'no': 2, 'material': 'brown_paper', 'y_lb': 11100, 'y_up': 11600},
    {'n': 1, 'no': 3, 'material': 'brown_paper', 'y_lb': 11600, 'y_up': 12100},

    # brown_pckg_papr (6800 - 7800)
    {'n': 2, 'no': 0, 'material': 'brown_pckg_papr', 'y_lb': 6800, 'y_up': 7300},
    {'n': 2, 'no': 1, 'material': 'brown_pckg_papr', 'y_lb': 7300, 'y_up': 7800},

    # bubble_wrap (5100 - 6100)
    {'n': 3, 'no': 0, 'material': 'bubble_wrap', 'y_lb': 5100, 'y_up': 5600},
    {'n': 3, 'no': 1, 'material': 'bubble_wrap', 'y_lb': 5600, 'y_up': 6100},

    # cardboard (8000 - 9000)
    {'n': 4, 'no': 0, 'material': 'cardboard', 'y_lb': 8000, 'y_up': 8500},
    {'n': 4, 'no': 1, 'material': 'cardboard', 'y_lb': 8500, 'y_up': 9000},

    # foam (7800 - 9800)
    {'n': 5, 'no': 0, 'material': 'foam', 'y_lb': 7800, 'y_up': 8300},
    {'n': 5, 'no': 1, 'material': 'foam', 'y_lb': 8300, 'y_up': 8800},
    {'n': 5, 'no': 2, 'material': 'foam', 'y_lb': 8800, 'y_up': 9300},
    {'n': 5, 'no': 3, 'material': 'foam', 'y_lb': 9300, 'y_up': 9800},

    # glossy (7500 - 9500)
    {'n': 6, 'no': 0, 'material': 'glossy', 'y_lb': 7500, 'y_up': 8000},
    {'n': 6, 'no': 1, 'material': 'glossy', 'y_lb': 8000, 'y_up': 8500},
    {'n': 6, 'no': 2, 'material': 'glossy', 'y_lb': 8500, 'y_up': 9000},
    {'n': 6, 'no': 3, 'material': 'glossy', 'y_lb': 9000, 'y_up': 9500},

    # grocery (8000 - 9600)
    {'n': 7, 'no': 0, 'material': 'grocery', 'y_lb': 8000, 'y_up': 8500},
    {'n': 7, 'no': 1, 'material': 'grocery', 'y_lb': 8500, 'y_up': 9000},
    {'n': 7, 'no': 2, 'material': 'grocery', 'y_lb': 9000, 'y_up': 9600},

    # hdpe (4000 - 5000)
    {'n': 8, 'no': 0, 'material': 'hdpe', 'y_lb': 4000, 'y_up': 4500},
    {'n': 8, 'no': 1, 'material': 'hdpe', 'y_lb': 4500, 'y_up': 5000},

    # metal (7300 - 8300)
    {'n': 9, 'no': 0, 'material': 'metal', 'y_lb': 7300, 'y_up': 7800},
    {'n': 9, 'no': 1, 'material': 'metal', 'y_lb': 7800, 'y_up': 8300},

    # misc (6200 - 8200)
    {'n': 10, 'no': 0, 'material': 'misc', 'y_lb': 6200, 'y_up': 6700},
    {'n': 10, 'no': 1, 'material': 'misc', 'y_lb': 6700, 'y_up': 7200},
    {'n': 10, 'no': 2, 'material': 'misc', 'y_lb': 7200, 'y_up': 7700},
    {'n': 10, 'no': 3, 'material': 'misc', 'y_lb': 7700, 'y_up': 8200},

    # newspaper (8500 - 10000)
    {'n': 11, 'no': 0, 'material': 'newspaper', 'y_lb': 8500, 'y_up': 9000},
    {'n': 11, 'no': 1, 'material': 'newspaper', 'y_lb': 9000, 'y_up': 9500},
    {'n': 11, 'no': 2, 'material': 'newspaper', 'y_lb': 9500, 'y_up': 10000},

    # other (6000 - 7500)
    {'n': 12, 'no': 0, 'material': 'other', 'y_lb': 6000, 'y_up': 6500},
    {'n': 12, 'no': 1, 'material': 'other', 'y_lb': 6500, 'y_up': 7000},
    {'n': 12, 'no': 2, 'material': 'other', 'y_lb': 7000, 'y_up': 7500},

    # other_film (6000 - 7900)
    {'n': 13, 'no': 0, 'material': 'other_film', 'y_lb': 6000, 'y_up': 6500},
    {'n': 13, 'no': 1, 'material': 'other_film', 'y_lb': 6500, 'y_up': 7000},
    {'n': 13, 'no': 2, 'material': 'other_film', 'y_lb': 7000, 'y_up': 7500},
    {'n': 13, 'no': 3, 'material': 'other_film', 'y_lb': 7500, 'y_up': 7900},

    # over_pkg (6000 - 8000)
    {'n': 14, 'no': 0, 'material': 'over_pkg', 'y_lb': 6000, 'y_up': 6500},
    {'n': 14, 'no': 1, 'material': 'over_pkg', 'y_lb': 6500, 'y_up': 7000},
    {'n': 14, 'no': 2, 'material': 'over_pkg', 'y_lb': 7000, 'y_up': 7500},
    {'n': 14, 'no': 3, 'material': 'over_pkg', 'y_lb': 7500, 'y_up': 8000},

    # paper (6000 - 6800)
    {'n': 15, 'no': 0, 'material': 'paper', 'y_lb': 6000, 'y_up': 6400},
    {'n': 15, 'no': 1, 'material': 'paper', 'y_lb': 6400, 'y_up': 6800},

    # pp (5500 - 6000)
    {'n': 16, 'no': 0, 'material': 'pp', 'y_lb': 5500, 'y_up': 6000},

    # thick_film (6500 - 8000)
    {'n': 17, 'no': 0, 'material': 'thick_film', 'y_lb': 6500, 'y_up': 7000},
    {'n': 17, 'no': 1, 'material': 'thick_film', 'y_lb': 7000, 'y_up': 7500},
    {'n': 17, 'no': 2, 'material': 'thick_film', 'y_lb': 7500, 'y_up': 8000},

    # tissue_paper (8000 - 10000)
    {'n': 18, 'no': 0, 'material': 'tissue_paper', 'y_lb': 8000, 'y_up': 8500},
    {'n': 18, 'no': 1, 'material': 'tissue_paper', 'y_lb': 8500, 'y_up': 9000},
    {'n': 18, 'no': 2, 'material': 'tissue_paper', 'y_lb': 9000, 'y_up': 9500},
    {'n': 18, 'no': 3, 'material': 'tissue_paper', 'y_lb': 9500, 'y_up': 10000},

    # transparent (8000 - 10000)
    {'n': 19, 'no': 0, 'material': 'transparent', 'y_lb': 8000, 'y_up': 8500},
    {'n': 19, 'no': 1, 'material': 'transparent', 'y_lb': 8500, 'y_up': 9000},
    {'n': 19, 'no': 2, 'material': 'transparent', 'y_lb': 9000, 'y_up': 9500},
    {'n': 19, 'no': 3, 'material': 'transparent', 'y_lb': 9500, 'y_up': 10000},

    # trash (6500 - 8500)
    {'n': 20, 'no': 0, 'material': 'trash', 'y_lb': 6500, 'y_up': 7000},
    {'n': 20, 'no': 1, 'material': 'trash', 'y_lb': 7000, 'y_up': 7500},
    {'n': 20, 'no': 2, 'material': 'trash', 'y_lb': 7500, 'y_up': 8000},
    {'n': 20, 'no': 3, 'material': 'trash', 'y_lb': 8000, 'y_up': 8500},

    # wood (4300 - 5500)
    {'n': 21, 'no': 0, 'material': 'wood', 'y_lb': 4300, 'y_up': 4900},
    {'n': 21, 'no': 1, 'material': 'wood', 'y_lb': 4900, 'y_up': 5500}
]

# %% Automate data extraction - this only gives true spectra
time_start = time.time()
y_length = 0
df_len=0
# for entry in material_specs_22_train:
# for entry in material_specs_22_valid:
for entry in material_specs_22_test:
    
    n = entry['n']
    no = entry['no']
    material = entry['material']#.strip("'")  # remove quotes if needed
    y_lb = entry['y_lb']
    y_up = entry['y_up']

    print(f"Processing: {material} [{no}]")
    
    main = NIR22.get(material)

    smoothed_cube, gray_img, final_mask, labels, stats, centroids = process_hyperspectral_subregion(
        image=main,                 
        x_lb=32,
        x_ub=160,
        y_lb=y_lb,
        y_ub=y_up,
        window_size=7,
        poly_order=2,
        bands_for_gray=[29,19,90],
        blur_ksize=(5,5),
        otsu_thresh_offset=0.0,
        morph_kernel_size=1,
        morph_dilate_iter=1,
        morph_erode_iter=1,
        display_plot=False
    )
    # plt.imshow(final_mask, cmap='gray')


    im = get_dis_spectra_gmm(
        smoothed_cube,
        labels,
        stats,
        n=10,#10,
        x=100,
        p=20, #20
        q=50, #50
        variance_threshold=500, #100
        alpha=0.2, #tune
        k_min=2,
        k_max=None,
        plot_results=False,
        display_cluster_map=False,
        print_summary=False    
    )

    df2 = create_material_label_spectra_dataframe(im, wavelengths22, material)
    unique_id = str(n) + '_' + str(no) + '_' + df2['label_idx'].astype(str) # Create unique blob ID for data training partitioning
    df2.insert(1, 'unique_blob_id', unique_id)# Insert it at index 1 (the 2nd column)
    df_len += len(df2)
    print(f"Extracted {df_len} spectra...now at {material} [{no}]")
    
    # output_folder1 = "D:/INL Project/Python_scripts/For_Paper/ClassNMSW/nir22/train"
    # output_folder1 = "D:/INL Project/Python_scripts/For_Paper/ClassNMSW/nir22/valid"
    output_folder1 = "D:/INL Project/Python_scripts/For_Paper/ClassNMSW/nir22/test"
    output_path1 = os.path.join(output_folder1, f"{material}_{no}_spectra.csv")
    df2.to_csv(output_path1, index=False)
    
    y_length += (y_up - y_lb)

time_end = time.time()
elapsed_time = time_end - time_start
print(f"Total processing time: {elapsed_time:.2f} seconds")
print(f"Total y_length processed: {y_length}")
average_time_per_1000_y = (elapsed_time / y_length) * 1000
print(f"Average time per 1000 y-units: {average_time_per_1000_y:.2f} seconds")


# %% manual Manually test one material and region
n = 1
material = material_names[n]
main = NIR22.get(material)
no = 0
print(material)

# no = 0 ################
smoothed_cube, gray_img, final_mask, labels, stats, centroids = process_hyperspectral_subregion(
    image=main,                 # your hyperspectral data object
    x_lb=32,
    x_ub=162,
    y_lb=5000,
    y_ub=5500,#6500
    window_size=7,
    poly_order=2,
    bands_for_gray=[29,19,90],
    blur_ksize=(5,5),
    otsu_thresh_offset=0.0,
    morph_kernel_size=1,
    morph_dilate_iter=1,
    morph_erode_iter=1,
    display_plot=False
)
plt.imshow(final_mask, cmap='gray')

# active_spectra = apply_mask_and_extract_spectra(smoothed_cube, final_mask)
# df = apply_mask_and_extract_spectra(smoothed_cube, final_mask,wavelengths17, group_name=material)

# output_folder = "D:/INL Project/Python_scripts/data1/all_data"
# output_path = os.path.join(output_folder, f"{material}_{no}_spectra.csv")
# df.to_csv(output_path, index=False)


im = get_dis_spectra_gmm(
    smoothed_cube,
    labels,
    stats,
    n=5,
    x=100,
    p=2, #20
    q=10, #50
    variance_threshold=1000,#100
    alpha=0.1, #tune
    k_min=2,
    k_max=None,
    plot_results=False,
    display_cluster_map=True,
    print_summary=False    
)

df2 = create_material_label_spectra_dataframe(im, wavelengths22, material)
unique_id = str(n) + '_' + str(no) + '_' + df2['label_idx'].astype(str)
df2.insert(1, 'unique_blob_id', unique_id)
# output_folder1 = "D:/INL Project/Python_scripts/data1/true_spectra"
# output_path1 = os.path.join(output_folder1, f"{material}_{no}_spectra.csv")
# df2.to_csv(output_path1, index=False)

# df3 = create_material_label_cluster_dataframe(im, wavelengths17, material)
# output_folder3 = "D:/INL Project/Python_scripts/data1/mean_variance"
# output_path3 = os.path.join(output_folder3, f"{material}_{no}_spectra.csv")
# df3.to_csv(output_path3, index=False)




# %%
