#%% import libraries

import os
import sys
import glob

import pickle
import sklearn.metrics as skm
import tensorflow as tf
from pyts.image import GramianAngularField

from tensorflow import keras
from tensorflow.keras import layers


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

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, random_split, Dataset

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import classification_report, balanced_accuracy_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay
)

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import label_binarize
from sklearn.metrics import average_precision_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif

import cv2
from scipy.signal import savgol_filter
import math
import random
from sklearn.mixture import GaussianMixture
   

from sklearn.cluster import KMeans
# from your_module import dynamic_k_for_area, build_cluster_map, visualize_filled_clusters
# from your_module import build_cluster_map_from_kmeans, visualize_cluster_map  # if you have KMeans-specific versions
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap
from skimage.segmentation import find_boundaries

from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    balanced_accuracy_score,
    average_precision_score
)
from sklearn.preprocessing import label_binarize
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score


#%% Some functions

def standard_normal_variate(X):
    """Apply SNV: zero-mean and unit variance per row (sample)."""
    return (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)


def pretty_label(s: str) -> str:
    overrides = {
        "amazon_film": "Amazon Film",
        "brown_paper": "Brown Paper",
        "brown_pckg_papr": "Brown Packaging Paper",
        "bubble_wrap": "Bubble Wrap",
        "cardboard": "Cardboard",
        "foam": "Foam",
        "glossy": "Glossy Paper",
        "grocery": "Grocery Bag",
        "hdpe": "HDPE",
        "metal": "Metal",
        "misc": "Miscellaneous",
        "newspaper": "Newspaper",
        "other": "Other",
        "other_film": "Other Film",
        "over_pkg": "Over-Packaging",
        "paper": "Paper",
        "pp": "PP",
        "thick_film": "Thick Film",
        "tissue_paper": "Tissue Paper",
        "transparent": "Transparent Film",
        "trash": "Trash",
        "wood": "Wood",
    }
    return overrides.get(s, s.replace("_", " ").title())

def apply_savgol(X):
    # Applies 1st derivative SG smoothing
    return savgol_filter(X, window_length=7, polyorder=2, deriv=1, axis=1)

def apply_snv(X):
    # Standard Normal Variate transformation
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)
    return (X - mean) / std

# %% Load wavelengths
loaded_data = np.load('wavelength_data17.npz')
wavelengths17 = loaded_data['wavelength']

loaded_data = np.load('wavelength_data22.npz')
wavelengths22 = loaded_data['wavelength']

# %% Is Cuda available for PyTorch?
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# %% Load NIR17 folder and files
# ts = "D:/INL Project/Python_scripts/data_08_50/true_spectra"
# ts = "D:/INL Project/Python_scripts/For_Paper/ClassNMSW/data"
ts = "D:/INL Project/Python_scripts/For_Paper/ClassNMSW/data_2"

folders = [ts]
folder_dataframes = {}

for folder in folders:
    folder_path = Path(folder)
    csv_files = folder_path.glob("*.csv")
    df_list = []
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        df_list.append(df)
    
    if df_list:
        combined_df = pd.concat(df_list, ignore_index=True)
    else:
        combined_df = pd.DataFrame()  # Empty DataFrame if no CSV files
    folder_dataframes[folder] = combined_df
    
NIR17_df = folder_dataframes[ts]

# %% Pixel-level processing
#drop rows with any NaN values
NIR17_df = NIR17_df.dropna()
df = NIR17_df.copy()

#%%split into X and y
X = df.drop(columns=['material'])
y = df['material']

# split into train, valid and test sets
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y)
X_train, X_valid, y_train, y_valid = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)  # 0.25 x 0.8 = 0.2 

#%% Data transformation
# First derivative with Savitzky-Golay filter
X_train_sg = savgol_filter(
    X_train, window_length=7, polyorder=2, deriv=1, axis=1)
X_valid_sg = savgol_filter(
    X_valid, window_length=7, polyorder=2, deriv=1, axis=1)
X_test_sg = savgol_filter(
    X_test, window_length=7, polyorder=2, deriv=1, axis=1)

# Standard Normal Variate (SNV)
X_train_snv = standard_normal_variate(X_train_sg)
X_valid_snv = standard_normal_variate(X_valid_sg)
X_test_snv = standard_normal_variate(X_test_sg)


# %% Encode labels
label_encoder = LabelEncoder()
y_train_enc = label_encoder.fit_transform(y_train)
y_valid_enc = label_encoder.transform(y_valid)
y_test_enc = label_encoder.transform(y_test)
num_classes = len(label_encoder.classes_)

# %% MLP Pipeline
mlp_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('mlp', MLPClassifier(
        hidden_layer_sizes=(64, 64),
        activation='relu',
        solver='adam',
        batch_size=64,
        learning_rate_init=0.001,
        max_iter=200,
        early_stopping=True,
        validation_fraction=0.1,
        verbose=False,
        random_state=42
    ))
])

# cross validate MLP
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(
    mlp_pipeline, X_train_snv, y_train_enc, cv=kf, scoring='balanced_accuracy')
print(f"Cross-validated Balanced Accuracy scores: {cv_scores}")
print(f"Mean Balanced Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# Fit on train
start_time = time.time()
mlp_pipeline.fit(X_train_snv, y_train_enc)
end_time = time.time()
training_time = end_time - start_time
print(f"Training time on training set: {training_time:.2f} seconds")

# Save model
joblib.dump(mlp_pipeline, 'class_nmsw_model.pkl')
# %% # Evaluate on test set
start_time = time.time()
y_pred = mlp_pipeline.predict(X_test_snv)
pred_time = time.time() - start_time
print(f"Test Prediction Time: {pred_time:.2f} seconds")

test_balanced_acc = balanced_accuracy_score(y_test_enc, y_pred)
print(f"Test Balanced Accuracy: {test_balanced_acc*100:.2f}%")

# %% Performance metrics
# Probabilities for mAP
y_score = mlp_pipeline.predict_proba(X_test_snv)  # shape: (n_samples, n_classes)

class_labels = np.unique(y_test_enc)  # integer-encoded labels
class_names = label_encoder.inverse_transform(class_labels)  

prec, rec, f1, support = precision_recall_fscore_support(
    y_test_enc,
    y_pred,
    labels=class_labels,
    zero_division=0
)

# Balanced accuracy = macro recall
balanced_acc = balanced_accuracy_score(y_test_enc, y_pred)

# %% Confusion matrix
def plot_confusion_matrix_subset(
    y_true_u, y_pred_u, le_under, figsize=(16, 10),
    title='Layer-2 CNN (Subset) — Confusion Matrix', show_colorbar=True
):
    classes = np.asarray(le_under.classes_)
    pretty = [pretty_label(c) for c in classes]

    labels_idx = np.arange(len(classes))
    cm = confusion_matrix(y_true_u, y_pred_u, labels=labels_idx)

    with np.errstate(invalid="ignore", divide="ignore"):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=figsize)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=pretty)
    disp.plot(ax=ax, cmap='Blues', values_format=".1f", colorbar=show_colorbar)

    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel("Predicted label", fontsize=13)
    ax.set_ylabel("True label", fontsize=13)

    # X tick styling
    for label in ax.get_xticklabels():
        label.set_rotation(60)      # or 90
        label.set_ha('right')
        label.set_rotation_mode('anchor')
        label.set_fontsize(11)

    for label in ax.get_yticklabels():
        label.set_fontsize(11)

    # Diagonal bold
    for txt in ax.texts:
        x, y = txt.get_position()
        if int(round(x)) == int(round(y)):
            txt.set_fontsize(10)
            txt.set_fontweight('bold')
        else:
            txt.set_fontsize(10)

    fig.subplots_adjust(bottom=0.28)  # more space for x labels
    plt.show()
    return fig, ax, cm_norm

# %% plot confusion matrix
_, _, cm = plot_confusion_matrix_subset(
    y_true_u= y_test_enc,
    y_pred_u= y_pred,
    le_under=label_encoder,
    figsize=(16, 12),
    title='MLP on NIR17'
)

#%% For material-wise/ blob-wise performance, 
# each materials are given a unique ID which is consolidated after a pixel-wise performance,
# the predicted modal class is assumed as the class of the material

# the major difference with blob wise performance is that the data is extracted with a unique blob id 
# such that the materials in train, test and valid are separated to avoid leakage of materials pixels 
# in any of the dataset, for fair accuracy result

# %% Load NIR17 folder and files
train = "D:/INL Project/Python_scripts/For_Paper/ClassNMSW/data_3/train"
valid = "D:/INL Project/Python_scripts/For_Paper/ClassNMSW/data_3/valid"
test = "D:/INL Project/Python_scripts/For_Paper/ClassNMSW/data_3/test"

folders = [train, valid, test]
folder_dataframes = {}

for folder in folders:
    folder_path = Path(folder)
    csv_files = folder_path.glob("*.csv")
    df_list = []
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        df_list.append(df)
    
    if df_list:
        combined_df = pd.concat(df_list, ignore_index=True)
    else:
        combined_df = pd.DataFrame()  # Empty DataFrame if no CSV files
    folder_dataframes[folder] = combined_df
    
NIR17_train = folder_dataframes[train]
NIR17_valid = folder_dataframes[valid]
NIR17_test = folder_dataframes[test]

#%%