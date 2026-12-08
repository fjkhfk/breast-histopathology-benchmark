from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

from breast_histopathology_benchmark.data.loader import load_rgb_image


def extract_color_features(
    rgb: np.ndarray,
    bins: int = 16,
) -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected a 3-channel RGB image array")
    if bins <= 0:
        raise ValueError("bins must be a positive integer")

    features: list[np.ndarray] = []
    rgb_float = rgb.astype(np.float32)

    for channel_idx in range(3):
        channel = rgb_float[:, :, channel_idx]
        mean_val = np.array([channel.mean()], dtype=np.float32)
        std_val = np.array([channel.std()], dtype=np.float32)
        hist = cv2.calcHist([rgb], [channel_idx], None, [bins], [0, 256]).flatten()
        hist_sum = hist.sum()
        if hist_sum > 0:
            hist = hist / hist_sum
        features.extend([mean_val, std_val, hist.astype(np.float32)])

    return np.concatenate(features)


def extract_glcm_features(
    rgb: np.ndarray,
    distances: list[int] | None = None,
    angles: list[float] | None = None,
) -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected a 3-channel RGB image array")

    dists = distances if distances is not None else [1, 3]
    angs = angles if angles is not None else [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray_q = (gray // 4).astype(np.uint8)

    glcm = graycomatrix(
        gray_q,
        distances=dists,
        angles=angs,
        levels=64,
        symmetric=True,
        normed=True,
    )

    props = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
    values: list[float] = []
    for prop in props:
        stat = graycoprops(glcm, prop)
        values.append(float(stat.mean()))
        values.append(float(stat.std()))

    return np.array(values, dtype=np.float32)


def extract_image_features(
    image_path: str | Path,
    image_size: int | None = 224,
    color_hist_bins: int = 16,
    use_glcm: bool = True,
) -> np.ndarray:
    rgb = load_rgb_image(image_path=image_path, image_size=image_size)
    parts = [extract_color_features(rgb=rgb, bins=color_hist_bins)]
    if use_glcm:
        parts.append(extract_glcm_features(rgb=rgb))
    return np.concatenate(parts)


def extract_features_dataframe(
    df: pd.DataFrame,
    path_col: str = "path",
    image_size: int | None = 224,
    color_hist_bins: int = 16,
    use_glcm: bool = True,
) -> np.ndarray:
    if df.empty:
        raise ValueError("Input dataframe is empty; cannot extract features")
    if path_col not in df.columns:
        raise KeyError(f"Missing required column '{path_col}' in dataframe")

    rows = [
        extract_image_features(
            image_path=img_path,
            image_size=image_size,
            color_hist_bins=color_hist_bins,
            use_glcm=use_glcm,
        )
        for img_path in df[path_col]
    ]
    return np.vstack(rows)