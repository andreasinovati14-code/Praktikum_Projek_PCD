import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def extract_glcm_features(rgb_image: np.ndarray):
    """Texture features from an RGB uint8 image using 32 gray levels."""
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    quantized = np.floor(gray.astype(np.float32) / 256.0 * 32).astype(np.uint8)
    glcm = graycomatrix(quantized, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=32, symmetric=True, normed=True)
    output = {}
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]:
        values = graycoprops(glcm, prop)
        output[f"glcm_{prop.lower()}_mean"] = float(values.mean())
    return output


def extract_hu_moments(binary_mask: np.ndarray):
    """Seven log-scaled Hu moments from a binary uint8 mask (foreground > 0)."""
    binary = (np.asarray(binary_mask) > 0).astype(np.uint8) * 255
    moments = cv2.moments(binary)
    hu = cv2.HuMoments(moments).flatten()
    return {f"hu_{i+1}": float(-np.sign(v) * np.log10(abs(v) + 1e-30)) for i, v in enumerate(hu)}
