"""
night_enhance.py
----------------
Low-light / night image enhancement for real-time surveillance.

Techniques used:
  1. Gamma correction  – brightens dark frames non-linearly (fast, no artifacts)
  2. CLAHE             – optional contrast-limited adaptive histogram equalization
                         applied to the luminance channel (better detail in shadows)
"""

import cv2
import numpy as np


def _build_gamma_lut(gamma: float) -> np.ndarray:
    """Pre-compute a 256-entry lookup table for gamma correction."""
    inv_gamma = 1.0 / gamma
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8
    )
    return table


# Cache the LUT so it is only built once per gamma value
_LUT_CACHE: dict[float, np.ndarray] = {}


def enhance_night_image(
    frame: np.ndarray,
    gamma: float = 2.0,
    use_clahe: bool = True,
    clahe_clip: float = 2.0,
    clahe_tile: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Enhance a dark/night frame for better human detection.

    Parameters
    ----------
    frame       : BGR image (numpy array) from OpenCV
    gamma       : gamma value > 1 brightens the image (default 2.0)
    use_clahe   : apply CLAHE on the luminance channel after gamma (default True)
    clahe_clip  : clip limit for CLAHE (default 2.0)
    clahe_tile  : tile grid size for CLAHE (default 8x8)

    Returns
    -------
    enhanced BGR frame (same shape as input)
    """
    if frame is None or frame.size == 0:
        return frame

    # --- Step 1: Gamma correction (applied to full BGR frame) ---
    if gamma not in _LUT_CACHE:
        _LUT_CACHE[gamma] = _build_gamma_lut(gamma)
    enhanced = cv2.LUT(frame, _LUT_CACHE[gamma])

    # --- Step 2: CLAHE on luminance channel (optional) ---
    if use_clahe:
        # Convert to LAB color space; apply CLAHE only to L channel
        lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_tile)
        l_channel = clahe.apply(l_channel)

        lab = cv2.merge((l_channel, a_channel, b_channel))
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return enhanced
