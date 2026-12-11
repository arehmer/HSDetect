"""
Numpy helpers for the detector input, shared by training and inference
(NetInput, DLEngine). Numpy only, so it can be imported without tensorflow.

Scene level
-----------
The 'median' and 'raw' channels subtract a scene level from absolute sensor
values (~3000 dK), so that 0 means "at scene temperature". Otherwise zero
padding in the network and the masked corners become steps of ~3000 dK, far
above the contrast of a person.

estimate_scene_level() takes the median of the valid pixels: not exactly 0
(masked by ZeroCorners or ShrinkCenter) and, if given, inside the detection
mask. A person covering less than half of the frame barely moves it.
subtract_scene_level() keeps exact zeros at 0, so the mask stays a mask. It
has to run before anything resamples the frame (ShrinkCenter), otherwise the
averaged mask border turns into a ring of strongly negative values.
"""

import numpy as np


def estimate_scene_level(frame_raw: np.ndarray,
                         mask: np.ndarray = None) -> float:
    """Estimate a frame's own scene level, in the frame's units (dK).

    Parameters
    ----------
    frame_raw : np.ndarray
        (H, W) or (H, W, 1) frame of absolute sensor values.
    mask : np.ndarray or None
        Optional boolean/0-1 mask of the pixels that carry data, i.e. the
        sensor's detection mask. Pixels outside it are excluded, as are exact
        zeros in either case. See the module docstring for why both.

    Returns
    -------
    float or None
        The median of the valid pixels, or None if there are none -- in which
        case subtract_scene_level() leaves the frame alone rather than shifting
        it by a made-up number.
    """
    raw = np.asarray(frame_raw, dtype=np.float32)

    if raw.ndim == 3 and raw.shape[-1] == 1:
        raw = raw[..., 0]

    valid = raw != 0.0

    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != raw.shape:
            raise ValueError(f'Mask {mask.shape} does not match frame '
                             f'{raw.shape}.')
        valid &= mask.astype(bool)

    if not valid.any():
        return None

    return float(np.median(raw[valid]))


def subtract_scene_level(frame_raw: np.ndarray, offset: float) -> np.ndarray:
    """Subtract a scene level from an absolute-value frame, keeping the mask.

    Pixels that are exactly 0 stay exactly 0: they are the mask written by
    ZeroCorners or ShrinkCenter, not measurements, and after the subtraction 0
    is precisely the value that means "at the scene's temperature" -- which is
    what makes it the right thing for zero padding to extend the frame with.

    An `offset` of None returns the frame unchanged (as float32), so a frame
    whose scene level could not be estimated is passed through rather than
    corrupted.
    """
    raw = np.asarray(frame_raw, dtype=np.float32)

    if offset is None:
        return raw

    return np.where(raw == 0.0,
                    np.float32(0.0),
                    raw - np.float32(offset)).astype(np.float32)


def make_net_input(frame: np.ndarray) -> np.ndarray:
    """The frame as float32 (H, W, C); a 2-D frame becomes (H, W, 1). No
    batch axis."""
    x = np.asarray(frame, dtype=np.float32)

    if x.ndim == 2:
        x = x[..., np.newaxis]
    elif x.ndim != 3:
        raise ValueError(f'Expected a (H,W) or (H,W,C) frame, '
                         f'got shape {x.shape}.')

    return x
