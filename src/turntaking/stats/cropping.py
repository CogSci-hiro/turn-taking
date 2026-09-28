import numpy as np


def crop_time_margins_samples(
    X: np.ndarray,
    *,
    sfreq: float,
    left_margin: float,
    right_margin: float,
) -> tuple[np.ndarray, int, int]:
    """
    Crop a time axis by margins expressed in seconds, using sample indices.

    Parameters
    ----------
    X
        Array with shape (n_observations, n_times, n_space).
        (Space can be channels, channels×freq, etc.)
    sfreq
        Sampling frequency (Hz).
    left_margin, right_margin
        Seconds to remove from the left and right edges.

    Returns
    -------
    X_crop
        Cropped array.
    start_idx, end_idx
        Indices used for cropping in the original time axis.
        end_idx follows Python slicing conventions (exclusive), can be negative or None-equivalent.
    """
    if X.ndim != 3:
        raise ValueError(f"X must be 3D (N,T,S). Got {X.shape}")
    if left_margin < 0 or right_margin < 0:
        raise ValueError("left_margin and right_margin must be >= 0.")

    n_times = X.shape[1]
    start_idx = int(round(left_margin * sfreq))
    right_samp = int(round(right_margin * sfreq))

    if start_idx >= n_times:
        raise ValueError(
            f"left_margin={left_margin}s too large for n_times={n_times} at sfreq={sfreq}."
        )

    if right_samp == 0:
        end_idx = n_times
    else:
        end_idx = n_times - right_samp
        if end_idx <= start_idx:
            raise ValueError(
                f"Cropping removes all data: start_idx={start_idx}, end_idx={end_idx}, n_times={n_times}."
            )

    X_crop = X[:, start_idx:end_idx, :]
    return X_crop, start_idx, end_idx


def crop_square_scores_to_time_window(
    scores: np.ndarray,
    *,
    times_s: np.ndarray,
    tmin_s: float,
    tmax_s: float,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Crop square temporal-generalization scores to an inclusive time window.

    Parameters
    ----------
    scores
        Array with shape (n_subjects, n_times, n_times) or
        (n_subjects, n_splits, n_times, n_times).
    times_s
        Time axis shaped (n_times,).
    tmin_s, tmax_s
        Inclusive crop bounds in seconds.
    """
    scores = np.asarray(scores)
    times_s = np.asarray(times_s, dtype=float)

    if scores.ndim not in (3, 4):
        raise ValueError(f"scores must be 3D or 4D. Got shape={scores.shape}.")
    if times_s.ndim != 1:
        raise ValueError(f"times_s must be 1D. Got shape={times_s.shape}.")
    if tmax_s < tmin_s:
        raise ValueError(f"tmax_s must be >= tmin_s. Got {tmin_s}..{tmax_s}.")

    n_times = scores.shape[-1]
    if scores.shape[-2] != n_times:
        raise ValueError(f"scores must be square in the last two dims. Got shape={scores.shape}.")
    if times_s.shape[0] != n_times:
        raise ValueError(f"times_s length must match score axes. Got len={times_s.shape[0]} vs n_times={n_times}.")

    keep_idx = np.flatnonzero((times_s >= float(tmin_s)) & (times_s <= float(tmax_s)))
    if keep_idx.size == 0:
        raise ValueError(f"Crop window [{tmin_s}, {tmax_s}] keeps no decoding samples.")

    start_idx = int(keep_idx[0])
    end_idx = int(keep_idx[-1]) + 1

    if scores.ndim == 4:
        scores_crop = scores[:, :, start_idx:end_idx, start_idx:end_idx]
    else:
        scores_crop = scores[:, start_idx:end_idx, start_idx:end_idx]
    times_crop = times_s[start_idx:end_idx]
    return scores_crop, times_crop, start_idx, end_idx
