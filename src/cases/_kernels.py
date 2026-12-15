"""Numba kernels imported from case bodies after the version gate."""

import numpy as np
from numba import njit


@njit
def nb_sum(x):
    return np.sum(x)


@njit
def nb_mean(x):
    return np.mean(x)


@njit
def nb_add(x, y):
    out = np.empty_like(x)
    for i in range(x.size):
        out[i] = x[i] + y[i]
    return out


@njit
def nb_dot(a, b):
    return np.dot(a, b)


@njit
def nb_sort(x):
    return np.sort(x)


@njit
def nb_cumsum(x):
    out = np.empty_like(x)
    acc = 0.0
    for i in range(x.size):
        acc += x[i]
        out[i] = acc
    return out


@njit
def nb_where(cond, x, y):
    return np.where(cond, x, y)


@njit
def nb_searchsorted(a, v):
    return np.searchsorted(a, v)


@njit
def nb_sum_axis(x, axis):
    return np.sum(x, axis=axis)


@njit
def nb_sum_pair(a, b):
    return np.sum(a) + np.sum(b)


@njit
def nb_cumsum_flat(x):
    return np.cumsum(x)


@njit
def nb_cumsum_axis(x, axis):
    return np.cumsum(x, axis=axis)


@njit
def nb_ediff1d(x):
    return np.ediff1d(x)


@njit
def nb_intersect1d(a, b):
    return np.intersect1d(a, b)


@njit
def nb_union1d(a, b):
    return np.union1d(a, b)


@njit
def nb_setdiff1d(a, b):
    return np.setdiff1d(a, b)


@njit
def nb_setxor1d(a, b):
    return np.setxor1d(a, b)


@njit
def nb_convolve(a, b):
    return np.convolve(a, b)


@njit
def nb_round(x):
    return np.round(x)


@njit
def nb_around(x):
    return np.around(x, 2)


@njit
def nb_norm(x):
    return np.linalg.norm(x)


@njit
def nb_nanmean(x):
    return np.nanmean(x)


@njit
def nb_nansum(x):
    return np.nansum(x)


@njit
def nb_sin(x):
    return np.sin(x)


@njit
def nb_cumprod(x):
    return np.cumprod(x)


@njit
def nb_min(x):
    return np.min(x)


@njit
def nb_max(x):
    return np.max(x)


@njit
def nb_datetime_add(a, b):
    return a + b


@njit
def nb_timedelta_add(a):
    return a + a


@njit
def nb_radians(x):
    return np.radians(x)


@njit
def nb_degrees(x):
    return np.degrees(x)


@njit
def nb_fabs(x):
    return np.fabs(x)


@njit
def nb_histogram(x):
    return np.histogram(x)


@njit
def nb_bincount(x):
    return np.bincount(x)


@njit
def nb_any(x):
    return np.any(x)


@njit
def nb_allclose(a, b):
    return np.allclose(a, b)


@njit
def nb_trace(x):
    return np.trace(x)


@njit
def nb_rot90(x):
    return np.rot90(x)
