"""Cases from the Numba-vs-NumPy overload sweep in numba/numba#10937.

The issue's script times every ``np`` overload Numba supports against NumPy on
the same inputs and lists, worst ratio first, where Numba loses: ``ediff1d``,
the set operations (``intersect1d``/``union1d``/``setdiff1d``/``setxor1d``),
``convolve``, ``round``/``around``, ``linalg.norm``, the ``nan*`` reductions,
float32 ``sin``, and ``searchsorted`` on float input; and, where Numba wins:
``cumsum``/``cumprod``, float ``sum``/``mean``/``min``/``max``, ``datetime64``
and ``timedelta64`` arithmetic, float32 ``radians``/``degrees``/``fabs``,
``histogram``/``bincount``, short-circuiting ``any``/``allclose``, and small
``trace``/``rot90``. The cases below reproduce those measurements so the report
tracks the specific comparisons that motivated the issue.

Context: numba/numba#10937.
"""

from . import case

N = 1_000_000
N_SET = 100_000
N_SET_SMALL = 60
N_CONVOLVE = 5_000
N_SQRT = 32
DT_D = "datetime64[D]"
TD_D = "timedelta64[D]"


def _set_pair(rng, dtype, n):
    import numpy as np

    a = rng.randint(0, N_SET_SMALL, n).astype(dtype)
    b = rng.randint(0, N_SET_SMALL, n).astype(dtype)
    return a, b


@case("ediff1d/float32/C")
def ediff1d_float32_c(rng):
    import numpy as np

    from ._kernels import nb_ediff1d

    x = rng.rand(N).astype(np.float32)
    return np.ediff1d, nb_ediff1d, (x,)


@case("intersect1d/int64/C")
def intersect1d_int64_c(rng):
    import numpy as np

    from ._kernels import nb_intersect1d

    a, b = _set_pair(rng, np.int64, N_SET)
    return np.intersect1d, nb_intersect1d, (a, b)


@case("union1d/int64/C")
def union1d_int64_c(rng):
    import numpy as np

    from ._kernels import nb_union1d

    a, b = _set_pair(rng, np.int64, N_SET)
    return np.union1d, nb_union1d, (a, b)


@case("setdiff1d/int32/C")
def setdiff1d_int32_c(rng):
    import numpy as np

    from ._kernels import nb_setdiff1d

    a, b = _set_pair(rng, np.int32, N_SET)
    return np.setdiff1d, nb_setdiff1d, (a, b)


@case("setxor1d/float64/C")
def setxor1d_float64_c(rng):
    import numpy as np

    from ._kernels import nb_setxor1d

    a, b = _set_pair(rng, np.float64, N_SET)
    return np.setxor1d, nb_setxor1d, (a, b)


@case("convolve/float32/C")
def convolve_float32_c(rng):
    import numpy as np

    from ._kernels import nb_convolve

    a = rng.rand(N_CONVOLVE).astype(np.float32)
    b = rng.rand(N_CONVOLVE).astype(np.float32)
    return np.convolve, nb_convolve, (a, b)


@case("round/float32/C")
def round_float32_c(rng):
    import numpy as np

    from ._kernels import nb_round

    x = rng.rand(N).astype(np.float32)
    return np.round, nb_round, (x,)


@case("around/float32/C")
def around_float32_c(rng):
    import numpy as np

    from ._kernels import nb_around

    x = rng.rand(N).astype(np.float32)
    return (lambda x: np.around(x, 2)), nb_around, (x,)


@case("linalg.norm/float32/C")
def linalg_norm_float32_c(rng):
    import numpy as np

    from ._kernels import nb_norm

    x = rng.rand(N).astype(np.float32)
    return np.linalg.norm, nb_norm, (x,)


@case("nanmean/float64/nan")
def nanmean_float64_nan(rng):
    import numpy as np

    from ._kernels import nb_nanmean

    x = rng.rand(N)
    x[::7] = np.nan
    return np.nanmean, nb_nanmean, (x,)


@case("nansum/float64/nan")
def nansum_float64_nan(rng):
    import numpy as np

    from ._kernels import nb_nansum

    x = rng.rand(N)
    x[::7] = np.nan
    return np.nansum, nb_nansum, (x,)


@case("sin/float32/C")
def sin_float32_c(rng):
    import numpy as np

    from ._kernels import nb_sin

    x = rng.rand(N).astype(np.float32)
    return np.sin, nb_sin, (x,)


@case("searchsorted/float32/C")
def searchsorted_float32_c(rng):
    import numpy as np

    from ._kernels import nb_searchsorted

    haystack = np.sort(rng.rand(N_SET).astype(np.float32))
    needles = rng.rand(N_SET).astype(np.float32)
    return np.searchsorted, nb_searchsorted, (haystack, needles)


@case("cumprod/int64/C")
def cumprod_int64_c(rng):
    import numpy as np

    from ._kernels import nb_cumprod

    x = rng.randint(0, 2, N).astype(np.int64)
    return np.cumprod, nb_cumprod, (x,)


@case("min/float64/C")
def min_float64_c(rng):
    import numpy as np

    from ._kernels import nb_min

    x = rng.rand(N)
    return np.min, nb_min, (x,)


@case("max/float64/C")
def max_float64_c(rng):
    import numpy as np

    from ._kernels import nb_max

    x = rng.rand(N)
    return np.max, nb_max, (x,)


@case("datetime64/add_timedelta64")
def datetime64_add_timedelta64(rng):
    import numpy as np

    from ._kernels import nb_datetime_add

    d = rng.randint(0, 100_000, N).astype(DT_D)
    td = rng.randint(0, 1_000, N).astype(TD_D)
    return (lambda a, b: a + b), nb_datetime_add, (d, td)


@case("timedelta64/add")
def timedelta64_add(rng):
    import numpy as np

    from ._kernels import nb_timedelta_add

    td = rng.randint(0, 100_000, N).astype(TD_D)
    return (lambda a: a + a), nb_timedelta_add, (td,)


@case("radians/float32/C")
def radians_float32_c(rng):
    import numpy as np

    from ._kernels import nb_radians

    x = rng.rand(N).astype(np.float32)
    return np.radians, nb_radians, (x,)


@case("degrees/float32/C")
def degrees_float32_c(rng):
    import numpy as np

    from ._kernels import nb_degrees

    x = rng.rand(N).astype(np.float32)
    return np.degrees, nb_degrees, (x,)


@case("fabs/float32/C")
def fabs_float32_c(rng):
    import numpy as np

    from ._kernels import nb_fabs

    x = rng.rand(N).astype(np.float32) - 0.5
    return np.fabs, nb_fabs, (x,)


@case("histogram/float64/C")
def histogram_float64_c(rng):
    import numpy as np

    from ._kernels import nb_histogram

    x = rng.rand(N)
    return np.histogram, nb_histogram, (x,)


@case("bincount/int64/C")
def bincount_int64_c(rng):
    import numpy as np

    from ._kernels import nb_bincount

    x = rng.randint(0, 8, N).astype(np.int64)
    return np.bincount, nb_bincount, (x,)


@case("any/bool/C")
def any_bool_c(rng):
    import numpy as np

    from ._kernels import nb_any

    x = rng.rand(N) > 0.5
    x[0] = True
    return np.any, nb_any, (x,)


@case("allclose/float64/C")
def allclose_float64_c(rng):
    import numpy as np

    from ._kernels import nb_allclose

    x = rng.rand(N)
    y = x + 1e-12 * rng.rand(N)
    return np.allclose, nb_allclose, (x, y)


@case("trace/float64/32")
def trace_float64_32(rng):
    import numpy as np

    from ._kernels import nb_trace

    x = rng.rand(N_SQRT, N_SQRT)
    return np.trace, nb_trace, (x,)


@case("rot90/float64/32")
def rot90_float64_32(rng):
    import numpy as np

    from ._kernels import nb_rot90

    x = rng.rand(N_SQRT, N_SQRT)
    return np.rot90, nb_rot90, (x,)
