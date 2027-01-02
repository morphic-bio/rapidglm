"""Bulk differential expression, the SCEPTRE-method perturbation workflow,
score scans, cis-QTL mapping and batch GLM fits through the RapidGLM C interface
(``librapidglm_c``; see docs/C_API.md).

Matrices are observations (samples or cells) by features, as in AnnData:
``counts`` and ``responses`` may be dense arrays, pandas DataFrames or SciPy
sparse matrices. Results are pandas DataFrames whose columns match the CLI
tables; run-level values (size factors, prior variances, rejection counts) are
in ``result.attrs``. Option names and values follow the CLI configuration keys
(docs/CLI.md).

The shared library is found through ``RAPIDGLM_C_LIBRARY``, next to this
package, or on the system library path.
"""

import ctypes
from functools import wraps
import ctypes.util
import os
import pathlib
from collections.abc import Mapping

import numpy as np
import pandas as pd

__all__ = ["bulk_de", "bulk_adjust", "nb_fixed_fits", "nb_dispersions", "sceptre", "sceptre_grid", "scan",
           "qtl", "fit_batch", "library_version"]

_size = ctypes.c_size_t
_double_p = ctypes.POINTER(ctypes.c_double)
_size_p = ctypes.POINTER(ctypes.c_size_t)
_text_p = ctypes.POINTER(ctypes.c_char_p)
_int_p = ctypes.POINTER(ctypes.c_int)


class _Dense(ctypes.Structure):
    _fields_ = [("rows", _size), ("cols", _size), ("values", _double_p)]


class _Sparse(ctypes.Structure):
    _fields_ = [
        ("rows", _size),
        ("cols", _size),
        ("column_ptr", _size_p),
        ("row_index", _size_p),
        ("values", _double_p),
    ]


class _FitOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", _size),
        ("family", ctypes.c_int),
        ("dispersion", ctypes.c_int),
        ("theta", ctypes.c_double),
        ("tolerance", ctypes.c_double),
        ("ridge", ctypes.c_double),
        ("max_iterations", _size),
        ("offset", _double_p),
        ("weights", _double_p),
        ("robust", ctypes.c_int),
        ("cox_reid", ctypes.c_int),
        ("singular_ok", ctypes.c_int),
    ]


class _BulkOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", _size),
        ("coefficient", _size),
        ("contrasts", _double_p),
        ("contrast_rows", _size),
        ("lrt", ctypes.c_int),
        ("size_factor_method", ctypes.c_int),
        ("size_factors", _double_p),
        ("trend", ctypes.c_int),
        ("min_mean", ctypes.c_double),
        ("outlier_sd", ctypes.c_double),
        ("cooks_cutoff", ctypes.c_double),
        ("alpha", ctypes.c_double),
        ("keep_minimum_start", ctypes.c_int),
        ("cooks_filter", ctypes.c_int),
        ("independent_filtering", ctypes.c_int),
        ("min_replicates_for_replace", _size),
        ("lfc_shrinkage", ctypes.c_int),
        ("seed", ctypes.c_uint64),
        ("threads", ctypes.c_int),
        ("min_dispersion", ctypes.c_double),
        ("max_dispersion", ctypes.c_double),
        ("legacy_cooks", ctypes.c_int),
    ]


class _QlOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", _size),
        ("coefficient", _size),
        ("contrasts", _double_p),
        ("contrast_rows", _size),
        ("filter", ctypes.c_int),
        ("min_count", ctypes.c_double),
        ("min_total_count", ctypes.c_double),
        ("large_n", ctypes.c_double),
        ("min_prop", ctypes.c_double),
        ("tmm", ctypes.c_int),
        ("norm_factors", _double_p),
        ("dispersion", ctypes.c_double),
        ("prior_count", ctypes.c_double),
        ("threads", ctypes.c_int),
    ]


class _SceptreOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", _size),
        ("model", _FitOptions),
        ("null_model", ctypes.c_int),
        ("high_moi", ctypes.c_int),
        ("nt_controls", ctypes.c_int),
        ("crt", ctypes.c_int),
        ("integration", ctypes.c_int),
        ("side", ctypes.c_int),
        ("approximate", ctypes.c_int),
        ("effect_fits", ctypes.c_int),
        ("budgets", _size_p),
        ("n_budgets", _size),
        ("screen", ctypes.c_double),
        ("cell_qc", ctypes.c_int),
        ("assignment_qc", ctypes.c_int),
        ("min_nonzero", _size),
        ("alpha", ctypes.c_double),
        ("lower_quantile", ctypes.c_double),
        ("upper_quantile", ctypes.c_double),
        ("max_mito", ctypes.c_double),
        ("qc_total", _double_p),
        ("qc_detected", _double_p),
        ("qc_mito", _double_p),
        ("seed", ctypes.c_uint64),
        ("threads", ctypes.c_int),
        ("bonferroni", ctypes.c_int),
        ("crt_draw", ctypes.c_int),
        ("fit_check", ctypes.c_int),
        ("confirm_draws", _size),
        ("stream_keys", ctypes.c_int),
        ("response_ids", _text_p),
        ("family", ctypes.c_int),
        ("family_size", _size * 3),
        ("null_start", ctypes.c_int),
        ("batch_scoring", ctypes.c_int),
    ]


class _ScanOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", _size),
        ("model", _FitOptions),
        ("null_model", ctypes.c_int),
        ("calibration", ctypes.c_int),
        ("side", ctypes.c_int),
        ("approximate", ctypes.c_int),
        ("effect_fits", ctypes.c_int),
        ("budgets", _size_p),
        ("n_budgets", _size),
        ("screen", ctypes.c_double),
        ("strata", _size_p),
        ("alpha", ctypes.c_double),
        ("min_nonzero", _size),
        ("bonferroni", ctypes.c_int),
        ("seed", ctypes.c_uint64),
        ("threads", ctypes.c_int),
        ("crt_draw", ctypes.c_int),
        ("fit_check", ctypes.c_int),
        ("confirm_draws", _size),
    ]


class _QtlOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", _size),
        ("model", _FitOptions),
        ("window", ctypes.c_int64),
        ("permutations", _size),
        ("nominal", ctypes.c_int),
        ("seed", ctypes.c_uint64),
        ("threads", ctypes.c_int),
        ("min_maf", ctypes.c_double),
        ("permutation_precision", ctypes.c_int),
        ("permutation_fits", ctypes.c_int),
    ]


_int64_p = ctypes.POINTER(ctypes.c_int64)
_int8_p = ctypes.POINTER(ctypes.c_int8)


class _QtlPhenotypes(ctypes.Structure):
    _fields_ = [("values", _Dense), ("id", _text_p), ("chrom", _text_p), ("start", _int64_p),
                ("end", _int64_p)]


class _QtlGenotypes(ctypes.Structure):
    _fields_ = [("variants", _size), ("samples", _size), ("calls", _int8_p), ("chrom", _text_p),
                ("position", _int64_p), ("id", _text_p), ("allele1", _text_p), ("allele2", _text_p)]


# Names used by the CLI configuration, mapped to the C enumerations.
_FAMILIES = {"gaussian": 0, "poisson": 1, "binomial": 2, "nb": 3, "negative_binomial": 3}
_DISPERSIONS = {"ml": 0, "moment": 1, "fixed": 2}
_SIZE_FACTORS = {"ratio": 0, "poscounts": 1}
_TRENDS = {"parametric": 0, "local": 1, "mean": 2}
_SHRINKAGE = {"none": 0, "normal": 1}
_PAIR_KINDS = {"discovery": 0, "negative": 1, "positive": 2}
_INTEGRATION = {"union": 0, "singleton": 1, "bonferroni": 2}
_SIDES = {"both": 0, "left": 1, "right": 2}
_NULL_MODELS = {"sceptre": 0, "direct": 1}
_EFFECT_FITS = {"significant": 0, "all": 1, "none": 2}
_CALIBRATIONS = {"asymptotic": 0, "permutation": 1, "crt": 2}
_CRT_DRAWS = {"thinned": 0, "direct": 1, "hazard": 2}
_SCEPTRE_DRAWS = dict(_CRT_DRAWS, alias_philox=3, hazard_philox=4)
_DEVICES = {"cpu": 0, "cuda": 1, "auto": 2}
_FIT_CHECKS = {"strict": 0, "ks": 1}
_APPROXIMATIONS = {"skew_normal": 1, "no_approximation": 0}
_ADJUSTMENTS = {"BH": 0, "bonferroni": 1}
_STREAM_KEYS = {"identity": 0, "position": 1}
_ADJUSTMENT_FAMILIES = {"tested": 0, "listed": 1}
_NULL_STARTS = {"refine": 0, "cold": 1}
_QTL_FAMILIES = {"gaussian": 0, "poisson": 1, "nb": 3, "negative_binomial": 3}
_QTL_PRECISIONS = {"single": 0, "double": 1}
_QTL_FITS = {"lockstep": 0, "separate": 1}


def _choice(name, value, choices):
    try:
        return choices[value]
    except KeyError:
        raise ValueError(f"{name} must be one of {'/'.join(choices)}, not {value!r}") from None


def _crt_draw_used(frame):
    """Name the CRT sampler used in ``attrs`` (the C interface gives its code)."""
    names = {code: name for name, code in _SCEPTRE_DRAWS.items()}
    names[5] = "legacy_mt19937"
    if "crt_draw_used" in frame.attrs:  # 1.6.0 on
        frame.attrs["crt_draw_used"] = names[int(frame.attrs["crt_draw_used"])]
    starts = {code: name for name, code in _NULL_STARTS.items()}
    if "null_start_used" in frame.attrs:  # 1.6.0 on
        frame.attrs["null_start_used"] = starts[int(frame.attrs["null_start_used"])]
    return frame


def _load():
    candidates = []
    if os.environ.get("RAPIDGLM_C_LIBRARY"):
        candidates.append(os.environ["RAPIDGLM_C_LIBRARY"])
    here = pathlib.Path(__file__).resolve().parent
    candidates += [str(p) for p in sorted(here.glob("librapidglm_c.*"))]
    found = ctypes.util.find_library("rapidglm_c")
    if found:
        candidates.append(found)
    errors = []
    for path in candidates:
        try:
            return ctypes.CDLL(path)
        except OSError as e:
            errors.append(f"{path}: {e}")
    raise OSError(
        "librapidglm_c not found; build it with CMake and set RAPIDGLM_C_LIBRARY"
        + ("".join(f"\n  {e}" for e in errors))
    )


_lib = None


def _library():
    global _lib
    if _lib is not None:
        return _lib
    lib = _load()
    # The feature/API version must be established before binding newer symbols.
    api = lib.rapidglm_c_api_version
    api.restype, api.argtypes = ctypes.c_int, []
    actual = api()
    if actual < 4:
        raise OSError(f"librapidglm_c has C API version {actual}, need 4")
    table_p = ctypes.c_void_p
    signatures = {
        "rapidglm_version": (ctypes.c_char_p, []),
        "rapidglm_c_api_version": (ctypes.c_int, []),
        "rapidglm_last_error": (ctypes.c_char_p, []),
        "rapidglm_set_division": (ctypes.c_int, [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]),
        "rapidglm_division_mode": (ctypes.c_int, []),
        "rapidglm_table_rows": (_size, [table_p]),
        "rapidglm_table_columns": (_size, [table_p]),
        "rapidglm_table_column_name": (ctypes.c_char_p, [table_p, _size]),
        "rapidglm_table_column_type": (ctypes.c_int, [table_p, _size]),
        "rapidglm_table_numeric": (_double_p, [table_p, ctypes.c_char_p]),
        "rapidglm_table_text": (ctypes.c_char_p, [table_p, ctypes.c_char_p, _size]),
        "rapidglm_table_scalars": (_size, [table_p]),
        "rapidglm_table_scalar_name": (ctypes.c_char_p, [table_p, _size]),
        "rapidglm_table_scalar": (ctypes.c_double, [table_p, ctypes.c_char_p]),
        "rapidglm_table_vectors": (_size, [table_p]),
        "rapidglm_table_vector_name": (ctypes.c_char_p, [table_p, _size]),
        "rapidglm_table_vector": (_double_p, [table_p, ctypes.c_char_p, _size_p]),
        "rapidglm_table_free": (None, [table_p]),
        "rapidglm_fit_options_init": (None, [ctypes.POINTER(_FitOptions)]),
        "rapidglm_bulk_options_init": (None, [ctypes.POINTER(_BulkOptions)]),
        "rapidglm_ql_options_init": (None, [ctypes.POINTER(_QlOptions)]),
        "rapidglm_sceptre_options_init": (None, [ctypes.POINTER(_SceptreOptions), ctypes.c_int]),
        "rapidglm_scan_options_init": (None, [ctypes.POINTER(_ScanOptions)]),
        "rapidglm_fit_batch": (
            ctypes.c_int,
            [
                ctypes.POINTER(_Dense),
                ctypes.POINTER(_Sparse),
                ctypes.POINTER(_FitOptions),
                ctypes.c_int,
                ctypes.POINTER(table_p),
            ],
        ),
        "rapidglm_bulk_de": (
            ctypes.c_int,
            [
                ctypes.POINTER(_Dense),
                ctypes.POINTER(_Sparse),
                ctypes.POINTER(_BulkOptions),
                ctypes.POINTER(table_p),
            ],
        ),
        "rapidglm_edger_ql": (
            ctypes.c_int,
            [
                ctypes.POINTER(_Dense),
                ctypes.POINTER(_Sparse),
                ctypes.POINTER(_QlOptions),
                ctypes.POINTER(table_p),
            ],
        ),
        "rapidglm_bulk_adjust": (
            ctypes.c_int,
            [_double_p, _double_p, _size, ctypes.c_double, ctypes.c_int, _double_p, _double_p],
        ),
        "rapidglm_nb_fixed_fits": (
            ctypes.c_int,
            [ctypes.POINTER(_Dense), ctypes.POINTER(_Dense), _double_p, _double_p, ctypes.c_double, _size,
             ctypes.c_double, ctypes.c_double, ctypes.c_int, _double_p, _double_p, _double_p, _int_p],
        ),
        "rapidglm_nb_floored_fits": (
            ctypes.c_int,
            [ctypes.POINTER(_Dense), ctypes.POINTER(_Dense), _double_p, _double_p, ctypes.c_double,
             ctypes.c_double, _size, ctypes.c_double, ctypes.c_double, ctypes.c_int, _double_p, _double_p,
             _double_p, _int_p],
        ),
        "rapidglm_nb_dispersions": (
            ctypes.c_int,
            [ctypes.POINTER(_Dense), ctypes.POINTER(_Dense), ctypes.POINTER(_Dense), _double_p,
             ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
             _double_p, _int_p],
        ),
        "rapidglm_sceptre": (
            ctypes.c_int,
            [
                ctypes.POINTER(_Dense),
                ctypes.POINTER(_Sparse),
                ctypes.POINTER(_Sparse),
                _size,
                _text_p,
                _text_p,
                _int_p,
                _size,
                _size_p,
                _text_p,
                _int_p,
                ctypes.POINTER(_SceptreOptions),
                ctypes.POINTER(table_p),
            ],
        ),
        "rapidglm_sceptre_grid": (
            ctypes.c_int,
            [
                ctypes.POINTER(_Dense),
                ctypes.POINTER(_Sparse),
                ctypes.POINTER(_Sparse),
                _size,
                _text_p,
                _text_p,
                _int_p,
                _size,
                _text_p,
                _size,
                _text_p,
                _size,
                _size_p,
                _size,
                _size_p,
                _text_p,
                _int_p,
                ctypes.POINTER(_SceptreOptions),
                ctypes.POINTER(table_p),
                ctypes.POINTER(table_p),
            ],
        ),
        "rapidglm_scan": (
            ctypes.c_int,
            [
                ctypes.POINTER(_Dense),
                ctypes.POINTER(_Sparse),
                ctypes.POINTER(_Sparse),
                _size,
                _size_p,
                _size_p,
                _text_p,
                ctypes.POINTER(_ScanOptions),
                ctypes.POINTER(table_p),
            ],
        ),
        "rapidglm_special_path": (ctypes.c_char_p, []),
    }
    # Raw addresses (rapidglm.special passes ndarray.ctypes.data).
    for f in ("log", "log1p", "exp", "lgamma", "digamma", "trigamma"):
        signatures[f"rapidglm_{f}_array"] = (ctypes.c_int, [ctypes.c_void_p, ctypes.c_void_p, _size])
    if actual >= 5:  # cis-QTL mapping (1.6.1)
        signatures["rapidglm_qtl_options_init"] = (None, [ctypes.POINTER(_QtlOptions)])
        signatures["rapidglm_qtl"] = (
            ctypes.c_int,
            [
                ctypes.POINTER(_QtlPhenotypes),
                ctypes.POINTER(_QtlGenotypes),
                ctypes.POINTER(_Dense),
                _double_p,
                ctypes.POINTER(_QtlOptions),
                ctypes.POINTER(table_p),
                ctypes.POINTER(table_p),
            ],
        )
    if actual >= 7:
        signatures["rapidglm_cuda_available"] = (ctypes.c_int, [])
        for name, outputs in (("rapidglm_sceptre", 1), ("rapidglm_sceptre_grid", 2)):
            result, args = signatures[name]
            signatures[name + "_ex"] = (result, args[:-outputs] + [ctypes.c_int] * 2 + args[-outputs:])
    if actual >= 8:
        for name, outputs in (("rapidglm_bulk_de", 1), ("rapidglm_edger_ql", 1), ("rapidglm_qtl", 2)):
            result, args = signatures[name]
            signatures[name + "_ex"] = (result, args[:-outputs] + [ctypes.c_int] + args[-outputs:])
    for name, (restype, argtypes) in signatures.items():
        function = getattr(lib, name)
        function.restype = restype
        function.argtypes = argtypes
    lib.api_version = actual
    _lib = lib
    return lib


def library_version():
    """Version of the loaded librapidglm_c."""
    return _library().rapidglm_version().decode()


def cuda_available():
    """Whether this C library can see a CUDA device for accelerated applications."""
    lib = _library()
    return lib.api_version >= 7 and bool(lib.rapidglm_cuda_available())


# Inputs. Each helper returns the C view plus the arrays it points into, which
# must stay alive until the call returns.


def _doubles(values, n=None, name="values"):
    if values is None:
        return None, None
    a = np.ascontiguousarray(np.asarray(values, dtype=np.float64).ravel())
    if n is not None and a.size != n:
        raise ValueError(f"{name} needs {n} values, got {a.size}")
    return a.ctypes.data_as(_double_p), a


def _sizes(values, n=None, name="values"):
    if values is None:
        return None, None
    a = np.asarray(values)
    if a.size and (a.min() < 0 or not np.all(np.equal(np.floor(a), a))):
        raise ValueError(f"{name} must be nonnegative integers")
    a = np.ascontiguousarray(a.astype(np.uintp).ravel())
    if n is not None and a.size != n:
        raise ValueError(f"{name} needs {n} values, got {a.size}")
    return a.ctypes.data_as(_size_p), a


def _texts(values):
    encoded = [str(v).encode() for v in values]
    array = (ctypes.c_char_p * len(encoded))(*encoded)
    return array, encoded


def _dense(x, name="design"):
    a = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        raise ValueError(f"{name} must be a matrix")
    return _Dense(a.shape[0], a.shape[1], a.ctypes.data_as(_double_p)), a


def _sparse(m, name):
    import scipy.sparse as sp

    if isinstance(m, pd.DataFrame):
        m = m.to_numpy()
    c = sp.csc_matrix(m, dtype=np.float64)
    c.sum_duplicates()
    c.sort_indices()
    ptr = np.ascontiguousarray(c.indptr.astype(np.uintp))
    index = np.ascontiguousarray(c.indices.astype(np.uintp))
    data = np.ascontiguousarray(c.data)
    view = _Sparse(
        c.shape[0],
        c.shape[1],
        ptr.ctypes.data_as(_size_p),
        index.ctypes.data_as(_size_p),
        data.ctypes.data_as(_double_p),
    )
    return view, (ptr, index, data)


def _feature_names(m):
    return list(m.columns) if isinstance(m, pd.DataFrame) else None


def _fit_options(o, n, family, dispersion, theta, tolerance, ridge, max_iterations, offset,
                 weights, robust, cox_reid, singular_ok):
    keep = []
    o.family = _choice("family", family, _FAMILIES)
    o.dispersion = _choice("dispersion", dispersion, _DISPERSIONS)
    for field, value in (("theta", theta), ("tolerance", tolerance), ("ridge", ridge)):
        if value is not None:
            setattr(o, field, float(value))
    if max_iterations is not None:
        o.max_iterations = int(max_iterations)
    o.offset, a = _doubles(offset, n, "offset")
    keep.append(a)
    o.weights, a = _doubles(weights, n, "weights")
    keep.append(a)
    o.robust, o.cox_reid, o.singular_ok = int(robust), int(cox_reid), int(singular_ok)
    return keep


def _call(function, *args, tables=1):
    """Call a C function whose last `tables` arguments receive result tables;
    returns the frame, or the list of frames when there are several."""
    results = [ctypes.c_void_p() for _ in range(tables)]
    status = function(*args, *(ctypes.byref(table) for table in results))
    if status != 0:
        message = _library().rapidglm_last_error().decode()
        raise (ValueError if status == 1 else RuntimeError)(message)
    try:
        frames = [_frame(table) for table in results]
    finally:
        for table in results:
            _library().rapidglm_table_free(table)
    return frames[0] if tables == 1 else frames


def _application(lib, name, device, *args, tables=1):
    """Call a version 8 device-aware entry point or the older CPU entry point."""
    backend = _choice("device", device, _DEVICES)
    if lib.api_version >= 8:
        result = _call(getattr(lib, name + "_ex"), *args, backend, tables=tables)
    else:
        if device == "cuda":
            raise ValueError("CUDA QTL and bulk DE need librapidglm_c with C API version 8 or newer")
        result = _call(getattr(lib, name), *args, tables=tables)
    attrs = (result if tables == 1 else result[0]).attrs
    attrs["device_used"] = ("cpu", "cuda")[int(attrs.get("device_used", 0))]
    return result


def _frame(table):
    lib = _library()
    rows = lib.rapidglm_table_rows(table)
    data = {}
    for k in range(lib.rapidglm_table_columns(table)):
        name = lib.rapidglm_table_column_name(table, k)
        if lib.rapidglm_table_column_type(table, k) == 0:
            pointer = lib.rapidglm_table_numeric(table, name)
            data[name.decode()] = np.ctypeslib.as_array(pointer, (rows,)).copy() if rows else np.empty(0)
        else:
            data[name.decode()] = [lib.rapidglm_table_text(table, name, i).decode() for i in range(rows)]
    frame = pd.DataFrame(data)
    for k in range(lib.rapidglm_table_scalars(table)):
        name = lib.rapidglm_table_scalar_name(table, k)
        frame.attrs[name.decode()] = lib.rapidglm_table_scalar(table, name)
    for k in range(lib.rapidglm_table_vectors(table)):
        name = lib.rapidglm_table_vector_name(table, k)
        length = _size()
        pointer = lib.rapidglm_table_vector(table, name, ctypes.byref(length))
        frame.attrs[name.decode()] = (
            np.ctypeslib.as_array(pointer, (length.value,)).copy() if length.value else np.empty(0)
        )
    frame.attrs["division"] = "fast" if frame.attrs["division_mode"] == 1 else "slow"
    return frame


def _index(frame, column, names):
    """Use feature names (from DataFrame inputs) for an index column."""
    if names is not None and len(frame):
        positions = frame[column].to_numpy().astype(np.int64)
        frame.insert(frame.columns.get_loc(column) + 1, column + "_name", [names[i] for i in positions])
    return frame


def _division_parameter(function):
    """Scope an explicit keyword-only division option to this calling thread."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        division = kwargs.get("division")
        if division is None:
            return function(*args, **kwargs)
        mode = _choice("division", division, {"slow": 0, "fast": 1})
        lib = _library()
        previous = ctypes.c_int()
        if lib.rapidglm_set_division(mode, ctypes.byref(previous)):
            raise ValueError(lib.rapidglm_last_error().decode())
        try:
            return function(*args, **kwargs)
        finally:
            lib.rapidglm_set_division(previous.value, None)
    return wrapped


@_division_parameter
def fit_batch(design, responses, family="nb", dispersion="ml", theta=None, tolerance=None,
              ridge=None, max_iterations=None, offset=None, weights=None, robust=False,
              cox_reid=False, singular_ok=False, threads=1, *, division=None):
    """Fit one GLM per response column. Columns: feature, status, theta,
    theta_boundary, log_likelihood, iterations and, per design column j,
    beta<j>, se<j>, wald_p<j>, boundary<j>."""
    lib = _library()
    x, xa = _dense(design)
    y, ya = _sparse(responses, "responses")
    o = _FitOptions()
    lib.rapidglm_fit_options_init(ctypes.byref(o))
    keep = _fit_options(o, x.rows, family, dispersion, theta, tolerance, ridge, max_iterations,
                        offset, weights, robust, cox_reid, singular_ok)
    frame = _call(lib.rapidglm_fit_batch, ctypes.byref(x), ctypes.byref(y), ctypes.byref(o),
                  int(threads))
    del xa, ya, keep
    return _index(frame, "feature", _feature_names(responses))


@_division_parameter
def bulk_de(design, counts, coefficient=None, contrast=None, coefficients=None, test="wald",
            size_factors="ratio", size_factor_values=None, trend="parametric", min_mean=None,
            keep_minimum_start=None, outlier_sd=None, cooks_filter=None, cooks_cutoff=None,
            min_replicates_for_replace=None, independent_filtering=None, alpha=None,
            lfc_shrink="none", min_dispersion=None, max_dispersion=None, legacy_cooks=True, seed=None,
            threads=1, *, division=None, device="cpu"):
    """Bulk differential expression by the DESeq2 procedure; counts are
    samples x genes. Tests the last design column unless ``coefficient``
    (a column index), ``contrast`` (one weight per column) or ``coefficients``
    (several columns tested jointly by LRT) is given.

    Columns: gene, status, baseMean, log2FoldChange, lfcSE, stat, pvalue, padj,
    dispGeneEst, dispFit, dispMAP, dispersion, dispOutlier, maxCooks, replaced,
    log2FoldChangeShrunk, lfcSEShrunk. ``attrs`` holds size_factors,
    prior_variance and the other run-level values.

    ``legacy_cooks`` (the default) computes Cook's distances with DESeq2's
    robust dispersion as implemented in PyDESeq2 (MIT; Muzellec et al. 2023),
    which reproduces DESeq2's outlier flags; ``legacy_cooks=False`` uses
    RapidGLM's own estimator, which flags more genes in designs with many small
    groups.

    device accepts "cpu" (default), "cuda" or "auto" with CPU fallback.
    CUDA estimates gene-wise and MAP dispersions for binary designs.
    The result's attrs["device_used"] records the selected backend."""
    lib = _library()
    x, xa = _dense(design)
    y, ya = _sparse(counts, "counts")
    o = _BulkOptions()
    lib.rapidglm_bulk_options_init(ctypes.byref(o))
    keep = []
    given = [v is not None for v in (coefficient, contrast, coefficients)]
    if sum(given) > 1:
        raise ValueError("give one of coefficient, contrast and coefficients")
    if coefficient is not None:
        if not 0 <= coefficient < x.cols or int(coefficient) != coefficient:
            raise ValueError("coefficient outside the design")
        o.coefficient = int(coefficient)
    rows = None
    if contrast is not None:
        rows = np.atleast_2d(np.asarray(contrast, dtype=np.float64))
    if coefficients is not None:
        rows = np.zeros((len(coefficients), x.cols))
        for r, j in enumerate(coefficients):
            if not 0 <= j < x.cols or int(j) != j:
                raise ValueError("coefficient outside the design")
            rows[r, int(j)] = 1
    if rows is not None:
        if rows.shape[1] != x.cols:
            raise ValueError(f"contrasts need {x.cols} weights per row")
        o.contrasts, a = _doubles(rows)
        o.contrast_rows = rows.shape[0]
        keep.append(a)
    o.lrt = int(_choice("test", test, {"wald": 0, "lrt": 1}))
    o.size_factor_method = _choice("size_factors", size_factors, _SIZE_FACTORS)
    o.size_factors, a = _doubles(size_factor_values, x.rows, "size_factor_values")
    keep.append(a)
    o.trend = _choice("trend", trend, _TRENDS)
    for field, value in (("min_mean", min_mean), ("min_dispersion", min_dispersion),
                         ("max_dispersion", max_dispersion), ("outlier_sd", outlier_sd),
                         ("cooks_cutoff", cooks_cutoff), ("alpha", alpha)):
        if value is not None:
            setattr(o, field, float(value))
    o.legacy_cooks = int(bool(legacy_cooks))
    for field, value in (("keep_minimum_start", keep_minimum_start), ("cooks_filter", cooks_filter),
                         ("independent_filtering", independent_filtering)):
        if value is not None:
            setattr(o, field, int(bool(value)))
    if min_replicates_for_replace is not None:
        o.min_replicates_for_replace = int(min_replicates_for_replace)
    o.lfc_shrinkage = _choice("lfc_shrink", lfc_shrink, _SHRINKAGE)
    if seed is not None:
        o.seed = int(seed)
    o.threads = int(threads)
    frame = _application(lib, "rapidglm_bulk_de", device,
                         ctypes.byref(x), ctypes.byref(y), ctypes.byref(o))
    del xa, ya, keep
    names = _feature_names(counts)
    if names is not None:
        frame.index = pd.Index(names, name="gene_name")
    return frame


@_division_parameter
def edger_ql(design, counts, coefficient=None, contrast=None, coefficients=None, filter=True,
             min_count=None, min_total_count=None, large_n=None, min_prop=None, normalization="tmm",
             norm_factors=None, dispersion=None, prior_count=None, threads=1, *, division=None, device="cpu"):
    """Quasi-likelihood differential expression following edgeR 4's default
    workflow (filterByExpr, TMM, glmQLFit, glmQLFTest); counts are samples x
    genes. Tests the last design column unless ``coefficient`` (a column
    index), ``contrast`` (one weight per column) or ``coefficients`` (several
    columns tested jointly) is given. ``normalization`` is "tmm" or "none";
    ``norm_factors`` (one per sample) are used as given; ``dispersion`` fixes the
    NB dispersion (default: estimated as edgeR does).

    Columns: gene, status, total, AveLogCPM, logFC, coefficient,
    unshrunk_coefficient, F, PValue, FDR, deviance, deviance_adj,
    df_residual_adj, s2, s2_prior, s2_post, df_total. ``attrs`` holds
    dispersion, top_proportion, average_ql_dispersion, df_prior,
    minimum_group, kept, top_genes and the library sizes and factors.

    device accepts "cpu" (default), "cuda" or "auto" with CPU fallback.
    CUDA accelerates TMM normalization when factors are estimated.
    The result's attrs["device_used"] records the selected backend."""
    lib = _library()
    x, xa = _dense(design)
    y, ya = _sparse(counts, "counts")
    o = _QlOptions()
    lib.rapidglm_ql_options_init(ctypes.byref(o))
    keep = []
    given = [v is not None for v in (coefficient, contrast, coefficients)]
    if sum(given) > 1:
        raise ValueError("give one of coefficient, contrast and coefficients")
    if coefficient is not None:
        if not 0 <= coefficient < x.cols or int(coefficient) != coefficient:
            raise ValueError("coefficient outside the design")
        o.coefficient = int(coefficient)
    rows = None
    if contrast is not None:
        rows = np.atleast_2d(np.asarray(contrast, dtype=np.float64))
    if coefficients is not None:
        rows = np.zeros((len(coefficients), x.cols))
        for r, j in enumerate(coefficients):
            if not 0 <= j < x.cols or int(j) != j:
                raise ValueError("coefficient outside the design")
            rows[r, int(j)] = 1
    if rows is not None:
        if rows.shape[1] != x.cols:
            raise ValueError(f"contrasts need {x.cols} weights per row")
        o.contrasts, a = _doubles(rows)
        o.contrast_rows = rows.shape[0]
        keep.append(a)
    o.filter = int(bool(filter))
    for field, value in (("min_count", min_count), ("min_total_count", min_total_count),
                         ("large_n", large_n), ("min_prop", min_prop), ("prior_count", prior_count),
                         ("dispersion", dispersion)):
        if value is not None:
            setattr(o, field, float(value))
    o.tmm = int(_choice("normalization", normalization, {"tmm": 1, "none": 0}))
    o.norm_factors, a = _doubles(norm_factors, x.rows, "norm_factors")
    keep.append(a)
    o.threads = int(threads)
    frame = _application(lib, "rapidglm_edger_ql", device,
                         ctypes.byref(x), ctypes.byref(y), ctypes.byref(o))
    del xa, ya, keep
    names = _feature_names(counts)
    if names is not None:
        frame.index = pd.Index(names, name="gene_name")
    return frame


@_division_parameter
def bulk_adjust(pvalue, base_mean, alpha=0.1, independent_filtering=True, *, division=None):
    """Adjusted p-values of a bulk_de table at another alpha: Benjamini-Hochberg
    after the same independent filtering on baseMean. Returns (padj, threshold)."""
    lib = _library()
    p, pa = _doubles(pvalue)
    n = pa.size
    b, ba = _doubles(base_mean, n, "base_mean")
    padj = np.empty(n)
    threshold = ctypes.c_double()
    status = lib.rapidglm_bulk_adjust(p, b, n, float(alpha), int(bool(independent_filtering)),
                                      padj.ctypes.data_as(_double_p), ctypes.byref(threshold))
    if status != 0:
        raise ValueError(lib.rapidglm_last_error().decode())
    del pa, ba
    return padj, threshold.value


@_division_parameter
def nb_fixed_fits(design, counts, size_factors, dispersions, tolerance=1e-8, max_iterations=1000,
                  min_beta=-30.0, max_beta=30.0, threads=1, *, division=None):
    """NB GLM fits at a fixed dispersion per feature with log size-factor offsets.
    counts: observations x features (dense). Returns (coefficients [features x
    columns, natural log], fitted [observations x features], hat values
    [observations x features], converged [features])."""
    lib = _library()
    x, xa = _dense(design)
    y, ya = _dense(counts, "counts")
    n, genes, p = x.rows, y.cols, x.cols
    sf, sfa = _doubles(size_factors, n, "size_factors")
    d, da = _doubles(dispersions, genes, "dispersions")
    beta, mu, hat = np.empty((genes, p)), np.empty((n, genes)), np.empty((n, genes))
    converged = np.empty(genes, dtype=np.intc)
    status = lib.rapidglm_nb_fixed_fits(
        ctypes.byref(x), ctypes.byref(y), sf, d, float(tolerance), int(max_iterations), float(min_beta),
        float(max_beta), int(threads), beta.ctypes.data_as(_double_p), mu.ctypes.data_as(_double_p),
        hat.ctypes.data_as(_double_p), converged.ctypes.data_as(_int_p))
    if status != 0:
        raise ValueError(lib.rapidglm_last_error().decode())
    del xa, ya, sfa, da
    return beta, mu, hat, converged.astype(bool)


@_division_parameter
def nb_floored_fits(design, counts, size_factors, dispersions, min_mu=0.5, tolerance=1e-8,
                    max_iterations=250, min_beta=-30.0, max_beta=30.0, threads=1, return_optimizer=False, *, division=None):
    """NB GLM fits as DESeq2 and PyDESeq2's irls make them: fitted counts floored
    at ``min_mu`` inside the iterations. counts: observations x features (dense).
    Returns (coefficients [features x columns, natural log], fitted [observations
    x features, unfloored means], hat values [observations x features, from the
    floored weights], converged [features]). With return_optimizer=True,
    append a mask of successful native bounded-optimizer fallbacks."""
    lib = _library()
    x, xa = _dense(design)
    y, ya = _dense(counts, "counts")
    n, genes, p = x.rows, y.cols, x.cols
    sf, sfa = _doubles(size_factors, n, "size_factors")
    d, da = _doubles(dispersions, genes, "dispersions")
    beta, mu, hat = np.empty((genes, p)), np.empty((n, genes)), np.empty((n, genes))
    converged = np.empty(genes, dtype=np.intc)
    status = lib.rapidglm_nb_floored_fits(
        ctypes.byref(x), ctypes.byref(y), sf, d, float(min_mu), float(tolerance), int(max_iterations),
        float(min_beta), float(max_beta), int(threads), beta.ctypes.data_as(_double_p),
        mu.ctypes.data_as(_double_p), hat.ctypes.data_as(_double_p), converged.ctypes.data_as(_int_p))
    if status != 0:
        raise ValueError(lib.rapidglm_last_error().decode())
    del xa, ya, sfa, da
    result = (beta, mu, hat, converged.astype(bool))
    return (*result, converged == 2) if return_optimizer else result


@_division_parameter
def nb_dispersions(design, counts, mu, start, min_dispersion=1e-8, max_dispersion=10.0,
                   prior_variance=0.0, cox_reid=True, keep_minimum_start=True, threads=1, *, division=None):
    """Dispersions at fixed means from `start`: Cox-Reid adjusted NB likelihood,
    plus a normal prior on log dispersion centred at log(start) when
    prior_variance > 0. Returns (dispersions, converged)."""
    lib = _library()
    x, xa = _dense(design)
    y, ya = _dense(counts, "counts")
    m, ma = _dense(mu, "mu")
    s, sa = _doubles(start, y.cols, "start")
    out = np.empty(y.cols)
    converged = np.empty(y.cols, dtype=np.intc)
    status = lib.rapidglm_nb_dispersions(
        ctypes.byref(x), ctypes.byref(y), ctypes.byref(m), s, float(min_dispersion), float(max_dispersion),
        float(prior_variance or 0.0), int(bool(cox_reid)), int(bool(keep_minimum_start)), int(threads),
        out.ctypes.data_as(_double_p),
        converged.ctypes.data_as(_int_p))
    if status != 0:
        raise ValueError(lib.rapidglm_last_error().decode())
    del xa, ya, ma, sa
    return out, converged.astype(bool)


def _budgets(o, budgets):
    if budgets is None:
        return None
    o.budgets, a = _sizes(budgets, name="budgets")
    o.n_budgets = a.size
    return a


def _family_size(o, family_size):
    """family_size: a mapping by pair kind, or the three sizes in the order
    discovery, negative, positive."""
    if family_size is None:
        return
    if isinstance(family_size, Mapping):
        unknown = [k for k in family_size if k not in _PAIR_KINDS]
        if unknown:
            raise ValueError(f"family_size kinds must be {'/'.join(_PAIR_KINDS)}, not {unknown[0]!r}")
        sizes = [family_size.get(kind, 0) for kind in _PAIR_KINDS]
    else:
        sizes = list(family_size)
        if len(sizes) != 3:
            raise ValueError("family_size needs three sizes: discovery, negative, positive")
    for k, size in enumerate(sizes):
        o.family_size[k] = int(size)


@_division_parameter
def sceptre(design, responses, assignments, guides, pairs, moi="low", control_group=None,
            resampling_mechanism=None, integration="union", side="both",
            approximation=None, budgets=None, screen=None, null_model="sceptre",
            effect_fits="significant", crt_draw=None, fit_check=None,
            confirm_draws=None, cell_qc=True, assignment_qc=True,
            min_nonzero=None, alpha=None, qc_lower=None, qc_upper=None, max_mito=None,
            qc_total=None, qc_detected=None, qc_mito=None, adjustment="BH", family="nb",
            dispersion="ml", theta=None, tolerance=None, max_iterations=None, offset=None,
            seed=1, threads=1, stream_keys="identity", response_ids=None,
            adjustment_family="tested", family_size=None, null_start="refine",
            batch_scoring=True, *, device="cpu", gasperini_tier2=False, legacy=False,
            legacy_gpu=False, _grid=None, division=None):
    """Perturbation screen analysis by the SCEPTRE method.

    responses: cells x genes; assignments: cells x guides (binary calls).
    device: "cpu" (default), "cuda" (require high-MOI batched CRT with
    complement controls), or "auto" (allow CPU fallback). CUDA defaults
    to independent empirical draws with budgets [499, 4999999] unless
    fitted tails are requested. CPU defaults to the shared KS procedure.
    Use crt_draw="alias_philox" for the fused GPU kernel. gasperini_tier2
    selects the CLI's adaptive alias schedule. Inspect attrs["device_used"]
    and attrs["gpu_draws"] for the backend and number of draws offloaded.
    guides: DataFrame (or records) with id, target and non_targeting, one row
    per assignment column. pairs: DataFrame with response (column index or
    name), target and kind (discovery/negative/positive).

    crt_draw: the sampler of CRT labels. "hazard" (default) draws them with
    an AES-based generator and needs the processor's AES instructions;
    without them it draws as "thinned" does, so CRT p-values depend on the
    kind of processor. "thinned" (the default of releases before 1.6.0) and
    "direct" (one uniform per cell) can be asked for. All three draw the same
    law from different random streams, so their p-values differ within Monte
    Carlo error. ``attrs["crt_draw_used"]`` names the sampler used.

    CUDA builds also offer "alias_philox" and "hazard_philox" on both devices.
    legacy=True selects the 0.99.0 high-MOI CRT stream (fixed seed 4),
    a 499-draw screen and a separate 4,999-draw fit or empirical fallback.
    legacy_gpu=True runs the same stages, tail rule and size estimate with
    the draws generated and every model fitted on the GPU, from ``seed``. It
    needs device="cuda" and crt_draw "alias_philox" (its default) or
    "hazard_philox", and stops with an error where a draw or a fit would be
    made on the CPU. legacy replays the package's random numbers on the CPU;
    the two exclude each other. ``attrs["legacy_bounded_nulls"]`` counts the
    response models whose size is at a bound of the package's estimate, and
    ``attrs["legacy_dense_pairs"]`` the pairs of targets assigned in a
    sixteenth of the cells or more, which "alias_philox" draws on the GPU
    cell by cell.
    fit_check selects the skew-normal check. The CPU default uses "ks", shares
    draws by target where supported and skips confirmation. "strict" checks
    the tail on independent streams and confirms small p-values with ten
    times the last budget (199,999 by default). Positive confirm_draws
    selects "strict" when fit_check is omitted. Zero disables confirmation.
    Empirical tails use independent draws.

    With stream_keys="identity", shared draws depend on the seed and target
    (guide for a per-guide test). Independent streams also use the response ID.
    With "position", the position of the target or pair determines the stream.
    response_ids: with identity keys, one ID per response column (distinct
    strings that stay with the response, such as gene names) to identify the
    responses by; None: their column indices.

    adjustment_family: the family within which p-values of a kind are
    adjusted. "tested" (default): the pairs that pass pair QC; the other
    pairs have no adjusted p-value (NaN). "listed": every listed pair, those
    that fail pair QC counting with p = 1 (releases before 1.3.0).
    family_size: the number of hypotheses in each kind's family when it is
    larger than the pairs at hand (the pairs not listed count with p = 1): a
    mapping by kind, such as {"discovery": 20000}, or the three sizes in the
    order discovery, negative, positive; None or 0: the pairs at hand.

    null_start: how a pair's null is started with NT controls and
    null_model="sceptre". "refine" (default): one Fisher-scoring step from the
    response's null on all retained cells, using additive totals, then exact
    passes over the pair's cells to the cold fit's convergence criteria; a
    pair that does not converge is fitted cold. "cold": every pair fitted from
    scratch, as before 1.6.0. Both give the same nulls to the convergence
    tolerance. ``attrs`` holds null_start_used, null_refined and
    null_cold_refits, and gpu_effect_fits and cpu_effect_fits, the effects of
    discoveries fitted on each device.

    batch_scoring: CRT with complement controls (high MOI): score each
    response's pairs together, all their draws of a stage in one pass over the
    response's score records (True, default). The results are those of
    scoring the pairs one by one (False).

    Columns: response, target, guide, kind, status, cells, nonzero_treatment,
    nonzero_control, draws, approximation, statistic, p_value, adjusted_p,
    log2fc, log2fc_se, sceptre_mean_ratio, mean_ratio_log2. ``attrs`` holds
    retained_cells, the rejection counts, null_fits (null models fitted),
    crt_draw_used and, by kind, pairs_listed_<kind>, pairs_passing_qc_<kind>
    and family_size_<kind> (the size of the adjustment family)."""
    # _grid: (discovery targets, negative targets, grid responses) from
    # sceptre_grid(), which then also gets the tally.
    lib = _library()
    high = _choice("moi", moi, {"low": 0, "high": 1})
    backend = _choice("device", device, _DEVICES)
    if crt_draw is None:
        crt_draw = "alias_philox" if gasperini_tier2 or legacy_gpu else "hazard"
    if lib.api_version < 7 and (device == "cuda" or gasperini_tier2 or
                                crt_draw in ("alias_philox", "hazard_philox")):
        raise ValueError("CUDA SCEPTRE needs librapidglm_c with C API version 7 or newer")
    x, xa = _dense(design)
    y, ya = _sparse(responses, "responses")
    g, ga = _sparse(assignments, "assignments")
    guides = pd.DataFrame(guides)
    pairs = pd.DataFrame(pairs)
    for table, columns in ((guides, ("id", "target", "non_targeting")), (pairs, ("response", "target", "kind"))):
        missing = [c for c in columns if c not in table.columns]
        if missing:
            raise ValueError(f"missing columns: {', '.join(missing)}")
    if len(guides) != g.cols:
        raise ValueError(f"{len(guides)} guides for {g.cols} assignment columns")
    names = _feature_names(responses)

    def columns_of(response):
        """Response columns given by index, or by name with DataFrame responses."""
        if names is not None and not pd.api.types.is_integer_dtype(response):
            position = {n: i for i, n in enumerate(names)}
            return [position[r] for r in response]
        return response

    response = columns_of(pairs["response"])
    ids, ids_keep = _texts(guides["id"])
    targets, targets_keep = _texts(guides["target"])
    nt = np.ascontiguousarray(np.asarray(guides["non_targeting"]).astype(np.intc))
    pair_responses, pr = _sizes(response, name="pair responses")
    pair_targets, pt_keep = _texts(pairs["target"])
    kinds = np.ascontiguousarray([_choice("kind", k, _PAIR_KINDS) for k in pairs["kind"]], dtype=np.intc)
    o = _SceptreOptions()
    lib.rapidglm_sceptre_options_init(ctypes.byref(o), high)
    keep = _fit_options(o.model, x.rows, family, dispersion, theta, tolerance, None, max_iterations,
                        offset, None, False, False, False)
    o.null_model = _choice("null_model", null_model, _NULL_MODELS)
    if control_group is not None:
        o.nt_controls = _choice("control_group", control_group, {"complement": 0, "nt_cells": 1})
    if resampling_mechanism is not None:
        o.crt = _choice("resampling_mechanism", resampling_mechanism, {"permutations": 0, "crt": 1})
    o.integration = _choice("integration", integration, _INTEGRATION)
    o.side = _choice("side", side, _SIDES)
    if approximation is not None:
        o.approximate = _choice("approximation", approximation, _APPROXIMATIONS)
    elif lib.api_version >= 7:
        o.approximate = -1
    keep.append(_budgets(o, budgets))
    if screen is not None:
        o.screen = float(screen)
    o.effect_fits = _choice("effect_fits", effect_fits, _EFFECT_FITS)
    o.crt_draw = _choice("crt_draw", crt_draw, _SCEPTRE_DRAWS)
    if legacy and legacy_gpu:
        raise ValueError("legacy and legacy_gpu are two modes: legacy replays the package's draws "
                         "and fits on the CPU, legacy_gpu draws and fits on the GPU")
    if legacy or legacy_gpu:
        if fit_check not in (None, "ks"):
            raise ValueError(f"{'legacy_gpu' if legacy_gpu else 'legacy'} cannot use strict checking")
        o.fit_check = 4 if legacy_gpu else 3
    elif fit_check is not None:
        o.fit_check = _choice("fit_check", fit_check, _FIT_CHECKS)
    if confirm_draws is not None:
        o.confirm_draws = int(confirm_draws)
    o.cell_qc, o.assignment_qc = int(bool(cell_qc)), int(bool(assignment_qc))
    for field, value in (("alpha", alpha), ("lower_quantile", qc_lower),
                         ("upper_quantile", qc_upper), ("max_mito", max_mito)):
        if value is not None:
            setattr(o, field, float(value))
    if min_nonzero is not None:
        o.min_nonzero = int(min_nonzero)
    for field, values in (("qc_total", qc_total), ("qc_detected", qc_detected), ("qc_mito", qc_mito)):
        pointer, a = _doubles(values, x.rows, field)
        setattr(o, field, pointer)
        keep.append(a)
    o.bonferroni = _choice("adjustment", adjustment, _ADJUSTMENTS)
    o.seed = int(seed)
    o.threads = int(threads)
    o.stream_keys = _choice("stream_keys", stream_keys, _STREAM_KEYS)
    if response_ids is not None:
        response_ids = list(response_ids)
        if len(response_ids) != y.cols:
            raise ValueError(f"response_ids needs {y.cols} IDs, got {len(response_ids)}")
        o.response_ids, a = _texts(response_ids)
        keep.append(a)
    o.family = _choice("adjustment_family", adjustment_family, _ADJUSTMENT_FAMILIES)
    _family_size(o, family_size)
    o.null_start = _choice("null_start", null_start, _NULL_STARTS)
    o.batch_scoring = int(bool(batch_scoring))
    inputs = (ctypes.byref(x), ctypes.byref(y), ctypes.byref(g), g.cols, ids, targets,
              nt.ctypes.data_as(_int_p))
    listed = (len(pairs), pair_responses, pair_targets, kinds.ctypes.data_as(_int_p), ctypes.byref(o))
    call, grid_call = lib.rapidglm_sceptre, lib.rapidglm_sceptre_grid
    if lib.api_version >= 7:
        listed += (backend, int(gasperini_tier2))
        call, grid_call = lib.rapidglm_sceptre_ex, lib.rapidglm_sceptre_grid_ex
    kind_names = list(_PAIR_KINDS)
    tally = None
    if _grid is None:
        frame = _call(call, *inputs, *listed)
    else:
        discovery, discovery_keep = _texts(_grid[0])
        negative, negative_keep = _texts(_grid[1])
        columns = None if _grid[2] is None else list(_grid[2])
        if columns is not None and not columns:
            raise ValueError("grid_responses is empty; None requests every response")
        grid_responses, gr = _sizes(None if columns is None else columns_of(pd.Series(columns)),
                                    name="grid responses")
        frame, tally = _call(grid_call, *inputs, len(discovery_keep), discovery,
                             len(negative_keep), negative, 0 if gr is None else gr.size, grid_responses,
                             *listed, tables=2)
        del discovery_keep, negative_keep, gr
        tally["kind"] = [kind_names[int(k)] for k in tally["kind"]]
    del xa, ya, ga, ids_keep, targets_keep, pr, pt_keep, keep
    _crt_draw_used(frame)
    frame.attrs["device_used"] = ("cpu", "cuda")[int(frame.attrs.get("device_used", 0))]
    frame["kind"] = [kind_names[int(k)] for k in frame["kind"]]
    frame = _index(frame, "response", names)
    return frame if _grid is None else (frame, tally)


def sceptre_grid(design, responses, assignments, guides, discovery_targets, negative_targets=(),
                 grid_responses=None, pairs=None, **options):
    """sceptre() for a grid request: every pair of some targets and some
    responses, without a list of the pairs.

    discovery_targets: targets tested against every grid response as
    discovery pairs; negative_targets: targets of non-targeting guides tested
    against them as negative controls. grid_responses: the response columns
    (distinct indices, or names with DataFrame responses); None: every
    response. pairs: further pairs listed as for sceptre(), such as positive
    controls (None: none); a pair of the grid may not be listed again in its
    kind. options: the keyword arguments of sceptre(); stream_keys must be
    "identity".

    Pair QC is decided for the whole grid first and only the pairs that pass
    it get a row: by response in the order requested, then discovery and
    negative targets in the order given, then the listed pairs. The rows are
    those sceptre() gives for a list of the same pairs, and the adjustment
    families those of listing every pair of the grid: with
    adjustment_family="listed" the pairs that fail pair QC are counted without
    being listed, and ``attrs`` pairs_listed_<kind> counts every pair of the
    grid.

    Returns (result, tally): the table of sceptre(), and one row per grid
    target and kind with the columns target, kind, requested, passing,
    few_treatment (too few treated cells with a nonzero count) and few_control
    (enough of those, too few such control cells)."""
    if pairs is None:
        pairs = pd.DataFrame(columns=["response", "target", "kind"])
    return sceptre(design, responses, assignments, guides, pairs, **options,
                   _grid=(list(discovery_targets), list(negative_targets), grid_responses))


@_division_parameter
def scan(design, responses, predictors, pairs=None, family="nb", dispersion="ml", theta=None,
         tolerance=None, ridge=None, max_iterations=None, offset=None, weights=None,
         null_model="direct", calibration="permutation", side="both", approximation="skew_normal",
         budgets=None, screen=None, effect_fits="significant", crt_draw="hazard",
         fit_check="strict", confirm_draws=None, strata=None,
         alpha=None, min_nonzero=None, adjustment="BH", seed=1, threads=1, *, division=None):
    """Score scan: each response's null model is fitted once and tested against
    many predictors. pairs: None (every response x predictor) or a DataFrame
    with response, predictor and optional family columns. crt_draw: the
    sampler of calibration="crt", as for sceptre().

    Columns: response, predictor, family, status, statistic, p_value,
    adjusted_p, estimate, standard_error, effect, effect_se, draws,
    approximation. ``attrs["crt_draw_used"]`` names the CRT sampler used."""
    lib = _library()
    x, xa = _dense(design)
    y, ya = _sparse(responses, "responses")
    g, ga = _sparse(predictors, "predictors")
    n_pairs, pr, pp, pf = 0, (None, None), (None, None), (None, None)
    if pairs is not None:
        pairs = pd.DataFrame(pairs)
        n_pairs = len(pairs)
        pr = _sizes(pairs["response"], name="pair responses")
        pp = _sizes(pairs["predictor"], name="pair predictors")
        if "family" in pairs:
            pf = _texts(pairs["family"])
    o = _ScanOptions()
    lib.rapidglm_scan_options_init(ctypes.byref(o))
    keep = _fit_options(o.model, x.rows, family, dispersion, theta, tolerance, ridge, max_iterations,
                        offset, weights, False, False, False)
    o.null_model = _choice("null_model", null_model, _NULL_MODELS)
    o.calibration = _choice("calibration", calibration, _CALIBRATIONS)
    o.side = _choice("side", side, _SIDES)
    o.approximate = _choice("approximation", approximation, _APPROXIMATIONS)
    keep.append(_budgets(o, budgets))
    if screen is not None:
        o.screen = float(screen)
    o.effect_fits = _choice("effect_fits", effect_fits, _EFFECT_FITS)
    o.crt_draw = _choice("crt_draw", crt_draw, _CRT_DRAWS)
    o.fit_check = _choice("fit_check", fit_check, _FIT_CHECKS)
    if confirm_draws is not None:
        o.confirm_draws = int(confirm_draws)
    o.strata, a = _sizes(strata, x.rows, "strata")
    keep.append(a)
    if alpha is not None:
        o.alpha = float(alpha)
    if min_nonzero is not None:
        o.min_nonzero = int(min_nonzero)
    o.bonferroni = _choice("adjustment", adjustment, _ADJUSTMENTS)
    o.seed = int(seed)
    o.threads = int(threads)
    frame = _call(lib.rapidglm_scan, ctypes.byref(x), ctypes.byref(y), ctypes.byref(g), n_pairs,
                  pr[0], pp[0], pf[0], ctypes.byref(o))
    del xa, ya, ga, pr, pp, pf, keep
    return _index(_crt_draw_used(frame), "response", _feature_names(responses))


def _annotation(info, columns, name):
    """The annotation table `info` as a DataFrame holding the required columns."""
    info = pd.DataFrame(info)
    missing = [c for c in columns if c not in info.columns]
    if missing:
        raise ValueError(f"{name} needs the columns {', '.join(columns)}; missing {', '.join(missing)}")
    return info


def _int64s(values, name):
    a = np.asarray(values)
    if a.dtype.kind not in "iu" and not (a.dtype.kind == "f" and np.all(np.isfinite(a)) and
                                         np.all(np.floor(a) == a)):
        raise ValueError(f"{name} must be integers")
    return np.ascontiguousarray(a.astype(np.int64))


def _calls(genotypes):
    """Genotype calls (samples x variants: copies of allele 1, NaN or negative
    for missing) as the int8 variants x samples array of the C interface,
    converted a block of variants at a time."""
    a = genotypes.to_numpy() if isinstance(genotypes, pd.DataFrame) else np.asarray(genotypes)
    if a.ndim != 2:
        raise ValueError("genotypes must be a samples x variants matrix")
    if a.dtype.kind == "b":
        a = a.astype(np.int8)
    if a.dtype.kind not in "iuf":
        raise ValueError("genotypes must be numeric")
    samples, variants = a.shape
    out = np.empty((variants, samples), dtype=np.int8)
    for first in range(0, variants, 4096):
        block = a[:, first:first + 4096]
        if block.dtype.kind == "f":
            missing = np.isnan(block) | (block < 0)
            bad = ~missing & ~np.isin(block, (0.0, 1.0, 2.0))
            block = np.where(missing, -1.0, block)
        else:
            missing = block < 0
            bad = ~missing & (block > 2)
            block = np.where(missing, -1, block)
        if bad.any():
            raise ValueError("genotype calls must be 0, 1 or 2 copies of allele 1, or missing (NaN or negative)")
        out[first:first + block.shape[1]] = block.T.astype(np.int8)
    return out


def _qtl_used(frame):
    """Name the permutation arithmetic and fits used in ``attrs`` (the C
    interface gives their codes; None where the CLI's run record has null)."""
    for key, names in (("permutation_precision_used", _QTL_PRECISIONS), ("permutation_fits_used", _QTL_FITS)):
        code = frame.attrs[key]
        by_code = {v: k for k, v in names.items()}
        frame.attrs[key] = None if np.isnan(code) else by_code[int(code)]
    return frame


@_division_parameter
def qtl(phenotypes, phenotype_info, genotypes, variant_info, covariates=None, library_sizes=None,
        family="nb", window=1_000_000, permutations=1000, min_maf=0.0, nominal=False, seed=1, threads=1,
        permutation_precision="single", permutation_fits="lockstep", dispersion="ml", theta=None,
        tolerance=None, ridge=None, max_iterations=None, robust=False, cox_reid=False, *,
        division=None, device="cpu"):
    """Cis-QTL mapping, as ``rapidglm qtl`` does it (docs/CLI.md): for each
    phenotype, the variants within ``window`` bases of it are tested one at a
    time against a covariate-only null model by the efficient score statistic,
    and the strongest variant's gene-level p-value is calibrated by
    ``permutations`` (0: nominal results only; otherwise at least 10) and a Beta
    approximation. Results do not depend on ``threads``.

    The samples are the same, in the same order, in every input (nothing is
    matched by ID). phenotypes: samples x phenotypes values (counts for
    ``family`` "nb" or "poisson"; "gaussian" for continuous values).
    phenotype_info: a table with one row per phenotype and the columns chrom,
    start, end and id, with the coordinates of a phenotype BED (zero-based,
    half-open; the anchor is [start + 1, end], and start = end anchors at that
    coordinate). genotypes: samples x variants calls, the number of copies of
    allele 1 (0, 1 or 2; NaN or a negative value for missing, replaced by the
    variant's mean in these samples), as a numeric array or DataFrame.
    variant_info: one row per variant with the columns chrom, position (1-based)
    and id, and optionally allele1 and allele2. Chromosome names must match
    literally; variants on chromosomes without a phenotype are ignored.
    covariates: None or samples x covariates (an intercept is added).
    library_sizes: None or one positive size per sample, for the count families
    (offsets are their logarithms). min_maf leaves out variants whose allele
    frequency in these samples is below it. dispersion, theta, tolerance, ridge,
    max_iterations, robust and cox_reid are the generic model controls.
    permutation_precision ("single" or "double") and permutation_fits
    ("lockstep" or "separate") are the settings of the CLI.

    Returns a DataFrame with one row per phenotype and the columns of
    PREFIX.cis.tsv: phenotype_id, chrom, start (the anchor's, 1-based), end,
    variants, status, lead_variant, lead_position, allele1, allele2, statistic,
    p_value, estimate, standard_error, theta, permutations,
    permutations_failed, permutation_p, beta_p, beta_k, beta_n, reference_ncp
    (NaN where the CLI prints NA). ``attrs`` holds samples, phenotypes,
    phenotypes_tested, variants (after min_maf), covariates, window,
    permutations, min_maf, threads, permutations_refitted,
    permutation_precision_used ("single", "double" or None without
    permutations) and permutation_fits_used ("lockstep", "separate" or None
    when no count-model refits are made). With ``nominal=True`` it returns
    ``(cis, pairs)``, the second a DataFrame with the columns of
    PREFIX.nominal.tsv: phenotype_id, variant, position, distance, statistic,
    p_value, estimate, standard_error.

    device accepts "cpu" (default), "cuda" or "auto" with CPU fallback.
    CUDA accelerates Gaussian (single precision) and NB permutations.
    The result's attrs["device_used"] records the selected backend."""
    lib = _library()
    if lib.api_version < 5:
        raise OSError(f"librapidglm_c has C API version {lib.api_version}, qtl needs 5")
    y = np.asarray(phenotypes.to_numpy() if isinstance(phenotypes, pd.DataFrame) else phenotypes,
                   dtype=np.float64)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if y.ndim != 2:
        raise ValueError("phenotypes must be a samples x phenotypes matrix")
    samples, count = y.shape
    pheno = _annotation(phenotype_info, ("chrom", "start", "end", "id"), "phenotype_info")
    if len(pheno) != count:
        raise ValueError(f"phenotype_info has {len(pheno)} rows for {count} phenotypes")
    variants = _annotation(variant_info, ("chrom", "position", "id"), "variant_info")
    calls = _calls(genotypes)
    if calls.shape[1] != samples:
        raise ValueError(f"genotypes have {calls.shape[1]} samples, phenotypes {samples}")
    if len(variants) != calls.shape[0]:
        raise ValueError(f"variant_info has {len(variants)} rows for {calls.shape[0]} variants")
    yt = np.ascontiguousarray(y.T)
    ids, ids_keep = _texts(pheno["id"])
    chrom, chrom_keep = _texts(pheno["chrom"])
    start = _int64s(pheno["start"], "start")
    end = _int64s(pheno["end"], "end")
    p = _QtlPhenotypes(_Dense(count, samples, yt.ctypes.data_as(_double_p)), ids, chrom,
                       start.ctypes.data_as(_int64_p), end.ctypes.data_as(_int64_p))
    v_ids, v_ids_keep = _texts(variants["id"])
    v_chrom, v_chrom_keep = _texts(variants["chrom"])
    position = _int64s(variants["position"], "position")
    alleles, alleles_keep = [], []
    for column in ("allele1", "allele2"):
        if column in variants:
            array, kept = _texts(variants[column])
        else:
            array, kept = None, None
        alleles.append(array)
        alleles_keep.append(kept)
    g = _QtlGenotypes(calls.shape[0], samples, calls.ctypes.data_as(_int8_p), v_chrom,
                      position.ctypes.data_as(_int64_p), v_ids, alleles[0], alleles[1])
    cov, cova = None, None
    if covariates is not None:
        cov, cova = _dense(covariates.to_numpy() if isinstance(covariates, pd.DataFrame) else covariates,
                           "covariates")
    sizes, sizes_keep = _doubles(library_sizes, samples, "library_sizes")
    o = _QtlOptions()
    lib.rapidglm_qtl_options_init(ctypes.byref(o))
    o.model.family = _choice("family", family, _QTL_FAMILIES)
    keep = _fit_options(o.model, samples, family, dispersion, theta, tolerance, ridge, max_iterations,
                        None, None, robust, cox_reid, False)
    o.model.family = _choice("family", family, _QTL_FAMILIES)
    o.window = int(window)
    o.permutations = int(permutations)
    o.nominal = int(bool(nominal))
    o.seed = int(seed)
    o.threads = int(threads)
    o.min_maf = float(min_maf)
    o.permutation_precision = _choice("permutation_precision", permutation_precision, _QTL_PRECISIONS)
    o.permutation_fits = _choice("permutation_fits", permutation_fits, _QTL_FITS)
    cis, pairs = _application(lib, "rapidglm_qtl", device, ctypes.byref(p), ctypes.byref(g),
                              None if cov is None else ctypes.byref(cov), sizes, ctypes.byref(o),
                              tables=2)
    del yt, ids_keep, chrom_keep, start, end, calls, v_ids_keep, v_chrom_keep, position, alleles_keep
    del cova, sizes_keep, keep
    _qtl_used(cis)
    return (cis, pairs) if nominal else cis
