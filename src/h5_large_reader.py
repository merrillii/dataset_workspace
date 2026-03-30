"""Read ``raw-data-rows-slim`` from ``*.slim.h5`` zip members (temp file on disk for h5py)."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import zipfile

import h5py
import numpy as np

# h5py can fail on some compound HDF5 layouts ("chunk layout / datatype size" errors);
# PyTables uses a different stack and often reads the same files. See h5py issues #735+.

logger = logging.getLogger(__name__)


def _log_hdf5_library_versions() -> None:
    """Emit DEBUG lines for h5py / HDF5 / PyTables versions (troubleshooting mismatched builds)."""
    try:
        logger.debug(
            "h5py %s (HDF5 lib %s)",
            h5py.__version__,
            getattr(h5py.version, "hdf5_version", "?"),
        )
    except Exception as e:
        logger.debug("Could not read h5py version info: %s", e)
    try:
        import tables

        logger.debug("PyTables %s", tables.__version__)
    except ImportError:
        logger.debug("PyTables not installed or not importable")


def _log_chained_causes(log: logging.Logger, level: int, prefix: str, err: BaseException) -> None:
    """Log exception chain (__cause__); attach traceback when a link has frame info."""
    depth = 0
    current: BaseException | None = err
    while current is not None and depth < 10:
        tb = current.__traceback__
        if tb is not None:
            log.log(
                level,
                "%s[%d] %s: %s",
                prefix,
                depth,
                type(current).__name__,
                current,
                exc_info=(type(current), current, tb),
            )
        else:
            log.log(
                level,
                "%s[%d] %s: %s",
                prefix,
                depth,
                type(current).__name__,
                current,
            )
        current = current.__cause__
        depth += 1


class H5LargeReadError(Exception):
    """User-facing failure reading replicate HDF5 from the archive."""


RAW_DATA_ROWS_SLIM = "raw-data-rows-slim"
PLOT_X_FIELD = "WavelengthRead"
PLOT_Y_FIELD = "CaDiffAUQuadCorrected"


def _copy_member_to_temp_h5(zf: zipfile.ZipFile, h5_inner_path: str) -> str:
    try:
        member = zf.getinfo(h5_inner_path)
    except KeyError as e:
        raise H5LargeReadError(f"Zip has no member {h5_inner_path!r}.") from e

    fd, tmp_path = tempfile.mkstemp(suffix=".slim.h5")
    os.close(fd)
    try:
        with zf.open(member) as src, open(tmp_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return tmp_path


def read_raw_data_rows_from_zip_member(
    zf: zipfile.ZipFile,
    h5_inner_path: str,
) -> np.ndarray:
    """
    Copy the zip member to a temp file and return ``raw-data-rows-slim`` as an ndarray.

    On Windows, h5py needs a real filesystem path; the temp file is removed after read.
    """
    tmp_path = _copy_member_to_temp_h5(zf, h5_inner_path)
    try:
        return _read_raw_data_rows_from_path(tmp_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _read_raw_data_rows_from_path(path: str) -> np.ndarray:
    try:
        with h5py.File(path, "r") as f:
            if RAW_DATA_ROWS_SLIM not in f:
                raise H5LargeReadError(
                    f"Dataset {RAW_DATA_ROWS_SLIM!r} not found in HDF5 root. "
                    "Expected RedShift slim archive layout."
                )
            try:
                ds = f[RAW_DATA_ROWS_SLIM]
            except KeyError as e:
                detail = e.args[0] if e.args else str(e)
                raise H5LargeReadError(
                    f"Could not open dataset {RAW_DATA_ROWS_SLIM!r} with h5py: {detail!r}. "
                    "If this mentions chunk layout or datatype size, reinstall h5py against a "
                    "matching HDF5 build (or read via PyTables if your code path supports it)."
                ) from e
            except OSError as e:
                raise H5LargeReadError(
                    f"Could not open dataset {RAW_DATA_ROWS_SLIM!r} with h5py: {e}. "
                    "If this mentions chunk layout or datatype size, reinstall h5py against a "
                    "matching HDF5 build."
                ) from e
            try:
                return np.asarray(ds[...])
            except Exception as e:
                raise H5LargeReadError(
                    f"Could not read dataset {RAW_DATA_ROWS_SLIM!r}. This often means the HDF5 file "
                    "was written with a different HDF5 library than your h5py build "
                    '(e.g. "stored datatype size in chunk layout does not match datatype description"). '
                    "Try aligning HDF5 and h5py (e.g. conda-forge h5py)."
                ) from e
    except H5LargeReadError:
        raise
    except Exception as e:
        raise H5LargeReadError(
            f"Failed to open or read HDF5 file: {e}. "
            "If the message mentions chunk layout or datatype size, reinstall h5py against a "
            "matching HDF5 build."
        ) from e


def read_plot_xy_from_zip_member(
    zf: zipfile.ZipFile,
    h5_inner_path: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Read x/y for plotting from ``raw-data-rows-slim``.

    Tries h5py first (``ds[field][:]`` for compound data); on HDF5 compound/chunk read errors,
    falls back to PyTables, which often succeeds when h5py hits datatype layout bugs.
    """
    logger.debug(
        "read_plot_xy_from_zip_member: inner_path=%r temp will be created under %s",
        h5_inner_path,
        tempfile.gettempdir(),
    )
    tmp_path = _copy_member_to_temp_h5(zf, h5_inner_path)
    try:
        return _read_plot_xy_from_h5_path(tmp_path, zip_inner_path=h5_inner_path)
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _plot_xy_h5py_error_should_try_pytables(err: H5LargeReadError) -> bool:
    """When False, PyTables would not add useful signal (wrong layout / bad data after decode)."""
    msg = str(err)
    never = (
        f"Dataset {RAW_DATA_ROWS_SLIM!r} not found in HDF5 root",
        "Could not find field(s)",
        "Length mismatch after reading fields",
        "All values are non-finite",
        "has unsupported shape",
    )
    return not any(s in msg for s in never)


def _read_plot_xy_with_h5py(path: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        with h5py.File(path, "r") as f:
            if RAW_DATA_ROWS_SLIM not in f:
                raise H5LargeReadError(
                    f"Dataset {RAW_DATA_ROWS_SLIM!r} not found in HDF5 root. "
                    "Expected RedShift slim archive layout."
                )
            # h5py can raise KeyError with the HDF5 error string as the "key" when opening a
            # dataset fails (e.g. compound chunk layout vs datatype mismatch). Convert so callers
            # get H5LargeReadError and PyTables fallback instead of a bare KeyError.
            try:
                ds = f[RAW_DATA_ROWS_SLIM]
            except KeyError as e:
                detail = e.args[0] if e.args else str(e)
                raise H5LargeReadError(
                    f"Could not open dataset {RAW_DATA_ROWS_SLIM!r} with h5py: {detail!r}. "
                    'If this mentions chunk layout or datatype size, a PyTables fallback is attempted; '
                    "or reinstall h5py against a matching HDF5 build."
                ) from e
            except OSError as e:
                raise H5LargeReadError(
                    f"Could not open dataset {RAW_DATA_ROWS_SLIM!r} with h5py: {e}. "
                    "If this mentions chunk layout or datatype size, a PyTables fallback is attempted; "
                    "or reinstall h5py against a matching HDF5 build."
                ) from e
            try:
                keys, decoded = _compound_field_keys(ds.dtype)
                if not keys:
                    raise H5LargeReadError(
                        f"Dataset {RAW_DATA_ROWS_SLIM!r} has no compound field names; "
                        f"expected fields {PLOT_X_FIELD!r} and {PLOT_Y_FIELD!r}. "
                        f"dtype={ds.dtype!r}, shape={ds.shape}."
                    )
                x_key = _resolve_h5_field_key(keys, decoded, PLOT_X_FIELD)
                y_key = _resolve_h5_field_key(keys, decoded, PLOT_Y_FIELD)
                missing_req = []
                if x_key is None:
                    missing_req.append(PLOT_X_FIELD)
                if y_key is None:
                    missing_req.append(PLOT_Y_FIELD)
                if missing_req:
                    raise H5LargeReadError(
                        f"Could not find field(s) {missing_req!r}. "
                        f"Available fields: {decoded}."
                    )
                x_raw = np.asarray(ds[x_key][...])
                y_raw = np.asarray(ds[y_key][...])
            except H5LargeReadError:
                raise
            except Exception as e:
                raise H5LargeReadError(
                    f"Could not read columns from {RAW_DATA_ROWS_SLIM!r}. This often means the HDF5 file "
                    "was written with a different HDF5 library than your h5py build "
                    '(e.g. "stored datatype size in chunk layout does not match datatype description"). '
                    "Try aligning HDF5 and h5py (e.g. conda-forge h5py)."
                ) from e
    except H5LargeReadError:
        raise
    except Exception as e:
        raise H5LargeReadError(
            f"Failed to open or read HDF5 file: {e}. "
            "If the message mentions chunk layout or datatype size, reinstall h5py against a "
            "matching HDF5 build."
        ) from e

    return xy_from_raw_columns(x_raw, y_raw)


def _pytables_field_name(key: object) -> str:
    """PyTables ``read(field=...)`` expects str; HDF5 keys may be bytes."""
    if isinstance(key, bytes):
        return key.decode("utf-8", "replace")
    return str(key)


def _read_plot_xy_with_pytables(path: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        import tables
    except ImportError as e:
        raise H5LargeReadError(
            "This HDF5 file could not be read with h5py. Install PyTables for an alternate reader "
            "(pip install tables)."
        ) from e

    try:
        with tables.open_file(path, mode="r") as hf:
            try:
                node = hf.get_node(f"/{RAW_DATA_ROWS_SLIM}")
                logger.debug(
                    "PyTables opened %s node %r class=%s",
                    os.path.basename(path),
                    RAW_DATA_ROWS_SLIM,
                    type(node).__name__,
                )
            except tables.NoSuchNodeError as e:
                raise H5LargeReadError(
                    f"Dataset {RAW_DATA_ROWS_SLIM!r} not found in HDF5 root (PyTables). "
                    "Expected RedShift slim archive layout."
                ) from e

            if isinstance(node, tables.Table):
                colnames = list(node.colnames)
                if not colnames:
                    raise H5LargeReadError(
                        f"Dataset {RAW_DATA_ROWS_SLIM!r} has no columns (PyTables). "
                        f"Expected fields {PLOT_X_FIELD!r} and {PLOT_Y_FIELD!r}."
                    )
                x_key = _resolve_h5_field_key(colnames, colnames, PLOT_X_FIELD)
                y_key = _resolve_h5_field_key(colnames, colnames, PLOT_Y_FIELD)
                missing_req = []
                if x_key is None:
                    missing_req.append(PLOT_X_FIELD)
                if y_key is None:
                    missing_req.append(PLOT_Y_FIELD)
                if missing_req:
                    raise H5LargeReadError(
                        f"Could not find field(s) {missing_req!r} (PyTables). "
                        f"Available fields: {colnames}."
                    )
                # PyTables Cols.__getitem__ only accepts int/slice (rows), not column names.
                # Use Table.read(field=...) for named columns (see tables.Table.read).
                xf = _pytables_field_name(x_key)
                yf = _pytables_field_name(y_key)
                x_raw = np.asarray(node.read(field=xf))
                y_raw = np.asarray(node.read(field=yf))
                return xy_from_raw_columns(x_raw, y_raw)

            if hasattr(node, "read"):
                try:
                    arr = np.asarray(node.read())
                except Exception as e:
                    raise H5LargeReadError(
                        f"Could not read dataset {RAW_DATA_ROWS_SLIM!r} with PyTables ({e})."
                    ) from e
                return xy_for_plot(arr)

            raise H5LargeReadError(
                f"Unsupported HDF5 node type {type(node).__name__!r} for {RAW_DATA_ROWS_SLIM!r} (PyTables)."
            )
    except H5LargeReadError:
        raise
    except Exception as e:
        raise H5LargeReadError(f"PyTables failed to open or read HDF5 file: {e}") from e


def _read_plot_xy_from_h5_path(path: str, *, zip_inner_path: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    label = zip_inner_path or os.path.basename(path)
    basename = os.path.basename(path)
    try:
        xy = _read_plot_xy_with_h5py(path)
        logger.debug(
            "HDF5 plot xy OK via h5py inner=%r temp=%s points=%d",
            label,
            basename,
            int(xy[0].size),
        )
        return xy
    except H5LargeReadError as e:
        if not _plot_xy_h5py_error_should_try_pytables(e):
            logger.warning("HDF5 plot xy failed (no PyTables fallback) inner=%r: %s", label, e)
            _log_chained_causes(logger, logging.WARNING, "h5py", e)
            raise
        _log_hdf5_library_versions()
        logger.warning(
            "HDF5 plot xy h5py failed, trying PyTables inner=%r temp=%s: %s",
            label,
            basename,
            e,
        )
        _log_chained_causes(logger, logging.WARNING, "h5py", e)
        try:
            xy = _read_plot_xy_with_pytables(path)
            logger.info(
                "HDF5 plot xy OK via PyTables after h5py failure inner=%r temp=%s points=%d",
                label,
                basename,
                int(xy[0].size),
            )
            return xy
        except H5LargeReadError as e2:
            logger.error(
                "HDF5 plot xy: both h5py and PyTables failed inner=%r temp=%s",
                label,
                basename,
            )
            _log_chained_causes(logger, logging.ERROR, "h5py", e)
            _log_chained_causes(logger, logging.ERROR, "PyTables", e2)
            raise H5LargeReadError(f"{e} (h5py). PyTables fallback: {e2}") from e2


def _decode_h5_field_name(name: object) -> str:
    if isinstance(name, bytes):
        return name.decode("utf-8", "replace")
    return str(name)


def _compound_field_names(dt: np.dtype) -> list[str]:
    _keys, decoded = _compound_field_keys(dt)
    return decoded


def _compound_field_keys(dt: np.dtype) -> tuple[list[object], list[str]]:
    """(keys usable with ``dataset[key]``, decoded names for matching)."""
    if dt.names:
        keys = list(dt.names)
        return keys, [_decode_h5_field_name(k) for k in keys]
    if getattr(dt, "fields", None):
        keys = list(dt.fields.keys())
        return keys, [_decode_h5_field_name(k) for k in keys]
    return [], []


def _resolve_field_name(available: list[str], requested: str) -> str | None:
    req = requested.strip()
    for a in available:
        if a == req:
            return a
    rlow = req.lower()
    for a in available:
        if a.lower() == rlow:
            return a
    rcompact = rlow.replace("_", "")
    for a in available:
        if a.lower().replace("_", "") == rcompact:
            return a
    return None


def _resolve_h5_field_key(keys: list[object], decoded: list[str], requested: str) -> object | None:
    name = _resolve_field_name(decoded, requested)
    if name is None:
        return None
    try:
        idx = decoded.index(name)
    except ValueError:
        return None
    return keys[idx]


def xy_from_raw_columns(x_col: np.ndarray, y_col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coerce two column arrays to matching 1D float series, drop non-finite pairs, sort by x."""
    x = _coerce_field_to_float_1d(x_col, PLOT_X_FIELD)
    y = _coerce_field_to_float_1d(y_col, PLOT_Y_FIELD)
    if x.size != y.size:
        raise H5LargeReadError(
            f"Length mismatch after reading fields: {PLOT_X_FIELD} has {x.size} points, "
            f"{PLOT_Y_FIELD} has {y.size} points."
        )
    mask = np.isfinite(x) & np.isfinite(y)
    if not np.any(mask):
        raise H5LargeReadError(
            f"All values are non-finite (NaN/Inf) for {PLOT_X_FIELD} / {PLOT_Y_FIELD}."
        )
    if not np.all(mask):
        x = x[mask]
        y = y[mask]
    # Row order in slim HDF5 is not guaranteed to follow wavelength; sort for a continuous line plot.
    order = np.argsort(x, kind="stable")
    return x[order], y[order]


def xy_for_plot(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract x/y for plotting from a structured ndarray (full ``raw-data-rows-slim`` table).

    Prefer :func:`read_plot_xy_from_zip_member` in the app, which reads columns via h5py.
    """
    keys, decoded = _compound_field_keys(arr.dtype)
    if not keys:
        raise H5LargeReadError(
            f"Table is not a compound (structured) array; "
            f"expected fields {PLOT_X_FIELD!r} and {PLOT_Y_FIELD!r}. "
            f"Got shape {arr.shape}, dtype {arr.dtype}."
        )
    missing = [
        n
        for n in (PLOT_X_FIELD, PLOT_Y_FIELD)
        if _resolve_h5_field_key(keys, decoded, n) is None
    ]
    if missing:
        raise H5LargeReadError(
            f"Slim table is missing field(s) {missing!r}. "
            f"Available fields: {decoded}."
        )
    xk = _resolve_h5_field_key(keys, decoded, PLOT_X_FIELD)
    yk = _resolve_h5_field_key(keys, decoded, PLOT_Y_FIELD)
    assert xk is not None and yk is not None
    return xy_from_raw_columns(np.asarray(arr[xk]), np.asarray(arr[yk]))


def _coerce_field_to_float_1d(column: np.ndarray, field_name: str) -> np.ndarray:
    """Turn one compound column into a 1D float64 vector for plotting."""
    col = np.asanyarray(column)

    if col.dtype == object:
        if col.size == 0:
            raise H5LargeReadError(f"Field {field_name!r} is empty.")
        for idx in range(col.size):
            el = col.flat[idx]
            if el is None:
                continue
            try:
                out = np.asarray(el, dtype=np.float64)
            except (TypeError, ValueError):
                continue
            if out.size == 0:
                continue
            return _numeric_array_to_plot_1d(out, field_name)
        raise H5LargeReadError(
            f"Field {field_name!r} has no readable numeric array in any row (object column)."
        )

    try:
        out = np.asarray(col, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise H5LargeReadError(f"Field {field_name!r} could not be read as numeric values.") from e

    return _numeric_array_to_plot_1d(out, field_name)


def _numeric_array_to_plot_1d(out: np.ndarray, field_name: str) -> np.ndarray:
    out = np.squeeze(out)
    if out.ndim == 0:
        return out.reshape(1)
    if out.ndim == 1:
        return np.ravel(out)
    if out.ndim == 2:
        # One spectrum per row: prefer a single row; if ambiguous, use the first row.
        if out.shape[0] == 1:
            return np.ravel(out[0])
        if out.shape[1] == 1:
            return np.ravel(out[:, 0])
        return np.ravel(out[0])
    raise H5LargeReadError(
        f"Field {field_name!r} has unsupported shape {out.shape} for plotting."
    )
