import sys
from pathlib import Path


def _try_open_dataset(nc_path: Path):
    """Open dataset with a few possible backends."""
    # Prefer xarray if available; it handles CF-time decoding nicely.
    try:
        import xarray as xr  # type: ignore

        # Try netcdf4 first (fast, common). Fallback to scipy if needed.
        for engine in ["netcdf4", "h5netcdf", "scipy", None]:
            try:
                ds = xr.open_dataset(nc_path, engine=engine) if engine else xr.open_dataset(nc_path)
                return ("xarray", ds)
            except Exception:
                continue
    except Exception:
        pass

    # Fallback to netCDF4 directly.
    try:
        from netCDF4 import Dataset  # type: ignore

        return ("netcdf4", Dataset(str(nc_path), mode="r"))
    except Exception:
        pass

    # Fallback to raw HDF5 inspection.
    try:
        import h5py  # type: ignore

        return ("h5py", h5py.File(str(nc_path), mode="r"))
    except Exception:
        pass

    return (None, None)


def _iter_h5_datasets(h5obj, prefix=""):
    for key in h5obj.keys():
        item = h5obj[key]
        path = f"{prefix}/{key}" if prefix else f"/{key}"
        try:
            import h5py  # type: ignore

            if isinstance(item, h5py.Dataset):
                yield path, item
            elif isinstance(item, h5py.Group):
                yield from _iter_h5_datasets(item, prefix=path)
        except Exception:
            # If h5py types are unavailable for any reason, skip.
            continue


def _decode_time_like(values, units, calendar="standard"):
    if units is None:
        return None
    try:
        from netCDF4 import num2date  # type: ignore

        return num2date(values, units=units, calendar=calendar)
    except Exception:
        return None


def _summarize_time_from_h5py(h5):
    import numpy as np  # type: ignore

    # Common NetCDF4/HDF5 paths include /time, or variables under /
    candidates = []
    for path, ds in _iter_h5_datasets(h5):
        name = path.split("/")[-1]
        if name.lower() == "time":
            candidates.append((path, ds))

    if not candidates:
        # As a fallback, look for any dataset with units containing "since".
        for path, ds in _iter_h5_datasets(h5):
            units = None
            try:
                units = ds.attrs.get("units")
                if isinstance(units, bytes):
                    units = units.decode("utf-8", errors="ignore")
                elif isinstance(units, np.ndarray) and units.dtype.kind in {"S", "U"}:
                    units = str(units.tolist())
            except Exception:
                units = None
            if units and "since" in str(units).lower():
                candidates.append((path, ds))

    if not candidates:
        raise KeyError("Could not locate a 'time' dataset inside the HDF5 file.")

    # Prefer exact /time if present
    candidates.sort(key=lambda x: 0 if x[0].lower() == "/time" else 1)
    time_path, tds = candidates[0]

    raw = tds[()]
    raw = np.array(raw)
    raw_flat = raw.reshape(-1)

    units = tds.attrs.get("units") if hasattr(tds, "attrs") else None
    calendar = tds.attrs.get("calendar") if hasattr(tds, "attrs") else "standard"
    if isinstance(units, bytes):
        units = units.decode("utf-8", errors="ignore")
    if isinstance(calendar, bytes):
        calendar = calendar.decode("utf-8", errors="ignore")

    tmin_raw = np.min(raw_flat)
    tmax_raw = np.max(raw_flat)

    decoded_min = None
    decoded_max = None
    if units is not None:
        decoded_min = _decode_time_like(tmin_raw, units, calendar=calendar)
        decoded_max = _decode_time_like(tmax_raw, units, calendar=calendar)

    return {
        "time_path": time_path,
        "n": int(raw_flat.size),
        "units": units,
        "calendar": calendar,
        "tmin_raw": tmin_raw,
        "tmax_raw": tmax_raw,
        "decoded_min": decoded_min,
        "decoded_max": decoded_max,
    }


def _summarize_time_from_xarray(ds):
    import numpy as np  # type: ignore

    if "time" not in ds.coords and "time" not in ds.variables:
        raise KeyError("Could not find a 'time' coordinate/variable in the dataset.")

    time = ds["time"].values
    # Convert to numpy datetime64 if possible
    try:
        time64 = time.astype("datetime64[ns]")
    except Exception:
        # Could be cftime objects; keep as is.
        time64 = time

    time_list = time64.tolist() if hasattr(time64, "tolist") else list(time64)

    # Robust min/max
    tmin = np.min(time64)
    tmax = np.max(time64)

    # Try infer monthly frequency from deltas (for datetime64)
    freq_note = ""
    try:
        if str(getattr(tmin, "dtype", "")).startswith("datetime64"):
            # compute deltas in days
            deltas = np.diff(np.sort(time64)).astype("timedelta64[D]").astype(int)
            if deltas.size:
                freq_note = f"median_delta_days={int(np.median(deltas))}, unique_deltas_days={sorted(set(map(int, deltas.tolist())))}"
    except Exception:
        pass

    return {
        "n": int(getattr(ds["time"], "size", len(time_list))),
        "tmin": tmin,
        "tmax": tmax,
        "freq_note": freq_note,
    }


def _summarize_time_from_netcdf4(nc):
    import numpy as np  # type: ignore

    if "time" not in nc.variables:
        raise KeyError("Dataset içinde 'time' değişkeni bulunamadı.")

    tvar = nc.variables["time"]
    units = getattr(tvar, "units", None)
    calendar = getattr(tvar, "calendar", "standard")

    raw = tvar[:]
    n = raw.size

    tmin_raw = np.min(raw)
    tmax_raw = np.max(raw)

    decoded_min = None
    decoded_max = None
    decode_err = None

    try:
        from netCDF4 import num2date  # type: ignore

        decoded_min = num2date(tmin_raw, units=units, calendar=calendar)
        decoded_max = num2date(tmax_raw, units=units, calendar=calendar)
    except Exception as e:
        decode_err = str(e)

    return {
        "n": int(n),
        "units": units,
        "calendar": calendar,
        "tmin_raw": tmin_raw,
        "tmax_raw": tmax_raw,
        "decoded_min": decoded_min,
        "decoded_max": decoded_max,
        "decode_err": decode_err,
    }


def _check_coverage(start_year: int, end_year: int, tmin, tmax):
    # Accept datetime-like objects with year attribute, or numpy datetime64
    def _get_year(x):
        if hasattr(x, "year"):
            return int(x.year)
        s = str(x)
        # handle '2004-01-01T00:00:00.000000000'
        return int(s[0:4])

    y_min = _get_year(tmin)
    y_max = _get_year(tmax)

    covers = (y_min <= start_year) and (y_max >= end_year)
    return y_min, y_max, covers


def main():
    folder = Path(__file__).resolve().parent
    nc_path = folder / "data_stream-moda.nc"

    if not nc_path.exists():
        print(f"ERROR: File not found: {nc_path}")
        sys.exit(1)

    backend, obj = _try_open_dataset(nc_path)
    if backend is None:
        print("ERROR: Could not open dataset. A NetCDF backend may be missing.")
        print("Fix: pip install netCDF4 h5netcdf")
        sys.exit(2)

    print(f"File: {nc_path}")
    print(f"Backend: {backend}")

    if backend == "xarray":
        ds = obj
        try:
            info = _summarize_time_from_xarray(ds)
            print(f"time_count: {info['n']}")
            print(f"time_min: {info['tmin']}")
            print(f"time_max: {info['tmax']}")
            if info["freq_note"]:
                print(f"time_freq_hint: {info['freq_note']}")

            y_min, y_max, covers = _check_coverage(2004, 2025, info["tmin"], info["tmax"])
            print(f"year_min: {y_min}")
            print(f"year_max: {y_max}")
            print(f"covers_2004_2025: {covers}")
            ds.close()
        except KeyError as e:
            # Some NetCDF4/HDF5 files store variables in groups; xarray may open
            # a view without the expected coordinate. Fall back to other readers.
            print(f"WARNING: xarray opened the file but {e}")
            try:
                ds.close()
            except Exception:
                pass

            # Try netCDF4 directly
            try:
                from netCDF4 import Dataset  # type: ignore

                nc = Dataset(str(nc_path), mode="r")
                print("BackendFallback: netcdf4")
                info2 = _summarize_time_from_netcdf4(nc)
                print(f"time_count: {info2['n']}")
                print(f"time_units: {info2['units']}")
                print(f"time_calendar: {info2['calendar']}")
                print(f"time_min_raw: {info2['tmin_raw']}")
                print(f"time_max_raw: {info2['tmax_raw']}")
                if info2["decoded_min"] is not None and info2["decoded_max"] is not None:
                    print(f"time_min: {info2['decoded_min']}")
                    print(f"time_max: {info2['decoded_max']}")
                    y_min, y_max, covers = _check_coverage(2004, 2025, info2["decoded_min"], info2["decoded_max"])
                    print(f"year_min: {y_min}")
                    print(f"year_max: {y_max}")
                    print(f"covers_2004_2025: {covers}")
                else:
                    print("WARNING: Could not decode time values (num2date failed).")
                    if info2["decode_err"]:
                        print(f"decode_error: {info2['decode_err']}")
                nc.close()
                return
            except Exception:
                pass

            # Try raw HDF5 scan
            try:
                import h5py  # type: ignore

                h5 = h5py.File(str(nc_path), mode="r")
                print("BackendFallback: h5py")
                info3 = _summarize_time_from_h5py(h5)
                print(f"time_path: {info3['time_path']}")
                print(f"time_count: {info3['n']}")
                print(f"time_units: {info3['units']}")
                print(f"time_calendar: {info3['calendar']}")
                print(f"time_min_raw: {info3['tmin_raw']}")
                print(f"time_max_raw: {info3['tmax_raw']}")
                if info3["decoded_min"] is not None and info3["decoded_max"] is not None:
                    print(f"time_min: {info3['decoded_min']}")
                    print(f"time_max: {info3['decoded_max']}")
                    y_min, y_max, covers = _check_coverage(2004, 2025, info3["decoded_min"], info3["decoded_max"])
                    print(f"year_min: {y_min}")
                    print(f"year_max: {y_max}")
                    print(f"covers_2004_2025: {covers}")
                else:
                    print("WARNING: Found a time-like dataset but could not decode it.")
                h5.close()
                return
            except Exception:
                pass

            print("ERROR: xarray opened the file but could not locate time; fallbacks also failed.")
            sys.exit(3)

    elif backend == "h5py":
        h5 = obj
        info = _summarize_time_from_h5py(h5)
        print(f"time_path: {info['time_path']}")
        print(f"time_count: {info['n']}")
        print(f"time_units: {info['units']}")
        print(f"time_calendar: {info['calendar']}")
        print(f"time_min_raw: {info['tmin_raw']}")
        print(f"time_max_raw: {info['tmax_raw']}")
        if info["decoded_min"] is not None and info["decoded_max"] is not None:
            print(f"time_min: {info['decoded_min']}")
            print(f"time_max: {info['decoded_max']}")
            y_min, y_max, covers = _check_coverage(2004, 2025, info["decoded_min"], info["decoded_max"])
            print(f"year_min: {y_min}")
            print(f"year_max: {y_max}")
            print(f"covers_2004_2025: {covers}")
        else:
            print("WARNING: Found a time-like dataset but could not decode it.")

        h5.close()

    else:
        nc = obj
        info = _summarize_time_from_netcdf4(nc)
        print(f"time_count: {info['n']}")
        print(f"time_units: {info['units']}")
        print(f"time_calendar: {info['calendar']}")
        print(f"time_min_raw: {info['tmin_raw']}")
        print(f"time_max_raw: {info['tmax_raw']}")
        if info["decoded_min"] is not None and info["decoded_max"] is not None:
            print(f"time_min: {info['decoded_min']}")
            print(f"time_max: {info['decoded_max']}")
            y_min, y_max, covers = _check_coverage(2004, 2025, info["decoded_min"], info["decoded_max"])
            print(f"year_min: {y_min}")
            print(f"year_max: {y_max}")
            print(f"covers_2004_2025: {covers}")
        else:
            print("WARNING: Could not decode time values (num2date failed).")
            if info["decode_err"]:
                print(f"decode_error: {info['decode_err']}")

        nc.close()


if __name__ == "__main__":
    main()
