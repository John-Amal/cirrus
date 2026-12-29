"""Compare chunk layouts for the two ways people read gridded data.

A time series at one point touches every time chunk; a map at one moment
touches exactly one. Longer time chunks help the first and hurt the second,
and on object storage each chunk is also one request. This measures both on
your own store instead of arguing from first principles.

    python scripts/benchmark_chunks.py s3://bucket/era5.zarr s3://bucket/bench

Run it in the same region as the bucket, or the numbers mostly measure your
internet connection.
"""

from __future__ import annotations

import argparse
import math
import statistics
import time
from collections.abc import Callable

import fsspec
import numpy as np
import xarray as xr


def timed(
    read: Callable[[xr.DataArray, int], xr.DataArray],
    store: str,
    var: str,
    repeats: int,
) -> float:
    """Median seconds per read, reopening the store so nothing is cached."""
    seconds = []
    for i in range(repeats):
        field = xr.open_zarr(store, chunks=None)[var]
        start = time.perf_counter()
        read(field, i).load()
        seconds.append(time.perf_counter() - start)
    return statistics.median(seconds)


def point_series(field: xr.DataArray, i: int) -> xr.DataArray:
    """Read every timestep at one grid cell."""
    ny, nx = field.sizes["latitude"], field.sizes["longitude"]
    return field.isel(latitude=(7 * i) % ny, longitude=(11 * i) % nx)


def single_map(field: xr.DataArray, i: int) -> xr.DataArray:
    """Read the whole grid at one timestep."""
    return field.isel(time=(977 * i) % field.sizes["time"])


def main() -> None:
    """Write one variable in several layouts and time both reads on each."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="store written by `cirrus ingest`")
    parser.add_argument("scratch", help="where to write the test copies")
    parser.add_argument("--variable", default="2m_temperature")
    parser.add_argument("--chunks", type=int, nargs="+", default=[4, 124, 1460])
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()

    field = xr.open_zarr(args.source, chunks=None)[[args.variable]].load()
    field = field.drop_vars("level", errors="ignore")
    shape = field[args.variable].shape
    field[args.variable].encoding = {}
    print(f"{args.variable}: {shape}, {field.nbytes / 1e6:.1f} MB uncompressed\n")
    print("| steps per chunk | objects | mean object | point series | one map |")
    print("| --- | --- | --- | --- | --- |")

    for steps in args.chunks:
        store = f"{args.scratch.rstrip('/')}/t{steps}.zarr"
        chunks = (min(steps, shape[0]), *shape[1:])
        field.to_zarr(
            store, mode="w", zarr_format=2, encoding={args.variable: {"chunks": chunks}}
        )
        fs, path = fsspec.core.url_to_fs(store)
        fs.invalidate_cache()
        stored = fs.du(f"{path}/{args.variable}")
        count = math.ceil(shape[0] / chunks[0])
        series = timed(point_series, store, args.variable, args.repeats)
        single = timed(single_map, store, args.variable, args.repeats)
        print(
            f"| {steps} | {count} | {stored / count / 1e3:.0f} KB "
            f"| {series * 1e3:.0f} ms | {single * 1e3:.0f} ms |"
        )
    assert np.isfinite(field[args.variable].values).all(), "source has gaps"


if __name__ == "__main__":
    main()
