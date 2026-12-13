"""Object storage for posterior draws and large artefacts, via obstore.

The store is a URL: file://./data/objects locally, s3://bucket/prefix in
production (any S3-compatible service). Draws are Parquet in long format:
one row per (chain, draw) with one column per scalar parameter element.
"""

from __future__ import annotations

import io
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import obstore
import pyarrow as pa
import pyarrow.parquet as pq
from obstore.store import LocalStore, from_url

from caliper.config import CaliperConfig, load_config


def get_store(cfg: CaliperConfig | None = None):
    url = (cfg or load_config()).storage.url
    parsed = urlparse(url)
    if parsed.scheme == "file":
        root = Path((parsed.netloc + parsed.path) or ".").resolve()
        root.mkdir(parents=True, exist_ok=True)
        return LocalStore(root), url
    return from_url(url), url


def _flatten(draws: dict[str, np.ndarray]) -> pa.Table:
    cols: dict[str, np.ndarray] = {}
    n_chains, n_draws = next(iter(draws.values())).shape[:2]
    cols["chain"] = np.repeat(np.arange(n_chains), n_draws)
    cols["draw"] = np.tile(np.arange(n_draws), n_chains)
    for name, arr in draws.items():
        if arr.shape[:2] != (n_chains, n_draws):
            raise ValueError(f"{name}: leading dims {arr.shape[:2]} != {(n_chains, n_draws)}")
        flat = arr.reshape(n_chains * n_draws, -1)
        if arr.ndim == 2:
            cols[name] = flat[:, 0]
        else:
            for idx in np.ndindex(arr.shape[2:]):
                cols[f"{name}[{','.join(map(str, idx))}]"] = arr[
                    (slice(None), slice(None), *idx)
                ].reshape(-1)
    return pa.table(cols)


def put_draws(run_id: str, draws: dict[str, np.ndarray], cfg: CaliperConfig | None = None) -> str:
    store, url = get_store(cfg)
    buf = io.BytesIO()
    pq.write_table(_flatten(draws), buf, compression="zstd")
    key = f"draws/{run_id}.parquet"
    obstore.put(store, key, buf.getvalue())
    return f"{url.rstrip('/')}/{key}"


def get_draws_table(run_id: str, cfg: CaliperConfig | None = None) -> pa.Table:
    store, _ = get_store(cfg)
    data = obstore.get(store, f"draws/{run_id}.parquet").bytes()
    return pq.read_table(io.BytesIO(bytes(data)))
