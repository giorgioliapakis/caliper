"""Reference engines that fit on Modal, behind the Caliper `Engine` contract.

`fit()` checks the spec locally, looks in the local cache, and only on a miss
passes the compute gate (`caliper_adapters.compute.require_remote`: compute
enabled, authorised caller), serialises the dataset, calls the Modal function
and caches the result bytes (never replacing an existing entry). Diagnostics are
then computed locally from the returned draws with `caliper.diagnostics`.
Modal apps live in adapters/modal_apps/ and run as ephemeral apps (`app.run()`),
so the remote side always runs the same adapter code as the local checkout.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

from caliper.contracts import ModelSpec
from caliper.engines import FitOutput, MMMDataset
from caliper_adapters import cache
from caliper_adapters.summarize import diagnose_draws
from caliper_adapters.wire import dataset_hash, dataset_to_npz, fit_from_npz

MODAL_APPS = Path(__file__).resolve().parents[2] / "modal_apps"
VARIANTS = ("cpu", "gpu")
VARIANT_ENV = "CALIPER_MODAL_VARIANT"


def load_app_module(filename: str) -> ModuleType:
    """Import a Modal app file as a top-level module, the way `modal run` does."""
    if str(MODAL_APPS) not in sys.path:
        sys.path.insert(0, str(MODAL_APPS))
    return importlib.import_module(Path(filename).stem)


class ModalEngine:
    """Base for reference engines. Subclasses set the names and `validate`."""

    name: str = ""
    implementation: str = "python"
    engine_version: str = ""
    app_file: str = ""
    app_name: str = ""
    #: Returned draws that are fixed or deterministic, so not convergence-checked (D108).
    excluded_params: tuple[str, ...] = ()
    #: Derived draws behind the reported estimates: excluded from R-hat/ESS, but must be finite.
    estimate_params: tuple[str, ...] = ("roi", "mroi", "incremental_outcome")
    #: Parameters the engine holds constant (a Deterministic prior): not convergence-checked,
    #: but their draws must really be constant (D162). Per spec: see `fixed_for`.
    fixed_params: tuple[str, ...] = ()

    def __init__(self, variant: str | None = None) -> None:
        variant = variant or os.environ.get(VARIANT_ENV, "cpu")
        if variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, not {variant!r}")
        self.variant = variant

    #: Reference engines run on Modal, behind the paid compute gate (D105, D160).
    remote: bool = True

    def version(self) -> str:
        return self.engine_version

    def fixed_for(self, spec: ModelSpec) -> tuple[str, ...]:
        """The parameters this engine holds fixed when fitting `spec` (D162)."""
        return self.fixed_params

    def validate(self, spec: ModelSpec, data: MMMDataset) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def cache_key(self, spec: ModelSpec, data: MMMDataset) -> str:
        return cache.cache_key(spec, dataset_hash(data), self.variant)

    @property
    def function_name(self) -> str:
        return f"{self.app_name}.fit_{self.variant}"

    _dispatch: str | None = None

    def started_remote(self, app_id: str | None, call_id: str | None) -> None:
        """The remote call is running: keep its references, on the dispatch record too, so
        it can be found (and cancelled) if this process dies while waiting."""
        from caliper import costs

        self.last_call = {"app_id": app_id, "call_id": call_id}
        costs.dispatch_started(self._dispatch, app_id, call_id)

    def remote_fit(self, spec_json: str, dataset_npz: bytes) -> bytes:
        """Call the Modal function. Network + spend: only reached through `fit()`'s gate."""
        import modal

        from caliper_adapters import compute

        module = load_app_module(self.app_file)
        fn = getattr(module, f"fit_{self.variant}")
        started = compute.now()
        # Modal's progress and container logs go to stderr: stdout carries the CLI's JSON envelope.
        with contextlib.redirect_stdout(sys.stderr), modal.enable_output(), module.app.run():
            call = fn.spawn(spec_json, dataset_npz)
            self.started_remote(module.app.app_id, call.object_id)
            blob = call.get()
        self.last_call["actual_usd"] = compute.actual_usd(
            self.last_call["app_id"], started, compute.now()
        )
        return blob

    def is_cached(self, spec: ModelSpec, data: MMMDataset) -> bool:
        return cache.contains(self.name, self.engine_version, self.cache_key(spec, data))

    def _call_remote(self, spec: ModelSpec, data: MMMDataset) -> tuple[bytes, dict[str, Any]]:
        # Imported here: the Modal images import this package but have no database libraries.
        from caliper import costs
        from caliper_adapters import compute

        grant = compute.require_remote(f"A {self.name} fit")
        self.last_call = {}
        started, t0 = compute.now(), time.perf_counter()
        # Written down before waiting: a worker killed mid-call leaves this record, and the
        # call is reconciled when the job is reclaimed (D163).
        self._dispatch = costs.begin_dispatch(self.function_name, self.variant, started)
        ok = False
        try:
            blob = self.remote_fit(spec.canonical_json(), dataset_to_npz(data))
            ok = True
        finally:
            call = compute.record_call(
                function=self.function_name,
                variant=self.variant,
                started_at=started,
                wall_seconds=time.perf_counter() - t0,
                app_id=self.last_call.get("app_id"),
                actual=self.last_call.get("actual_usd"),
                grant=grant,
                ok=ok,
                extra={"engine": self.name, "engine_version": self.engine_version},
            )
        return blob, call.model_dump(mode="json")

    def fit(self, spec: ModelSpec, data: MMMDataset, *, use_cache: bool | None = None) -> FitOutput:
        """Fit (cache, else Modal). `use_cache=False` skips reading the cache; None follows
        CALIPER_NO_CACHE. A fresh result is cached only if the inputs have no entry yet."""
        self.validate(spec, data)
        key = self.cache_key(spec, data)
        read = not cache.cache_disabled() if use_cache is None else use_cache
        blob = cache.read(self.name, self.engine_version, key) if read else None
        hit = blob is not None
        calls: list[dict[str, Any]] = []
        if blob is None:
            blob, call = self._call_remote(spec, data)
            calls.append(call)
            got = fit_from_npz(blob).engine_version
            if got != self.engine_version:
                raise RuntimeError(
                    f"{self.name}: Modal image runs {got}, adapter expects {self.engine_version}"
                )
            cache.put(self.name, self.engine_version, key, blob, replace=False)
        out = fit_from_npz(blob)
        out.diagnostics = diagnose_draws(
            out.draws,
            self.excluded_params,
            out.diagnostics.divergences,
            estimate_params=self.estimate_params,
            fixed=self.fixed_for(spec),
        )
        out.extra = {
            **out.extra,
            "cache": {
                "hit": hit,
                "key": key,
                "path": str(cache.fit_path(self.name, self.engine_version, key)),
            },
            "variant": self.variant,
            "compute_calls": calls,
        }
        return out
