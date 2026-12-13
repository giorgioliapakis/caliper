"""Build and import google/trimmed_match (the reference for port 7).

trimmed_match ships its C++ core as a Bazel target and has no wheel. This
clones it at a pinned commit into the oracle cache and compiles the core
(`estimator.cc`, `geox_data_util.cc`, `math_util.cc`) and its pybind11
binding (`core/python/estimator_ext.cc`) unmodified, with two tiny shim
headers standing in for glog's `CHECK` and absl's `optional`. The package's
own Python (`trimmed_match.estimator`, `trimmed_match.design`) then imports
as usual.

    uv run --group geo-oracle python -m oracles.geo.trimmed_match_ref
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import sysconfig
from pathlib import Path

from oracles.geo.data import CACHE

TRIMMED_MATCH_COMMIT = "0be855234ee3a589eaddc8b945e2a0d924ad8791"
REPO = CACHE / "trimmed_match" / TRIMMED_MATCH_COMMIT

GLOG_SHIM = """\
// Shim for glog's CHECK used by trimmed_match's C++ core: throws instead of aborting.
#pragma once
#include <sstream>
#include <stdexcept>
namespace caliper_shim {
struct CheckFailure {
  std::ostringstream s;
  explicit CheckFailure(const char* cond) { s << "CHECK failed: " << cond << " "; }
  [[noreturn]] ~CheckFailure() noexcept(false) { throw std::runtime_error(s.str()); }
  template <class T> CheckFailure& operator<<(const T& v) { s << v; return *this; }
};
}  // namespace caliper_shim
#define CHECK(cond) if (cond) {} else caliper_shim::CheckFailure(#cond)
"""

ABSL_SHIM = """\
// Shim for absl::optional (C++17 std::optional).
#pragma once
#include <optional>
namespace absl {
using std::nullopt;
using std::optional;
}  // namespace absl
"""


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_built() -> Path:
    if not (REPO / ".git").exists():
        REPO.parent.mkdir(parents=True, exist_ok=True)
        _run(["git", "clone", "--quiet", "https://github.com/google/trimmed_match.git", str(REPO)])
        _run(["git", "checkout", "--quiet", TRIMMED_MATCH_COMMIT], cwd=REPO)
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    out = REPO / "trimmed_match" / "core" / "python" / f"estimator_ext{suffix}"
    if out.exists():
        return REPO
    shim = REPO.parent / "shim"
    (shim / "glog").mkdir(parents=True, exist_ok=True)
    (shim / "absl" / "types").mkdir(parents=True, exist_ok=True)
    (shim / "glog" / "logging.h").write_text(GLOG_SHIM)
    (shim / "absl" / "types" / "optional.h").write_text(ABSL_SHIM)
    import pybind11

    core = REPO / "trimmed_match" / "core"
    cmd = [
        "c++",
        "-O2",
        "-std=c++20",
        # Strict IEEE arithmetic (no fused multiply-add), as Rust computes.
        "-ffp-contract=off",
        "-shared",
        "-fPIC",
        f"-I{REPO}",
        f"-I{shim}",
        f"-I{pybind11.get_include()}",
        f"-I{sysconfig.get_paths()['include']}",
        *(str(core / f) for f in ("estimator.cc", "geox_data_util.cc", "math_util.cc")),
        str(core / "python" / "estimator_ext.cc"),
        "-o",
        str(out),
    ]
    if sys.platform == "darwin":
        cmd[1:1] = ["-undefined", "dynamic_lookup"]
    _run(cmd)
    return REPO


def load():
    """`(trimmed_match.estimator, trimmed_match.design.geo_assignment, trimmed_match_design)`."""
    repo = ensure_built()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    est = importlib.import_module("trimmed_match.estimator")
    ga = importlib.import_module("trimmed_match.design.geo_assignment")
    tmd = importlib.import_module("trimmed_match.design.trimmed_match_design")
    return est, ga, tmd


if __name__ == "__main__":
    est, _, _ = load()
    r = est.TrimmedMatch([1, 10, 3, 8], [1, 5, 2, 5]).Report()
    print(r)
