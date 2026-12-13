# Second reference for the PSIS-LOO oracle: the R package `loo` (GPL-3).
# Used only as a black box: this script calls loo's exported functions and
# writes their outputs. No loo code is copied into Caliper (see NOTICE).
#
# Called by generate_fixtures.py. Inputs and outputs are little-endian
# float64; NA is written as NaN.
#
#   Rscript loo_ref.R loo <ll.bin> <S> <N> <n_chains> <r_eff.bin> <out.bin>
#     ll: (S, N) column-major, i.e. numpy (N, S) C order, draws chain-major.
#     out: 6 estimates (elpd, se, p_loo, se_p_loo, looic, se_looic), then N
#     each of elpd_loo_i, p_loo_i, pareto_k, n_eff, tail_len, then N of
#     relative_eff(exp(ll), chain_id).
#   Rscript loo_ref.R weights <lpd.bin> <N> <K> <bb_n> <seed> <out.bin>
#     lpd: (N, K) column-major. out: K stacking weights, K pseudo-BMA
#     weights, K pseudo-BMA+ weights (BB_n bootstrap draws after set.seed(seed)).
#   Rscript loo_ref.R compare <ll.bin> <S> <N> <K> <out.bin>
#     ll: K blocks of (S, N); r_eff = 1. out: K each of elpd_diff, se_diff
#     and p_worse in input order from loo_compare, then K stacking weights
#     from loo_model_weights(method = "stacking").

suppressPackageStartupMessages(library(loo))
args <- commandArgs(trailingOnly = TRUE)
mode <- args[1]
rd <- function(path, n) readBin(path, what = "double", n = n, size = 8, endian = "little")
wr <- function(x, path) {
  x <- as.double(x)
  x[is.na(x)] <- NaN
  writeBin(x, path, size = 8, endian = "little")
}

if (mode == "loo") {
  S <- as.integer(args[3]); N <- as.integer(args[4]); C <- as.integer(args[5])
  ll <- matrix(rd(args[2], S * N), nrow = S, ncol = N)
  r_eff <- rd(args[6], N)
  x <- suppressWarnings(loo(ll, r_eff = r_eff))
  p <- suppressWarnings(psis(-ll, r_eff = r_eff))
  est <- x$estimates
  chain_id <- rep(seq_len(C), each = S / C)
  re <- suppressWarnings(relative_eff(exp(ll), chain_id = chain_id))
  out <- c(
    est["elpd_loo", "Estimate"], est["elpd_loo", "SE"],
    est["p_loo", "Estimate"], est["p_loo", "SE"],
    est["looic", "Estimate"], est["looic", "SE"],
    x$pointwise[, "elpd_loo"], x$pointwise[, "p_loo"],
    x$diagnostics$pareto_k, x$diagnostics$n_eff,
    rep(attr(p, "tail_len"), length.out = N),
    re
  )
  wr(out, args[7])
} else if (mode == "weights") {
  N <- as.integer(args[3]); K <- as.integer(args[4])
  bb_n <- as.integer(args[5]); seed <- as.integer(args[6])
  lpd <- matrix(rd(args[2], N * K), nrow = N, ncol = K)
  st <- as.numeric(stacking_weights(lpd))
  pb <- as.numeric(pseudobma_weights(lpd, BB = FALSE))
  set.seed(seed)
  bb <- as.numeric(pseudobma_weights(lpd, BB = TRUE, BB_n = bb_n))
  wr(c(st, pb, bb), args[7])
} else if (mode == "compare") {
  S <- as.integer(args[3]); N <- as.integer(args[4]); K <- as.integer(args[5])
  v <- rd(args[2], S * N * K)
  loos <- lapply(seq_len(K), function(k) {
    ll <- matrix(v[(k - 1) * S * N + seq_len(S * N)], nrow = S, ncol = N)
    suppressWarnings(loo(ll, r_eff = rep(1, N)))
  })
  names(loos) <- paste0("m", seq_len(K))
  cmp <- loo_compare(loos)
  ord <- match(names(loos), as.character(cmp$model))
  diff <- cmp$elpd_diff[ord]
  se <- cmp$se_diff[ord]
  pw <- cmp$p_worse[ord]
  w <- as.numeric(suppressWarnings(loo_model_weights(loos, method = "stacking")))
  wr(c(diff, se, pw, w), args[6])
} else {
  stop("unknown mode")
}
cat(as.character(packageVersion("loo")), R.version$major, R.version$minor, "\n")
