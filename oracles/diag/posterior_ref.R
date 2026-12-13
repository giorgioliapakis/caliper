# Second reference for the diagnostics oracle: R package `posterior`.
# Called by generate_fixtures.py. Reads little-endian float64 draws laid out
# (param, chain, draw) in C order and writes one row of float64 outputs per
# parameter, in the order of OUTPUTS below. NA is written as NaN.
#
# Usage: Rscript posterior_ref.R <in.bin> <n_params> <n_chains> <n_draws> <out.bin>

suppressPackageStartupMessages(library(posterior))

OUTPUTS <- c(
  "rhat", "rhat_split", "ess_bulk", "ess_tail", "ess_mean",
  "ess_q05", "ess_q50", "ess_q95", "mcse_mean", "mcse_sd",
  "mcse_q05", "mcse_q50", "mcse_q95", "mean", "sd", "q05", "q95"
)

args <- commandArgs(trailingOnly = TRUE)
n_params <- as.integer(args[2])
n_chains <- as.integer(args[3])
n_draws <- as.integer(args[4])
total <- n_params * n_chains * n_draws
v <- readBin(args[1], what = "double", n = total, size = 8, endian = "little")

safe <- function(expr) {
  out <- tryCatch(suppressWarnings(expr), error = function(e) NA_real_)
  if (length(out) != 1 || is.null(out)) NA_real_ else as.numeric(out)
}

res <- numeric(0)
for (p in seq_len(n_params)) {
  start <- (p - 1) * n_chains * n_draws
  # C-order (chain, draw) is column-major (draw, chain): iterations x chains
  x <- matrix(v[start + seq_len(n_chains * n_draws)], nrow = n_draws, ncol = n_chains)
  row <- c(
    safe(rhat(x)),
    safe(rhat_basic(x)),
    safe(ess_bulk(x)),
    safe(ess_tail(x)),
    safe(ess_mean(x)),
    safe(ess_quantile(x, 0.05, names = FALSE)),
    safe(ess_quantile(x, 0.5, names = FALSE)),
    safe(ess_quantile(x, 0.95, names = FALSE)),
    safe(mcse_mean(x)),
    safe(mcse_sd(x)),
    safe(mcse_quantile(x, 0.05, names = FALSE)),
    safe(mcse_quantile(x, 0.5, names = FALSE)),
    safe(mcse_quantile(x, 0.95, names = FALSE)),
    safe(mean(x)),
    safe(sd(x)),
    safe(quantile2(x, 0.05, names = FALSE)),
    safe(quantile2(x, 0.95, names = FALSE))
  )
  row[is.na(row)] <- NaN
  res <- c(res, row)
}
writeBin(as.double(res), args[5], size = 8, endian = "little")
cat(as.character(packageVersion("posterior")), R.version$major, R.version$minor, "\n")
