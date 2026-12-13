# GeoLift 2.7.5 and augsynth 0.2.0 reference runs for oracles/test_geolift.py.
# Runs on Modal only (adapters/modal_apps/geolift_reference_app.py); never locally.
#
#   Rscript geolift_ref.R in.json out.json
#
# in.json: {"tasks": [{"kind": ..., ...}, ...]}; out.json: {"results": [...]}.
# Doubles cross as base64 little-endian float64, so fixtures hold exactly the
# numbers R computed. Location names sort in the C locale (set below), the order
# dplyr already uses; base R's sort() would otherwise follow the system locale.
#
# Each GeoLift task can run "stock" (augsynth as installed: OSQP for the
# synthetic control weights) or "exact" (the same code with augsynth's synth_qp
# replaced by quadprog's exact active-set solution of the same problem), so the
# deterministic steps after the weights can be checked tightly (DECISIONS D433).

suppressPackageStartupMessages({
  library(GeoLift)
  library(augsynth)
  library(dplyr)
  library(jsonlite)
})
invisible(Sys.setlocale("LC_COLLATE", "C"))

args <- commandArgs(trailingOnly = TRUE)
inp <- jsonlite::fromJSON(args[1], simplifyVector = TRUE, simplifyDataFrame = FALSE,
                          simplifyMatrix = FALSE)

enc <- function(x) {
  x <- as.double(x)
  jsonlite::base64_enc(writeBin(x, raw(), size = 8, endian = "little"))
}
dec <- function(s) {
  r <- jsonlite::base64_dec(s)
  readBin(r, "double", n = length(r) / 8, size = 8, endian = "little")
}
f64 <- function(x) list(b64 = enc(x), n = length(x))

stock_qp <- get("synth_qp", envir = asNamespace("augsynth"))
qp_state <- new.env()
qp_state$calls <- 0L
qp_state$fallbacks <- 0L
qp_state$error <- NULL
exact_qp <- function(X1, X0, V) {
  qp_state$calls <- qp_state$calls + 1L
  n0 <- nrow(X0)
  D <- tcrossprod(X0 %*% V, X0)
  # augsynth centres the outcomes by the control mean in each period, so the
  # controls' rows sum to zero and D is singular along the all-ones direction.
  # Adding 11' changes the objective by a constant on the simplex (1'w = 1),
  # so the minimiser is the same and quadprog gets the positive definite D it needs.
  # Both are scaled by mean(diag(D)) first (the minimiser doesn't change): quadprog's
  # dual method reports inconsistent constraints at the raw scale (1e8 and up).
  sc <- mean(diag(D))
  D <- D / sc + matrix(1, n0, n0)
  d <- c(X0 %*% V %*% X1) / sc
  A <- cbind(rep(1, n0), diag(n0))
  b <- c(1, rep(0, n0))
  sol <- tryCatch(quadprog::solve.QP(D, d, A, b, meq = 1)$solution,
                  error = function(e) {
                    if (is.null(qp_state$error)) qp_state$error <- conditionMessage(e)
                    NULL
                  })
  if (is.null(sol)) {
    qp_state$fallbacks <- qp_state$fallbacks + 1L
    return(stock_qp(X1, X0, V))
  }
  sol
}
set_qp <- function(exact) {
  qp_state$calls <- 0L
  qp_state$fallbacks <- 0L
  qp_state$error <- NULL
  utils::assignInNamespace("synth_qp", if (isTRUE(exact)) exact_qp else stock_qp,
                           ns = "augsynth")
}

# --- data -------------------------------------------------------------------------

load_data <- function(task) {
  if (!is.null(task$dataset)) {
    e <- new.env()
    utils::data(list = task$dataset, package = "GeoLift", envir = e)
    raw <- get(task$dataset, envir = e)
    d <- GeoDataRead(data = raw, date_id = "date", location_id = "location",
                     Y_id = "Y", X = c(), format = "yyyy-mm-dd", summary = FALSE)
  } else {
    p <- task$panel
    d <- data.frame(location = unlist(p$location), time = as.integer(unlist(p$time)),
                    Y = dec(p$Y), stringsAsFactors = FALSE)
  }
  as.data.frame(d)
}

long_out <- function(d) {
  list(location = d$location, time = as.integer(d$time), Y = f64(d$Y))
}

# --- tasks ------------------------------------------------------------------------

geolift_task <- function(task) {
  d <- load_data(task)
  set_qp(task$exact)
  if (!is.null(task$seed)) set.seed(task$seed)
  model <- task$model
  t_start <- task$start
  t_end <- task$end
  conformal_type <- task$conformal_type
  ns <- if (is.null(task$ns)) 1000 else task$ns
  stat_test <- if (is.null(task$stat_test)) "Total" else task$stat_test
  method <- if (is.null(task$method)) "conformal" else task$method
  t0 <- proc.time()[["elapsed"]]
  # GeoLift says when its conformal grid accepted nothing and it fell back to
  # jackknife+; record which method gave the interval.
  fell_back <- FALSE
  g <- withCallingHandlers(
    GeoLift(Y_id = "Y", data = d, locations = unlist(task$locations),
            treatment_start_time = t_start, treatment_end_time = t_end,
            alpha = task$alpha, model = model, fixed_effects = task$fixed_effects,
            ConfidenceIntervals = TRUE, method = method, grid_size = 250,
            stat_test = stat_test, conformal_type = conformal_type, ns = ns),
    message = function(m) {
      if (grepl("Changing Confidence Interval calculation method to jackknife",
                conditionMessage(m))) fell_back <<- TRUE
    })
  # GeoLift uses jackknife+ on request only for stat_test "Total"
  ci_method <- if (fell_back || (method == "jackknife+" && tolower(stat_test) == "total"))
    "jackknife+" else "conformal"
  wall <- proc.time()[["elapsed"]] - t0
  a <- g$results
  # the wide panel augsynth fitted (rows in its unit order)
  units <- g$data %>% dplyr::filter(time < t_start) %>%
    dplyr::select(location, time, Y) %>% tidyr::spread(time, Y) %>% dplyr::pull(location)
  sm <- g$summary
  out <- list(
    kind = "geolift", wall_seconds = wall, ci_method = ci_method,
    units = units, trt = as.integer(a$data$trt),
    data = long_out(d),
    att_average = g$inference$ATT, perc_lift = g$inference$Perc.Lift,
    pvalue = g$inference$pvalue,
    ci = f64(c(g$inference$Lower.Conf.Int, g$inference$Upper.Conf.Int)),
    incremental = g$incremental,
    bounds = f64(c(g$lower_bound, g$upper_bound)),
    y_hat = f64(g$y_hat), att = f64(g$ATT),
    weights = f64(c(a$weights)), synw = f64(if (is.null(a$synw)) c(a$weights) else c(a$synw)),
    lambda = if (is.null(a$lambda)) NULL else a$lambda,
    lambdas = if (is.null(a$lambdas)) NULL else f64(a$lambdas),
    lambda_errors = if (is.null(a$lambda_errors)) NULL else f64(a$lambda_errors),
    lambda_errors_se = if (is.null(a$lambda_errors_se)) NULL else f64(a$lambda_errors_se),
    l2_imbalance = a$l2_imbalance, scaled_l2_imbalance = a$scaled_l2_imbalance,
    pointwise_lower = f64(sm$att$lower_bound), pointwise_upper = f64(sm$att$upper_bound),
    pointwise_p = f64(sm$att$p_val),
    qp_calls = qp_state$calls, qp_fallbacks = qp_state$fallbacks, qp_error = qp_state$error
  )
  # GeoLift's ConfIntervals grid, recomputed point by point (its own code)
  if (isTRUE(task$grid)) {
    stat_func <- GeoLift:::type_of_test(
      side_of_test = if (tolower(stat_test) == "total") "two_sided" else "one_sided",
      alternative_hypothesis = if (tolower(stat_test) == "total") NULL else stat_test)
    wide <- a$data
    synth_data <- a$data$synth_data
    n <- nrow(wide$X)
    tt0 <- dim(synth_data$Z0)[1]
    tf <- dim(synth_data$Y0plot)[1]
    att <- predict(a, att = TRUE)
    post_att <- att[(tt0 + 1):tf]
    post_sd <- sqrt(mean(post_att^2))
    nw <- wide
    nw$X <- cbind(wide$X, wide$y)
    nw$y <- matrix(1, nrow = n, ncol = 1)
    grid <- c(0, seq(mean(post_att) - 6 * post_sd, mean(post_att) + 6 * post_sd,
                     length.out = 250))
    pv <- sapply(grid, function(h) augsynth:::compute_permute_pval(
      wide_data = nw, ascm = a, h0 = h, post_length = t_end - t_start + 1,
      type = conformal_type, q = 1, ns = ns, stat_func = stat_func))
    out$grid <- f64(grid)
    out$grid_p <- f64(pv)
  }
  if (isTRUE(task$jackknife)) {
    j <- summary(a, alpha = task$alpha, inf_type = "jackknife+")
    out$jack_average <- f64(c(j$average_att$lower_bound, j$average_att$upper_bound))
    out$jack_lower <- f64(j$att$lower_bound)
    out$jack_upper <- f64(j$att$upper_bound)
  }
  set_qp(FALSE)
  out
}

table_out <- function(df) {
  df <- as.data.frame(df)
  lapply(df, function(col) {
    if (is.numeric(col)) f64(col) else as.character(col)
  })
}

market_task <- function(task) {
  d <- load_data(task)
  set_qp(task$exact)
  if (!is.null(task$seed)) set.seed(task$seed)
  sim <- GeoLift::MarketSelection(d, location_id = "location", time_id = "time",
                                  Y_id = "Y", dtw = 0,
                                  exclude_markets = unlist(task$exclude_markets))
  t0 <- proc.time()[["elapsed"]]
  ms <- GeoLiftMarketSelection(
    data = d, treatment_periods = unlist(task$treatment_periods),
    N = unlist(task$N), Y_id = "Y", location_id = "location", time_id = "time",
    effect_size = unlist(task$effect_size), lookback_window = task$lookback_window,
    include_markets = unlist(task$include_markets),
    exclude_markets = unlist(task$exclude_markets),
    holdout = unlist(task$holdout), cpic = task$cpic, budget = task$budget,
    alpha = task$alpha, normalize = isTRUE(task$normalize), model = task$model,
    fixed_effects = task$fixed_effects, dtw = 0, Correlations = TRUE,
    ProgressBar = FALSE, print = FALSE, run_stochastic_process = FALSE,
    parallel = FALSE, side_of_test = task$side_of_test,
    conformal_type = task$conformal_type, ns = if (is.null(task$ns)) 1000 else task$ns)
  wall <- proc.time()[["elapsed"]] - t0
  qp <- list(calls = qp_state$calls, fallbacks = qp_state$fallbacks, error = qp_state$error)
  set_qp(FALSE)
  list(kind = "market_selection", qp = qp, wall_seconds = wall, data = long_out(d),
       similarity = lapply(seq_len(nrow(sim)), function(i) unname(sim[i, ])),
       best = table_out(ms$BestMarkets), curves = table_out(ms$PowerCurves))
}

power_task <- function(task) {
  d <- load_data(task)
  set_qp(task$exact)
  if (!is.null(task$seed)) set.seed(task$seed)
  t0 <- proc.time()[["elapsed"]]
  p <- GeoLiftPower(data = d, locations = unlist(task$locations),
                    effect_size = unlist(task$effect_size),
                    treatment_periods = unlist(task$treatment_periods),
                    lookback_window = task$lookback_window, cpic = task$cpic,
                    alpha = task$alpha, model = task$model,
                    fixed_effects = task$fixed_effects, parallel = FALSE,
                    side_of_test = task$side_of_test,
                    conformal_type = task$conformal_type,
                    ns = if (is.null(task$ns)) 1000 else task$ns)
  wall <- proc.time()[["elapsed"]] - t0
  qp <- list(calls = qp_state$calls, fallbacks = qp_state$fallbacks, error = qp_state$error)
  set_qp(FALSE)
  list(kind = "power", qp = qp, wall_seconds = wall, data = long_out(d),
       table = table_out(as.data.frame(p)))
}

numerics_task <- function(task) {
  x <- dec(task$x)
  sizes <- lapply(seq_len(task$max_n), function(n) {
    as.integer(unique(round(quantile(c(1:n), probs = seq(0, 0.5, 0.1), type = 1,
                                     names = FALSE))))
  })
  q <- dec(task$q_x)
  probs <- dec(task$probs)
  list(kind = "numerics", round3 = f64(round(x, 3)), round1 = f64(round(x, 1)),
       sizes = sizes,
       quantile7 = f64(sapply(probs, function(p) stats::quantile(q, p, names = FALSE))),
       seq50 = f64(seq(-1.37, 2.91, length.out = 50)),
       seq250 = f64(seq(-123.4, 567.8, length.out = 250)))
}

results <- lapply(inp$tasks, function(task) {
  res <- tryCatch(
    switch(task$kind,
           geolift = geolift_task(task),
           market_selection = market_task(task),
           power = power_task(task),
           numerics = numerics_task(task),
           stop(paste("unknown task", task$kind))),
    error = function(e) list(kind = task$kind, error = conditionMessage(e)))
  res$name <- task$name
  res
})
session <- list(
  R = R.version.string,
  GeoLift = as.character(utils::packageVersion("GeoLift")),
  augsynth = as.character(utils::packageVersion("augsynth")),
  osqp = as.character(utils::packageVersion("osqp")),
  quadprog = as.character(utils::packageVersion("quadprog")),
  collate = Sys.getlocale("LC_COLLATE")
)
jsonlite::write_json(list(results = results, session = session), args[2],
                     auto_unbox = TRUE, digits = NA, null = "null", na = "null")
