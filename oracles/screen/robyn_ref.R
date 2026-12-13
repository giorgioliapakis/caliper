# Reference driver for the screening oracles (engine/screen). Runs Robyn
# 3.12.1 unmodified, on Modal only (adapters/modal_apps/robyn_reference_app.py).
#
#   Rscript robyn_ref.R in.json out.json
#
# Numbers cross as base64 little-endian float64 so nothing is lost in text.
# Robyn's internal stages are observed with trace() (exit hooks that copy what
# a function received and returned); nothing in Robyn is changed, except in
# the "tight" pass, where Robyn's glmnet import is wrapped to converge fully
# (control thresh 1e-22). That pass measures how far glmnet's default
# convergence (thresh 1e-7) is from the exact ridge solution.

suppressPackageStartupMessages({
  library(Robyn)
  library(jsonlite)
  library(dplyr)
  library(glmnet)
})

args <- commandArgs(TRUE)
inp <- fromJSON(args[1], simplifyVector = FALSE)

b64 <- function(x) base64_enc(writeBin(as.double(unlist(x)), raw(), size = 8, endian = "little"))
unb64 <- function(s) {
  r <- base64_dec(s)
  readBin(r, "double", n = length(r) / 8, size = 8, endian = "little")
}
num_cols <- function(df) {
  df <- as.data.frame(df)
  out <- list()
  for (nm in names(df)) {
    v <- df[[nm]]
    if (inherits(v, "Date")) {
      out[[nm]] <- list(type = "date", values = as.character(v))
    } else if (is.numeric(v) || is.logical(v)) {
      out[[nm]] <- list(type = "f64", b64 = b64(as.double(v)))
    } else {
      out[[nm]] <- list(type = "str", values = as.character(v))
    }
  }
  out
}
as_frame <- function(cols) {
  df <- list()
  for (nm in names(cols)) {
    c <- cols[[nm]]
    if (c$type == "date") {
      df[[nm]] <- as.Date(unlist(c$values))
    } else if (c$type == "str") {
      df[[nm]] <- unlist(c$values)
    } else {
      df[[nm]] <- unb64(c$b64)
    }
  }
  as_tibble(as.data.frame(df, stringsAsFactors = FALSE, check.names = FALSE))
}
nul <- function(x) if (is.null(x) || length(x) == 0) NULL else unlist(x)

versions <- function() {
  pk <- c("Robyn", "glmnet", "prophet", "dplyr", "reticulate", "lares", "rstan")
  v <- lapply(pk, function(p) as.character(packageVersion(p)))
  names(v) <- pk
  v$R <- R.version.string
  ng <- tryCatch(reticulate::import("nevergrad")$`__version__`, error = function(e) NA)
  v$nevergrad <- ng
  v$numpy <- tryCatch(reticulate::import("numpy")$`__version__`, error = function(e) NA)
  v
}

make_inputs <- function(cfg) {
  dt <- if (identical(cfg$data, "dt_simulated_weekly")) Robyn::dt_simulated_weekly else as_frame(cfg$data)
  hyp <- lapply(cfg$hyperparameters, unlist)
  calib <- NULL
  if (!is.null(cfg$calibration)) {
    calib <- as.data.frame(as_frame(cfg$calibration))
    calib$liftStartDate <- as.Date(calib$liftStartDate)
    calib$liftEndDate <- as.Date(calib$liftEndDate)
  }
  holidays <- if (isTRUE(cfg$use_robyn_holidays)) Robyn::dt_prophet_holidays else NULL
  robyn_inputs(
    dt_input = dt,
    dt_holidays = holidays,
    date_var = cfg$date_var,
    dep_var = cfg$dep_var,
    dep_var_type = cfg$dep_var_type,
    prophet_vars = nul(cfg$prophet_vars),
    prophet_country = nul(cfg$prophet_country),
    prophet_signs = nul(cfg$prophet_signs),
    context_vars = nul(cfg$context_vars),
    context_signs = nul(cfg$context_signs),
    paid_media_spends = nul(cfg$paid_media_spends),
    paid_media_vars = nul(cfg$paid_media_vars),
    paid_media_signs = nul(cfg$paid_media_signs),
    organic_vars = nul(cfg$organic_vars),
    organic_signs = nul(cfg$organic_signs),
    window_start = cfg$window_start,
    window_end = cfg$window_end,
    adstock = cfg$adstock,
    hyperparameters = hyp,
    calibration_input = calib
  )
}

input_summary <- function(IC) {
  list(
    dt_input = num_cols(IC$dt_input),
    dt_mod = num_cols(IC$dt_mod),
    window_start_which = IC$rollingWindowStartWhich,
    window_end_which = IC$rollingWindowEndWhich,
    refresh_added_start = as.character(IC$refreshAddedStart),
    all_media = IC$all_media,
    paid_media_selected = IC$paid_media_selected,
    paid_media_spends = IC$paid_media_spends,
    organic_vars = nul(IC$organic_vars),
    context_vars = nul(IC$context_vars),
    prophet_vars = nul(IC$prophet_vars),
    prophet_signs = nul(IC$prophet_signs),
    context_signs = nul(IC$context_signs),
    paid_media_signs = nul(IC$paid_media_signs),
    organic_signs = nul(IC$organic_signs),
    day_interval = IC$dayInterval,
    dt_input_window_spend = num_cols(
      IC$dt_input[IC$rollingWindowStartWhich:IC$rollingWindowEndWhich, IC$paid_media_spends]
    ),
    calibration = if (is.null(IC$calibration_input)) NULL else num_cols(IC$calibration_input)
  )
}

# Capture each call to a Robyn internal: arguments on entry, value on exit.
.cap <- new.env()
capture <- function(fun, keep_args) {
  .cap[[fun]] <- list()
  trace(
    fun,
    tracer = bquote({
      ..a <- mget(.(keep_args), envir = environment(), ifnotfound = list(NULL))
      assign(".caliper_args", ..a, envir = get(".cap", envir = globalenv()))
    }),
    exit = bquote({
      e <- get(".cap", envir = globalenv())
      e[[.(fun)]][[length(e[[.(fun)]]) + 1]] <- list(args = e$.caliper_args, value = returnValue())
    }),
    where = asNamespace("Robyn"), print = FALSE
  )
}

tighten_glmnet <- function() {
  imp <- parent.env(asNamespace("Robyn"))
  orig <- glmnet::glmnet
  unlockBinding("glmnet", imp)
  assign("glmnet", function(...) orig(..., control = list(thresh = 1e-22, maxit = 1e8)), envir = imp)
  lockBinding("glmnet", imp)
}

run_fixed <- function(IC, hset, cfg, lambda_max) {
  if (!is.null(hset$lambda_hp)) {
    # Robyn's scaling (robyn_mmm): lambda_min + (lambda_max - lambda_min) * lambda_hp
    lambda_min <- lambda_max * 1e-4
    hset$lambda <- lambda_min + (lambda_max - lambda_min) * hset$lambda_hp
    hset$lambda_hp <- NULL
  }
  hyp <- as.data.frame(lapply(hset, function(v) unlist(v)))
  hc <- Robyn:::hyper_collector(IC,
    hyper_in = IC$hyperparameters, ts_validation = isTRUE(cfg$ts_validation),
    add_penalty_factor = FALSE, dt_hyper_fixed = hyp, cores = 1
  )
  for (f in c("run_transformations", "model_refit", "model_decomp", "lift_calibration")) .cap[[f]] <- list()
  out <- Robyn:::robyn_train(IC, hc,
    cores = 1, iterations = 1, trials = 1,
    intercept_sign = cfg$intercept_sign, intercept = isTRUE(cfg$intercept),
    nevergrad_algo = "TwoPointsDE", dt_hyper_fixed = hyp,
    ts_validation = isTRUE(cfg$ts_validation), add_penalty_factor = FALSE,
    objective_weights = NULL, rssd_zero_penalty = isTRUE(cfg$rssd_zero_penalty),
    refresh = FALSE, seed = 123L, quiet = TRUE
  )
  rc <- out$trial1$resultCollect
  tr <- .cap$run_transformations[[1]]$value
  rf <- .cap$model_refit[[1]]
  dc <- .cap$model_decomp[[1]]$value
  lc <- .cap$lift_calibration
  coefs <- rf$value$coefs
  list(
    transforms = list(
      dt_modSaturated = num_cols(tr$dt_modSaturated),
      immediate = num_cols(tr$dt_saturatedImmediate),
      carryover = num_cols(tr$dt_saturatedCarryover),
      inflexions = as.list(tr$inflexions),
      inflations = as.list(tr$inflations)
    ),
    refit = list(
      x_train = b64(rf$args$x_train), x_train_dim = dim(rf$args$x_train),
      x_names = colnames(rf$args$x_train),
      y_train = b64(rf$args$y_train),
      lambda = rf$args$lambda, hyper = lapply(hyp, function(v) v),
      lower = b64(rf$args$lower.limits), upper = b64(rf$args$upper.limits),
      coef_names = rownames(coefs), coefs = b64(coefs[, 1]),
      df_int = rf$value$df.int,
      y_pred = b64(rf$value$y_pred),
      nrmse_train = rf$value$nrmse_train, nrmse_val = rf$value$nrmse_val,
      nrmse_test = rf$value$nrmse_test, rsq_train = rf$value$rsq_train,
      rsq_val = rf$value$rsq_val, rsq_test = rf$value$rsq_test
    ),
    decomp_vec = num_cols(dc$xDecompVec),
    result = num_cols(rc$resultHypParam),
    agg = num_cols(rc$xDecompAgg),
    lift = if (length(lc) > 0 && !is.null(lc[[1]]$value)) num_cols(lc[[1]]$value) else NULL
  )
}

task_fixed <- function(inp) {
  cfg <- inp$config
  IC <- make_inputs(cfg)
  x <- select(IC$dt_mod, -ds, -dep_var)
  lambdas <- Robyn:::lambda_seq(x = x, y = IC$dt_mod$dep_var, seq_len = 100, lambda_min_ratio = 1e-4)
  capture("run_transformations", c("adstock"))
  capture("model_refit", c("x_train", "y_train", "lambda", "lower.limits", "upper.limits", "intercept"))
  capture("model_decomp", c("inputs"))
  capture("lift_calibration", c("calibration_input"))
  lmax <- max(lambdas) * 0.1
  stock <- lapply(inp$hyper_sets, run_fixed, IC = IC, cfg = cfg, lambda_max = lmax)
  tight <- NULL
  if (isTRUE(inp$tight)) {
    tighten_glmnet()
    tight <- lapply(inp$hyper_sets, run_fixed, IC = IC, cfg = cfg, lambda_max = lmax)
  }
  list(
    inputs = input_summary(IC),
    lambda_seq = b64(lambdas),
    lambda_max = max(lambdas) * 0.1,
    stock = stock,
    tight = tight
  )
}

task_transforms <- function(inp) {
  lapply(inp$cases, function(c) {
    x <- unb64(c$x)
    if (c$kind == "geometric") {
      r <- adstock_geometric(x, c$theta)
      list(x_decayed = b64(r$x_decayed), theta_vec_cum = b64(r$thetaVecCum), inflation = r$inflation_total)
    } else if (c$kind %in% c("weibull_cdf", "weibull_pdf")) {
      r <- adstock_weibull(x, c$shape, c$scale, type = substr(c$kind, 9, 11))
      list(
        x_decayed = b64(r$x_decayed), theta_vec_cum = b64(r$thetaVecCum),
        x_imme = b64(r$x_imme), inflation = r$inflation_total
      )
    } else if (c$kind == "hill") {
      m <- if (is.null(c$x_marginal)) NULL else unb64(c$x_marginal)
      r <- saturation_hill(x, c$alpha, c$gamma, x_marginal = m)
      list(x_saturated = b64(r$x_saturated), inflexion = r$inflexion)
    } else if (c$kind == "hill_range_quantile") {
      # Robyn <= 3.10's gammaTrans: the inflexion at the gamma quantile of a
      # 100-point grid over range(x), rounded to 4 decimals.
      g <- round(quantile(seq(range(x)[1], range(x)[2], length.out = 100), c$gamma), 4)
      list(x_saturated = b64(x**c$alpha / (x**c$alpha + g**c$alpha)), inflexion = unname(g))
    } else {
      stop("unknown transform ", c$kind)
    }
  })
}

task_glmnet <- function(inp) {
  lapply(inp$cases, function(c) {
    X <- matrix(unb64(c$x), nrow = c$n, ncol = c$p)
    y <- unb64(c$y)
    lo <- unb64(c$lower)
    hi <- unb64(c$upper)
    fit <- function(ctrl) {
      a <- list(X, y, family = "gaussian", alpha = 0, lambda = c$lambda,
        lower.limits = lo, upper.limits = hi, intercept = isTRUE(c$intercept))
      if (!is.null(ctrl)) a$control <- ctrl
      m <- do.call(glmnet, a)
      as.vector(coef(m))
    }
    list(default = b64(fit(NULL)), tight = b64(fit(list(thresh = 1e-22, maxit = 1e8))))
  })
}

task_search <- function(inp) {
  cfg <- inp$config
  IC <- make_inputs(cfg)
  t0 <- Sys.time()
  OM <- robyn_run(
    InputCollect = IC, iterations = inp$iterations, trials = inp$trials,
    cores = inp$cores, seed = as.integer(inp$seed), ts_validation = isTRUE(cfg$ts_validation),
    add_penalty_factor = FALSE, nevergrad_algo = inp$algo,
    intercept = isTRUE(cfg$intercept), intercept_sign = cfg$intercept_sign,
    # quiet = FALSE: with quiet = TRUE Robyn 3.12.1 closes a progress bar it
    # never opened ("object 'pb' not found").
    rssd_zero_penalty = isTRUE(cfg$rssd_zero_penalty), quiet = FALSE
  )
  run_s <- as.numeric(difftime(Sys.time(), t0, units = "secs"))
  t1 <- Sys.time()
  par <- robyn_outputs(IC, OM,
    pareto_fronts = "auto", calibration_constraint = 0.1, plot_folder = tempdir(),
    plot_pareto = FALSE, csv_out = NULL, clusters = isTRUE(inp$clusters), export = FALSE,
    quiet = TRUE
  )
  pareto_s <- as.numeric(difftime(Sys.time(), t1, units = "secs"))
  hp <- par$resultHypParam
  agg <- par$xDecompAgg %>%
    filter(!is.na(.data$robynPareto)) %>%
    select(any_of(c(
      "solID", "rn", "coef", "xDecompAgg", "xDecompPerc", "effect_share", "spend_share",
      "total_spend", "roi_total", "robynPareto", "cluster", "top_sol"
    )))
  list(
    inputs = list(all_media = IC$all_media, paid_media_selected = IC$paid_media_selected),
    run_seconds = run_s, pareto_seconds = pareto_s,
    elapsed_min_trials = lapply(OM[grepl("^trial[0-9]+$", names(OM))], function(t) t$resultCollect$elapsed.min),
    pareto_fronts = par$pareto_fronts,
    n_clusters = if (is.null(par$clusters)) NULL else par$clusters$n_clusters,
    cluster_models = if (is.null(par$clusters)) NULL else num_cols(par$clusters$models),
    result = num_cols(hp),
    agg = num_cols(agg)
  )
}

task_versions <- function(inp) versions()

res <- switch(inp$task,
  fixed = task_fixed(inp),
  transforms = task_transforms(inp),
  glmnet = task_glmnet(inp),
  search = task_search(inp),
  versions = task_versions(inp),
  stop("unknown task ", inp$task)
)
out <- list(versions = versions(), result = res)
writeLines(toJSON(out, auto_unbox = TRUE, null = "null", na = "null", digits = NA), args[2])
