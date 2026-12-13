# Reference outputs from facebookexperimental/siMMMulator (MIT) for the Caliper
# world generator's `simmmulator` preset.
#
#   R_LIBS_USER=~/Library/R/caliper-lib Rscript oracles/simmmulator/generate_fixtures.R
#
# Writes oracles/fixtures/simmmulator/{transforms,distribution}.json in the
# harness format {"reference": {name, version}, "inputs", "outputs"}.
#  - transforms:   step_5b (geometric adstock) and step_5c (diminishing returns)
#                  applied to fixed impression series. Deterministic.
#  - distribution: summary statistics of the full demo pipeline (steps 0-7)
#                  over many seeds, to compare with the preset in distribution.

suppressPackageStartupMessages({
  library(siMMMulator)
  library(jsonlite)
  library(dplyr)
})

args <- commandArgs(trailingOnly = TRUE)
n_seeds <- if (length(args) > 0) as.integer(args[1]) else 30L
out_dir <- file.path("oracles", "fixtures", "simmmulator")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
reference <- list(name = "siMMMulator", version = as.character(packageVersion("siMMMulator")))

quiet <- function(expr) {
  res <- NULL
  invisible(capture.output(res <- suppressWarnings(expr)))
  res
}

write_fixture <- function(case, inputs, outputs) {
  path <- file.path(out_dir, paste0(case, ".json"))
  write_json(list(reference = reference, inputs = inputs, outputs = outputs),
             path, auto_unbox = TRUE, digits = NA, pretty = TRUE)
  message("wrote ", path)
}

# ---- deterministic transforms -------------------------------------------------
set.seed(20261016)
n <- 200
chans <- c("a", "b", "c")
lambda <- c(0.1, 0.5, 0.8)
alpha <- c(1, 2, 3)
gamma <- c(0.1, 0.3, 0.6)
my_vars <- quiet(step_0_define_basic_parameters(
  years = 1, channels_impressions = chans, channels_clicks = c(),
  frequency_of_campaigns = 1, true_cvr = c(0.01, 0.01, 0.01),
  revenue_per_conv = 1, start_date = "2024/1/1"))
df <- data.frame(DATE = as.Date("2024-01-01") + 0:(n - 1))
x <- list()
for (i in seq_along(chans)) {
  v <- rlnorm(n, meanlog = 13, sdlog = 0.6)
  v[sample(n, 20)] <- 0  # flights off
  x[[chans[i]]] <- v
  df[[paste0("sum_n_", chans[i], "_imps_this_day")]] <- v
}
d5b <- quiet(step_5b_decay(my_variables = my_vars, df_ads_step5a_before_mmm = df,
                           true_lambda_decay = lambda))
adstocked <- list(); diminished <- list(); gamma_trans <- list()
for (i in seq_along(chans)) {
  col <- paste0("sum_n_", chans[i], "_imps_this_day_adstocked")
  adstocked[[chans[i]]] <- d5b[[col]]
  a <- d5b[[col]]
  gamma_trans[[chans[i]]] <- round(quantile(seq(range(a)[1], range(a)[2], length.out = 100), gamma[i]), 4)[[1]]
}
# siMMMulator 1.1.0's step_5c uses the whole alpha/gamma vectors inside each
# channel's curve (`x**alpha_saturation` recycles them across rows), so with
# different values per channel the curves mix. We call it once per channel with
# that channel's value repeated, which is the documented intent.
for (i in seq_along(chans)) {
  d5c <- quiet(step_5c_diminishing_returns(my_variables = my_vars, df_ads_step5b = d5b,
                                           alpha_saturation = rep(alpha[i], length(chans)),
                                           gamma_saturation = rep(gamma[i], length(chans))))
  col <- paste0("sum_n_", chans[i], "_imps_this_day_adstocked_adstocked_decay_diminishing")
  diminished[[chans[i]]] <- d5c[[col]]
}
write_fixture("transforms",
              list(channels = chans, x = x, lambda = lambda, alpha = alpha, gamma = gamma),
              list(adstocked = adstocked, diminished = diminished, gamma_trans = gamma_trans))

# ---- distribution of the demo pipeline -----------------------------------------
demo <- list(
  years = 1, channels_impressions = c("Facebook", "TV"), channels_clicks = c("Search"),
  frequency_of_campaigns = 1, true_cvr = c(0.001, 0.002, 0.003), revenue_per_conv = 1,
  start_date = "2017/1/1",
  base_p = 10000, trend_p = 0.5, temp_var = 2, temp_coef_mean = 100, temp_coef_sd = 500,
  error_std = 100,
  campaign_spend_mean = 329000, campaign_spend_std = 100000,
  max_min_proportion_on_each_channel = c(0.45, 0.55, 0.1, 0.15),
  true_cpm = c(2, 20, NA), true_cpc = c(NA, NA, 0.25),
  mean_noisy_cpm_cpc = c(1, 0.05, 0.01), std_noisy_cpm_cpc = c(0.01, 0.15, 0.01),
  mean_noisy_cvr = c(0, 0.0001, 0.0002), std_noisy_cvr = c(0.001, 0.002, 0.003),
  true_lambda_decay = c(0.1, 0.2, 0.3), alpha_saturation = c(2, 2, 2),
  gamma_saturation = c(0.1, 0.2, 0.3)
)

run_demo <- function(seed, p = demo) {
  set.seed(seed)
  v <- step_0_define_basic_parameters(years = p$years, channels_impressions = p$channels_impressions,
    channels_clicks = p$channels_clicks, frequency_of_campaigns = p$frequency_of_campaigns,
    true_cvr = p$true_cvr, revenue_per_conv = p$revenue_per_conv, start_date = p$start_date)
  base <- step_1_create_baseline(my_variables = v, base_p = p$base_p, trend_p = p$trend_p,
    temp_var = p$temp_var, temp_coef_mean = p$temp_coef_mean, temp_coef_sd = p$temp_coef_sd,
    error_std = p$error_std)
  s2 <- step_2_ads_spend(my_variables = v, campaign_spend_mean = p$campaign_spend_mean,
    campaign_spend_std = p$campaign_spend_std,
    max_min_proportion_on_each_channel = p$max_min_proportion_on_each_channel)
  s3 <- step_3_generate_media(my_variables = v, df_ads_step2 = s2, true_cpm = p$true_cpm,
    true_cpc = p$true_cpc, mean_noisy_cpm_cpc = p$mean_noisy_cpm_cpc,
    std_noisy_cpm_cpc = p$std_noisy_cpm_cpc)
  s4 <- step_4_generate_cvr(my_variables = v, df_ads_step3 = s3,
    mean_noisy_cvr = p$mean_noisy_cvr, std_noisy_cvr = p$std_noisy_cvr)
  s5a <- step_5a_pivot_to_mmm_format(my_variables = v, df_ads_step4 = s4)
  s5b <- step_5b_decay(my_variables = v, df_ads_step5a_before_mmm = s5a,
    true_lambda_decay = p$true_lambda_decay)
  # One call per channel (see above): alpha/gamma are scalars in practice.
  s5c <- s5b
  chans <- c(p$channels_impressions, p$channels_clicks)
  for (j in seq_along(chans)) {
    one <- step_5c_diminishing_returns(my_variables = v, df_ads_step5b = s5b,
      alpha_saturation = rep(p$alpha_saturation[j], length(chans)),
      gamma_saturation = rep(p$gamma_saturation[j], length(chans)))
    unit <- if (chans[j] %in% p$channels_impressions) "_imps" else "_clicks"
    col <- paste0("sum_n_", chans[j], unit, "_this_day_adstocked_adstocked_decay_diminishing")
    s5c[[col]] <- one[[col]]
  }
  s6 <- step_6_calculating_conversions(my_variables = v, df_ads_step5c = s5c)
  s7 <- as.data.frame(step_7_expanded_df(my_variables = v, df_ads_step6 = s6, df_baseline = base))
  stats <- list(
    baseline_mean = mean(s7$baseline_revenue), baseline_sd = sd(s7$baseline_revenue),
    revenue_mean = mean(s7$total_revenue), revenue_sd = sd(s7$total_revenue)
  )
  for (ch in chans) {
    sp <- s7[[paste0("spend_", ch)]]
    conv <- s7[[paste0("conv_", ch)]]
    k <- tolower(ch)
    stats[[paste0("spend_mean_", k)]] <- mean(sp)
    stats[[paste0("spend_sd_", k)]] <- sd(sp)
    stats[[paste0("roi_", k)]] <- (sum(conv) * p$revenue_per_conv - sum(sp)) / sum(sp)
    media <- if (ch %in% p$channels_impressions) s7[[paste0("impressions_", ch)]] else s7[[paste0("clicks_", ch)]]
    stats[[paste0(if (ch %in% p$channels_impressions) "impressions_mean_" else "clicks_mean_", k)]] <- mean(media)
  }
  # Delivery variance: realised daily CPM (impression channels) and CPC (click
  # channels), driven by std_noisy_cpm_cpc.
  for (ch in chans) {
    sp <- s7[[paste0("spend_", ch)]]
    k <- tolower(ch)
    if (ch %in% p$channels_impressions) {
      media <- s7[[paste0("impressions_", ch)]]
      ok <- media > 0
      stats[[paste0("cpm_sd_", k)]] <- sd(sp[ok] / media[ok] * 1000)
    } else {
      media <- s7[[paste0("clicks_", ch)]]
      ok <- media > 0
      stats[[paste0("cpc_sd_", k)]] <- sd(sp[ok] / media[ok])
    }
  }
  stats[["spend_corr_facebook_tv"]] <- cor(s7$spend_Facebook, s7$spend_TV)
  stats[["spend_corr_facebook_search"]] <- cor(s7$spend_Facebook, s7$spend_Search)
  stats
}

seeds <- seq_len(n_seeds)
t0 <- Sys.time()
per_seed <- lapply(seeds, function(s) quiet(run_demo(s)))
message("demo runs: ", format(Sys.time() - t0))
names_ <- names(per_seed[[1]])
stats <- lapply(setNames(names_, names_), function(k) sapply(per_seed, function(s) s[[k]]))
summary <- lapply(stats, function(v) list(mean = mean(v), sd = sd(v), n = length(v)))
demo_inputs <- demo
demo_inputs$true_cpm[is.na(demo_inputs$true_cpm)] <- -1
demo_inputs$true_cpc[is.na(demo_inputs$true_cpc)] <- -1
write_fixture("distribution",
              list(params = demo_inputs, na_marker = -1, seeds = seeds),
              list(per_seed = stats, summary = summary))

# ---- delivery variance at non-default std_noisy_cpm_cpc ----------------------------
noisy <- demo
noisy$std_noisy_cpm_cpc <- c(0.3, 3, 0.03)
per_seed <- lapply(seeds, function(s) quiet(run_demo(s, noisy)))
keys <- grep("^(cpm|cpc)_sd_|^impressions_mean_|^clicks_mean_", names(per_seed[[1]]), value = TRUE)
stats <- lapply(setNames(keys, keys), function(k) sapply(per_seed, function(s) s[[k]]))
summary <- lapply(stats, function(v) list(mean = mean(v), sd = sd(v), n = length(v)))
noisy_inputs <- noisy
noisy_inputs$true_cpm[is.na(noisy_inputs$true_cpm)] <- -1
noisy_inputs$true_cpc[is.na(noisy_inputs$true_cpc)] <- -1
write_fixture("delivery",
              list(params = noisy_inputs, na_marker = -1, seeds = seeds),
              list(per_seed = stats, summary = summary))
