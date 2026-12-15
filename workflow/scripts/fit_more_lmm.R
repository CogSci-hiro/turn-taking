#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(optparse)
  library(readr)
  library(dplyr)
  library(tibble)
  library(lme4)
})

script_file_arg <- commandArgs(trailingOnly = FALSE)[grep("^--file=", commandArgs(trailingOnly = FALSE))]
if (length(script_file_arg) == 0) {
  stop("Unable to determine fit_more_lmm.R path for sourcing preproc.R", call. = FALSE)
}
script_dir <- dirname(normalizePath(sub("^--file=", "", script_file_arg[[1]])))
source(file.path(script_dir, "preproc.R"))

# ================================================================================================
# Utilities
# ================================================================================================

get_cmp_value <- function(cmp_row, candidates, row_index = 2L, required = TRUE) {
  for (name in candidates) {
    if (name %in% colnames(cmp_row)) {
      return(cmp_row[[name]][row_index])
    }
  }
  if (!required) return(NA_real_)
  stop(
    paste0(
      "anova(base, full) is missing expected column(s): ",
      paste(candidates, collapse = ", "),
      ". Available columns: ",
      paste(colnames(cmp_row), collapse = ", ")
    ),
    call. = FALSE
  )
}

get_coef_stats <- function(mod, term) {
  sm <- summary(mod)
  coefs <- as.data.frame(sm$coefficients)
  coefs$term <- rownames(coefs)
  rownames(coefs) <- NULL

  row <- coefs[coefs$term == term, , drop = FALSE]
  if (nrow(row) != 1) {
    stop(paste0("Term not found in fixed effects: ", term), call. = FALSE)
  }

  beta_col <- if ("Estimate" %in% colnames(row)) "Estimate" else stop("Missing Estimate column", call. = FALSE)
  se_col <- if ("Std. Error" %in% colnames(row)) "Std. Error" else if ("Std._Error" %in% colnames(row)) "Std._Error" else stop("Missing Std. Error column", call. = FALSE)

  list(
    beta = as.numeric(row[[beta_col]][1]),
    se = as.numeric(row[[se_col]][1])
  )
}

fit_lrt_result <- function(data, test, formula_null, formula_full, added_term, ctrl) {
  null_mod <- lmer(formula_null, data = data, REML = FALSE, control = ctrl)
  full_mod <- lmer(formula_full, data = data, REML = FALSE, control = ctrl)

  cmp_row <- as.data.frame(anova(null_mod, full_mod))
  coef_stats <- get_coef_stats(full_mod, added_term)

  tibble(
    test = test,
    beta = coef_stats$beta,
    se = coef_stats$se,
    kh2 = as.numeric(get_cmp_value(cmp_row, c("Chisq"))),
    p = as.numeric(get_cmp_value(cmp_row, c("Pr(>Chisq)")))
  )
}

# ================================================================================================
# CLI
# ================================================================================================

option_list <- list(
  make_option(c("--in"), dest = "in_path", type = "character", help = "Input CSV (trial table)"),
  make_option(c("--out"), dest = "out_path", type = "character", help = "Output CSV path"),
  make_option(c("--zscore"), dest = "zscore", type = "logical", default = TRUE,
              help = "Z-score numeric variables (default: TRUE, legacy-like)"),
  make_option(c("--run_as_factor"), dest = "run_as_factor", type = "logical", default = FALSE,
              help = "Treat run as factor instead of z-scoring it (default: FALSE, legacy-like scaling)"),
  make_option(c("--optimizer"), dest = "optimizer", type = "character", default = "bobyqa",
              help = "lmer optimizer (default: bobyqa)"),
  make_option(c("--maxfun"), dest = "maxfun", type = "integer", default = 200000,
              help = "Optimizer maxfun (default: 200000)")
)

parser <- OptionParser(option_list = option_list)
opt <- parse_args(parser)

if (is.null(opt$in_path) || is.null(opt$out_path)) {
  print_help(parser)
  stop("Missing required arguments: --in and --out", call. = FALSE)
}

# ================================================================================================
# I/O + preprocessing
# ================================================================================================

df <- preprocess_lmm_input(
  opt$in_path,
  zscore = isTRUE(opt$zscore),
  run_as_factor = isTRUE(opt$run_as_factor)
)

# Current table conventions:
# - ERP feature: tw1_mean_posterior
# - alpha feature: tw1_alpha_posterior (power, not amplitude)
col_subject <- "subject"
col_duration <- "self_duration"
col_erp <- "tw1_mean_posterior"
col_alpha <- "tw1_alpha_posterior"
col_latency <- "latency"
col_other <- "other_duration"

required_cols <- c(col_subject, col_duration, col_erp, col_alpha, col_latency, col_other)
missing_cols <- setdiff(required_cols, colnames(df))
if (length(missing_cols) > 0) {
  stop(paste0("Input CSV missing required columns for focused LMM tests: ", paste(missing_cols, collapse = ", ")), call. = FALSE)
}

ctrl <- lmerControl(
  optimizer = opt$optimizer,
  optCtrl = list(maxfun = opt$maxfun)
)

# ================================================================================================
# Focused model comparisons
# ================================================================================================

results <- bind_rows(
  fit_lrt_result(
    data = df,
    test = "alpha_add_erp",
    formula_null = as.formula(paste0(col_alpha, " ~ ", col_latency, " + ", col_other, " + (1|", col_subject, ")")),
    formula_full = as.formula(paste0(col_alpha, " ~ ", col_erp, " + ", col_latency, " + ", col_other, " + (1|", col_subject, ")")),
    added_term = col_erp,
    ctrl = ctrl
  ),
  fit_lrt_result(
    data = df,
    test = "duration_add_alpha",
    formula_null = as.formula(paste0(col_duration, " ~ ", col_erp, " + ", col_latency, " + ", col_other, " + (1|", col_subject, ")")),
    formula_full = as.formula(paste0(col_duration, " ~ ", col_erp, " + ", col_alpha, " + ", col_latency, " + ", col_other, " + (1|", col_subject, ")")),
    added_term = col_alpha,
    ctrl = ctrl
  )
)

out_dir <- dirname(opt$out_path)
if (!dir.exists(out_dir)) {
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
}

readr::write_csv(results, opt$out_path)
