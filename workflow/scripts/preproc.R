scale_z <- function(x) {
  # scale() returns a matrix with attributes; coerce to plain numeric for safety.
  as.numeric(scale(x))
}

preprocess_lmm_input <- function(in_path, zscore = TRUE, run_as_factor = FALSE) {
  df <- readr::read_csv(in_path, show_col_types = FALSE)

  required_cols <- c(
    "subject", "run",
    "self_duration", "other_duration", "latency", "abs_diff",
    "baseline_mean_anterior", "baseline_mean_posterior",
    "tw1_mean_anterior", "tw1_mean_posterior", "tw2_mean_anterior", "tw2_mean_posterior",
    "tw1_alpha_anterior", "tw1_alpha_posterior", "tw2_alpha_anterior", "tw2_alpha_posterior",
    "tw1_beta_anterior", "tw1_beta_posterior", "tw2_beta_anterior", "tw2_beta_posterior"
  )

  missing <- setdiff(required_cols, colnames(df))
  if (length(missing) > 0) {
    stop(paste0("Input CSV missing required columns: ", paste(missing, collapse = ", ")), call. = FALSE)
  }

  # Ensure subject is a factor with stable ordering
  df <- df %>%
    mutate(
      subject = factor(subject, levels = sort(unique(subject)))
    )

  # run: legacy scaled it; we keep default legacy-like behavior (numeric -> zscore)
  if (isTRUE(run_as_factor)) {
    df <- df %>% mutate(run = factor(run))
  } else {
    df <- df %>% mutate(run = as.numeric(run))
  }

  # Z-scoring (legacy-like)
  if (isTRUE(zscore)) {
    # Only scale numeric columns; never touch factors/characters.
    # NOTE: timestamp is currently present but not used in models; scaling it would be harmless but confusing.
    numeric_cols <- df %>%
      select(where(is.numeric)) %>%
      colnames()

    numeric_cols <- setdiff(numeric_cols, "timestamp")

    df <- df %>%
      mutate(across(all_of(numeric_cols), scale_z))
  }

  df
}
