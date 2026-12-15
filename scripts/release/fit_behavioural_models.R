#!/usr/bin/env Rscript
# Approved TURN v1 behavioural fits from Section 1 transition metadata.

require_check <- function(condition, message) {
  if (!isTRUE(condition)) stop(message, call. = FALSE)
}

sha256_file <- function(path) {
  digest::digest(file = path, algo = "sha256", serialize = FALSE)
}

event_id_hash <- function(ids) {
  bytes <- paste0(sort(ids, method = "radix"), "\n", collapse = "")
  digest::digest(enc2utf8(bytes), algo = "sha256", serialize = FALSE)
}

verify_input_binding <- function(paths, hashes, spec, source_receipt) {
  require_check(
    hashes$cohort_audit == spec$audited_inputs$cohort_audit_sha256,
    "The audited cohort table hash changed"
  )
  keys <- c("master_event_table", "run_manifest")
  if (is.null(source_receipt)) {
    for (key in keys) {
      require_check(
        hashes[[key]] == spec$audited_inputs[[paste0(key, "_sha256")]],
        paste("Input differs from the audited Section 1 file:", key)
      )
    }
    return(invisible(NULL))
  }
  receipt <- jsonlite::read_json(source_receipt)
  require_check(
    receipt$route == "sources" && receipt$stage == "preprocessing" && receipt$status == "passed",
    "Invalid same-build preprocessing receipt"
  )
  root <- dirname(dirname(dirname(normalizePath(source_receipt, mustWork = TRUE))))
  for (key in keys) {
    relative <- paste0("upstream/section1/manifests/", basename(paths[[key]]))
    declared <- Filter(function(product) product$path == relative, receipt$products)
    require_check(
      length(declared) == 1L && declared[[1L]]$sha256 == hashes[[key]] &&
        normalizePath(file.path(root, relative), mustWork = TRUE) == normalizePath(paths[[key]], mustWork = TRUE),
      paste("Input does not match the same-build Section 1 product:", key)
    )
  }
}

checked_log <- function(raw, saved, label) {
  positive <- is.finite(raw) & raw > 0
  computed <- rep(NA_real_, length(raw))
  computed[positive] <- log(raw[positive])
  require_check(identical(is.finite(saved), positive), paste("Saved log domain differs:", label))
  error <- max(abs(computed[positive] - saved[positive]))
  require_check(is.finite(error) && error <= 1e-10, paste("Saved log differs from log(seconds):", label))
  list(values = computed, max_abs_error = error)
}

cohort_summary <- function(events) {
  list(
    events = nrow(events),
    participants = length(unique(events$participant)),
    dyads = length(unique(events$dyad_id)),
    participant_runs = length(unique(events$participant_run)),
    event_ids_sha256 = event_id_hash(events$event_id),
    negative_latencies = sum(events$signed_latency < 0),
    self_durations_at_least_six_seconds = sum(events$self_duration >= 6)
  )
}

TERM_LABELS <- c(
  log_self_duration = "log(self_duration)",
  log_partner_duration = "log(partner_duration)",
  signed_latency = "signed_latency"
)

prepare_models <- function(events, runs, audit, spec) {
  require_check(!anyNA(events$event_id) && all(nzchar(events$event_id)) && !anyDuplicated(events$event_id),
                "Master event IDs must be present and unique")
  events$participant_run <- paste0(events$subject_id, "/run-", events$run)
  run_key <- paste0(runs$subject_id, "/run-", runs$run)
  run_index <- match(events$participant_run, run_key)
  require_check(
    !anyNA(run_key) && !anyDuplicated(run_key) && !anyNA(run_index) &&
      !anyNA(events$dyad_id) && all(events$dyad_id == runs$dyad_id[run_index]),
    "Master events do not join uniquely to the run manifest"
  )
  require_check(all(is.finite(events$self_onset_s)), "Event onsets are required for residual ordering")

  columns <- spec$columns
  events$self_duration <- events[[columns$log_self_duration$raw]]
  events$partner_duration <- events[[columns$log_partner_duration$raw]]
  events$signed_latency <- events[[columns$signed_latency$source]]
  events$participant <- events[[columns$participant]]
  self_log <- checked_log(events$self_duration, events[[columns$log_self_duration$source]], "self duration")
  partner_log <- checked_log(events$partner_duration, events[[columns$log_partner_duration$source]], "partner duration")
  events$log_self_duration <- self_log$values
  events$log_partner_duration <- partner_log$values

  chronology <- order(events$participant_run, events$self_onset_s, events$event_id, method = "radix")
  events$source_position <- integer(nrow(events))
  events$source_position[chronology] <- seq_len(nrow(events))
  cohort <- spec$cohort
  policy <- cohort$self_duration_cutoff$approved
  cutoff <- cohort$self_duration_cutoff$alternatives[[policy]]
  require_check(identical(policy, "ge_100_ms") && identical(cutoff$operator, ">=") && cutoff$seconds == 0.100,
                "The approved v1 cutoff is self duration >= 0.100 seconds")
  lower <- cohort$signed_latency_open_interval_seconds[[1L]]
  upper <- cohort$signed_latency_open_interval_seconds[[2L]]
  eligible <- which(
    runs$legacy_cohort_status[run_index] == cohort$legacy_cohort_status &
      events$eligibility_status == cohort$transition_status &
      is.finite(events$signed_latency) & events$signed_latency > lower & events$signed_latency < upper &
      is.finite(events$self_duration) & events$self_duration >= cutoff$seconds
  )
  base <- events[eligible, , drop = FALSE]
  require_check(!anyNA(base$participant) && all(nzchar(base$participant)), "Missing participant in the eligible cohort")
  reference <- audit[audit$stage == "model_eligible" & audit$policy == policy, ]
  require_check(nrow(reference) == 3L && setequal(reference$model, names(spec$models)),
                "The audit must contain one approved cohort for each model")
  prepared <- lapply(names(spec$models), function(model) {
    definition <- spec$models[[model]]
    expected_formula <- paste(
      TERM_LABELS[[definition$outcome]], "~", TERM_LABELS[[definition$predictor]], "+ (1 | participant)"
    )
    require_check(identical(definition$formula, expected_formula), paste("Formula and model terms differ:", model))
    complete <- is.finite(base[[definition$outcome]]) & is.finite(base[[definition$predictor]])
    selected <- base[complete, , drop = FALSE]
    reference_row <- reference[reference$model == model, ]
    summary <- cohort_summary(selected)
    count_columns <- c("events", "participants", "dyads", "participant_runs")
    require_check(
      identical(as.integer(unlist(summary[count_columns])), as.integer(unlist(reference_row[count_columns]))) &&
        identical(summary$event_ids_sha256, reference_row$event_ids_sha256),
      paste("Selected cohort counts or event IDs differ from the approved audit:", model)
    )
    summary$complete_case_exclusions <- sum(!complete)
    message(model, " verified before fitting: ", summary$events, " turns, ID SHA-256 ", summary$event_ids_sha256)
    list(events = selected, cohort = summary, definition = definition)
  })
  names(prepared) <- names(spec$models)
  list(models = prepared, saved_log_max_abs_error = c(self = self_log$max_abs_error, partner = partner_log$max_abs_error))
}

verified_coefficients <- function(fit, model, prepared) {
  selected <- prepared$events
  definition <- prepared$definition
  response <- TERM_LABELS[[definition$outcome]]
  predictor <- TERM_LABELS[[definition$predictor]]
  frame <- stats::model.frame(fit)
  require_check(
    lme4::isREML(fit) && stats::nobs(fit) == nrow(selected) &&
      identical(rownames(frame), selected$event_id) &&
      identical(names(frame), c(response, predictor, "participant")) &&
      identical(as.character(frame$participant), selected$participant) &&
      identical(as.numeric(frame[[response]]), selected[[definition$outcome]]) &&
      identical(as.numeric(frame[[predictor]]), selected[[definition$predictor]]) &&
      identical(lme4::getME(fit, "cnms"), list(participant = "(Intercept)")),
    paste("Saved fit frame or random effects differ from the verified model:", model)
  )
  values <- coef(summary(fit))
  estimate <- as.numeric(values[, "Estimate"])
  se <- as.numeric(values[, "Std. Error"])
  t <- as.numeric(values[, "t value"])
  require_check(
    identical(rownames(values), c("(Intercept)", predictor)) &&
      all(is.finite(c(estimate, se, t))) && all(se > 0) && identical(estimate / se, t),
    paste("Fixed-effect estimate, SE or t identity failed:", model)
  )
  data.frame(model = model, term = rownames(values), estimate = estimate, se = se, t = t,
             row.names = NULL, stringsAsFactors = FALSE)
}

residual_diagnostics <- function(fit, model, events) {
  residual <- as.numeric(stats::residuals(fit, type = "response"))
  fitted_value <- as.numeric(stats::fitted(fit))
  sigma <- stats::sigma(fit)
  quintile <- ceiling(5 * rank(fitted_value, ties.method = "first") / length(fitted_value))
  by_fitted_quintile <- vapply(split(residual, quintile), stats::sd, numeric(1L))
  chronology <- order(events$participant_run, events$self_onset_s, events$event_id, method = "radix")
  key <- events$participant_run[chronology]
  source_position <- events$source_position[chronology]
  earlier <- which(key[-length(key)] == key[-1L])
  adjacent <- earlier[source_position[earlier + 1L] == source_position[earlier] + 1L]
  ordered_residual <- residual[chronology]
  lag_correlation <- function(index) {
    stats::cor(ordered_residual[index], ordered_residual[index + 1L])
  }
  quantiles <- stats::quantile(residual, c(0, .25, .5, .75, 1), names = FALSE)
  data.frame(
    model = model,
    residual_mean = mean(residual),
    residual_sd = stats::sd(residual),
    residual_sigma = sigma,
    residual_min = quantiles[1L],
    residual_q25 = quantiles[2L],
    residual_median = quantiles[3L],
    residual_q75 = quantiles[4L],
    residual_max = quantiles[5L],
    residual_abs_gt_3_sigma = sum(abs(residual) > 3 * sigma),
    normal_qq_correlation = stats::cor(sort(residual), stats::qnorm(stats::ppoints(length(residual)))),
    residual_sd_fitted_q1 = by_fitted_quintile[[1L]],
    residual_sd_fitted_q2 = by_fitted_quintile[[2L]],
    residual_sd_fitted_q3 = by_fitted_quintile[[3L]],
    residual_sd_fitted_q4 = by_fitted_quintile[[4L]],
    residual_sd_fitted_q5 = by_fitted_quintile[[5L]],
    lag1_retained_pairs = length(earlier),
    lag1_retained_correlation = lag_correlation(earlier),
    lag1_source_adjacent_pairs = length(adjacent),
    lag1_source_adjacent_correlation = lag_correlation(adjacent)
  )
}

fit_model <- function(model, prepared, destination) {
  selected <- prepared$events
  model_data <- data.frame(
    self_duration = selected$self_duration,
    partner_duration = selected$partner_duration,
    signed_latency = selected$signed_latency,
    participant = factor(selected$participant),
    row.names = selected$event_id
  )
  formula <- stats::as.formula(prepared$definition$formula, env = baseenv())
  fit_warnings <- fit_messages <- character()
  fit <- withCallingHandlers(
    lme4::lmer(formula, data = model_data, REML = TRUE, na.action = stats::na.fail),
    warning = function(warning) {
      fit_warnings <<- c(fit_warnings, conditionMessage(warning))
      invokeRestart("muffleWarning")
    },
    message = function(message) {
      fit_messages <<- c(fit_messages, conditionMessage(message))
      invokeRestart("muffleMessage")
    }
  )
  saveRDS(fit, destination)
  saved <- readRDS(destination)
  coefficients <- verified_coefficients(saved, model, prepared)
  diagnostics <- residual_diagnostics(saved, model, selected)
  optimizer <- saved@optinfo
  status <- list(
    formula = prepared$definition$formula,
    cohort = prepared$cohort,
    model_frame_verified = TRUE,
    t_equals_estimate_over_se = TRUE,
    optimizer = optimizer$optimizer,
    optimizer_code = optimizer$conv$opt,
    lme4_convergence_code = optimizer$conv$lme4$code,
    converged = isTRUE(optimizer$conv$opt == 0) &&
      (is.null(optimizer$conv$lme4$code) || isTRUE(optimizer$conv$lme4$code == 0)),
    singular = lme4::isSingular(saved),
    convergence_messages = as.list(optimizer$conv$lme4$messages),
    messages = as.list(fit_messages),
    warnings = as.list(fit_warnings),
    participant_intercept_sd = as.numeric(attr(lme4::VarCorr(saved)$participant, "stddev"))
  )
  list(coefficients = coefficients, diagnostics = diagnostics, status = status)
}

write_full_precision_csv <- function(table, path) {
  encoded <- table
  encoded[] <- lapply(table, function(values) {
    if (is.double(values)) sprintf("%.17g", values) else as.character(values)
  })
  utils::write.csv(encoded, path, row.names = FALSE)
  # Verify the exported digits without rounding them through R's CSV number parser.
  saved <- utils::read.csv(path, colClasses = "character", na.strings = NULL)
  require_check(identical(as.list(saved), as.list(encoded)), "CSV round-trip changed the exported digits")
}

main <- function(args) {
  require_check(length(args) %in% c(6L, 7L), paste(
    "Usage: fit_behavioural_models.R MASTER RUNS SPEC COHORT_AUDIT PRIVATE_OUTPUT_DIR COEFFICIENTS_CSV",
    "[SOURCE_PREPROCESSING_RECEIPT]"
  ))
  packages <- c("lme4", "Matrix", "yaml", "jsonlite", "digest")
  for (package in packages) {
    require_check(requireNamespace(package, quietly = TRUE), paste("Required R package missing:", package))
  }
  source_receipt <- if (length(args) == 7L) args[[7L]] else NULL
  paths <- list(master_event_table = args[[1L]], run_manifest = args[[2L]],
                model_specification = args[[3L]], cohort_audit = args[[4L]])
  script_path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  hashes <- lapply(c(paths, list(recipe = script_path)), sha256_file)
  spec <- yaml::read_yaml(paths$model_specification)
  require_check(
    identical(spec$identity, "approved_v1_behavioural_models") &&
      identical(names(spec$models), c("M1", "M2", "M3")) &&
      identical(spec$fit[["function"]], "lme4::lmer") && identical(spec$fit$estimation, "REML") &&
      identical(spec$fit$random_intercept, "participant") &&
      identical(spec$transforms$standardisation, "none"),
    "Invalid approved v1 execution specification"
  )
  verify_input_binding(paths, hashes, spec, source_receipt)
  read_csv <- function(path) utils::read.csv(path, na.strings = c("", "NA"), stringsAsFactors = FALSE)
  inputs <- prepare_models(
    read_csv(paths$master_event_table), read_csv(paths$run_manifest), read_csv(paths$cohort_audit), spec
  )
  if (!is.null(source_receipt)) hashes$source_preprocessing_receipt <- sha256_file(source_receipt)

  output_dir <- args[[5L]]
  coefficient_path <- args[[6L]]
  Sys.umask("077")
  dir.create(output_dir, recursive = TRUE, showWarnings = FALSE, mode = "0700")
  Sys.chmod(output_dir, mode = "0700")
  dir.create(dirname(coefficient_path), recursive = TRUE, showWarnings = FALSE, mode = "0700")
  staging <- tempfile(".fit-", tmpdir = output_dir)
  dir.create(staging, mode = "0700")
  temporary_coefficients <- tempfile(".coefficients-", tmpdir = dirname(coefficient_path))
  on.exit(unlink(c(staging, temporary_coefficients), recursive = TRUE), add = TRUE)

  rds <- paste0(names(inputs$models), ".rds")
  fitted <- Map(
    function(model, input, filename) fit_model(model, input, file.path(staging, filename)),
    names(inputs$models), inputs$models, rds
  )
  names(fitted) <- names(inputs$models)
  coefficients <- do.call(rbind, unname(lapply(fitted, "[[", "coefficients")))
  diagnostics <- do.call(rbind, unname(lapply(fitted, "[[", "diagnostics")))
  write_full_precision_csv(coefficients, temporary_coefficients)
  write_full_precision_csv(diagnostics, file.path(staging, "residual_diagnostics.csv"))

  products <- c(rds, "residual_diagnostics.csv")
  output_hashes <- setNames(lapply(file.path(staging, products), sha256_file), products)
  output_hashes[["behavioural_mixed_effects.csv"]] <- sha256_file(temporary_coefficients)
  provenance <- list(
    identity = spec$identity,
    input_binding = if (is.null(source_receipt)) "audited_section1" else "same_build_section1",
    self_duration_cutoff = spec$cohort$self_duration_cutoff$alternatives[[spec$cohort$self_duration_cutoff$approved]],
    signed_latency_open_interval_seconds = spec$cohort$signed_latency_open_interval_seconds,
    input_sha256 = hashes,
    output_sha256 = output_hashes,
    saved_log_max_abs_error = as.list(inputs$saved_log_max_abs_error),
    environment = list(
      R = R.version.string,
      packages = as.list(setNames(vapply(packages, utils::packageDescription, character(1L), fields = "Version"), packages)),
      session = as.list(capture.output(utils::sessionInfo()))
    ),
    inference = list(function_name = "lme4::lmer", REML = TRUE, standardisation = "none", latency_unit = "second"),
    models = lapply(fitted, "[[", "status")
  )
  jsonlite::write_json(provenance, file.path(staging, "fit_provenance.json"), auto_unbox = TRUE, pretty = TRUE,
                       digits = NA, null = "null")
  require_check(all(file.rename(file.path(staging, products), file.path(output_dir, products))),
                "Could not publish verified fit files")
  require_check(file.rename(temporary_coefficients, coefficient_path), "Could not publish the coefficients")
  require_check(file.rename(file.path(staging, "fit_provenance.json"), file.path(output_dir, "fit_provenance.json")),
                "Could not publish the fit provenance")
}

main(commandArgs(trailingOnly = TRUE))
