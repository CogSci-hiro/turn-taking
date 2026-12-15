#!/usr/bin/env Rscript

# Persistent/batched lme4 worker. One R process reads a metadata table and a
# wide matrix of response vectors, then fits every manifest row with the same
# bounded optimizer policy. It never changes the scientific random structure.

suppressPackageStartupMessages({
  library(lme4)
  library(jsonlite)
})

parse_args <- function(values) {
  if (length(values) %% 2L != 0L) stop("arguments must be --key value pairs")
  result <- list()
  if (length(values) == 0L) return(result)
  for (index in seq(1L, length(values), by = 2L)) {
    result[[sub("^--", "", values[[index]])]] <- values[[index + 1L]]
  }
  result
}

empty_or <- function(value, replacement = "") {
  if (is.null(value) || length(value) == 0L) replacement else value
}

compact_json <- function(value) {
  as.character(jsonlite::toJSON(value, auto_unbox = TRUE, null = "null"))
}

formula_for <- function(model_kind, tested_term) {
  fixed_terms <- c(
    "latency", "log_self_duration", "log_other_duration", "run", "time_within_run"
  )
  if (identical(model_kind, "reduced")) fixed_terms <- setdiff(fixed_terms, tested_term)
  fixed_rhs <- paste(fixed_terms, collapse = " + ")
  random_rhs <- "(1 + latency + log_self_duration || subject_id) + (1 | dyad_id)"
  stats::as.formula(paste("signal ~", fixed_rhs, "+", random_rhs))
}

extract_status <- function(model, warning_messages) {
  lme4_messages <- model@optinfo$conv$lme4$messages
  if (is.null(lme4_messages)) lme4_messages <- character()
  numerical_messages <- lme4_messages[
    !grepl("boundary (singular)", lme4_messages, fixed = TRUE)
  ]
  numerical_warning_pattern <- paste(
    c(
      "failed to converge", "unable to evaluate", "degenerate",
      "not positive definite", "non-finite", "NaN"
    ),
    collapse = "|"
  )
  numerical_warnings <- warning_messages[
    grepl(numerical_warning_pattern, warning_messages, ignore.case = TRUE)
  ]
  numerical_messages <- unique(c(numerical_messages, numerical_warnings))
  optimizer_code <- model@optinfo$conv$opt
  if (is.null(optimizer_code) || length(optimizer_code) == 0L) optimizer_code <- NA_integer_
  optimizer_code <- suppressWarnings(as.integer(optimizer_code[[1]]))
  coefficient_table <- as.data.frame(summary(model)$coefficients)
  fixed_finite <- all(is.finite(coefficient_table$Estimate))
  se_finite_positive <- all(
    is.finite(coefficient_table$`Std. Error`) & coefficient_table$`Std. Error` > 0
  )
  log_likelihood <- as.numeric(stats::logLik(model))
  residual_variance <- stats::sigma(model)^2
  dropped_columns <- attr(lme4::getME(model, "X"), "col.dropped")
  rank_deficient <- !is.null(dropped_columns) && length(dropped_columns) > 0L
  optimizer_converged <- (
    isTRUE(optimizer_code == 0L) &&
      length(numerical_messages) == 0L
  )
  converged <- (
    optimizer_converged &&
      fixed_finite &&
      se_finite_positive &&
      is.finite(log_likelihood) &&
      is.finite(residual_variance) && residual_variance > 0 &&
      !rank_deficient
  )
  list(
    accepted = converged,
    converged = converged,
    optimizer_converged = optimizer_converged,
    numerical_failure = !converged,
    singular = lme4::isSingular(model, tol = 1e-4),
    optimizer_code = optimizer_code,
    lme4_messages = lme4_messages,
    numerical_messages = numerical_messages,
    warning_messages = unique(warning_messages),
    fixed_finite = fixed_finite,
    se_finite_positive = se_finite_positive,
    rank_deficient = rank_deficient,
    dropped_columns = if (is.null(dropped_columns)) integer() else dropped_columns,
    log_likelihood = log_likelihood,
    residual_variance = residual_variance
  )
}

clock_now <- function() {
  value <- proc.time()
  c(elapsed = unname(value[["elapsed"]]), cpu = unname(value[["user.self"]] + value[["sys.self"]]))
}

clock_delta <- function(start) clock_now() - start

phase_totals <- list(
  model_design = c(elapsed = 0, cpu = 0),
  optimisation_checks = c(elapsed = 0, cpu = 0),
  diagnostic_extraction = c(elapsed = 0, cpu = 0)
)

add_phase <- function(name, value) {
  phase_totals[[name]] <<- phase_totals[[name]] + value
}

make_control <- function(optimizer, maxfun) {
  optimizer_controls <- if (identical(optimizer, "nloptwrap")) {
    list(maxeval = maxfun)
  } else {
    list(maxfun = maxfun)
  }
  lme4::lmerControl(
    optimizer = optimizer,
    optCtrl = optimizer_controls,
    calc.derivs = TRUE,
    check.rankX = "message+drop"
  )
}

build_template <- function(formula, data, reml, control) {
  start <- clock_now()
  result <- lme4:::lFormula(formula, data = data, REML = reml, control = control)
  add_phase("model_design", clock_delta(start))
  result
}

fit_modular_once <- function(formula, data, reml, control, template = NULL) {
  lmod <- if (is.null(template)) {
    build_template(formula, data, reml, control)
  } else if (is.raw(template)) {
    restore_start <- clock_now()
    copied <- unserialize(template)
    copied$fr[[1L]] <- data$signal
    add_phase("model_design", clock_delta(restore_start))
    copied
  } else {
    copied <- template
    copied$fr[[1L]] <- data$signal
    copied
  }
  model_formula <- lmod$formula
  lmod$formula <- NULL
  construction_start <- clock_now()
  devfun <- do.call(
    lme4::mkLmerDevfun,
    c(lmod, list(start = NULL, verbose = 0L, control = control))
  )
  rho <- environment(devfun)
  nobs <- nrow(lmod$fr)
  npar <- length(rho$lower)
  add_phase("model_design", clock_delta(construction_start))
  optimisation_start <- clock_now()
  opt <- lme4::optimizeLmer(
    devfun,
    optimizer = control$optimizer,
    restart_edge = control$restart_edge,
    boundary.tol = control$boundary.tol,
    control = control$optCtrl,
    verbose = 0L,
    start = NULL,
    calc.derivs = TRUE,
    force.calc.derivs = TRUE,
    use.last.params = control$use.last.params
  )
  cc <- lme4:::checkConv(
    attr(opt, "derivs"), opt$par, ctrl = control$checkConv,
    lbound = rho$lower, ubound = rho$upper, nobs = nobs, ndim = npar
  )
  model_call <- call(
    "lmer", formula = model_formula, data = quote(data), REML = reml,
    control = control
  )
  model <- lme4::mkMerMod(
    rho, opt, lmod$reTrms, fr = lmod$fr, mc = model_call, lme4conv = cc
  )
  add_phase("optimisation_checks", clock_delta(optimisation_start))
  model
}

fit_with_policy <- function(formula, data, reml, optimizer_policy, engine, template = NULL) {
  attempts <- list()
  selected_model <- NULL
  selected_status <- NULL
  selected_index <- NA_integer_
  for (attempt_index in seq_len(nrow(optimizer_policy))) {
    optimizer <- optimizer_policy$optimizer[[attempt_index]]
    maxfun <- optimizer_policy$maxfun[[attempt_index]]
    warning_messages <- character()
    start <- proc.time()[["elapsed"]]
    fit_error <- NULL
    control <- make_control(optimizer, maxfun)
    model <- tryCatch(
      withCallingHandlers(
        suppressMessages(
          if (identical(engine, "lmer_current")) {
            lme4::lmer(formula, data = data, REML = reml, control = control)
          } else {
            fit_modular_once(formula, data, reml, control, template = template)
          }
        ),
        warning = function(warning) {
          warning_messages <<- c(warning_messages, conditionMessage(warning))
          invokeRestart("muffleWarning")
        }
      ),
      error = function(error) {
        fit_error <<- paste(class(error)[[1]], conditionMessage(error), sep = ": ")
        NULL
      }
    )
    elapsed <- proc.time()[["elapsed"]] - start
    if (is.null(model)) {
      attempt <- list(
        attempt = attempt_index,
        optimizer = optimizer,
        maxfun = maxfun,
        accepted = FALSE,
        converged = FALSE,
        optimizer_converged = FALSE,
        numerical_failure = TRUE,
        singular = NULL,
        rank_deficient = NULL,
        optimizer_code = NULL,
        warnings = unique(warning_messages),
        lme4_messages = character(),
        error = fit_error,
        elapsed_seconds = elapsed
      )
      attempts[[attempt_index]] <- attempt
      next
    }
    diagnostic_start <- clock_now()
    status <- extract_status(model, warning_messages)
    add_phase("diagnostic_extraction", clock_delta(diagnostic_start))
    attempt <- list(
      attempt = attempt_index,
      optimizer = optimizer,
      maxfun = maxfun,
      accepted = status$accepted,
      converged = status$converged,
      optimizer_converged = status$optimizer_converged,
      numerical_failure = status$numerical_failure,
      singular = status$singular,
      rank_deficient = status$rank_deficient,
      optimizer_code = status$optimizer_code,
      warnings = status$warning_messages,
      lme4_messages = status$lme4_messages,
      error = NULL,
      elapsed_seconds = elapsed
    )
    attempts[[attempt_index]] <- attempt
    selected_model <- model
    selected_status <- status
    selected_index <- attempt_index
    if (status$accepted) break
  }
  list(
    model = selected_model,
    status = selected_status,
    attempts = attempts,
    selected_index = selected_index
  )
}

args <- parse_args(commandArgs(trailingOnly = TRUE))
if (is.null(args$`request-dir`) || is.null(args$`output-dir`)) {
  stop("required arguments: --request-dir DIR --output-dir DIR")
}
request_dir <- args$`request-dir`
output_dir <- args$`output-dir`
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

input_start <- clock_now()
metadata <- read.csv(file.path(request_dir, "metadata.csv"), stringsAsFactors = FALSE)
responses <- read.csv(
  file.path(request_dir, "responses.csv.gz"), stringsAsFactors = FALSE, check.names = FALSE
)
manifest <- read.csv(file.path(request_dir, "manifest.csv"), stringsAsFactors = FALSE)
policy <- jsonlite::fromJSON(file.path(request_dir, "policy.json"))
optimizer_policy <- as.data.frame(policy$optimizers, stringsAsFactors = FALSE)
reml <- isTRUE(policy$reml)
engine <- if (is.null(policy$engine)) "lmer_current" else as.character(policy$engine)
if (!(engine %in% c(
  "lmer_current", "modular_uncached", "modular_cached", "modular_cached_pristine"
))) {
  stop(paste("unsupported lme4 engine", engine))
}
input_timing <- clock_delta(input_start)

required_metadata <- c(
  "row_id", "latency", "log_self_duration", "log_other_duration", "run",
  "time_within_run", "subject_id", "dyad_id"
)
missing_metadata <- setdiff(required_metadata, names(metadata))
if (length(missing_metadata) > 0L) {
  stop(paste("metadata missing:", paste(missing_metadata, collapse = ", ")))
}
if (!is.numeric(metadata$run)) stop("run must be numeric")
if (!identical(metadata$row_id, responses$row_id)) stop("response row order does not match metadata")
if (anyDuplicated(metadata$row_id)) stop("row_id must be unique")
if (any(table(metadata$subject_id, metadata$dyad_id) > 0) &&
    any(rowSums(table(metadata$subject_id, metadata$dyad_id) > 0) != 1L)) {
  stop("participant IDs are not globally nested in exactly one dyad")
}
if (anyDuplicated(unique(metadata[c("subject_id", "dyad_id")])$subject_id)) {
  stop("participant IDs map to more than one dyad")
}

fixed_rows <- list()
variance_rows <- list()
diagnostic_rows <- list()
observation_rows <- list()
batch_start <- proc.time()[["elapsed"]]
batch_cpu_start <- sum(proc.time()[c("user.self", "sys.self")])
template_cache <- new.env(parent = emptyenv())
for (manifest_index in seq_len(nrow(manifest))) {
  item <- manifest[manifest_index, ]
  if (!(item$response_column %in% names(responses))) {
    stop(paste("missing response column", item$response_column))
  }
  data <- metadata
  data$signal <- responses[[item$response_column]]
  formula <- formula_for(item$model_kind, item$tested_term)
  template <- NULL
  if (engine %in% c("modular_cached", "modular_cached_pristine")) {
    template_key <- paste(deparse(formula), collapse = " ")
    if (!exists(template_key, envir = template_cache, inherits = FALSE)) {
      template_control <- make_control(
        optimizer_policy$optimizer[[1L]], optimizer_policy$maxfun[[1L]]
      )
      built_template <- build_template(formula, data, reml, template_control)
      cached_template <- if (identical(engine, "modular_cached_pristine")) {
        serialize(built_template, NULL, xdr = FALSE)
      } else {
        built_template
      }
      assign(template_key, cached_template, envir = template_cache)
    }
    template <- get(template_key, envir = template_cache, inherits = FALSE)
  }
  fitted <- fit_with_policy(
    formula, data, reml, optimizer_policy, engine = engine, template = template
  )
  attempts_json <- compact_json(fitted$attempts)
  if (is.null(fitted$model)) {
    diagnostic_rows[[length(diagnostic_rows) + 1L]] <- data.frame(
      fit_id = item$fit_id,
      tested_term = item$tested_term,
      model_kind = item$model_kind,
      formula = paste(deparse(formula), collapse = " "),
      n_obs = nrow(data),
      converged = FALSE,
      optimizer_converged = FALSE,
      numerical_failure = TRUE,
      singular = NA,
      rank_deficient = NA,
      fixed_finite = NA,
      se_finite_positive = NA,
      optimizer = NA,
      selected_attempt = NA,
      optimizer_code = NA,
      log_likelihood = NA,
      residual_variance = NA,
      retry_history_json = attempts_json,
      error_message = paste(vapply(fitted$attempts, function(x) empty_or(x$error), ""), collapse = " | "),
      stringsAsFactors = FALSE
    )
    next
  }
  model <- fitted$model
  status <- fitted$status
  coefficient_table <- as.data.frame(summary(model)$coefficients)
  coefficient_table$term <- rownames(coefficient_table)
  rownames(coefficient_table) <- NULL
  fixed_rows[[length(fixed_rows) + 1L]] <- data.frame(
    fit_id = item$fit_id,
    term = coefficient_table$term,
    estimate = coefficient_table$Estimate,
    std_error = coefficient_table$`Std. Error`,
    t_value = coefficient_table$`t value`,
    stringsAsFactors = FALSE
  )
  variance_table <- as.data.frame(lme4::VarCorr(model))
  component <- ifelse(
    variance_table$grp == "Residual",
    "residual",
    ifelse(
      grepl("^dyad_id", variance_table$grp),
      "dyad_intercept",
      ifelse(
        variance_table$var1 == "(Intercept)",
        "subject__1",
        paste0("subject__", variance_table$var1)
      )
    )
  )
  variance_rows[[length(variance_rows) + 1L]] <- data.frame(
    fit_id = item$fit_id,
    component = component,
    group = variance_table$grp,
    variable = ifelse(is.na(variance_table$var1), "residual", variance_table$var1),
    variance = variance_table$vcov,
    std_deviation = variance_table$sdcor,
    stringsAsFactors = FALSE
  )
  selected_attempt <- fitted$attempts[[fitted$selected_index]]
  diagnostic_rows[[length(diagnostic_rows) + 1L]] <- data.frame(
    fit_id = item$fit_id,
    tested_term = item$tested_term,
    model_kind = item$model_kind,
    formula = paste(deparse(formula), collapse = " "),
    n_obs = stats::nobs(model),
    converged = status$converged,
    optimizer_converged = status$optimizer_converged,
    numerical_failure = status$numerical_failure,
    singular = status$singular,
    rank_deficient = status$rank_deficient,
    fixed_finite = status$fixed_finite,
    se_finite_positive = status$se_finite_positive,
    optimizer = selected_attempt$optimizer,
    selected_attempt = fitted$selected_index,
    optimizer_code = status$optimizer_code,
    log_likelihood = status$log_likelihood,
    residual_variance = status$residual_variance,
    retry_history_json = attempts_json,
    error_message = paste(status$numerical_messages, collapse = " | "),
    stringsAsFactors = FALSE
  )
  if (isTRUE(as.logical(item$store_observations)) && status$accepted) {
    observation_rows[[length(observation_rows) + 1L]] <- data.frame(
      fit_id = item$fit_id,
      row_id = metadata$row_id,
      fitted_value = stats::fitted(model),
      residual = stats::residuals(model),
      stringsAsFactors = FALSE
    )
  }
}
batch_elapsed <- proc.time()[["elapsed"]] - batch_start
batch_cpu <- sum(proc.time()[c("user.self", "sys.self")]) - batch_cpu_start

bind_or_empty <- function(rows, columns) {
  if (length(rows) == 0L) {
    result <- as.data.frame(setNames(replicate(length(columns), logical(0), simplify = FALSE), columns))
    return(result)
  }
  do.call(rbind, rows)
}

fixed <- bind_or_empty(fixed_rows, c("fit_id", "term", "estimate", "std_error", "t_value"))
variance <- bind_or_empty(
  variance_rows,
  c("fit_id", "component", "group", "variable", "variance", "std_deviation")
)
diagnostics <- do.call(rbind, diagnostic_rows)
observations <- bind_or_empty(
  observation_rows,
  c("fit_id", "row_id", "fitted_value", "residual")
)
output_start <- clock_now()
write.csv(fixed, file.path(output_dir, "fixed_effects.csv"), row.names = FALSE)
write.csv(variance, file.path(output_dir, "variance_components.csv"), row.names = FALSE)
write.csv(diagnostics, file.path(output_dir, "diagnostics.csv"), row.names = FALSE)
connection <- gzfile(file.path(output_dir, "observation_arrays.csv.gz"), open = "wt")
write.csv(observations, connection, row.names = FALSE)
close(connection)
output_timing <- clock_delta(output_start)
writeLines(
  jsonlite::toJSON(
    list(
      backend = "lme4_batch_v2_profiled",
      engine = engine,
      lme4_version = as.character(packageVersion("lme4")),
      reml = reml,
      n_fits = nrow(manifest),
      n_accepted = sum(!diagnostics$numerical_failure),
      n_numerical_failures = sum(diagnostics$numerical_failure),
      n_singular = sum(diagnostics$singular, na.rm = TRUE),
      batch_wall_seconds = batch_elapsed,
      batch_cpu_seconds = batch_cpu,
      phase_timings = list(
        input_read = as.list(input_timing),
        model_design = as.list(phase_totals$model_design),
        optimisation_derivatives_convergence = as.list(phase_totals$optimisation_checks),
        diagnostic_extraction = as.list(phase_totals$diagnostic_extraction),
        output_write = as.list(output_timing)
      ),
      optimizer_policy = optimizer_policy,
      fixed_contrasts = "all predictors numeric; intercept plus raw supplied columns",
      random_structure = paste(
        "(1 + latency + log_self_duration || subject_id) + (1 | dyad_id)"
      )
    ),
    auto_unbox = TRUE,
    pretty = TRUE,
    null = "null"
  ),
  file.path(output_dir, "summary.json")
)
