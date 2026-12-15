#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(lme4)
  library(jsonlite)
})

parse_args <- function(values) {
  result <- list()
  for (i in seq(1L, length(values), by = 2L)) {
    result[[sub("^--", "", values[[i]])]] <- values[[i + 1L]]
  }
  result
}

capture_fit <- function(formula, data, reml, optimizer, maxfun) {
  warnings <- character()
  error <- NULL
  control <- lmerControl(
    optimizer = optimizer,
    optCtrl = if (optimizer == "nloptwrap") list(maxeval = maxfun) else list(maxfun = maxfun),
    calc.derivs = TRUE,
    check.rankX = "message+drop"
  )
  started <- proc.time()[["elapsed"]]
  model <- tryCatch(
    withCallingHandlers(
      suppressMessages(lmer(formula, data = data, REML = reml, control = control)),
      warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ),
    error = function(e) {
      error <<- paste(class(e)[[1L]], conditionMessage(e), sep = ": ")
      NULL
    }
  )
  elapsed <- proc.time()[["elapsed"]] - started
  if (is.null(model)) {
    return(list(model = NULL, accepted = FALSE, singular = NA, rank_deficient = NA,
                optimizer_code = NA, messages = character(), warnings = unique(warnings),
                error = error, elapsed = elapsed))
  }
  messages <- model@optinfo$conv$lme4$messages
  if (is.null(messages)) messages <- character()
  numerical_messages <- messages[!grepl("boundary (singular)", messages, fixed = TRUE)]
  numerical_warning_pattern <- paste(
    c("failed to converge", "unable to evaluate", "degenerate", "not positive definite", "non-finite", "NaN"),
    collapse = "|"
  )
  numerical_warnings <- warnings[grepl(numerical_warning_pattern, warnings, ignore.case = TRUE)]
  optimizer_code <- model@optinfo$conv$opt
  if (is.null(optimizer_code) || length(optimizer_code) == 0L) optimizer_code <- NA_integer_
  optimizer_code <- suppressWarnings(as.integer(optimizer_code[[1L]]))
  coef_table <- as.data.frame(summary(model)$coefficients)
  dropped <- attr(getME(model, "X"), "col.dropped")
  rank_deficient <- !is.null(dropped) && length(dropped) > 0L
  finite <- all(is.finite(coef_table$Estimate)) &&
    all(is.finite(coef_table$`Std. Error`) & coef_table$`Std. Error` > 0)
  accepted <- isTRUE(optimizer_code == 0L) && length(numerical_messages) == 0L &&
    length(numerical_warnings) == 0L && finite && !rank_deficient &&
    is.finite(as.numeric(logLik(model))) && is.finite(sigma(model)) && sigma(model) > 0
  list(
    model = model,
    accepted = accepted,
    singular = isSingular(model, tol = 1e-4),
    rank_deficient = rank_deficient,
    optimizer_code = optimizer_code,
    messages = unique(messages),
    warnings = unique(warnings),
    error = error,
    elapsed = elapsed
  )
}

bind_rows <- function(rows, columns) {
  if (length(rows) == 0L) {
    return(as.data.frame(setNames(replicate(length(columns), logical(0), simplify = FALSE), columns)))
  }
  do.call(rbind, rows)
}

args <- parse_args(commandArgs(trailingOnly = TRUE))
request_dir <- args$`request-dir`
output_dir <- args$`output-dir`
if (is.null(request_dir) || is.null(output_dir)) stop("--request-dir and --output-dir are required")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

metadata <- read.csv(file.path(request_dir, "metadata.csv"), stringsAsFactors = FALSE, check.names = FALSE)
responses <- read.csv(file.path(request_dir, "responses.csv.gz"), stringsAsFactors = FALSE, check.names = FALSE)
manifest <- read.csv(file.path(request_dir, "manifest.csv"), stringsAsFactors = FALSE, check.names = FALSE)
policy <- fromJSON(file.path(request_dir, "policy.json"))

required <- c("row_id", "latency", "log_self_duration", "log_other_duration",
              "partner_speech_act", "partner_speech_fraction", "run", "time_within_run",
              "subject_id", "dyad_id")
if (length(setdiff(required, names(metadata))) > 0L) stop("metadata columns are incomplete")
if (!identical(metadata$row_id, responses$row_id)) stop("response order does not match metadata")
if (anyDuplicated(metadata$row_id)) stop("row_id is not unique")
metadata$partner_speech_act <- factor(
  metadata$partner_speech_act,
  levels = c("FPP", "SPP", "MISC/other", "Mixed", "Unknown/unresolved")
)
if (anyNA(metadata$partner_speech_act)) stop("unexpected partner_speech_act category")

formula <- signal ~ latency + log_self_duration + log_other_duration +
  partner_speech_act + partner_speech_fraction + run + time_within_run +
  (1 | dyad_id) + (1 + latency + log_self_duration || subject_id)

fixed_rows <- list()
variance_rows <- list()
diagnostic_rows <- list()
attempt_rows <- list()
batch_started <- proc.time()[["elapsed"]]
batch_cpu_started <- sum(proc.time()[c("user.self", "sys.self")])

for (i in seq_len(nrow(manifest))) {
  item <- manifest[i, ]
  data <- metadata
  data$signal <- responses[[item$response_column]]
  selected <- NULL
  selected_attempt <- NA_integer_
  for (j in seq_len(nrow(policy$optimizers))) {
    optimizer <- policy$optimizers$optimizer[[j]]
    maxfun <- policy$optimizers$maxfun[[j]]
    result <- capture_fit(formula, data, isTRUE(policy$reml), optimizer, maxfun)
    attempt_rows[[length(attempt_rows) + 1L]] <- data.frame(
      fit_id = item$fit_id, attempt = j, optimizer = optimizer, maxfun = maxfun,
      accepted = result$accepted, singular = result$singular,
      rank_deficient = result$rank_deficient, optimizer_code = result$optimizer_code,
      elapsed_seconds = result$elapsed,
      warning_messages = paste(result$warnings, collapse = " | "),
      convergence_messages = paste(result$messages, collapse = " | "),
      error_message = if (is.null(result$error)) "" else result$error,
      stringsAsFactors = FALSE
    )
    if (!is.null(result$model)) {
      selected <- result
      selected_attempt <- j
    }
    if (result$accepted) break
  }
  if (is.null(selected)) {
    diagnostic_rows[[length(diagnostic_rows) + 1L]] <- data.frame(
      fit_id = item$fit_id, converged = FALSE, numerical_failure = TRUE,
      singular = NA, rank_deficient = NA, optimizer = NA, selected_attempt = NA,
      optimizer_code = NA, n_obs = nrow(data), log_likelihood = NA, AIC = NA,
      BIC = NA, deviance = NA, residual_sd = NA, elapsed_seconds = NA,
      error_message = "all optimizer attempts failed to return a model",
      stringsAsFactors = FALSE
    )
    next
  }
  model <- selected$model
  coef_table <- as.data.frame(summary(model)$coefficients)
  coef_table$term <- rownames(coef_table)
  rownames(coef_table) <- NULL
  fixed_rows[[length(fixed_rows) + 1L]] <- data.frame(
    fit_id = item$fit_id, term = coef_table$term, estimate = coef_table$Estimate,
    std_error = coef_table$`Std. Error`, statistic = coef_table$`t value`,
    stringsAsFactors = FALSE
  )
  variance_table <- as.data.frame(VarCorr(model))
  component <- ifelse(
    variance_table$grp == "Residual", "residual",
    ifelse(grepl("^dyad_id", variance_table$grp), "dyad_intercept",
           ifelse(variance_table$var1 == "(Intercept)", "subject__1",
                  paste0("subject__", variance_table$var1)))
  )
  variance_rows[[length(variance_rows) + 1L]] <- data.frame(
    fit_id = item$fit_id, component = component, group = variance_table$grp,
    variable = ifelse(is.na(variance_table$var1), "residual", variance_table$var1),
    variance = variance_table$vcov, std_deviation = variance_table$sdcor,
    stringsAsFactors = FALSE
  )
  selected_optimizer <- policy$optimizers$optimizer[[selected_attempt]]
  diagnostic_rows[[length(diagnostic_rows) + 1L]] <- data.frame(
    fit_id = item$fit_id, converged = selected$accepted,
    numerical_failure = !selected$accepted, singular = selected$singular,
    rank_deficient = selected$rank_deficient, optimizer = selected_optimizer,
    selected_attempt = selected_attempt, optimizer_code = selected$optimizer_code,
    n_obs = nobs(model), log_likelihood = as.numeric(logLik(model)),
    AIC = AIC(model), BIC = BIC(model), deviance = deviance(model),
    residual_sd = sigma(model),
    elapsed_seconds = sum(vapply(
      attempt_rows[(length(attempt_rows) - selected_attempt + 1L):length(attempt_rows)],
      function(x) x$elapsed_seconds[[1L]], numeric(1L)
    )),
    error_message = paste(c(selected$messages, selected$warnings), collapse = " | "),
    stringsAsFactors = FALSE
  )
}

fixed <- bind_rows(fixed_rows, c("fit_id", "term", "estimate", "std_error", "statistic"))
variance <- bind_rows(variance_rows, c("fit_id", "component", "group", "variable", "variance", "std_deviation"))
diagnostics <- bind_rows(diagnostic_rows, c("fit_id", "converged", "numerical_failure"))
attempts <- bind_rows(attempt_rows, c("fit_id", "attempt", "optimizer"))
write.csv(fixed, file.path(output_dir, "fixed_effects.csv"), row.names = FALSE)
write.csv(variance, file.path(output_dir, "variance_components.csv"), row.names = FALSE)
write.csv(diagnostics, file.path(output_dir, "diagnostics.csv"), row.names = FALSE)
write.csv(attempts, file.path(output_dir, "attempts.csv"), row.names = FALSE)

elapsed <- proc.time()[["elapsed"]] - batch_started
cpu <- sum(proc.time()[c("user.self", "sys.self")]) - batch_cpu_started
writeLines(toJSON(list(
  backend = "persistent_lme4_full_lmm_v1", lme4_version = as.character(packageVersion("lme4")),
  formula = paste(deparse(formula), collapse = " "), reml = isTRUE(policy$reml),
  n_fits = nrow(manifest), n_accepted = sum(!diagnostics$numerical_failure),
  n_failures = sum(diagnostics$numerical_failure), n_singular = sum(diagnostics$singular, na.rm = TRUE),
  wall_seconds = elapsed, cpu_seconds = cpu, optimizer_policy = policy$optimizers
), auto_unbox = TRUE, pretty = TRUE, null = "null"), file.path(output_dir, "summary.json"))
