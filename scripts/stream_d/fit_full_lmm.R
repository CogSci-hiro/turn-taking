#!/usr/bin/env Rscript

# Direct lme4 reference interface for one channel/time node.  It is intentionally
# standalone: no shared workflow or CLI entrypoint is modified by Stream D.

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

write_json <- function(value, path) {
  writeLines(jsonlite::toJSON(value, auto_unbox = TRUE, pretty = TRUE, null = "null"), path)
}

args <- parse_args(commandArgs(trailingOnly = TRUE))
if (is.null(args$input) || is.null(args$output)) {
  stop("required arguments: --input CSV --output DIR [--tested-term TERM] [--reduced true|false]")
}
tested_term <- if (is.null(args$`tested-term`)) "latency" else args$`tested-term`
reduced <- !is.null(args$reduced) && tolower(args$reduced) %in% c("true", "1", "yes")
if (!(tested_term %in% c("latency", "log_self_duration"))) {
  stop("--tested-term must be latency or log_self_duration")
}

output_dir <- args$output
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
data <- read.csv(args$input, stringsAsFactors = FALSE)
required <- c(
  "signal", "latency", "log_self_duration", "log_other_duration", "run",
  "time_within_run", "subject_id", "dyad_id"
)
missing <- setdiff(required, names(data))
if (length(missing) > 0L) stop(paste("missing columns:", paste(missing, collapse = ", ")))
if (!is.numeric(data$run)) stop("run must be numeric")

fixed_terms <- c(
  "latency", "log_self_duration", "log_other_duration", "run", "time_within_run"
)
if (reduced) fixed_terms <- setdiff(fixed_terms, tested_term)
fixed_rhs <- paste(fixed_terms, collapse = " + ")
random_rhs <- "(1 + latency + log_self_duration || subject_id) + (1 | dyad_id)"
formula_text <- paste("signal ~", fixed_rhs, "+", random_rhs)
formula <- stats::as.formula(formula_text)
control <- lme4::lmerControl(
  optimizer = "bobyqa",
  optCtrl = list(maxfun = 200000),
  calc.derivs = TRUE
)

warning_messages <- character()
fit_error <- NULL
model <- tryCatch(
  withCallingHandlers(
    lme4::lmer(formula, data = data, REML = FALSE, control = control),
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

if (is.null(model)) {
  diagnostics <- list(
    formula = formula_text,
    reduced = reduced,
    tested_term = tested_term,
    converged = FALSE,
    numerical_failure = TRUE,
    singular = NULL,
    warnings = warning_messages,
    error = fit_error
  )
  write_json(diagnostics, file.path(output_dir, "diagnostics.json"))
  quit(status = 2L)
}

coefficient_table <- as.data.frame(summary(model)$coefficients)
coefficient_table$term <- rownames(coefficient_table)
rownames(coefficient_table) <- NULL
names(coefficient_table) <- gsub(" ", "_", names(coefficient_table), fixed = TRUE)
write.csv(coefficient_table, file.path(output_dir, "fixed_effects.csv"), row.names = FALSE)

variance_table <- as.data.frame(lme4::VarCorr(model))
write.csv(variance_table, file.path(output_dir, "variance_components.csv"), row.names = FALSE)
saveRDS(model, file.path(output_dir, "model.rds"))

messages <- model@optinfo$conv$lme4$messages
if (is.null(messages)) messages <- character()
numerical_messages <- messages[!grepl("boundary (singular)", messages, fixed = TRUE)]
optimizer_code <- model@optinfo$conv$opt
if (length(optimizer_code) == 0L) optimizer_code <- NA_integer_
gradient <- model@optinfo$derivs$gradient
max_abs_gradient <- if (is.null(gradient)) NA_real_ else max(abs(as.numeric(gradient)))
finite_coefficients <- all(is.finite(lme4::fixef(model))) && all(is.finite(coefficient_table$Std._Error))
converged <- length(numerical_messages) == 0L && isTRUE(optimizer_code[[1]] == 0L) && finite_coefficients
diagnostics <- list(
  formula = formula_text,
  reduced = reduced,
  tested_term = tested_term,
  n_obs = stats::nobs(model),
  converged = converged,
  numerical_failure = !converged,
  singular = lme4::isSingular(model, tol = 1e-4),
  optimizer = model@optinfo$optimizer,
  optimizer_code = optimizer_code[[1]],
  max_abs_gradient = max_abs_gradient,
  lme4_messages = messages,
  numerical_convergence_messages = numerical_messages,
  warnings = unique(warning_messages),
  error = NULL,
  reml = FALSE,
  participant_random_slope_retained_in_reduced_model = tested_term %in% c("latency", "log_self_duration")
)
write_json(diagnostics, file.path(output_dir, "diagnostics.json"))
