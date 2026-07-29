#!/usr/bin/env Rscript
# -----------------------------------------------------------------------------
# MICE engine for the manuscript pipeline.
#
# This script receives:
#   1) an input table to impute,
#   2) a metadata table defining per-variable methods,
#   3) output path and MICE settings (m, maxit, seed),
# and returns a long-format imputed dataset (`.imp` stacks).
#
# It supports:
# - two-level specification (cluster = mergeid),
# - method overrides based on variable type,
# - quickpred-based predictor matrix initialization.
# -----------------------------------------------------------------------------

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) {
  stop("Usage: mice_impute.R <input_csv> <meta_csv> <output_csv> <m> <maxit> <seed> [log_path] [two_level]")
}

input_path <- args[1]
meta_path <- args[2]
output_path <- args[3]
m <- as.integer(args[4])
maxit <- as.integer(args[5])
seed <- as.integer(args[6])

log_path <- if (length(args) >= 7) args[7] else file.path(dirname(output_path), "mice_log.txt")
two_level <- TRUE
if (length(args) >= 8) {
  two_level <- as.logical(as.integer(args[8]))
}
log_con <- file(log_path, open = "a")
sink(log_con, split = TRUE)
sink(log_con, type = "message")
on.exit({
  sink(type = "message")
  sink()
  close(log_con)
}, add = TRUE)

cat(sprintf("MICE started: %s\n", format(Sys.time(), "%Y-%m-%d %H:%M:%S")))
cat(sprintf("Input: %s\n", input_path))
cat(sprintf("Meta: %s\n", meta_path))
cat(sprintf("Output: %s\n", output_path))
cat(sprintf("m=%d | maxit=%d | seed=%d\n", m, maxit, seed))
cat(sprintf("two_level=%s\n", ifelse(two_level, "TRUE", "FALSE")))

suppressPackageStartupMessages(library(mice))

df <- read.csv(input_path, stringsAsFactors = FALSE, check.names = FALSE)
meta <- read.csv(meta_path, stringsAsFactors = FALSE)
cat(sprintf("Loaded data: n=%d | p=%d\n", nrow(df), ncol(df)))
miss_rates <- sort(colMeans(is.na(df)), decreasing = TRUE)
cat("Top missing rates:\n")
print(head(miss_rates, 10))
if (two_level && !"mergeid" %in% names(df)) {
  stop("Missing mergeid column: required for 2-level MICE clustering.")
}

methods <- rep("", ncol(df))
names(methods) <- names(df)
# Fill method vector from metadata generated in Python.
for (i in seq_len(nrow(meta))) {
  name <- meta$name[i]
  method <- meta$method[i]
  if (name %in% names(methods)) {
    methods[name] <- method
  }
}

if (two_level) {
  # In the two-level setting, continuous methods are mapped to 2l.norm.
  continuous_method <- "2l.norm"
  methods[methods == "pmm"] <- continuous_method
  methods[methods == "norm"] <- "2l.norm"
} else {
  # For single-level imputations, map any 2-level methods back to standard mice methods.
  methods[methods == "2l.norm"] <- "norm"
  methods[methods == "2l.pmm"] <- "pmm"
  methods[methods == "2l.bin"] <- "logreg"
}
if ("mergeid" %in% names(methods)) {
  methods["mergeid"] <- ""
}
cat("Method counts (after overrides):\n")
print(table(methods[methods != ""]))

for (name in names(methods)) {
  # Coerce each variable to a type compatible with its imputation method.
  method <- methods[name]
  if (!name %in% names(df)) next

  if (method == "logreg") {
    df[[name]] <- as.factor(df[[name]])
  } else if (method == "2l.bin") {
    df[[name]] <- suppressWarnings(as.numeric(df[[name]]))
  } else if (method == "polr") {
    vals <- df[[name]]
    levels <- sort(unique(vals[!is.na(vals)]))
    df[[name]] <- ordered(vals, levels = levels)
  } else if (method == "polyreg") {
    df[[name]] <- as.factor(df[[name]])
  } else if (method != "") {
    df[[name]] <- suppressWarnings(as.numeric(df[[name]]))
  } else if (is.character(df[[name]])) {
    df[[name]] <- as.factor(df[[name]])
  }
}

cat("Building predictor matrix with quickpred...\n")
include_vars <- intersect(
  c("event_01", "duration_months", "age_w6", "ragender", "country_t0", "phase_t0"),
  names(df)
)
pred <- quickpred(df, mincor = 0.1, minpuc = 0.2, include = include_vars)
if ("mergeid" %in% colnames(pred)) {
  if (two_level) {
    pred[, "mergeid"] <- -2
    pred["mergeid", ] <- 0
  } else {
    pred[, "mergeid"] <- 0
    pred["mergeid", ] <- 0
  }
}
pred[pred > 0] <- 1
for (i in seq_len(nrow(meta))) {
  name <- meta$name[i]
  method <- meta$method[i]
  if (method == "" && name %in% rownames(pred)) {
    pred[name, ] <- 0
  }
}

set.seed(seed)
cat("Running mice...\n")
imp <- mice(
  df,
  m = m,
  maxit = maxit,
  method = methods,
  predictorMatrix = pred,
  printFlag = TRUE
)
cat("MICE completed.\n")
if (!is.null(imp$loggedEvents)) {
  cat("Logged events (tail):\n")
  print(tail(imp$loggedEvents, 10))
}

cat("Exporting long format...\n")
long <- complete(imp, action = "long", include = FALSE)
write.csv(long, output_path, row.names = FALSE, na = "")
cat(sprintf("Wrote output: %s\n", output_path))
cat(sprintf("MICE finished: %s\n", format(Sys.time(), "%Y-%m-%d %H:%M:%S")))
