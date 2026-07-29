#!/usr/bin/env Rscript
# -----------------------------------------------------------------------------
# Livingston-style communality helper.
#
# Input:
#   1) CSV path containing a stacked binary exposure matrix with a mandatory
#      `.imp` column, an optional `__weight` column, and one column per binary
#      exposure.
#   2) Output CSV path.
#
# For each imputation:
# - compute a tetrachoric correlation matrix on the binary exposures,
# - run PCA on that matrix,
# - retain components with eigenvalue > 1,
# - derive factor communalities as the sum of squared retained loadings.
#
# Output columns:
#   .imp, variable, communality
# -----------------------------------------------------------------------------

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: livingston_communality.R <input_csv> <output_csv>")
}

input_path <- args[1]
output_path <- args[2]

have_psych <- requireNamespace("psych", quietly = TRUE)
have_polycor <- requireNamespace("polycor", quietly = TRUE)

if (!have_psych && !have_polycor) {
  stop(
    "This script requires the R package 'psych' or 'polycor'. ",
    "Install them with: install.packages(c('psych', 'polycor'), repos='https://cloud.r-project.org')"
  )
}

df <- read.csv(input_path, stringsAsFactors = FALSE, check.names = FALSE)
if (!".imp" %in% names(df)) {
  stop("Input CSV must contain a '.imp' column.")
}

weight_col <- if ("__weight" %in% names(df)) "__weight" else NULL
exposure_cols <- setdiff(names(df), c(".imp", "__weight"))
if (length(exposure_cols) == 0) {
  stop("Input CSV must contain at least one exposure column in addition to '.imp'.")
}

compute_corr <- function(dat, w = NULL) {
  dat[] <- lapply(dat, function(x) as.numeric(x))
  keep <- rowSums(!is.na(dat)) > 0
  if (!is.null(w)) {
    w <- as.numeric(w)
    keep <- keep & is.finite(w) & (w > 0)
  }
  dat <- dat[keep, , drop = FALSE]
  if (!is.null(w)) {
    w <- w[keep]
  }
  if (nrow(dat) == 0) {
    stop("No informative rows available for communality computation.")
  }

  if (have_psych) {
    out <- psych::tetrachoric(dat, smooth = TRUE, weight = w)
    rho <- out$rho
  } else {
    if (!is.null(w)) {
      message("Weighted communality requested but psych is unavailable; falling back to unweighted polycor::hetcor.")
    }
    out <- polycor::hetcor(dat, ML = TRUE, std.err = FALSE, use = "complete.obs")
    rho <- out$correlations
  }

  rho <- as.matrix(rho)
  diag(rho) <- 1
  rho[!is.finite(rho)] <- 0
  rho <- (rho + t(rho)) / 2
  rho
}

results <- list()
imp_values <- sort(unique(df$.imp))

for (imp in imp_values) {
  block <- df[df$.imp == imp, exposure_cols, drop = FALSE]
  block_weights <- if (!is.null(weight_col)) df[df$.imp == imp, weight_col] else NULL
  if (ncol(block) == 0) {
    next
  }

  corr <- tryCatch(
    compute_corr(block, block_weights),
    error = function(e) {
      message(sprintf("Communality warning for imputation %s: %s", imp, e$message))
      diag(ncol(block))
    }
  )

  eig <- eigen(corr, symmetric = TRUE)
  keep <- which(eig$values > 1)

  if (length(keep) == 0) {
    communality <- rep(0, ncol(block))
    names(communality) <- colnames(block)
  } else {
    loadings <- eig$vectors[, keep, drop = FALSE] %*% diag(sqrt(eig$values[keep]), nrow = length(keep))
    communality <- rowSums(loadings^2)
    names(communality) <- colnames(block)
  }

  communality <- pmin(pmax(communality, 0), 1)

  results[[length(results) + 1]] <- data.frame(
    .imp = imp,
    variable = names(communality),
    communality = as.numeric(communality),
    stringsAsFactors = FALSE
  )
}

out <- do.call(rbind, results)
write.csv(out, output_path, row.names = FALSE, na = "")
