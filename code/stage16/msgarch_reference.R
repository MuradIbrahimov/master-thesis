# Evaluate the published MSGARCH package at supplied parameters, without fitting.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
library(MSGARCH)
input <- read.csv(args[1])
rows <- lapply(split(input, input$family), function(fixture) {
  model <- fixture$family[1]
  par <- c(0.18, 0.06, 0.88, 0.60, 0.28, 0.52, 0.93, 0.18)
  if (model == "std") {
    par <- c(par[1:3], 7, par[4:6], 7, par[7:8])
  }
  spec <- CreateSpec(variance.spec = list(model = rep("sGARCH", 2)),
                     distribution.spec = list(distribution = rep(model, 2)))
  par <- setNames(par, spec$label)
  ll <- MSGARCH:::Kernel(spec, par, fixture$return_pct, do.prior = FALSE)
  state <- State(spec, par = par, data = fixture$return_pct)
  data.frame(family = model, index = seq_len(nrow(fixture)),
             ll = ll, p01 = TransMat(spec, par)[1, 2],
             p10 = TransMat(spec, par)[2, 1], predicted_high = state$PredProb[seq_len(nrow(fixture)), 1, 2],
             filtered_high = state$FiltProb[, 1, 2], package = as.character(packageVersion("MSGARCH")),
             r_version = as.character(getRversion()))
})
write.csv(do.call(rbind, rows), args[2], row.names = FALSE)
