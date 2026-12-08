args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
library(MSGARCH)
stopifnot(getRversion() == "4.6.2", packageVersion("MSGARCH") == "2.51")
fixture <- read.csv(args[1])
rows <- lapply(split(fixture, fixture$family), function(frame) {
  family <- frame$family[1]
  specification <- CreateSpec(
    variance.spec = list(model = "sGARCH"),
    distribution.spec = list(distribution = family)
  )
  state_volatility <- function(par) {
    if (family == "std") par <- c(par, 7)
    as.numeric(Volatility(specification, par = par, data = frame$return_pct))
  }
  data.frame(
    family = family,
    index = seq_len(nrow(frame)),
    low_variance = state_volatility(c(0.18, 0.06, 0.88))^2,
    high_variance = state_volatility(c(0.60, 0.28, 0.52))^2
  )
})
write.csv(do.call(rbind, rows), args[2], row.names = FALSE)
