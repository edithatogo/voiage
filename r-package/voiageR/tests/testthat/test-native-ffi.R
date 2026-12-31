test_that("installed package calls its packaged Rust EVPI symbol", {
  cache <- get(".voiage_cache", envir = asNamespace("voiageR"))
  old_module <- cache$module
  on.exit(cache$module <- old_module, add = TRUE)
  cache$module <- NULL

  net_benefits <- matrix(
    c(
      0, 1,
      2, 0
    ),
    nrow = 2,
    byrow = TRUE
  )

  expect_equal(evpi(net_benefits), 0.5, tolerance = 1e-12)
})

test_that("installed package calls its packaged Rust ENBS symbol", {
  cache <- get(".voiage_cache", envir = asNamespace("voiageR"))
  old_module <- cache$module
  on.exit(cache$module <- old_module, add = TRUE)
  cache$module <- NULL

  expect_equal(enbs(12.5, 3.0), 9.5, tolerance = 1e-12)
  expect_equal(enbs(2.0, 3.0), -1.0, tolerance = 1e-12)
  expect_error(enbs(-1.0, -1.0))
})

test_that("native EVPI is stable to machine-scale perturbations and degeneracy", {
  net_benefits <- matrix(c(0, 1, 2, 0, 1, 3), nrow = 3, byrow = TRUE)
  perturbation <- matrix(
    rep(c(.Machine$double.eps, -.Machine$double.eps), 3),
    nrow = 3,
    byrow = TRUE
  )

  expect_equal(
    evpi(net_benefits + perturbation),
    evpi(net_benefits),
    tolerance = 1e-12
  )
  expect_equal(evpi(matrix(4, nrow = 3, ncol = 2)), 0, tolerance = 1e-12)
})

test_that("packaged EVPI preserves common offsets and repeated support exactly", {
  for (repeats in c(1L, 10L, 20L, 100L)) {
    for (offsets in list(c(0, 0), c(1e16, 1e16), c(-1e16, -1e16), c(1e16, -1e16))) {
      pair <- rbind(c(offsets[1], offsets[1] + 2), c(offsets[2] + 2, offsets[2]))
      values <- pair[rep(1:2, repeats), , drop = FALSE]
      expect_identical(evpi(values), 1)
    }
  }
})

test_that("packaged EVPI distinguishes intermediate and final range overflow", {
  limit <- .Machine$double.xmax
  finite <- rbind(c(limit, 0), c(0, limit), c(0, limit))
  expect_identical(evpi(finite), limit / 3)
  expect_identical(evpi(rbind(c(1e308, -1e308), c(-1e308, 1e308))), 1e308)
  expect_identical(evpi(rbind(c(limit, -limit), c(limit, -limit))), 0)
  unrepresentable <- matrix(-limit, nrow = 4, ncol = 4)
  diag(unrepresentable) <- limit
  expect_error(evpi(unrepresentable))
  for (invalid in c(NaN, Inf, -Inf)) {
    expect_error(evpi(rbind(c(invalid, 0), c(0, 1))))
  }
})
