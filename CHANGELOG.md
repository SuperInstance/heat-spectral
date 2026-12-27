# Changelog

## 0.2.1

Hardening release: version 0.2.0->0.2.1; README install snippet added; README related-crates cross-links.

## 0.2.0

- `equilibrium_time` is `1 / lambda2` (it was `1 / mean degree`), and `None`
  for a disconnected graph. `conservation_ratio` is now `Option`.
- The Fiedler value comes from a converged Jacobi decomposition.
- The heat kernel is a correct Chebyshev sum, and refuses an order that is too small.
- Unstable `dt`, non-finite input, bad weights, self-loops and oversized graphs
  are errors. A loaded graph is checked.
- `Graph::new` returns `Result`; `degree` and `neighbors` return `Option`.
- `remove_edge` removes every parallel edge; an isolated node has a zero row in
  the normalised Laplacian.
