# heat-spectral

Heat diffusion on weighted graphs: forward-Euler simulation, a Chebyshev heat
kernel filter, and the Fiedler value (lambda2).

```rust
use heat_spectral::{fiedler, DiffusionSimulator, Graph};

let mut g = Graph::new(3)?;
g.add_edge(0, 1, 1.0)?;
g.add_edge(1, 2, 1.0)?;

let (lambda2, _vector) = fiedler(&g)?;
assert!((lambda2 - 1.0).abs() < 1e-9);

let run = DiffusionSimulator::new(g, 0.1, 100).run(&[3.0, 0.0, 0.0])?;
assert!((run.equilibrium_time.unwrap() - 1.0).abs() < 1e-9); // 1 / lambda2
# Ok::<(), heat_spectral::HeatError>(())
```

Limits, all reported as errors: at most 1000 nodes (the matrices are dense),
weights finite and not negative, no self-loops, `dt` below `2 / lambda_max`,
and a Chebyshev order large enough for the `tau` you ask for (error about
1e-4 of the signal size at worst).

## Install

`cargo add heat-spectral`, or in `Cargo.toml`:

```toml
[dependencies]
heat-spectral = "0.2.1"
```

## Related crates

- [lau-harmonic-analysis](https://crates.io/crates/lau-harmonic-analysis) — Discrete signal processing: DFT/FFT, Fourier series, windows, Haar wavelet, periodograms, numerical Laplace and Z transforms
- [ergodic-transport](https://crates.io/crates/ergodic-transport) — Ergodic theory for Markov chains: stationary distributions, mixing time, Birkhoff bounds, Wasserstein drift and consumption control
- [conservation-sheaf-flow](https://crates.io/crates/conservation-sheaf-flow) — Vector diffusion on a graph with one restriction map per edge, with spectral gap and conservation checks

## Licence

MIT
