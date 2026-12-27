use heat_spectral::*;

fn path(n: usize) -> Graph {
    let mut g = Graph::new(n).unwrap();
    for i in 1..n {
        g.add_edge(i - 1, i, 1.0).unwrap();
    }
    g
}

/// lambda2 of the n-node unit path, by the textbook formula.
fn path_lambda2(n: usize) -> f64 {
    2.0 - 2.0 * (std::f64::consts::PI / n as f64).cos()
}

#[test]
fn equilibrium_time_is_one_over_lambda2() {
    let mut u0 = vec![0.0; 50];
    u0[0] = 1.0;
    let r = DiffusionSimulator::new(path(50), 0.1, 1).run(&u0).unwrap();
    let t: f64 = r.equilibrium_time.into_iter().sum();
    assert!((t - 1.0 / path_lambda2(50)).abs() < 1e-6, "{t}");
}

#[test]
fn fiedler_value_is_converged() {
    let (l, _) = fiedler(&path(50)).unwrap();
    assert!((l - path_lambda2(50)).abs() < 1e-10, "{l}");
}

#[test]
fn unstable_dt_is_an_error() {
    let r = DiffusionSimulator::new(path(3), 1.0, 200).run(&[1.0, 0.0, 0.0]);
    assert!(r.is_err());
}

#[test]
fn too_small_an_order_is_an_error() {
    let mut x = vec![0.0; 20];
    x[0] = 1.0;
    assert!(HeatKernel::new(path(20), 50.0, 3)
        .unwrap()
        .apply(&x)
        .is_err());
}

#[test]
fn bad_weights_are_errors() {
    let mut g = path(3);
    assert!(g.add_edge(0, 1, f64::NAN).is_err());
    assert!(g.add_edge(0, 1, -1.0).is_err());
    assert!(g.add_edge(1, 1, 1.0).is_err());
}
