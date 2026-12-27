use heat_spectral::{fiedler, DiffusionSimulator, Graph};
fn main() -> Result<(), heat_spectral::HeatError> {
    let mut g = Graph::new(3)?;
    g.add_edge(0, 1, 1.0)?;
    g.add_edge(1, 2, 1.0)?;
    let (lambda2, _) = fiedler(&g)?;
    let run = DiffusionSimulator::new(g, 0.1, 100).run(&[3.0, 0.0, 0.0])?;
    let eq = run.equilibrium_time.unwrap_or(-1.0);
    let checksum = ((lambda2 * 1e9).round() as i64) + ((eq * 1e9).round() as i64);
    println!(
        "PROVING heat-spectral lambda2={:.9} equilibrium={:.9} checksum={}",
        lambda2, eq, checksum
    );
    assert!((lambda2 - 1.0).abs() < 1e-9);
    Ok(())
}
