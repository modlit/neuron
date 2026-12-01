fn main() {
    for seed in 1..4 {
        let mut c = neuron::random_cell(seed);
        c.stimulate(0, 2.0, 1.0);
        let t0 = std::time::Instant::now();
        c.step(4000);
        let k: Vec<usize> = (0..3).map(|k| c.kind.iter().filter(|&&x| x == k as u8).count()).collect();
        println!("seed {seed}: {} nodes (soma/dend/axon {:?}), {:.1} us/step", c.n, k, t0.elapsed().as_secs_f64() * 1e6 / 4000.0);
    }
}
