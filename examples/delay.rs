fn main() {
    let base = neuron::random_cell(7);
    let tips: Vec<usize> = (0..base.n).filter(|&i| base.kind[i] == neuron::DEND && (0..base.n).all(|j| base.parent[j] != i as i32)).collect();
    let mut d = vec![];
    for &t in &tips {
        let mut c = neuron::random_cell(7); c.gna[1] = 60.0; c.gk[1] = 18.0;
        c.stimulate(t, 1.0, 1.0);
        for _ in 0..1200 { c.step(1); if c.v[0] > 0.0 { break; } }
        d.push(c.t);
    }
    d.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("tip -> cell body spike: min {:.1} median {:.1} max {:.1} ms", d[0], d[d.len()/2], d[d.len()-1]);
}
