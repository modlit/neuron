// Every dendrite tip, 1 or 3 quick 1 nA x 1 ms jolts ~0.3 ms apart: does the cell body fire? Default 50% dendritic Na.
fn main() {
    for seed in [7u64, 11, 12345] {
        let base = neuron::random_cell(seed);
        let tips: Vec<usize> = (0..base.n).filter(|&i| base.kind[i] != neuron::SOMA && (0..base.n).all(|j| base.parent[j] != i as i32)).collect();
        for clicks in [1, 3] {
            let mut fails = vec![];
            for &t in &tips {
                let mut c = neuron::random_cell(seed);
                c.gna[1] = 60.0; c.gk[1] = 18.0;
                for _ in 0..clicks { c.stimulate(t, 1.0, 1.0); c.step(12); }
                let (mut vs, mut vt) = (f64::MIN, f64::MIN);
                for _ in 0..1200 { c.step(1); vs = vs.max(c.v[0]); vt = vt.max(c.v[t]); }
                if vs < 0.0 { fails.push(format!("{}#{} (kind {}, tip peak {:.0}, soma {:.0})", t, c.n, c.kind[t], vt, vs)); }
            }
            println!("seed {seed}, {clicks} click(s): {} of {} tips failed {:?}", fails.len(), tips.len(), &fails[..fails.len().min(4)]);
        }
    }
}
