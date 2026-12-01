// Does a jolt at a dendrite tip reach the cell body? Peak soma voltage for 1, 2 and 3 quick jolts.
fn main() {
    for g in [0.0, 50.0, 100.0] {
        let mut line = format!("dendrite Na {g:>3}%:");
        for clicks in 1..=3 {
            let mut worst: f64 = f64::MAX; let mut best: f64 = f64::MIN; let mut fired = 0; let mut ntips = 0;
            let base = neuron::random_cell(7);
            let tips: Vec<usize> = (0..base.n).filter(|&i| base.kind[i] == neuron::DEND && (0..base.n).all(|j| base.parent[j] != i as i32)).collect();
            for &t in tips.iter().step_by(4) {
                let mut c = neuron::random_cell(7);
                c.gna[1] = 1.2 * g; c.gk[1] = 0.3 * c.gna[1];
                for k in 0..clicks { c.stimulate(t, 1.0, 1.0); let _ = k; c.step(20); } // clicks ~0.5 ms apart
                let mut vmax: f64 = f64::MIN;
                for _ in 0..800 { c.step(1); vmax = vmax.max(c.v[0]); }
                if vmax > 0.0 { fired += 1; }
                worst = worst.min(vmax); best = best.max(vmax); ntips += 1;
            }
            line += &format!("  {clicks} click(s): soma fired for {fired}/{ntips} tips (peak {worst:.0}..{best:.0} mV)");
        }
        println!("{line}");
    }
}
