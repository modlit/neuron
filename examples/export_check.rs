// For the check against Jaxley (reference/vs_jaxley.py runs it). Writes the opening cell (seed 7)
// as SWC, then injects 1 nA for 1 ms at each listed node with passive dendrites, and prints the
// voltage at the stimulated node and at the cell body every 0.025 ms as JSON. With NEURON_SWC set,
// the cell is read from that SWC file instead (and written back out unchanged). With NEURON_ACTIVE
// set, the dendrites keep their default channels, and NEURON_AMP / NEURON_DUR (nA, ms) change the
// current; NEURON_PROBE names one more node whose voltage is printed as "probe".
//   cargo run --release --example export_check -- <out.swc> <node> [<node> ...]
fn cell() -> neuron::Cell {
    match std::env::var("NEURON_SWC") {
        Ok(f) => neuron::parse_swc(&std::fs::read_to_string(f).unwrap()).unwrap(),
        Err(_) => neuron::random_cell(7),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let base = cell();
    let mut swc = String::from("# neuron, random_cell(7)\n");
    for i in 0..base.n {
        let t = match base.kind[i] { neuron::SOMA => 1, neuron::AXON => 2, _ => 3 };
        let p = &base.pos[3 * i..3 * i + 3];
        let parent = if base.parent[i] < 0 { -1 } else { base.parent[i] + 1 };
        swc += &format!("{} {} {} {} {} {} {}\n", i + 1, t, p[0], p[1], p[2], base.radius[i], parent);
    }
    std::fs::write(&args[1], swc).unwrap();
    let tips: Vec<usize> = (0..base.n)
        .filter(|&i| base.kind[i] == neuron::DEND && (0..base.n).all(|j| base.parent[j] != i as i32))
        .collect();
    let nodes: Vec<usize> = if args.len() > 2 { args[2..].iter().map(|a| a.parse().unwrap()).collect() } else { tips.clone() };
    let mut runs = vec![];
    for &node in &nodes {
        let mut c = cell();
        if std::env::var("NEURON_ACTIVE").is_err() { c.gna[1] = 0.0; c.gk[1] = 0.0; }
        let env = |k: &str, d: f64| std::env::var(k).map(|v| v.parse().unwrap()).unwrap_or(d);
        let probe = env("NEURON_PROBE", 0.0) as usize;
        c.stimulate(node, env("NEURON_AMP", 1.0), env("NEURON_DUR", 1.0));
        let (mut vs, mut vn, mut vp) = (vec![c.v[0]], vec![c.v[node]], vec![c.v[probe]]);
        for _ in 0..800 { c.step(1); vs.push(c.v[0]); vn.push(c.v[node]); vp.push(c.v[probe]); }
        let f = |v: &Vec<f64>| v.iter().map(|x| format!("{x:.6}")).collect::<Vec<_>>().join(",");
        runs.push(format!("{{\"node\":{node},\"soma\":[{}],\"stim\":[{}],\"probe\":[{}]}}", f(&vs), f(&vn), f(&vp)));
    }
    let tips_s = tips.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
    println!("{{\"n\":{},\"tips\":[{tips_s}],\"runs\":[{}]}}", base.n, runs.join(","));
}
