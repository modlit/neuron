# neuron

A neuron as branching electrical cables with Hodgkin-Huxley channels, solved with the Hines method.

This is the engine behind [neuron](https://modlit.io/neuron/), which runs in the browser as WebAssembly, with nothing to install. The write-up is at [modlit.io/projects/neuron](https://modlit.io/projects/neuron/): *70 millivolts at the tip of a dendrite, 3.5 at the cell body*.

Checked against [Jaxley](https://github.com/jaxleyverse/jaxley).

## How it's checked

Checked against Jaxley: on the same cell the two converge to within 1.4%, and spikes reach the axon tip within one 25 µs step. The scripts in `reference/` reproduce the comparison.

## Build

You need Rust (via [rustup](https://rustup.rs)) and the WebAssembly target:

```
rustup target add wasm32-unknown-unknown
cargo test --release
cargo build --release --target wasm32-unknown-unknown
```

The engine is then `target/wasm32-unknown-unknown/release/neuron.wasm`, the file the page loads.

## Licence

MIT, see [LICENSE](LICENSE).
