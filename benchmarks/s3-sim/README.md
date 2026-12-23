<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright the Vortex contributors -->

# s3-sim

Wrap a Rust `object_store::ObjectStore` to simulate GET, HEAD and LIST timing
without AWS credentials. Writes pass through to the backing store. Clones
share connection limits and bandwidth.

Use a directory of object keys as a local bucket. `backing(root, false)`
reads from disk. `backing(root, true)` copies the whole directory into
memory before returning. Both implement the Rust `object_store` API.

## Use from another project

Copy this directory beside your project's `Cargo.toml` and add these dependencies.
The crate builds with stable Rust and has no Vortex dependencies.

```toml
[dependencies]
s3-sim = { path = "s3-sim" }
object_store = { version = "0.14.2", default-features = false }
tokio = { version = "1", features = ["macros", "rt"] }
```

```rust
use object_store::ObjectStoreExt;
use object_store::memory::InMemory;
use object_store::path::Path;
use s3_sim::{Config, Mode, SimulatedStore};

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = Config {
        mode: Mode::Fixed,
        latency_ms: Some(20),
        ..Config::default()
    };
    let store = SimulatedStore::new(InMemory::new(), config)?;
    let key = Path::from("prefix/data");
    store.put(&key, "hello".into()).await?;
    let bytes = store.get_range(&key, 1..4).await?;
    assert_eq!(bytes.as_ref(), b"ell");
    assert_eq!(store.metrics().bytes, 3);
    Ok(())
}
```

Replace `InMemory::new()` with `s3_sim::backing(root, false).await?` to
read existing keys from a directory. `root` is a `&std::path::Path`.
The example writes a key, so use a scratch directory when trying it on disk.

## Timing models

- `Mode::Empirical` is the default. It samples measured GET timings by request
  size and concurrency using a bundled us-east-1 profile. Set `Config::profile`
  to a JSON file to use your own measurements.
- `Mode::Fixed` applies constant request delays and per-stream bandwidth.
- `Mode::Distribution` samples the bundled S3 Standard latency table or a custom table.
- `Mode::Local` bypasses simulated delays.

Set `Config::total_mib_s` to cap shared throughput. Use `Config::network`
for shard limits, jitter and connection setup costs. See `NOTICE` for the
source of the bundled latency table.

Empirical profiles can supply a measured setup delay for each new connection.
Set `network.connection_setup_ms` to override it, including zero to simulate a
warm pool. Profiles without this field retain zero setup cost.

Keep `profiles/` with the Rust source when copying the crate. Cargo embeds
both JSON files at compile time. The default model needs no runtime data
files, Python scripts or credentials.

## Observing a run

Call `store.metrics()` for a snapshot of requests, bytes and queue time.
To report a run once all store handles and responses have been dropped,
set `Config::on_finish` to a function taking `&s3_sim::Metrics` before
constructing the store. The caller chooses how to record the counters.

Run `cargo test` inside `s3-sim/` to check the crate and this example.
