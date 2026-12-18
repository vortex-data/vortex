<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright the Vortex contributors -->

# s3-sim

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
use std::path::Path;
use object_store::ObjectStoreExt;
use object_store::path::Path as Key;

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bucket = s3_sim::backing(Path::new("."), false).await?;
    let meta = bucket.head(&Key::from("Cargo.toml")).await?;
    assert!(meta.size > 0);
    Ok(())
}
```

Run `cargo test` inside `s3-sim/` to check the crate and this example.
