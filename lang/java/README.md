# Vortex Java bindings

We provide two interfaces for working with Vortex from Java:

- `vortex-jni` - a low-level JNI interface for working with Vortex files on cloud and local storage. See the
  [Java quickstart](https://docs.vortex.dev/getting-started/java.html) for how to write, read, filter, and project
  Vortex files.
- `vortex-spark` - A Spark connector for working with datasets of Vortex files. See
  [vortex-spark/README.md](vortex-spark/README.md) for how to load the connector into Spark
  and query Vortex files from the DataFrame API or Spark SQL.

## Publishing

We publish these artifacts from this repo to Maven Central at CI time:

* `dev.vortex:vortex-jni` JAR containing the JNI code, plus compiled native libraries for all of the following targets: `aarch64-apple-darwin`, `aarch64-unknown-linux-gnu`, `x86_64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`. The `all` classifier is the "shadow JAR", which also bundles the upstream Java dependencies and relocates Arrow, Guava, and Jackson.
* `dev.vortex:vortex-spark-3.5_2.12`, `dev.vortex:vortex-spark-3.5_2.13`, `dev.vortex:vortex-spark-4.0_2.13`, `dev.vortex:vortex-spark-4.1_2.13`, and `dev.vortex:vortex-spark-4.2_2.13`, the Spark-versioned connector artifacts (the Spark 4 connectors also read and write `VARIANT` columns). Use the `all` classifier JAR, which bundles `vortex-jni`.

We use the [following GPG key](https://keyserver.ubuntu.com/pks/lookup?search=8745D1A87C0B2159&fingerprint=on&op=index) for publishing:

```
-----BEGIN PGP PUBLIC KEY BLOCK-----

mDMEZ/0bQRYJKwYBBAHaRw8BAQdACooQXQF2hAgoEdDtFaMaFMuVVwC/EE5WNKUr
80aZmvK0P1ZvcnRleCAoVm9ydGV4IE1hdmVuIENlbnRyYWwgcHVibGlzaCBrZXkp
IDx2b3J0ZXhAc3BpcmFsZGIuY29tPoiTBBMWCgA7FiEEAqFvWj3Y1EBr8ebQh0XR
qHwLIVkFAmf9G0ECGwMFCwkIBwICIgIGFQoJCAsCBBYCAwECHgcCF4AACgkQh0XR
qHwLIVmALgD6A9yZ/s9v/TQxmw3Pp8FlKHUMenQWqJefNUz9VHhSoA4A/0i+dqYx
r+LSBcohX00O/CHGhzr5CaxNH7SVdaP4XjkBuDgEZ/0bQRIKKwYBBAGXVQEFAQEH
QL3jcgwAKKq3MQR+YGhCC+od0dDVtqt3u1sFNuS98KBFAwEIB4h4BBgWCgAgFiEE
AqFvWj3Y1EBr8ebQh0XRqHwLIVkFAmf9G0ECGwwACgkQh0XRqHwLIVnt5wEAn54g
t062oWUzNLPcHRzOTjDVzAiUzj5wqJvbiSjttCUBAN4jEfOJPyGKwUcK8zurQTT+
vWBCujQBRqlcCGIIawcI
=qWSF
-----END PGP PUBLIC KEY BLOCK-----
```

The private key and passphrase for the publish key are owned by the Vortex Dev Team.
