{% set corruption = target.startswith("file_corruption") %}
{% set wasm = target.endswith("_wasm") %}
{% set sanitizer = "address" if corruption else "none" %}
{% if hegel %}
Property test failed
{%- else %}
Target crashed
{%- endif %}
 in [`{{ commit[:10] }}`]({{ repo }}/commit/{{ commit }})
{%- if branch != "develop" %}
 on [{{ branch }}]({{ repo }}/tree/{{ branch }})
{%- endif %}
 at `{{ crash.location }}`:

```
{{ crash.message }}
```
{% if crash.stack %}

<details>
<summary>Stack trace</summary>

```
{{ crash.stack }}
```

</details>
{% endif %}
{% if crash.harness %}

```
{{ crash.harness }}
```
{% endif %}

Reproduce:

```bash
{% if hegel %}
gh run download {{ run }} --repo {{ slug }} \
  --pattern 'hegel-db-*' --merge-multiple --dir hegel-db
HEGEL_DATABASE=$PWD/hegel-db cargo nextest run --all-features \
  -p {{ target.split("::")[0] }} '{{ crash.file }}'
{% elif wasm %}
gh run download {{ run }} --repo {{ slug }} \
  --name {{ target }}-crash-artifacts --dir fuzz-artifacts
NIGHTLY_TOOLCHAIN=nightly .github/scripts/fuzz/run-wasm.sh \
  fuzz-artifacts/{{ target }}/{{ crash.file }}
{% else %}
gh run download {{ run }} --repo {{ slug }} \
  --name {{ target }}-crash-artifacts --dir fuzz-artifacts
{% if corruption %}
curl -fsSL https://ci.vortex.dev/file_corruption_files.tar.zst | tar --zstd -x
{% endif %}
RUST_BACKTRACE=1 cargo +nightly fuzz run -D --sanitizer={{ sanitizer }} \
{% if target == "compress_gpu" %}
  --features cuda \
{% endif %}
  {{ target }} fuzz-artifacts/{{ target }}/{{ crash.file }} -- \
{% if corruption %}
  --corruption-files=fuzz/corruption_files \
{% endif %}
  -rss_limit_mb={{ rss_limit_mb }}
{% endif %}
```

<!-- fuzz {{ meta }} -->
