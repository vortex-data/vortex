{% set corruption = target == "file_corruption" %}
Target crashed in [`{{ commit[:10] }}`]({{ repo }}/commit/{{ commit }})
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
gh run download {{ run }} --repo {{ slug }} \
  --name {{ name }}-crash-artifacts --dir fuzz-artifacts
{% if corruption %}
curl -fsSL https://ci.vortex.dev/file_corruption_files.tar.zst | tar --zstd -x
{% endif %}
RUST_BACKTRACE=1 cargo +nightly fuzz run -D --sanitizer=none \
{% if target == "compress_gpu" %}
  --features cuda \
{% endif %}
  {{ target }} fuzz-artifacts/{{ name }}/{{ crash.file }} -- \
{% if corruption %}
  --corruption-files=fuzz/corruption_files \
{% endif %}
  -rss_limit_mb={{ rss_limit_mb }}
```

<!-- fuzz {{ meta }} -->
