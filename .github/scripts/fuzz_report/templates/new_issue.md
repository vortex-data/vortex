- Crash File: `{{CRASH_FILE}}`
{% if BRANCH != "develop" %}- Branch: {{BRANCH}}
{% endif %}- Commit: {{COMMIT}}
- Crash Artifact: {{ARTIFACT_URL}}

Target crashed at `{{CRASH_LOCATION}}`:

```
{{PANIC_MESSAGE}}
```

<details>
<summary>Stack trace</summary>

```
{{STACK_TRACE_RAW}}
```

</details>
{% if HARNESS_OUTPUT %}
Harness output:

```
{{HARNESS_OUTPUT}}
```
{% endif %}

To reproduce, download the crash artifact to `~/Downloads` and run these
commands from the repository root:

```bash
unzip ~/Downloads/{{FUZZ_NAME}}-crash-artifacts.zip -d fuzz-artifacts
{% if FUZZ_TARGET == "file_corruption" %}curl -fsSL \
  https://ci.vortex.dev/file_corruption_files.tar.zst | tar --zstd -x
{% endif %}VORTEX_EXPERIMENTAL_PATCHED_ARRAY=1 RUST_BACKTRACE=1 \
  cargo +nightly fuzz run -D --sanitizer=none \
  {% if EXTRA_CARGO_ARGS %}{{EXTRA_CARGO_ARGS}} {% endif %}{{FUZZ_TARGET}} \
  fuzz-artifacts/{{FUZZ_NAME}}/{{CRASH_FILE}} \
  -- -rss_limit_mb={{RSS_LIMIT_MB}} --corruption-files=fuzz/corruption_files
```

<!-- seed_hash:{{SEED_HASH}} stack_hash:{{STACK_TRACE_HASH}} message_hash:{{MESSAGE_HASH}} -->

---

_Auto-created by fuzzing workflow_
