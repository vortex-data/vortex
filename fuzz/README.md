`cargo fuzz` instruments all crates, including external dependencies, which is
unreasonable for performance reasons. Therefore we run the following script
which instruments only vortex crates for fuzzing:

```sh
NIGHTLY_TOOLCHAIN=<toolchain> FUZZ_TARGET=file_corruption \
    bash .github/scripts/build-fuzzers.sh
```

File corruption fuzzer requires a corpus of vortex files which you can download
from [R2](https://ci.vortex.dev/file_corruption_files.tar.zst).
