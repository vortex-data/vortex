# Contributing to Vortex

Welcome, and thank you for your interest in contributing to Vortex! We are delighted to receive all forms of community contributions (issues, pull requests, questions).

We ask that you read the guidelines below in order to make the process as streamlined as possible.

## AI Assistance

> [!IMPORTANT]
> The Vortex project permits and embraces AI-assisted contributions. Contributors
> should disclose usage of conversational or agentic AI tools in the PR description.
>
> **Fully AI-generated tracking issues and epics will be closed.**
> Write the goal and proposed changes in your own words.
>
> For the full AI policy — including disclosure requirements, review standards for
> AI-generated PRs, and rules for autonomous agents — see the
> [contributing guide](https://docs.vortex.dev/project/contributing#ai-assistance).

## Code Contributions

The contribution process is outlined below:

1. Start a discussion by creating or commenting on a GitHub Issue (unless it's a very minor change).

2. Implement the change.
   - If the change is large, consider opening a draft pull request (PR) and sharing it with the
     team to get early feedback.
   - Explain why the change is needed and why this approach was chosen, usually in 1–3 sentences.
     Reviewers can read the diff to see what changed. Summarize what changed only when the diff
     is large enough that reviewers need guidance on where to focus. With the title, the
     description becomes the commit message when the PR is squash-merged.
   - Link relevant design documents and tracking issues.
     Complex changes and changes that need context from other work require a tracking issue.
     If one is missing, write it in your own words.
   - Create any supporting documentation the change needs, and link it from the PR.
   - Write the title in the imperative mood, in 72 characters or fewer, without a `feat:`-style
     prefix; the required `changelog/*` label categorizes the PR.
   - For significant new functionality, ensure that you write tests to cover that new functionality. Similarly,
     for bugfixes, include a test that reproduces the original bug (and that should now pass after the fix).
   - Make sure the PR passes all CI tests.

3. Open a PR to indicate that the change is ready for review.
   - Ensure that you sign your work via DCO (see below).
   - Disclose LLM usage as described in [AI Assistance](#ai-assistance).
   - CI requires approval from external committers.

## Development Workflows

### Build prerequisites

Bindings for the `.proto` schemas are checked in under `<crate>/src/proto/generated/`. After
changing a schema, regenerate them with:

```bash
cargo run -p xtask -- generate-proto
```

Generation parses schemas in pure Rust, so `protoc` is not required, and its output is pinned by
`Cargo.lock`.

Bindings for the `.fbs` schemas are checked in under `<crate>/src/flatbuffers/generated/`, so
building needs no FlatBuffers tooling. After changing a schema, regenerate them with:

```bash
cargo run -p xtask -- generate-flatbuffers
```

This shells out to the [`flatc`](https://github.com/google/flatbuffers/releases) compiler on
`PATH`, or at the location in the `FLATC` environment variable, and refuses any version other
than the one pinned in `xtask/src/generate_flatbuffers.rs`, since generated code is not
source-compatible across `flatc` releases. CI regenerates both sets of bindings and fails if the
checked-in copies differ.

The repository uses [`uv`](https://docs.astral.sh/uv/) to manage its Python workspace. From the
repository root, create or update the development environment with:

```bash
uv sync --all-packages
```

### Rust toolchain and MSRV

Workspace declares a Minimum Supported Rust Version through `rust-version`
in the root `Cargo.toml`, which the `Rust (MSRV)` check verifies in the merge queue by
loading the workspace manifests and building the publishable crates with exactly that toolchain.
Pull requests do not run it, so run it locally when you change dependencies or use a newer language
feature:

```bash
cargo hack --rust-version -p vortex metadata --no-deps --locked --format-version 1 > /dev/null
cargo hack --rust-version --no-dev-deps --ignore-private check --all-features
```

Read the [Rust version compatibility policy](README.md#rust-version-compatibility-policy) before
changing `rust-version`; when the MSRV job fails, the usual fix is in the code or the dependency
update, not the MSRV.

### Pruning Rust dependencies

Use [cargo-shear](https://github.com/Boshen/cargo-shear) to find unused dependencies. Install it
and inspect the workspace from the repository root:

```bash
cargo install --locked cargo-shear
cargo shear
```

Run `cargo shear --fix` to apply suggested fixes, then review the manifest changes. Dependencies
used only by generated code or to enable transitive features may need an entry in the affected
crate's `[package.metadata.cargo-shear]` `ignored` list, with a comment explaining why.

### Dependency release cooldown

New releases wait 7 days before they reach the Python and JavaScript lock files, so most malicious
publishes are found and removed upstream first. Renovate applies the wait to the version updates
that it proposes. For lock file refreshes, uv applies the wait to `uv.lock` through `exclude-newer`
in the root `pyproject.toml`. npm and Bun apply it to the JavaScript lock files, as `renovate.json`
describes. `Cargo.lock` has no such wait. The weekly Rust lock file maintenance takes the latest
compatible crate releases at once.

Renovate opens security updates at once, but uv still refuses a fix released less than 7 days ago.
The security PR then reports that it could not update `uv.lock`. To take the fix, add this
exception to the PR's `pyproject.toml`:

```toml
[tool.uv]
exclude-newer-package = { <package> = false }
```

Then run `uv lock --upgrade-package <package>`. Plain `uv lock` keeps the vulnerable version if it
still satisfies the constraints, for example for a transitive dependency. Remove the exception once
that release is 7 days old.

### Python bindings

`vortex-data` is a mixed Python and Rust package. `uv` manages its Python environment, and
[Maturin](https://www.maturin.rs/) compiles the PyO3 code in `vortex-python/src/` into the
`vortex._lib` extension.

Python-only changes do not require an explicit extension rebuild. Run the affected tests directly:

```bash
uv run --all-packages pytest <changed-python-tests>
```

After changing the PyO3 Rust code, `vortex-python/Cargo.toml`, or relevant Cargo features, rebuild
the extension before testing. For a single build-and-test cycle, ask `uv` to reinstall the local
package, which invokes its Maturin build backend:

```bash
uv run --all-packages --reinstall-package vortex-data pytest <changed-python-tests>
```

For repeated Rust edits, install the extension into the development environment explicitly:

```bash
(cd vortex-python && uv run maturin develop)
uv run --all-packages pytest <changed-python-tests>
```

Rerun `maturin develop` after each Rust change. Pass Cargo features through Maturin when needed:

```bash
(cd vortex-python && uv run maturin develop --features <feature>)
```

Use one rebuild path per test cycle. Before handing off broad Python binding changes, run the full
Python check:

```bash
./vortex-python/check.sh
```

This synchronizes the workspace, rebuilds the extension, runs Python formatting, linting, type
checks and tests, and validates the documentation.

### Releases

Maintainers cut releases with the [release runbook](.github/workflows/README.md).

### Documentation

Use `docs/Makefile` as the canonical interface for Sphinx. From the repository root, run the full
clean build and doctest flow with:

```bash
uv run --all-packages make -C docs check
```

For live-reloading development, run:

```bash
make -C docs serve
```

Use `make -C docs help` to list focused targets, and finish documentation changes with `check`.

#### PR previews

PRs with branches in `vortex-data/vortex` get a docs preview when they change `docs/`,
`vortex-web/`, a docs or Explorer build workflow, or the Vercel deploy files in
`.github/vercel-cli/`. This includes draft PRs and PRs
targeting another feature branch. Fork PRs do not get hosted previews. Resolve merge conflicts
before building a preview.

Add the `action/preview-docs` label to preview other changes, such as API documentation generated from
source code. The label stays on the PR and enables previews for later pushes. Removing it stops
updates only if the PR no longer changes docs or a docs workflow.

Previews are hosted on Vercel. The `vercel-docs` deployment status links to the latest preview for
the PR, and the workflow summary records its URL. One Vercel project serves the docs and the
Explorer, so each preview also serves the Explorer at `/explorer/`. Each preview keeps its own URL. Previews build the
PR head commit. Eligibility uses the complete PR diff, so rebasing over upstream docs changes does
not enable a preview for an unrelated PR.

Closing a PR or removing its last reason for a preview stops new preview builds. The last hosted
build and its deployment record remain available. Preview checks are not required for merging.

## Governance

Vortex is an independent open-source project and not controlled by any single company. The Vortex Project is a sub-project of the Linux Foundation Projects. As such, the governance is subject to the terms of the [Technical Charter](https://vortex.dev/charter.pdf).

## Project Roles

- Contributor: anyone who contributes intellectual property to the common endeavor of the project under the project license.
- Committer: a subset of Contributors, who collectively determine the project's technical direction. Committers have permissions to review & merge code contributions. Unless they are also Maintainers, Committers are non-voting members of the Technical Steering Committee (TSC).
- Maintainer: a subset of Committers, who are also _voting_ members of the Technical Steering Committee (TSC). In practice, Maintainers' primary responsibility is to manage membership of the Committers/Maintainers group over time and ensure the long-term health of the project.

### Committers

At the time of writing, the following individuals serve as Committers (non-voting TSC members) on the project:

1. Adam Gutglick
2. Alexander Droste
3. Alfonso Subiotto
4. Andy Pavlo
5. Ashvin Agrawal
6. Connor Tsui
7. Daniel King
8. Dmitrii Blaginin
9. Lorenz Hübschle
10. Marko Bakovic
11. Matthew Katz
12. Mikhail Kot
13. Mosha Pasumansky
14. Onur Satici
15. Xinyu Zeng

### Maintainers

At the time of writing, the following individuals serve as Committers & Maintainers (voting TSC members) on the project:

1. Andrew Duffy
2. Benjamin Wagner
3. Carlo Curino
4. Frederic Branczyk
5. Joseph Isaacs
6. Nicholas Gates
7. Robert Kruszewski
8. Wes McKinney
9. Will Manning (chair)

## Coding style

Our CI process enforces an extensive set of linter (e.g., `clippy`) rules, as well as language-specific formatters (e.g., `cargo fmt`). Beyond that, we document additional style guidelines in [STYLE.md](STYLE.md).

## Issues and Questions

Bugs, feature requests, and questions should all be filed as
[GitHub Issues](https://github.com/vortex-data/vortex/issues/new/choose). We strongly prefer that
you use one of the provided issue templates rather than opening a blank issue; templates make sure
we get the information needed to act on your report. For quick questions, the
[Vortex Slack channel](https://vortex.dev/slack) is also a good option.

## Developer Certificate of Origin (DCO)

The Vortex project, like all Linux Foundation projects, uses Developer Certificates of Origin to ensure
compliance with the project license for submitted patches. Signing off a patch certifies that you have
the right to submit it as an open-source patch.

From <https://developercertificate.org>, only sign & submit patches where you can
certify that:

```git
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
1 Letterman Drive
Suite D4700
San Francisco, CA, 94129

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.


Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

Signing off is simple, simply add this line to every commit message:

```git
Signed-off-by: Your Real Name <your.real.email@email.com>
```

Please note that pseudonyms and fake email addresses are not allowed.

If you have configured `user.name` and `user.email` in git, then you can sign your commit with `git commit -s`.
Similarly `git rebase -s` can be used to sign commits in bulk.
