// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Write;
use std::sync::Arc;

use object_store::ObjectStore;
use object_store::path::Path;
use object_store::registry::ObjectStoreRegistry;
use url::Url;
use vortex_session::VortexSession;

use super::Registry;

/// A registry whose S3 configuration comes from a fixed map rather than the process environment,
/// so these tests neither read nor mutate global state.
fn registry() -> Registry {
    Registry::with_vars([("AWS_REGION".to_string(), "us-east-3".to_string())])
}

/// A percent-encoded segment (as HuggingFace dataset URLs use for `refs/convert/parquet`) decodes
/// to more path parts than the raw URL has segments. Both the build-and-cache branch and the
/// cached-store branch must decode it rather than underflowing the segment-count subtraction.
#[test]
fn test_resolve_percent_encoded_path() -> Result<(), Box<dyn std::error::Error>> {
    let registry = registry();
    let url = Url::parse(
        "https://example.com/datasets/org/name/resolve/refs%2Fconvert%2Fparquet/dir/file.vortex",
    )?;
    let expected = Path::from("datasets/org/name/resolve/refs/convert/parquet/dir/file.vortex");

    // First resolution parses and registers the store; it must decode the path, not panic.
    let (_store, path) = registry.resolve(&url)?;
    assert_eq!(path, expected);

    // Second resolution takes the cached-store branch and must agree.
    let (_store, path) = registry.resolve(&url)?;
    assert_eq!(path, expected);
    Ok(())
}

#[test]
#[expect(clippy::use_debug)]
fn test_resolve_url() -> Result<(), Box<dyn std::error::Error>> {
    let (store, _) = registry().resolve(&Url::parse("s3://my-bucket/test")?)?;

    // NOTE(aduffy): object_store doesn't let us downcast stores, the only way to verify
    //  that a configuration was added was to validate that it ends up in the Debug
    //  output :/
    let mut debug_str = String::new();
    write!(&mut debug_str, "{store:?}")?;

    assert!(debug_str.contains("us-east-3"));
    Ok(())
}

/// Two resolves of the same URL must return the same `Arc` (the cached client) and the same
/// path, and two different keys must get distinct stores. This pins the symmetry the registry
/// promises: cache hit returns the same client and the same key.
#[test]
fn test_resolve_url_caches_per_key() -> Result<(), Box<dyn std::error::Error>> {
    let registry = registry();
    let first = Url::parse("s3://my-bucket/first/second")?;
    let second = Url::parse("s3://my-bucket/first/second")?;

    let (store_a, path_a) = registry.resolve(&first)?;
    let (store_b, path_b) = registry.resolve(&second)?;
    assert!(Arc::ptr_eq(&store_a, &store_b));
    assert_eq!(path_a, path_b);

    // A different bucket gets its own client.
    let other = Url::parse("s3://other-bucket/first/second")?;
    let (store_c, _) = registry.resolve(&other)?;
    assert!(!Arc::ptr_eq(&store_a, &store_c));
    Ok(())
}

/// Two objects in the same bucket must share a cached client. This is the regression that
/// the bespoke "walk every segment then return the whole key" path caused: by walking all
/// segments it stored the store at full depth, so the next resolve saw the whole key
/// already consumed and returned an empty path. Pinning the path here guards against that.
#[test]
fn test_resolve_url_shared_client_same_bucket() -> Result<(), Box<dyn std::error::Error>> {
    let registry = registry();
    let a = Url::parse("s3://my-bucket/path/to/data.vortex")?;
    let b = Url::parse("s3://my-bucket/other/data.vortex")?;

    let (store_a, path_a) = registry.resolve(&a)?;
    let (store_b, path_b) = registry.resolve(&b)?;
    assert!(Arc::ptr_eq(&store_a, &store_b));
    assert_eq!(path_a.as_ref(), "path/to/data.vortex");
    assert_eq!(path_b.as_ref(), "other/data.vortex");
    Ok(())
}

/// Pinning the `entry_at` helper at depth > 0 (the path-prefix case) protects the shared
/// `entry_at` / `cache_and_resolve` helpers from regressing prefix registration.
#[test]
fn test_register_at_prefix_shares_store() -> Result<(), Box<dyn std::error::Error>> {
    let registry = registry();
    let prefix = Url::parse("s3://my-bucket/prefix/")?;
    let (inner, _) = registry.resolve(&prefix)?;
    let cached: Arc<dyn ObjectStore> = Arc::clone(&inner);
    let replaced = registry.register(prefix.clone(), Arc::clone(&cached));
    // First registration at this prefix replaces nothing.
    assert!(replaced.is_none());

    // A resolve at a deeper key still walks through the registered prefix's store.
    let deeper = Url::parse("s3://my-bucket/prefix/inner/key")?;
    let (store_deeper, path_deeper) = registry.resolve(&deeper)?;
    assert!(Arc::ptr_eq(&store_deeper, &cached));
    assert_eq!(path_deeper.as_ref(), "inner/key");
    Ok(())
}

/// A `file://` URL with its path cleared must resolve to a local store. `vortex-duckdb` resolves
/// exactly this shape — it clears the path off the glob's base URL before asking for a
/// filesystem — so this pins the most common local-file case.
#[test]
fn test_resolve_file_url_with_empty_path() -> Result<(), Box<dyn std::error::Error>> {
    let registry = registry();

    let mut base = Url::parse("file:///data/part-0.vortex")?;
    base.set_path("");
    let (store, path) = registry.resolve(&base)?;
    assert!(format!("{store:?}").contains("LocalFileSystem"));
    assert_eq!(path.as_ref(), "");

    // The same store is reused for a second glob rooted at the same authority.
    let (store_again, _) = registry.resolve(&base)?;
    assert!(Arc::ptr_eq(&store, &store_again));
    Ok(())
}

/// An explicitly registered store must win over the build-and-cache fallback, including for
/// schemes `object_store` does not recognize natively. `memory://` stands in for any such scheme
/// so this holds regardless of which service features are enabled.
#[test]
fn test_registered_store_wins_over_build() -> Result<(), Box<dyn std::error::Error>> {
    let registry = registry();
    let registered: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    registry.register(Url::parse("memory://bucket/")?, Arc::clone(&registered));

    let (store, path) = registry.resolve(&Url::parse("memory://bucket/a/b.vortex")?)?;
    assert!(Arc::ptr_eq(&store, &registered));
    assert_eq!(path.as_ref(), "a/b.vortex");
    Ok(())
}

/// An `hf://` URL must resolve to a store rooted at the repository revision, leaving the
/// in-repository path as the object key. The repository and revision occupy URL path segments, so
/// this is the one scheme whose store is not mounted at the URL authority — getting the depth wrong
/// would send the repository name to the Hub as part of the file path.
#[cfg(feature = "hf")]
#[rstest::rstest]
#[case("hf://datasets/org/name/data/train.vortex", "data/train.vortex")]
#[case(
    "hf://datasets/org/name@refs%2Fconvert%2Fparquet/data/train.vortex",
    "data/train.vortex"
)]
#[case("hf://org/name/model.vortex", "model.vortex")]
fn test_hf_scheme_mounts_at_the_repository(
    #[case] url: &str,
    #[case] expected: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let registry = registry();
    let url = Url::parse(url)?;

    // First resolution builds and caches the store; the second takes the cached-store branch.
    // Both must report the same key, since the cached branch recomputes it from the mount depth.
    let (_store, path) = registry.resolve(&url)?;
    assert_eq!(path, Path::from(expected));
    let (_store, path) = registry.resolve(&url)?;
    assert_eq!(path, Path::from(expected));
    Ok(())
}

/// Two revisions of one repository are different stores, since the revision is part of the prefix
/// the store is rooted at.
#[cfg(feature = "hf")]
#[test]
fn test_hf_revisions_do_not_share_a_store() -> Result<(), Box<dyn std::error::Error>> {
    let registry = registry();

    let (main, _) = registry.resolve(&Url::parse("hf://datasets/org/name/train.vortex")?)?;
    let (tagged, _) = registry.resolve(&Url::parse("hf://datasets/org/name@v2/train.vortex")?)?;

    assert!(!Arc::ptr_eq(&main, &tagged));
    Ok(())
}

/// Resolving an `hf://` URL with `%2F` in the object path must still cache the store at the exact
/// repository prefix: files in the same repository share the client, while adjacent repositories,
/// organizations, and revisions get distinct clients and exact keys.
#[cfg(feature = "hf")]
#[test]
fn test_hf_encoded_separators_cache_isolation_and_sharing() -> Result<(), Box<dyn std::error::Error>>
{
    let reg = registry();

    // Populate the cache using a key with multiple encoded separators (which previously collapsed
    // the computed mount depth to 0 or 1).
    let (encoded_store, encoded_path) =
        reg.resolve(&Url::parse("hf://datasets/org/name/a%2Fb%2Fc/d.vortex")?)?;
    assert_eq!(encoded_path, Path::from("a/b/c/d.vortex"));

    let (sibling_store, sibling_path) =
        reg.resolve(&Url::parse("hf://datasets/org/name/plain.vortex")?)?;
    assert_eq!(sibling_path, Path::from("plain.vortex"));
    assert!(Arc::ptr_eq(&encoded_store, &sibling_store));

    let (other_repo_store, other_repo_path) =
        reg.resolve(&Url::parse("hf://datasets/org/other/train.vortex")?)?;
    assert_eq!(other_repo_path, Path::from("train.vortex"));
    assert!(!Arc::ptr_eq(&encoded_store, &other_repo_store));

    let (other_rev_store, other_rev_path) =
        reg.resolve(&Url::parse("hf://datasets/org/name@v2/train.vortex")?)?;
    assert_eq!(other_rev_path, Path::from("train.vortex"));
    assert!(!Arc::ptr_eq(&encoded_store, &other_rev_store));

    let (other_org_store, other_org_path) =
        reg.resolve(&Url::parse("hf://datasets/other-org/repo/train.vortex")?)?;
    assert_eq!(other_org_path, Path::from("train.vortex"));
    assert!(!Arc::ptr_eq(&encoded_store, &other_org_store));

    Ok(())
}

/// Bucket/container-rooted `https://` URLs handled by `parse_url_opts` (such as Azure Blob) must
/// also keep their container prefix isolated when the object key contains percent-encoded `/`.
#[test]
fn test_azure_encoded_separators_keep_container_isolation() -> Result<(), Box<dyn std::error::Error>>
{
    let reg = Registry::with_vars([("AZURE_STORAGE_SKIP_SIGNATURE".into(), "true".into())]);

    let (container_a_encoded, path_a_encoded) = reg.resolve(&Url::parse(
        "https://acct.blob.core.windows.net/container-a/a%2Fb/c.vortex",
    )?)?;
    assert_eq!(path_a_encoded, Path::from("a/b/c.vortex"));

    let (container_a_plain, path_a_plain) = reg.resolve(&Url::parse(
        "https://acct.blob.core.windows.net/container-a/plain.vortex",
    )?)?;
    assert_eq!(path_a_plain, Path::from("plain.vortex"));
    assert!(Arc::ptr_eq(&container_a_encoded, &container_a_plain));

    let (container_b, path_b) = reg.resolve(&Url::parse(
        "https://acct.blob.core.windows.net/container-b/x.vortex",
    )?)?;
    assert_eq!(path_b, Path::from("x.vortex"));
    assert!(!Arc::ptr_eq(&container_a_encoded, &container_b));

    // Redundant `/` or leading `%2F` after the container name must still resolve on a cold registry.
    let cold_double_slash =
        Registry::with_vars([("AZURE_STORAGE_SKIP_SIGNATURE".into(), "true".into())]);
    let (ds_store, ds_path) = cold_double_slash.resolve(&Url::parse(
        "https://acct.blob.core.windows.net/container-a//dir/file.vortex",
    )?)?;
    assert_eq!(ds_path, Path::from("dir/file.vortex"));
    let (ds_other, _) = cold_double_slash.resolve(&Url::parse(
        "https://acct.blob.core.windows.net/container-b/file.vortex",
    )?)?;
    assert!(!Arc::ptr_eq(&ds_store, &ds_other));

    let cold_encoded_slash =
        Registry::with_vars([("AZURE_STORAGE_SKIP_SIGNATURE".into(), "true".into())]);
    let (es_store, es_path) = cold_encoded_slash.resolve(&Url::parse(
        "https://acct.blob.core.windows.net/container-a/%2Fdir/file.vortex",
    )?)?;
    assert_eq!(es_path, Path::from("dir/file.vortex"));
    let (es_other, _) = cold_encoded_slash.resolve(&Url::parse(
        "https://acct.blob.core.windows.net/container-b/file.vortex",
    )?)?;
    assert!(!Arc::ptr_eq(&es_store, &es_other));

    Ok(())
}

/// The OpenDAL-backed schemes must resolve through the registry rather than falling through to
/// `parse_url_opts`, which does not recognize them.
///
/// COS and OSS need an endpoint that is not derivable from the URL, so a bare
/// `scheme://bucket/key.vortex` URL fails the build; that failure must come from the OpenDAL
/// builder ("missing required OpenDAL store configuration"), not from `object_store`'s
/// unrecognized-scheme path. GooseFS is different: its `master_addr` is taken from the URL
/// authority, so the same URL builds a store successfully — which itself proves it reached the
/// OpenDAL builder, since `parse_url_opts` would have rejected `goosefs://`.
#[cfg(any(feature = "cos", feature = "oss", feature = "goosefs"))]
#[test]
fn test_opendal_schemes_reach_the_opendal_builder() -> Result<(), Box<dyn std::error::Error>> {
    for scheme in crate::opendal::SUPPORTED_SCHEMES {
        let url = Url::parse(&format!("{scheme}://bucket/key.vortex"))?;
        match registry().resolve(&url) {
            // GooseFS derives `master_addr` from the URL authority, so the store builds
            // successfully. `parse_url_opts` does not recognize `goosefs://`, so an `Ok`
            // here proves the OpenDAL builder ran.
            Ok(_) => {}
            Err(err) => {
                let message = err.to_string();
                assert!(
                    message.contains("OpenDAL"),
                    "{scheme} did not reach the OpenDAL builder: {message}"
                );
            }
        }
    }
    Ok(())
}

/// The key the registry reports must be the object's *literal* key.
///
/// `~` is unreserved, so it travels through a URL verbatim; characters a URL has to escape decode
/// back to their literal form.
#[rstest::rstest]
#[case("repro~tilde~key/data.vortex", "repro~tilde~key/data.vortex")]
#[case("tablets/~~all~0/data.vortex", "tablets/~~all~0/data.vortex")]
#[case("dir/a[1].vortex", "dir/a[1].vortex")]
#[case("dir/a%23b.vortex", "dir/a#b.vortex")]
#[case("dir/a%3Fb.vortex", "dir/a?b.vortex")]
#[case("dir/a%20b.vortex", "dir/a b.vortex")]
#[case("dir/a%2520b.vortex", "dir/a%20b.vortex")]
fn test_resolve_reports_literal_key(
    #[case] url_path: &str,
    #[case] expected: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let registry = registry();
    registry.register(
        Url::parse("memory://bucket/")?,
        Arc::new(object_store::memory::InMemory::new()),
    );

    // Both the registered-store branch and the recomputed cached branch must agree.
    let url = Url::parse(&format!("memory://bucket/{url_path}"))?;
    let (_store, path) = registry.resolve(&url)?;
    assert_eq!(path.as_ref(), expected);
    let (_store, path) = registry.resolve(&url)?;
    assert_eq!(path.as_ref(), expected);
    Ok(())
}

#[rstest::rstest]
#[case::tilde("repro~tilde~key/data.vortex")]
#[case::double_tilde("tablets/~~all~0/data.vortex")]
#[case::brackets("dir/a[1].vortex")]
#[case::braces("dir/a{x}.vortex")]
#[case::caret("dir/a^b.vortex")]
#[case::pipe("dir/a|b.vortex")]
#[case::star("dir/a*b.vortex")]
#[case::space("dir/a b.vortex")]
#[case::plain("plain/data.vortex")]
#[tokio::test]
async fn test_resolved_key_reaches_the_object(
    #[case] key: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    use object_store::ObjectStoreExt;
    use vortex_file::OpenOptionsSessionExt;

    let session = VortexSession::empty()
        .with::<vortex_layout::session::LayoutSession>()
        .with::<vortex_io::session::RuntimeSession>();

    // Seed the store with the literal key, the way any other client would.
    let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    let location = Path::parse(key)?;
    assert_eq!(
        location.as_ref(),
        key,
        "the store must hold the literal key"
    );
    store.put(&location, vec![0u8; 1024].into()).await?;

    let registry = registry();
    registry.register(Url::parse("memory://bucket/")?, Arc::clone(&store));
    let (store, path) = registry.resolve(&Url::parse(&format!("memory://bucket/{key}"))?)?;
    assert_eq!(
        path.as_ref(),
        key,
        "the registry must report the literal key"
    );

    let Err(err) = session.open_options().open_object_store(&store, path).await else {
        panic!("the payload is not a Vortex file, so opening it must fail")
    };
    assert!(
        err.to_string()
            .contains("Malformed file, invalid magic bytes, got [0, 0, 0, 0]"),
        "opening {key:?} must read the stored payload and reject its footer: {err}"
    );
    Ok(())
}

/// Cold resolution of an OpenDAL-backed URL must validate the URL path via `Path::from_url_path`
/// before caching the store, so empty path segments (`a//b`) are rejected while valid paths
/// (`a/b`) resolve normally.
#[cfg(feature = "cos")]
#[test]
fn test_cos_cold_lookup_validates_url_path() -> Result<(), Box<dyn std::error::Error>> {
    let vars = [(
        "COS_ENDPOINT".to_string(),
        "https://cos.ap-guangzhou.myqcloud.com".to_string(),
    )];
    let reg = Registry::with_vars(vars.clone());
    assert!(
        reg.resolve(&Url::parse("cos://bucket/a//b")?).is_err(),
        "empty segment in cos://bucket/a//b must be rejected on cold lookup"
    );

    let fresh = Registry::with_vars(vars);
    let (_store, path) = fresh.resolve(&Url::parse("cos://bucket/a/b")?)?;
    assert_eq!(path, Path::from("a/b"));
    Ok(())
}

#[rstest::rstest]
#[case("s3://my-bucket/a")]
#[case("https://example.com/a")]
fn test_query_and_fragment_rejected_on_cold_and_warm(
    #[case] base: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let warm = registry();
    warm.resolve(&Url::parse(base)?)?;

    for (suffix, component, escape) in [
        ("?versionId=pinXYZ", "query", "%3F"),
        ("?X-Amz-Signature=super-secret-token", "query", "%3F"),
        ("?", "query", "%3F"),
        ("#b.vortex", "fragment", "%23"),
        ("#", "fragment", "%23"),
    ] {
        let url = Url::parse(&format!("{base}{suffix}"))?;
        for reg in [&registry(), &warm] {
            let message = reg.resolve(&url).unwrap_err().to_string();
            assert!(message.contains(component), "{url}: {message}");
            assert!(message.contains(escape), "{url}: {message}");
            assert!(!message.contains("super-secret-token"));
            assert!(!message.contains("b.vortex"));
        }
    }
    Ok(())
}

/// Empty path segments (`//`) must be rejected on both cold and warm cache lookups.
#[rstest::rstest]
#[case("s3://my-bucket/a//b", "s3://my-bucket/x")]
#[case("https://example.com/a//b", "https://example.com/x")]
#[case(
    "https://acct.blob.core.windows.net/container-a/dir//file.vortex",
    "https://acct.blob.core.windows.net/container-a/other.vortex"
)]
#[cfg_attr(feature = "cos", case("cos://bucket/a//b", "cos://bucket/x"))]
#[cfg_attr(
    feature = "hf",
    case("hf://datasets/org/name/a//b", "hf://datasets/org/name/x")
)]
fn test_double_slash_rejected_on_cold_and_warm(
    #[case] double_slash_url: &str,
    #[case] warm_url: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let vars = [
        ("AWS_REGION".to_string(), "us-east-3".to_string()),
        (
            "AZURE_STORAGE_SKIP_SIGNATURE".to_string(),
            "true".to_string(),
        ),
        (
            "COS_ENDPOINT".to_string(),
            "https://cos.ap-guangzhou.myqcloud.com".to_string(),
        ),
    ];
    let ds_url = Url::parse(double_slash_url)?;
    let warm = Url::parse(warm_url)?;

    let cold_reg = Registry::with_vars(vars.clone());
    assert!(
        cold_reg.resolve(&ds_url).is_err(),
        "cold lookup must reject empty segment in {double_slash_url}"
    );

    let warm_reg = Registry::with_vars(vars);
    warm_reg.resolve(&warm)?;
    assert!(
        warm_reg.resolve(&ds_url).is_err(),
        "warm lookup must reject empty segment in {double_slash_url}"
    );
    Ok(())
}

/// Empty path segments inside a registered mount prefix (e.g. `https://h//prefix/a` against a
/// store mounted at `https://h/prefix`) must also be rejected.
#[test]
fn test_double_slash_in_mount_prefix_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let reg = registry();
    let store: Arc<dyn ObjectStore> = Arc::new(object_store::memory::InMemory::new());
    reg.register(Url::parse("https://h/prefix")?, store);

    let (_, path) = reg.resolve(&Url::parse("https://h/prefix/a")?)?;
    assert_eq!(path, Path::from("a"));
    assert!(
        reg.resolve(&Url::parse("https://h//prefix/a")?).is_err(),
        "empty segment inside mount prefix must be rejected"
    );
    Ok(())
}

#[cfg(any(feature = "cos", feature = "goosefs", feature = "hf", feature = "oss"))]
#[test]
fn test_lookup_env_case_insensitive() {
    let vars = || {
        vec![
            (
                std::ffi::OsString::from("HF_TOKEN"),
                std::ffi::OsString::from("upper"),
            ),
            (
                std::ffi::OsString::from("OTHER"),
                std::ffi::OsString::from("ignored"),
            ),
        ]
    };

    // Exact match wins without calling the fallback scanner.
    assert_eq!(
        super::lookup_env_case_insensitive("hf_token", Ok("exact".to_string()), || {
            panic!("exact match must not scan the environment");
            #[allow(unreachable_code)]
            vars()
        })
        .as_deref(),
        Some("exact")
    );

    // Missing exact key falls back to case-insensitive scan.
    assert_eq!(
        super::lookup_env_case_insensitive("hf_token", Err(std::env::VarError::NotPresent), vars)
            .as_deref(),
        Some("upper")
    );

    // Non-Unicode exact match returns None without scanning.
    assert_eq!(
        super::lookup_env_case_insensitive(
            "hf_token",
            Err(std::env::VarError::NotUnicode(std::ffi::OsString::from(
                "bad"
            ))),
            || {
                panic!("NotUnicode must not scan the environment");
                #[allow(unreachable_code)]
                vars()
            },
        ),
        None
    );

    // Absent key returns None.
    assert_eq!(
        super::lookup_env_case_insensitive("missing", Err(std::env::VarError::NotPresent), vars),
        None
    );
}
