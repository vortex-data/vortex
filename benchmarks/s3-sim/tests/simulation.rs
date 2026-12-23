// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::num::NonZeroUsize;
    use std::time::Duration;

    use futures::TryStreamExt;
    use object_store::ObjectStore;
    use object_store::ObjectStoreExt;
    use object_store::memory::InMemory;
    use object_store::path::Path;
    use object_store::throttle::ThrottleConfig;
    use object_store::throttle::ThrottledStore;
    use s3_sim::Config;
    use s3_sim::Mode;
    use s3_sim::Network;
    use s3_sim::SimulatedStore;
    use tokio::time::Instant;

    fn fixed() -> Config {
        Config {
            mode: Mode::Fixed,
            latency_ms: Some(20),
            connection_mib_s: NonZeroU32::new(1),
            ..Config::default()
        }
    }

    async fn store(config: Config) -> anyhow::Result<SimulatedStore<InMemory>> {
        let store = SimulatedStore::new(InMemory::new(), config)?;
        for key in ["a/one", "a/two", "b/one"] {
            store.put(&Path::from(key), vec![7; 4 << 20].into()).await?;
        }
        Ok(store)
    }

    fn elapsed(start: Instant, ms: u128) {
        let actual = start.elapsed().as_millis();
        assert!(
            (ms..=ms + 4).contains(&actual),
            "expected {ms}ms, got {actual}ms"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn paused_body_cannot_block_another_key() -> anyhow::Result<()> {
        let mut config = fixed();
        config.latency_ms = Some(0);
        config.max_connections = NonZeroUsize::new(2);
        config.total_mib_s = NonZeroU32::new(1);
        let store = store(config).await?;
        let mut body = store.get(&Path::from("a/one")).await?.into_stream();
        let start = Instant::now();
        assert!(
            tokio::time::timeout(Duration::from_millis(1), body.try_next())
                .await
                .is_err()
        );
        tokio::time::timeout(
            Duration::from_millis(30),
            store.get_range(&Path::from("b/one"), 0..8192),
        )
        .await??;
        elapsed(start, 15);
        assert_eq!(body.try_next().await?.map(|b| b.len()), Some(8192));
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn list_holds_slot_only_while_fetching_each_page() -> anyhow::Result<()> {
        let inner = InMemory::new();
        for key in ["a", "b", "c", "d"] {
            inner.put(&Path::from(key), vec![1].into()).await?;
        }
        let throttle = ThrottleConfig {
            wait_list_per_entry: Duration::from_millis(20),
            wait_list_with_delimiter_per_call: Duration::from_millis(20),
            ..Default::default()
        };
        let mut config = fixed();
        config.latency_ms = Some(0);
        config.max_connections = NonZeroUsize::new(1);
        config.network.list_page_size = NonZeroUsize::new(2);
        let store = SimulatedStore::new(ThrottledStore::new(inner, throttle), config)?;
        let key = Path::from("a");
        let mut listing = store.list(None);
        for _ in 0..2 {
            let (item, queued) = tokio::join!(biased; listing.try_next(), tokio::time::timeout(
                Duration::from_millis(5), store.get_range(&key, 0..1)));
            assert!(queued.is_err());
            assert!(item?.is_some());
            tokio::time::timeout(Duration::from_millis(5), store.get_range(&key, 0..1)).await??;
            assert!(listing.try_next().await?.is_some());
        }
        let unread = store.get(&key).await?;
        assert!(
            tokio::time::timeout(Duration::from_millis(5), listing.try_next())
                .await??
                .is_none()
        );
        drop(unread);
        assert_eq!(store.metrics().list, 2);
        let (page, queued) = tokio::join!(biased; store.list_with_delimiter(None), tokio::time::timeout(
            Duration::from_millis(5), store.get_range(&key, 0..1)));
        assert_eq!(page?.objects.len(), 4);
        assert!(queued.is_err());
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn cancelled_frames_leave_no_backlog() -> anyhow::Result<()> {
        let mut config = fixed();
        config.latency_ms = Some(0);
        config.total_mib_s = NonZeroU32::new(1);
        config.network.shard_mib_s = NonZeroU32::new(1);
        let store = store(config).await?;
        let key = Path::from("a/one");
        let pending =
            futures::future::try_join_all((0..128).map(|_| store.get_range(&key, 0..8192)));
        assert!(
            tokio::time::timeout(Duration::from_millis(3), pending)
                .await
                .is_err()
        );
        assert_eq!(store.metrics().active, 0);
        let start = Instant::now();
        store.get_range(&key, 0..8192).await?;
        elapsed(start, 7);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn global_queue_cannot_bank_shard_capacity() -> anyhow::Result<()> {
        let mut config = fixed();
        config.latency_ms = Some(0);
        config.total_mib_s = NonZeroU32::new(2);
        config.network.shards = NonZeroUsize::new(1024);
        config.network.shard_mib_s = NonZeroU32::new(1);
        config.network.burst_ms = Some(0);
        let store = store(config).await?;
        let mut keys = Vec::new();
        for i in 0..12 {
            let key = Path::from(format!("background-{i}"));
            store.put(&key, vec![0; 8192].into()).await?;
            keys.push(key);
        }
        let background =
            futures::future::try_join_all(keys.iter().map(|key| store.get_range(key, 0..8192)));
        let read = || async {
            store.get_range(&Path::from("a/one"), 0..8192).await?;
            Ok::<_, object_store::Error>(Instant::now())
        };
        let (_, first, second) = tokio::try_join!(biased; background, read(), read())?;
        // 8 KiB at 1 MiB/s takes 7.8125 ms, allowing for timer rounding.
        let gap = second.duration_since(first);
        assert!(gap >= Duration::from_millis(7), "shard gap {gap:?}");
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn distribution_uses_operation_samples_and_rate_overrides() -> anyhow::Result<()> {
        let profile = tempfile::NamedTempFile::new()?;
        std::fs::write(
            profile.path(),
            r#"{"get_ms":[32],"head_ms":[7],"list_ms":[53],"connection_mib_s":1}"#,
        )?;
        let key = Path::from("a/one");
        for (rate, body_ms) in [(None, 4000), (NonZeroU32::new(2), 2000)] {
            let store = store(Config {
                mode: Mode::Distribution,
                profile: Some(profile.path().into()),
                connection_mib_s: rate,
                ..Config::default()
            })
            .await?;
            let start = Instant::now();
            store.head(&key).await?;
            elapsed(start, 7);
            let start = Instant::now();
            store.list(None).try_collect::<Vec<_>>().await?;
            elapsed(start, 53);
            let start = Instant::now();
            let body = store.get(&key).await?;
            elapsed(start, 32);
            let start = Instant::now();
            body.bytes().await?;
            elapsed(start, body_ms);
        }
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn bundled_distribution_replays_gets_independently_of_metadata() -> anyhow::Result<()> {
        let config = Config {
            mode: Mode::Distribution,
            seed: Some(42),
            ..Config::default()
        };
        let a = store(config.clone()).await?;
        let b = store(config).await?;
        let key = Path::from("a/one");
        let mut delays = Vec::new();
        for _ in 0..8 {
            let start = Instant::now();
            drop(a.get(&key).await?);
            let delay = start.elapsed();
            delays.push(delay);
            b.head(&key).await?;
            b.list(None).try_collect::<Vec<_>>().await?;
            let start = Instant::now();
            drop(b.get(&key).await?);
            assert_eq!(start.elapsed(), delay);
        }
        assert!(delays.windows(2).any(|pair| pair[0] != pair[1]));
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn local_preserves_backing_chunks() -> anyhow::Result<()> {
        let store = store(Config {
            mode: Mode::Local,
            ..Config::default()
        })
        .await?;
        let mut body = store.get(&Path::from("a/one")).await?.into_stream();
        assert_eq!(body.try_next().await?.map(|b| b.len()), Some(4 << 20));
        assert_eq!(store.metrics().get, 0);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn concurrent_gets_share_global_and_shard_limits() -> anyhow::Result<()> {
        for (global, shard, target) in [
            (None, None, 145),
            (Some(1), None, 270),
            (None, Some(1), 270),
            (Some(1), Some(1), 270),
        ] {
            let mut config = fixed();
            config.total_mib_s = global.and_then(NonZeroU32::new);
            config.network.shard_mib_s = shard.and_then(NonZeroU32::new);
            let store = store(config).await?;
            let key = Path::from("a/one");
            let start = Instant::now();
            let (a, b) = tokio::try_join!(
                store.get_range(&key, 0..131072),
                store.get_range(&key, 131072..262144)
            )?;
            elapsed(start, target);
            assert_eq!(a.len() + b.len(), 262144);
            assert_eq!(store.metrics().peak_inflight, 2);
            assert_eq!(store.metrics().bytes, 262144);
            assert_eq!(store.metrics().active, 0);
        }
        Ok(())
    }

    // Run explicitly on an idle host. Timer slack is invisible with paused time.
    #[tokio::test]
    #[ignore = "wall-clock throughput depends on host load"]
    async fn sustained_shared_throughput() -> anyhow::Result<()> {
        let mut config = fixed();
        config.latency_ms = Some(0);
        config.connection_mib_s = NonZeroU32::new(125);
        config.total_mib_s = NonZeroU32::new(64);
        let store = store(config).await?;
        let key = Path::from("a/one");
        let start = Instant::now();
        let bodies =
            futures::future::try_join_all((0..8).map(|_| store.get_range(&key, 0..4 << 20)))
                .await?;
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!(bodies.len(), 8);
        let rate = 32.0 / seconds;
        eprintln!("Shared throughput {rate:.2} MiB/s");
        assert!((57.6..=65.0).contains(&rate), "{rate} MiB/s");
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn long_read_cannot_bank_bandwidth_behind_short_reads() -> anyhow::Result<()> {
        let mut config = fixed();
        config.total_mib_s = NonZeroU32::new(2);
        let store = store(config).await?;
        let key = Path::from("a/one");
        let short = futures::future::try_join_all((0..7).map(|_| store.get_range(&key, 0..131072)));
        let start = Instant::now();
        tokio::try_join!(store.get_range(&key, 0..1048576), short)?;
        // Eight equal shares for 512 KiB of time at 1 MiB/s, then the long
        // stream must take another 875 ms for its remaining 896 KiB.
        let ms = start.elapsed().as_millis();
        assert!((1380..=1430).contains(&ms), "mixed read elapsed {ms} ms");
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn cancelled_stream_releases_link_and_starts_idle_timer() -> anyhow::Result<()> {
        let mut config = fixed();
        config.total_mib_s = NonZeroU32::new(1);
        config.max_connections = NonZeroUsize::new(1);
        config.network.cold_extra_ms = Some(40);
        config.network.cold_after_ms = NonZeroU32::new(30);
        let store = store(config).await?;
        let key = Path::from("a/one");
        let mut stream = store.get(&key).await?.into_stream();
        for _ in 0..3 {
            assert!(stream.try_next().await?.is_some());
        }
        assert!(
            tokio::time::timeout(Duration::from_millis(1), stream.try_next())
                .await
                .is_err()
        );
        drop(stream);
        assert_eq!(store.metrics().active_gets, 0);
        let start = Instant::now();
        store.get_range(&key, 0..131072).await?;
        elapsed(start, 145);
        // Cancel again and let this key expire without another read in between.
        let mut stream = store.get(&key).await?.into_stream();
        assert!(stream.try_next().await?.is_some());
        drop(stream);
        tokio::time::sleep(Duration::from_millis(31)).await;
        let start = Instant::now();
        store.get_range(&key, 0..131072).await?;
        elapsed(start, 185);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn dropping_body_releases_slot() -> anyhow::Result<()> {
        let mut config = fixed();
        config.max_connections = NonZeroUsize::new(1);
        let store = store(config).await?;
        let key = Path::from("a/one");
        let get = store.get(&key).await?;
        assert!(
            tokio::time::timeout(Duration::from_millis(40), store.head(&key))
                .await
                .is_err()
        );
        drop(get);
        store.head(&key).await?;
        assert_eq!(store.metrics().active, 0);
        let empty = Path::from("empty");
        store.put(&empty, Vec::new().into()).await?;
        let result = store.get(&empty).await?;
        assert_eq!(store.metrics().active, 0);
        assert!(result.bytes().await?.is_empty());
        assert_eq!(store.metrics().connections, 1);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn logical_slots_and_cold_reads_charge_only_on_first_use() -> anyhow::Result<()> {
        let mut config = fixed();
        config.network = Network {
            connection_setup_ms: Some(10),
            cold_extra_ms: Some(60),
            cold_after_ms: NonZeroU32::new(50),
            ..Default::default()
        };
        let store = store(config).await?;
        let key = Path::from("a/one");
        let start = Instant::now();
        store.get_range(&key, 0..131072).await?;
        elapsed(start, 215);
        let start = Instant::now();
        store.get_range(&key, 0..131072).await?;
        elapsed(start, 145);
        tokio::time::sleep(Duration::from_millis(51)).await;
        let start = Instant::now();
        store.get_range(&key, 0..131072).await?;
        elapsed(start, 205);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn prefix_shares_one_jitter_draw_and_concurrency_limit() -> anyhow::Result<()> {
        let mut config = fixed();
        config.network = Network {
            shards: NonZeroUsize::new(16),
            prefix_depth: Some(1),
            shard_jitter_ms: Some(50),
            shard_window_ms: NonZeroU32::new(5000),
            shard_connections: NonZeroUsize::new(1),
            ..Default::default()
        };
        let store = store(config).await?;
        let (a, b) = (Path::from("a/one"), Path::from("a/two"));
        let start = Instant::now();
        tokio::try_join!(store.head(&a), store.head(&b))?;
        let metrics = store.metrics();
        assert_eq!(metrics.peak_inflight, 1);
        assert_eq!(metrics.extra_delay_us % 2000, 0);
        assert!(metrics.queue_us >= 20000);
        elapsed(start, 40 + metrics.extra_delay_us / 1000);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn head_and_list_charge_independent_page_latencies() -> anyhow::Result<()> {
        let mut config = fixed();
        config.head_latency_ms = Some(7);
        config.list_latency_ms = Some(43);
        config.network.list_page_size = NonZeroUsize::new(2);
        let store = store(config).await?;
        let start = Instant::now();
        assert!(matches!(
            store.get(&Path::from("missing")).await,
            Err(object_store::Error::NotFound { .. })
        ));
        elapsed(start, 20);
        let start = Instant::now();
        store.head(&Path::from("a/two")).await?;
        elapsed(start, 7);
        let start = Instant::now();
        assert_eq!(store.list(None).try_collect::<Vec<_>>().await?.len(), 3);
        elapsed(start, 86);
        assert_eq!(
            store
                .list(Some(&Path::from("missing")))
                .try_collect::<Vec<_>>()
                .await?
                .len(),
            0
        );
        assert_eq!(store.metrics().list, 3);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn profile_setup_applies_once_per_slot_unless_overridden() -> anyhow::Result<()> {
        let profile = tempfile::NamedTempFile::new()?;
        std::fs::write(
            profile.path(),
            serde_json::to_vec(&serde_json::json!({
                "profile_version": 2, "seed": 1, "connection_setup_ms": 24,
                "training": {"measurement_windows": [["test", 1], ["test", 2]]},
                "bands": [{"max_bytes": 4096, "observations": 1,
                    "samples": [[10000, 0, 0, 4096, 1, 4096]], "concurrency": []}]
            }))?,
        )?;
        for (setup, first_ms) in [(None, 34), (Some(0), 10), (Some(8), 18)] {
            let store = store(Config {
                profile: Some(profile.path().into()),
                network: Network {
                    connection_setup_ms: setup,
                    ..Default::default()
                },
                ..Config::default()
            })
            .await?;
            for ms in [first_ms, 10] {
                let start = Instant::now();
                store.get_range(&Path::from("a/one"), 0..4096).await?;
                elapsed(start, ms);
            }
        }
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn steady_state_burst_uses_the_shared_load_band() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("profile.json");
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "profile_version": 1, "seed": 1, "steady_state": true,
                "training": {"measurement_windows": [["test", 1], ["test", 2]]},
                "bands": [{"max_bytes": 1024, "observations": 2,
                    "samples": [[10000, 0, 0, 128, 1],[30000, 0, 0, 128, 1]],
                    "concurrency": [
                        {"max_inflight": 1, "observations": 1, "samples": [[10000, 0, 0, 128, 1]]},
                        {"max_inflight": 4, "observations": 1, "samples": [[30000, 0, 0, 128, 1]]}
                    ]}]
            }))?,
        )?;
        let store = store(Config {
            profile: Some(path),
            ..Config::default()
        })
        .await?;
        let key = Path::from("a/one");
        let start = Instant::now();
        tokio::try_join!(
            store.get_range(&key, 0..128),
            store.get_range(&key, 128..256)
        )?;
        elapsed(start, 30);
        let start = Instant::now();
        store.get_range(&key, 0..128).await?;
        elapsed(start, 10);
        assert_eq!(store.metrics().get_bands, [(1, 1), (4, 2)].into());
        // The draw happens after the 1 ms load window and before the 10 ms header.
        assert!(
            tokio::time::timeout(Duration::from_millis(5), store.get_range(&key, 0..128))
                .await
                .is_err()
        );
        assert_eq!(store.metrics().get_bands, [(1, 2), (4, 2)].into());
        assert_eq!(store.metrics().active, 0);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn first_chunk_can_split_or_span_frames() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("profile.json");
        std::fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({
                "profile_version": 2, "seed": 1,
                "training": {"measurement_windows": [["test", 1], ["test", 2]]},
                "bands": [{"max_bytes": 4096, "observations": 1,
                    "samples": [[10000, 1000, 9000, 4096, 1, 1024]], "concurrency": []},
                    {"max_bytes": 32768, "observations": 1,
                    "samples": [[10000, 5000, 80000, 32768, 1, 16384]], "concurrency": []}]
            }))?,
        )?;
        let store = store(Config {
            profile: Some(path),
            ..Config::default()
        })
        .await?;
        let start = Instant::now();
        let mut small = store
            .get_opts(
                &Path::from("a/one"),
                object_store::GetOptions {
                    range: Some((0..4096).into()),
                    ..Default::default()
                },
            )
            .await?
            .into_stream();
        for (bytes, ms) in [(1024, 11), (3072, 20)] {
            assert_eq!(
                small.try_next().await?.map(|frame| frame.len()),
                Some(bytes)
            );
            elapsed(start, ms);
        }
        assert!(small.try_next().await?.is_none());
        let start = Instant::now();
        let mut stream = store
            .get_opts(
                &Path::from("a/one"),
                object_store::GetOptions {
                    range: Some((0..32768).into()),
                    ..Default::default()
                },
            )
            .await?
            .into_stream();
        for ms in [15, 15, 55, 95] {
            assert_eq!(
                stream.try_next().await?.map(|frame| frame.len()),
                Some(8192)
            );
            elapsed(start, ms);
        }
        let mut delayed = store.get(&Path::from("a/one")).await?.into_stream();
        assert!(delayed.try_next().await?.is_some());
        tokio::time::sleep(Duration::from_millis(200)).await;
        let resumed = Instant::now();
        for _ in 0..3 {
            assert!(delayed.try_next().await?.is_some());
        }
        assert_eq!(resumed.elapsed(), Duration::ZERO);
        assert_eq!(store.metrics().late_frames, 0);
        Ok(())
    }

    #[tokio::test(start_paused = true)]
    async fn distant_ranges_cost_separate_gets() -> anyhow::Result<()> {
        let store = store(Config::default()).await?;
        let ranges = [0..128, 1024..2048, (3 << 20)..(3 << 20) + 256];
        let reads = store.get_ranges(&Path::from("a/one"), &ranges).await?;
        assert_eq!(
            reads.iter().map(|r| r.len()).collect::<Vec<_>>(),
            [128, 1024, 256]
        );
        assert_eq!(store.metrics().get, 2);
        assert_eq!(store.metrics().bytes, 2048 + 256);
        Ok(())
    }
}
