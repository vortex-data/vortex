// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fs;

use super::*;

#[tokio::test]
async fn sql_and_compression_reuse_the_same_local_parquet() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let benchmark = WestermoBenchmark {
        data_url: Url::from_directory_path(dir.path()).expect("absolute temporary directory"),
        local: true,
    };
    let parquet = dir.path().join("parquet");
    fs::create_dir(&parquet)?;
    let samples = parquet.join("samples.parquet");
    fs::write(&samples, b"cached samples")?;

    benchmark.generate_base_data().await?;
    assert_eq!(benchmark.to_parquet_path().await?, samples);
    assert_eq!(fs::read(samples)?, b"cached samples");
    Ok(())
}

#[tokio::test]
async fn leaves_a_custom_directory_untouched() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let parquet = dir.path().join("parquet");
    fs::create_dir(&parquet)?;
    let samples = parquet.join("samples.parquet");
    let sibling = dir.path().join("unrelated");
    fs::create_dir(&sibling)?;

    let url = Url::from_directory_path(dir.path()).expect("absolute temporary directory");
    let benchmark = WestermoBenchmark::new(Some(url.as_str()))?;
    benchmark.generate_base_data().await?;

    assert!(!samples.exists());
    assert!(sibling.is_dir());
    Ok(())
}

#[test]
fn westermo_query_ids_match_the_workload() -> Result<()> {
    let benchmark = WestermoBenchmark::new(None)?;
    let queries = benchmark.queries()?;
    assert_eq!(queries.len(), 15);
    for (id, sql) in queries {
        assert!(sql.contains(&format!("-- Q{id}:")));
    }
    Ok(())
}
