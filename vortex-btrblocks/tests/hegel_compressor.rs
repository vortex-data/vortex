// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Property-based tests for [`BtrBlocksCompressor`] across nested schemas, unsampled and sampled
//! length regimes, `CORE` edition allowlists, `exclude_schemes`, and [`ChildPolicy`] overrides.

#![allow(clippy::cast_possible_truncation, clippy::tests_outside_test_module)]

use std::f64::consts::FRAC_1_SQRT_2;
use std::fmt;
use std::sync::Arc;
use std::sync::LazyLock;

use hegel::TestCase;
use hegel::generators as gs;
use vortex_array::ArrayContext;
use vortex_array::ArrayId;
use vortex_array::ArrayRef;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::DecimalArray;
use vortex_array::arrays::FixedSizeListArray;
use vortex_array::arrays::ListArray;
use vortex_array::arrays::ListViewArray;
use vortex_array::arrays::MapArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::StructArray;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::compute::conformance::hegel::EncodingCheckOptions;
use vortex_array::compute::conformance::hegel::check_encoding_roundtrip_and_ops;
use vortex_array::compute::conformance::hegel::draw_bool_pattern;
use vortex_array::compute::conformance::hegel::draw_validity_for;
use vortex_array::display::EncodingSummaryExtractor;
use vortex_array::display::MetadataExtractor;
use vortex_array::display::TreeContext;
use vortex_array::display::TreeExtractor;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::FieldNames;
use vortex_array::dtype::MapDType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::serde::SerializeOptions;
use vortex_array::validity::Validity;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::ChildDecision;
use vortex_btrblocks::ChildKind;
use vortex_btrblocks::ChildPolicy;
use vortex_btrblocks::ChildRequest;
use vortex_btrblocks::SchemeExt;
use vortex_btrblocks::SchemeId;
use vortex_btrblocks::schemes::float::ALPScheme;
use vortex_btrblocks::schemes::integer::SequenceScheme;
use vortex_btrblocks::schemes::integer::ZigZagScheme;
use vortex_btrblocks::schemes::string::FSSTScheme;
use vortex_btrblocks::schemes::string::OnPairScheme;
use vortex_buffer::BitBuffer;
use vortex_buffer::Buffer;
use vortex_edition::ComponentKind;
use vortex_edition::EDITION_DECLARATIONS;
use vortex_edition::EDITION_FAMILIES;
use vortex_edition::EditionId;
use vortex_edition::EditionSession;
use vortex_edition::EditionSessionExt;
use vortex_edition::declarations::core::CORE_2025_05_0;
use vortex_edition::declarations::core::CORE_2025_10_0;
use vortex_edition::declarations::core::CORE_2026_08_2;
use vortex_edition::declarations::core::CORE_2026_08_3;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_session::VortexSession;
use vortex_utils::aliases::hash_set::HashSet;

fn build_edition_session(edition: EditionId) -> VortexSession {
    let session = VortexSession::empty().with::<EditionSession>();
    vortex_array::initialize(&session);
    vortex_alp::initialize(&session);
    vortex_datetime_parts::initialize(&session);
    vortex_decimal_byte_parts::initialize(&session);
    vortex_elias_fano::initialize(&session);
    vortex_fastlanes::initialize(&session);
    vortex_fsst::initialize(&session);
    vortex_onpair::initialize(&session);
    vortex_sequence::initialize(&session);
    vortex_sparse::initialize(&session);
    vortex_zigzag::initialize(&session);
    #[cfg(feature = "pco")]
    vortex_pco::initialize(&session);
    #[cfg(feature = "zstd")]
    vortex_zstd::initialize(&session);

    for family in EDITION_FAMILIES {
        session
            .editions()
            .declare_family(family)
            .vortex_expect("declare family");
    }
    for declaration in EDITION_DECLARATIONS {
        session
            .register_edition(declaration)
            .vortex_expect("register edition");
    }
    session
        .enable_edition(edition)
        .vortex_expect("enable core edition");
    session
}

static EDITION_SESSIONS: LazyLock<[VortexSession; 4]> = LazyLock::new(|| {
    [
        build_edition_session(CORE_2025_05_0),
        build_edition_session(CORE_2025_10_0),
        build_edition_session(CORE_2026_08_2),
        build_edition_session(CORE_2026_08_3),
    ]
});

#[derive(Debug)]
struct KeepAllChildren;

impl ChildPolicy for KeepAllChildren {
    fn decide(&self, _request: &ChildRequest<'_>) -> ChildDecision {
        ChildDecision::Keep
    }
}

#[derive(Debug)]
struct KeepValidityChildren;

impl ChildPolicy for KeepValidityChildren {
    fn decide(&self, request: &ChildRequest<'_>) -> ChildDecision {
        match request.kind {
            ChildKind::Validity => ChildDecision::Keep,
            _ => request.requested,
        }
    }
}

struct ExactNbytesExtractor;

impl TreeExtractor<ArrayRef, TreeContext> for ExactNbytesExtractor {
    fn write_header(
        &self,
        array: &ArrayRef,
        _ctx: &TreeContext,
        f: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(f, " nbytes={}", array.nbytes())
    }
}

fn render_tree(array: &ArrayRef) -> String {
    format!(
        "{}",
        array
            .tree_display_builder()
            .with(EncodingSummaryExtractor)
            .with(ExactNbytesExtractor)
            .with(MetadataExtractor)
    )
}

fn serialized_encoding_ids(
    array: &ArrayRef,
    session: &VortexSession,
) -> VortexResult<HashSet<ArrayId>> {
    let array_ctx = ArrayContext::empty();
    drop(array.serialize(&array_ctx, session, &SerializeOptions::default())?);
    Ok(array_ctx.to_ids().into_iter().collect())
}

fn collect_encoding_ids(array: &ArrayRef, out: &mut HashSet<ArrayId>) {
    out.insert(array.encoding_id());
    for child in array.children() {
        collect_encoding_ids(&child, out);
    }
}

fn draw_nullability(tc: &TestCase) -> Nullability {
    if tc.draw(gs::booleans()) {
        Nullability::Nullable
    } else {
        Nullability::NonNullable
    }
}

fn draw_leaf_array(
    tc: &TestCase,
    len: usize,
    nullability: Nullability,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let validity = draw_validity_for(tc, nullability, len);
    let mask = validity.execute_mask(len, ctx)?;
    match tc.draw(gs::integers::<u8>().max_value(5)) {
        // Structured integers (arithmetic sequence, runs, sparse outliers, signed small, or random)
        0 => {
            let mode = tc.draw(gs::integers::<u8>().max_value(4));
            let base = tc.draw(gs::integers::<i32>().min_value(-10_000).max_value(10_000));
            let step = tc.draw(gs::integers::<i32>().min_value(-7).max_value(7));
            let values: Vec<i32> = match mode {
                0 => (0..len)
                    .map(|i| base.wrapping_add(step.wrapping_mul(i as i32)))
                    .collect(),
                1 => (0..len)
                    .map(|i| base.wrapping_add((i / 6) as i32))
                    .collect(),
                2 => (0..len)
                    .map(|i| if i % 19 == 0 { base ^ 0x5555 } else { base })
                    .collect(),
                3 => (0..len).map(|i| ((i as i32) % 31) - 15).collect(),
                _ => (0..len)
                    .map(|i| {
                        // Mix small draws with deterministic mixing so sampled lengths stay fast.
                        base.wrapping_mul((i as i32).wrapping_add(1)) ^ (i as i32)
                    })
                    .collect(),
            };
            Ok(PrimitiveArray::new(Buffer::from(values), validity).into_array())
        }
        // Decimal-like / low-cardinality / special floats
        1 => {
            let mode = tc.draw(gs::integers::<u8>().max_value(2));
            let values: Vec<f64> = match mode {
                0 => (0..len)
                    .map(|i| ((i % 250) as i32 - 125) as f64 / 100.0)
                    .collect(),
                1 => {
                    const SPECIALS: [f64; 5] = [0.0, -0.0, 1.25, -3.5, f64::NAN];
                    (0..len).map(|i| SPECIALS[i % SPECIALS.len()]).collect()
                }
                _ => (0..len).map(|i| (i as f64) * FRAC_1_SQRT_2).collect(),
            };
            Ok(PrimitiveArray::new(Buffer::from(values), validity).into_array())
        }
        // Bool
        2 => {
            let bits = draw_bool_pattern(tc, len);
            Ok(BoolArray::new(BitBuffer::from_iter(bits), validity).into_array())
        }
        // Decimal
        3 => {
            let dec = DecimalDType::new(10, 2);
            let offset = tc.draw(gs::integers::<i64>().min_value(-50_000).max_value(50_000));
            let values: Vec<i64> = (0..len)
                .map(|i| offset + ((i as i64 % 500) - 250))
                .collect();
            Ok(DecimalArray::new(Buffer::from(values), dec, validity, ctx).into_array())
        }
        // Structured UTF-8 strings (FSST / OnPair / Dict habitat)
        4 => {
            const TEMPLATES: [&str; 5] = [
                "https://example.com/item/",
                "user@vortex.dev/",
                "",
                "short",
                "utf8_你好_segment_",
            ];
            let strings: Vec<String> = (0..len)
                .map(|i| format!("{}{:03}", TEMPLATES[i % TEMPLATES.len()], i % 29))
                .collect();
            Ok(VarBinViewArray::from_iter(
                strings
                    .iter()
                    .enumerate()
                    .map(|(i, s)| mask.value(i).then_some(s.as_str())),
                DType::Utf8(nullability),
            )
            .into_array())
        }
        // Binary blobs
        _ => {
            const BLOBS: [&[u8]; 4] = [
                b"",
                b"\x00\x01\x02\x03",
                b"binary_payload_prefix_0123456789",
                b"\xDE\xAD\xBE\xEF\x00\xFF",
            ];
            Ok(VarBinViewArray::from_iter(
                (0..len).map(|i| mask.value(i).then_some(BLOBS[i % BLOBS.len()])),
                DType::Binary(nullability),
            )
            .into_array())
        }
    }
}

fn draw_nested_array(
    tc: &TestCase,
    len: usize,
    depth: usize,
    ctx: &mut ExecutionCtx,
) -> VortexResult<ArrayRef> {
    let nullability = draw_nullability(tc);
    if depth == 0 || tc.draw(gs::integers::<u8>().max_value(2)) == 0 {
        return draw_leaf_array(tc, len, nullability, ctx);
    }

    let validity = draw_validity_for(tc, nullability, len);
    match tc.draw(gs::integers::<u8>().max_value(4)) {
        // Struct (1..=2 fields)
        0 => {
            let num_fields = tc.draw(gs::integers::<usize>().min_value(1).max_value(2));
            let mut names = Vec::with_capacity(num_fields);
            let mut dtypes = Vec::with_capacity(num_fields);
            let mut children = Vec::with_capacity(num_fields);
            for field_idx in 0..num_fields {
                let child = draw_nested_array(tc, len, depth - 1, ctx)?;
                names.push(Arc::from(format!("f{field_idx}")));
                dtypes.push(child.dtype().clone());
                children.push(child);
            }
            let fields = StructFields::new(FieldNames::from(names), dtypes);
            Ok(StructArray::try_new_with_dtype(children, fields, len, validity)?.into_array())
        }
        // FixedSizeList
        1 => {
            let list_size = tc.draw(gs::integers::<u32>().min_value(1).max_value(2));
            let elements = draw_nested_array(tc, len * list_size as usize, depth - 1, ctx)?;
            Ok(FixedSizeListArray::try_new(elements, list_size, validity, len)?.into_array())
        }
        // List (offsets)
        2 => {
            let max_item = if len > 64 { 2usize } else { 3usize };
            let mut offsets = Vec::with_capacity(len + 1);
            let mut cursor = 0u32;
            offsets.push(cursor);
            for i in 0..len {
                cursor += ((i % (max_item + 1)) as u32).min(max_item as u32);
                offsets.push(cursor);
            }
            let elements = draw_nested_array(tc, cursor as usize, depth - 1, ctx)?;
            let offsets_arr = PrimitiveArray::new(Buffer::from(offsets), Validity::NonNullable);
            Ok(ListArray::try_new(elements, offsets_arr.into_array(), validity, ctx)?.into_array())
        }
        // ListView (offsets + sizes)
        3 => {
            let max_item = if len > 64 { 2usize } else { 3usize };
            let mut offsets = Vec::with_capacity(len);
            let mut sizes = Vec::with_capacity(len);
            let mut cursor = 0u32;
            for i in 0..len {
                let size = (i % (max_item + 1)) as u32;
                offsets.push(cursor);
                sizes.push(size);
                cursor += size;
            }
            let elements = draw_nested_array(tc, cursor as usize, depth - 1, ctx)?;
            Ok(ListViewArray::new(
                elements,
                PrimitiveArray::new(Buffer::from(offsets), Validity::NonNullable).into_array(),
                PrimitiveArray::new(Buffer::from(sizes), Validity::NonNullable).into_array(),
                validity,
                ctx,
            )
            .into_array())
        }
        // Map (non-nullable keys + nested values inside ListView<Struct{key, value}>)
        _ => {
            let max_entries = if len > 64 { 1usize } else { 2usize };
            let mut offsets = Vec::with_capacity(len);
            let mut sizes = Vec::with_capacity(len);
            let mut cursor = 0u32;
            for i in 0..len {
                let size = (i % (max_entries + 1)) as u32;
                offsets.push(cursor);
                sizes.push(size);
                cursor += size;
            }
            let total_entries = cursor as usize;
            let keys = PrimitiveArray::new(
                Buffer::from_iter((0..total_entries).map(|i| i as i32)),
                Validity::NonNullable,
            )
            .into_array();
            let vals = draw_nested_array(tc, total_entries, depth - 1, ctx)?;
            let map_dtype = MapDType::try_new(keys.dtype().clone(), vals.dtype().clone(), false)?;
            let entry_fields = StructFields::new(
                FieldNames::from(["key", "value"]),
                vec![keys.dtype().clone(), vals.dtype().clone()],
            );
            let entry_struct = StructArray::try_new_with_dtype(
                vec![keys, vals],
                entry_fields,
                total_entries,
                Validity::NonNullable,
            )?
            .into_array();
            let entries = ListViewArray::new(
                entry_struct,
                PrimitiveArray::new(Buffer::from(offsets), Validity::NonNullable).into_array(),
                PrimitiveArray::new(Buffer::from(sizes), Validity::NonNullable).into_array(),
                validity,
                ctx,
            );
            Ok(MapArray::try_new(map_dtype, entries)?.into_array())
        }
    }
}

#[hegel::test(test_cases = 20, print_blob = true)]
fn test_btrblocks_hegel_compressor(tc: TestCase) {
    let edition_idx = tc.draw(gs::integers::<usize>().max_value(EDITION_SESSIONS.len() - 1));
    let session = &EDITION_SESSIONS[edition_idx];
    let mut ctx = session.create_execution_ctx();

    // Span both unsampled (0..=64) and sampled (1025..=2200) length regimes.
    let sampled = tc.draw(gs::integers::<u8>().max_value(2)) == 0;
    let len = if sampled {
        tc.draw(gs::integers::<usize>().min_value(1025).max_value(2200))
    } else {
        tc.draw(gs::integers::<usize>().max_value(64))
    };
    let max_depth = if sampled { 2 } else { 3 };
    let depth = tc.draw(gs::integers::<usize>().max_value(max_depth));
    let input = draw_nested_array(&tc, len, depth, &mut ctx).vortex_expect("draw nested array");

    let mut builder = BtrBlocksCompressorBuilder::from_session(session);

    // Randomly exclude schemes whose produced encoding is unique so exclusion compliance is exact.
    let excludable: [(SchemeId, &str); 5] = [
        (FSSTScheme.id(), "vortex.fsst"),
        (OnPairScheme::default().id(), "vortex.onpair"),
        (ALPScheme.id(), "vortex.alp"),
        (ZigZagScheme.id(), "vortex.zigzag"),
        (SequenceScheme.id(), "vortex.sequence"),
    ];
    let mut excluded_ids = Vec::new();
    let mut forbidden_encodings = Vec::new();
    for (scheme_id, encoding_name) in excludable {
        if tc.draw(gs::booleans()) {
            excluded_ids.push(scheme_id);
            forbidden_encodings.push(encoding_name);
        }
    }
    if !excluded_ids.is_empty() {
        builder = builder.exclude_schemes(excluded_ids);
    }

    builder = match tc.draw(gs::integers::<u8>().max_value(2)) {
        0 => builder,
        1 => builder.with_child_policy(Arc::new(KeepAllChildren)),
        _ => builder.with_child_policy(Arc::new(KeepValidityChildren)),
    };
    let compressor = builder.build();

    let compressed = compressor
        .compress(&input, &mut ctx)
        .vortex_expect("compress");
    let compressed_again = compressor
        .compress(&input, &mut ctx)
        .vortex_expect("compress second pass");

    // 1. Determinism across repeated compress calls.
    assert_eq!(
        compressed.nbytes(),
        compressed_again.nbytes(),
        "nbytes differed across repeated compress calls"
    );
    assert_eq!(
        render_tree(&compressed),
        render_tree(&compressed_again),
        "encoding tree differed across repeated compress calls"
    );

    // 2. Strict edition allowlist & exclude_schemes compliance on every output node (#12204, #12255).
    // Editions govern serialized array IDs (e.g. uniform BitPacked uses `fastlanes.bitpacked.v2`
    // in memory but serializes as `fastlanes.bitpacked` under older core editions).
    let input_serialized =
        serialized_encoding_ids(&input, session).vortex_expect("serialize input");
    let output_serialized =
        serialized_encoding_ids(&compressed, session).vortex_expect("serialize compressed");
    let edition_allowed: HashSet<ArrayId> = session
        .enabled_component_ids(ComponentKind::Array)
        .into_iter()
        .collect();
    for id in &output_serialized {
        assert!(
            edition_allowed.contains(id) || input_serialized.contains(id),
            "compressor emitted disallowed serialized encoding {id} outside edition allowlist\n{}",
            render_tree(&compressed)
        );
    }
    let mut output_ids = HashSet::new();
    collect_encoding_ids(&compressed, &mut output_ids);
    for id in output_ids.iter().chain(output_serialized.iter()) {
        for &forbidden in &forbidden_encodings {
            assert_ne!(
                id.as_ref(),
                forbidden,
                "compressor emitted excluded scheme encoding {forbidden}\n{}",
                render_tree(&compressed)
            );
        }
    }

    // 3. Roundtrip, scalar probes, serde, compare, and chained slice/take/filter/mask parity.
    let options = EncodingCheckOptions {
        serde_roundtrip: true,
        compare: true,
        max_ops: 2,
        max_scalar_probes: 4,
    };
    check_encoding_roundtrip_and_ops(&tc, &compressed, &input, &options, &mut ctx)
        .vortex_expect("btrblocks compressed output failed harness check");
}
