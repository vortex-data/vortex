// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::num::NonZeroU16;
use std::panic;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::Once;

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use vortex::editions::ComponentKind;
use vortex::editions::EditionSessionExt;
use vortex::expr::Expression;
use vortex::layout::layouts::flat::writer::FlatLayoutStrategy;
use vortex_array::ArrayPlugin;
use vortex_array::ArrayRef;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::Union;
use vortex_array::dtype::DType;
use vortex_array::dtype::StructFields;
use vortex_btrblocks::BtrBlocksCompressorBuilder;
use vortex_btrblocks::CompressionSessionExt;
use vortex_btrblocks::SchemeExt;
use vortex_expr::arbitrary::filter_expr;
use vortex_expr::arbitrary::projection_expr;
use vortex_file::VortexWriteOptions;
use vortex_file::WriteOptionsSessionExt;
use vortex_file::WriteStrategyBuilder;
use vortex_utils::aliases::DefaultHashBuilder;
use vortex_utils::aliases::hash_set::HashSet;

use crate::FUZZ_FILE_ARRAY_MAX_LEN;
use crate::SESSION;
use crate::array::arbitrary_array;

#[derive(Debug, Clone, Copy)]
pub struct WriteSettings {
    pub scheme_mask: u32,
    pub row_block_size: u16,
    pub dict_max_bytes: u16,
    pub file_statistics: bool,
    pub include_padding: bool,
    pub disable_editions: bool,
    pub data_block_target_bytes: Option<NonZeroU16>,
    pub max_variable_length_statistics_size: u16,
    pub unrestricted: bool,
}

impl<'a> Arbitrary<'a> for WriteSettings {
    #[expect(clippy::cast_possible_truncation)]
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        // tight packing gives roughly same distribution but less entropy consumption
        let first = u64::arbitrary(u)?;
        let second = u64::arbitrary(u)?;
        Ok(Self {
            scheme_mask: first as u32,
            // When entropy is exhausted, first and second return 0.
            // We don't want row_block_size to be 1 in this case since this
            // produces very slow inputs.
            row_block_size: 8192 - ((first >> 32) as u16 & 0x1fff),
            dict_max_bytes: (first >> 45) as u16,
            file_statistics: first & 1 << 61 != 0,
            include_padding: first & 1 << 62 != 0,
            disable_editions: first & 1 << 63 != 0,
            data_block_target_bytes: NonZeroU16::new(second as u16),
            max_variable_length_statistics_size: (second >> 16) as u16 & 0x3ff,
            unrestricted: second & 1 << 26 != 0,
        })
    }
}

impl WriteSettings {
    pub fn write_options(&self) -> VortexWriteOptions {
        let excluded = SESSION
            .compression()
            .schemes()
            .iter()
            .enumerate()
            .filter(|(index, _)| self.scheme_mask >> (index % 32) & 1 != 0)
            .map(|(_, scheme)| scheme.id())
            .collect::<Vec<_>>();
        let mut compressor =
            BtrBlocksCompressorBuilder::from_session(&SESSION).exclude_schemes(excluded);
        if self.disable_editions {
            compressor = compressor.disable_editions();
        }
        if self.unrestricted {
            compressor = compressor.unrestricted();
        }
        let flat = FlatLayoutStrategy::default()
            .with_include_padding(self.include_padding)
            .with_max_variable_length_statistics_size(usize::from(
                self.max_variable_length_statistics_size,
            ));
        let strategy = WriteStrategyBuilder::from_session(&SESSION)
            .with_row_block_size(usize::from(self.row_block_size))
            .with_data_block_target_bytes(
                self.data_block_target_bytes
                    .map(|bytes| u64::from(bytes.get())),
            )
            .with_dict_max_bytes(usize::from(self.dict_max_bytes))
            .with_flat_strategy(Arc::new(flat))
            .with_btrblocks_builder(compressor)
            .build();
        let mut options = SESSION.write_options().with_strategy(strategy);
        if self.disable_editions || self.unrestricted {
            options = options.disable_editions();
        }
        if !self.file_statistics {
            options = options.with_file_statistics(Vec::new());
        }
        options
    }
}

#[derive(Debug)]
pub struct FuzzFileAction {
    pub array: ArrayRef,
    pub projection_expr: Option<Expression>,
    pub filter_expr: Option<Expression>,
    pub write_settings: WriteSettings,
}

impl<'a> Arbitrary<'a> for FuzzFileAction {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        let (array, write_settings) = file_input(u)?;
        let dtype = array.dtype().clone();
        Ok(FuzzFileAction {
            projection_expr: projection_expr(u, &dtype)?,
            filter_expr: filter_expr(u, &array, &mut SESSION.create_execution_ctx())?,
            array,
            write_settings,
        })
    }
}

/// Whether the enabled fuzz editions let a file writer serialize union arrays.
static UNION_WRITABLE: LazyLock<bool> = LazyLock::new(|| {
    SESSION
        .enabled_component_ids(ComponentKind::Array)
        .contains(&ArrayPlugin::id(&Union))
});

pub fn file_input(u: &mut Unstructured<'_>) -> arbitrary::Result<(ArrayRef, WriteSettings)> {
    let array = arbitrary_array(u, 0..=FUZZ_FILE_ARRAY_MAX_LEN)?;
    if !*UNION_WRITABLE && has_union(array.dtype()) {
        return Err(arbitrary::Error::IncorrectFormat);
    }
    let mut write_settings = WriteSettings::arbitrary(u)?;
    write_settings.disable_editions = false;
    write_settings.unrestricted = false;
    Ok((array, write_settings))
}

pub fn report_on_panic(report: fn()) {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let previous = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            report();
            previous(info);
        }));
    });
}

pub fn has_duplicate_field_names(dtype: &DType) -> bool {
    match dtype {
        DType::Struct(struct_dtype, _) => struct_has_duplicate_names(struct_dtype),
        DType::List(elem, _) | DType::FixedSizeList(elem, ..) => has_duplicate_field_names(elem),
        DType::Map(map_dtype, _) => {
            has_duplicate_field_names(&map_dtype.key_dtype())
                || has_duplicate_field_names(&map_dtype.value_dtype())
        }
        DType::Union(variants, _) => variants
            .variants()
            .any(|dtype| has_duplicate_field_names(&dtype)),
        DType::Extension(ext) => has_duplicate_field_names(ext.storage_dtype()),
        _ => false,
    }
}

fn has_union(dtype: &DType) -> bool {
    match dtype {
        DType::Union(..) => true,
        DType::Struct(fields, _) => fields.fields().any(|field| has_union(&field)),
        DType::List(elem, _) | DType::FixedSizeList(elem, ..) => has_union(elem),
        DType::Map(map_dtype, _) => {
            has_union(&map_dtype.key_dtype()) || has_union(&map_dtype.value_dtype())
        }
        DType::Extension(ext) => has_union(ext.storage_dtype()),
        _ => false,
    }
}

fn struct_has_duplicate_names(struct_dtype: &StructFields) -> bool {
    HashSet::<_, DefaultHashBuilder>::from_iter(struct_dtype.names().iter()).len()
        != struct_dtype.names().len()
        || struct_dtype
            .fields()
            .any(|dtype| has_duplicate_field_names(&dtype))
}
