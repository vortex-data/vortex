// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use arbitrary::Arbitrary;
use arbitrary::Unstructured;
use itertools::Itertools;
use vortex::expr::lit;
use vortex::expr::root;
use vortex_array::ArrayRef;
use vortex_array::Canonical;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::bool::BoolArrayExt;
use vortex_array::assert_arrays_eq;
use vortex_error::VortexExpect;
use vortex_expr::ArrayExprExt;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::WriteOptionsSessionExt;

use super::FuzzFileAction;
use super::has_duplicate_field_names;
use crate::RUNTIME;
use crate::SESSION;

/// Inputs to the `file_io` target.
#[derive(Debug)]
pub enum FileRoundTrip {
    /// An arbitrary file with generated write settings and scan expressions.
    File(FuzzFileAction),
    /// A Variant column and an optional input batch boundary.
    Variant {
        array: ArrayRef,
        split_at: Option<usize>,
    },
}

impl<'a> Arbitrary<'a> for FileRoundTrip {
    fn arbitrary(u: &mut Unstructured<'a>) -> arbitrary::Result<Self> {
        // Preserve existing corpus decoding outside the Variant prefix.
        if u.peek_bytes(1) == Some(&[0xff]) {
            u.bytes(1)?;
            return super::variant::arbitrary_file(u);
        }
        Ok(Self::File(u.arbitrary()?))
    }
}

impl FileRoundTrip {
    /// Writes, reopens, and scans the file. Returns false for unsupported schemas.
    pub fn check(self) -> bool {
        let (array_data, split_at, projection_expr, filter_expr, write_options) = match self {
            Self::File(action) => (
                action.array,
                None,
                action.projection_expr,
                action.filter_expr,
                action.write_settings.write_options(),
            ),
            Self::Variant { array, split_at } => {
                (array, split_at, None, None, SESSION.write_options())
            }
        };
        if has_duplicate_field_names(array_data.dtype()) {
            return false;
        }

        let mut ctx = SESSION.create_execution_ctx();
        let expected_array = if filter_expr.is_none() && projection_expr.is_none() {
            array_data.clone()
        } else {
            let bool_mask = array_data
                .clone()
                .apply(&filter_expr.clone().unwrap_or_else(|| lit(true)))
                .vortex_expect("filter expression evaluation should succeed in fuzz test");
            let bool_mask_bool = bool_mask
                .execute::<BoolArray>(&mut ctx)
                .vortex_expect("execute bool");
            let mask = bool_mask_bool.to_mask_fill_null_false(&mut ctx);
            let filtered = array_data
                .filter(mask)
                .vortex_expect("filter operation should succeed in fuzz test");
            filtered
                .apply(&projection_expr.clone().unwrap_or_else(root))
                .vortex_expect("projection expression evaluation should succeed in fuzz test")
        };

        let input = if let Some(split) = split_at {
            let first = array_data.slice(0..split).vortex_expect("valid split");
            let second = array_data
                .slice(split..array_data.len())
                .vortex_expect("valid split");
            ChunkedArray::from_iter([first, second]).into_array()
        } else {
            array_data
        };

        let mut full_buff = Vec::new();
        let _footer = write_options
            .blocking(&*RUNTIME)
            .write(&mut full_buff, input.to_array_iterator())
            .vortex_expect("file write should succeed in fuzz test");

        let file = SESSION
            .open_options()
            .open_buffer(full_buff)
            .vortex_expect("open_buffer should succeed in fuzz test");
        let projection = projection_expr
            .unwrap_or_else(root)
            .bind(file.dtype())
            .and_then(|expr| expr.optimize_recursive())
            .vortex_expect("projection should bind in fuzz test");
        let filter = filter_expr
            .map(|filter| {
                filter
                    .bind(file.dtype())
                    .and_then(|expr| expr.optimize_recursive())
            })
            .transpose()
            .vortex_expect("filter should bind in fuzz test");
        let mut output = file
            .scan()
            .vortex_expect("scan should succeed in fuzz test")
            .with_projection(projection)
            .with_some_filter(filter)
            .into_array_iter(&*RUNTIME)
            .vortex_expect("into_array_iter should succeed in fuzz test")
            .try_collect::<_, Vec<_>, _>()
            .vortex_expect("collect should succeed in fuzz test");

        let output_array = match output.len() {
            0 => Canonical::empty(expected_array.dtype()).into_array(),
            1 => output.pop().vortex_expect("one output"),
            _ => ChunkedArray::from_iter(output).into_array(),
        };

        assert_arrays_eq!(output_array, expected_array, &mut ctx);

        true
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU16;

    use vortex::expr::col;
    use vortex::expr::eq;
    use vortex::expr::lit;
    use vortex::expr::pack;
    use vortex_array::ArrayRef;
    use vortex_array::IntoArray;
    use vortex_array::VortexSessionExecute;
    use vortex_array::arrays::FixedSizeListArray;
    use vortex_array::arrays::ListViewArray;
    use vortex_array::arrays::MapArray;
    use vortex_array::arrays::PrimitiveArray;
    use vortex_array::arrays::StructArray;
    use vortex_array::dtype::DType;
    use vortex_array::dtype::FieldNames;
    use vortex_array::dtype::MapDType;
    use vortex_array::dtype::Nullability;
    use vortex_array::dtype::PType;
    use vortex_array::validity::Validity;
    use vortex_error::VortexResult;

    use super::FileRoundTrip;
    use crate::SESSION;
    use crate::file::FuzzFileAction;
    use crate::file::FuzzFileSession;
    use crate::file::WriteSettings;
    use crate::file::mask_without_dropping;
    use crate::file::run_file_session;

    fn default_write_settings(row_block_size: u16, file_statistics: bool) -> WriteSettings {
        WriteSettings {
            scheme_mask: 0,
            row_block_size,
            dict_max_bytes: 1024,
            file_statistics,
            include_padding: false,
            disable_editions: false,
            data_block_target_bytes: NonZeroU16::new(4096),
            max_variable_length_statistics_size: 64,
            unrestricted: false,
        }
    }

    fn nullable_struct_array() -> VortexResult<ArrayRef> {
        let ids = PrimitiveArray::from_iter([1i32, 2, 3, 4, 5]).into_array();
        let vals = PrimitiveArray::from_option_iter([Some(10i32), None, Some(30), Some(40), None])
            .into_array();
        Ok(StructArray::try_new(
            FieldNames::from(["id", "val"]),
            vec![ids, vals],
            5,
            Validity::from_iter([true, false, true, false, true]),
        )?
        .into_array())
    }

    #[test]
    fn nullable_struct_and_container_file_roundtrips() -> VortexResult<()> {
        let mut ctx = SESSION.create_execution_ctx();
        let top_nullable = nullable_struct_array()?;
        let all_null_struct = StructArray::try_new(
            FieldNames::from(["x"]),
            vec![PrimitiveArray::from_iter([1i32, 2, 3]).into_array()],
            3,
            Validity::AllInvalid,
        )?
        .into_array();
        let fieldless_nullable = StructArray::try_new(
            FieldNames::empty(),
            vec![],
            4,
            Validity::from_iter([true, false, true, false]),
        )?
        .into_array();
        let nested_in_non_nullable = StructArray::try_new(
            FieldNames::from(["outer", "inner"]),
            vec![
                PrimitiveArray::from_iter([10u32, 20, 30, 40, 50]).into_array(),
                top_nullable.clone(),
            ],
            5,
            Validity::NonNullable,
        )?
        .into_array();
        let nested_in_nullable = StructArray::try_new(
            FieldNames::from(["outer", "inner"]),
            vec![
                PrimitiveArray::from_iter([10u32, 20, 30, 40, 50]).into_array(),
                top_nullable.clone(),
            ],
            5,
            Validity::from_iter([true, true, false, true, false]),
        )?
        .into_array();
        let fsl_primitives = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter([1i32, 2, 3, 4, 5, 6]).into_array(),
            2,
            Validity::from_iter([true, false, true]),
            3,
        )?
        .into_array();
        let fsl_zero_width = FixedSizeListArray::try_new(
            PrimitiveArray::from_iter(Vec::<i32>::new()).into_array(),
            0,
            Validity::from_iter([true, false, true]),
            3,
        )?
        .into_array();
        let fsl_nullable_struct = FixedSizeListArray::try_new(
            StructArray::try_new(
                FieldNames::from(["a"]),
                vec![PrimitiveArray::from_iter([1i32, 2, 3, 4]).into_array()],
                4,
                Validity::from_iter([true, false, true, true]),
            )?
            .into_array(),
            2,
            Validity::from_iter([true, false]),
            2,
        )?
        .into_array();
        let list_nullable_struct = ListViewArray::try_new(
            top_nullable.clone(),
            PrimitiveArray::from_iter([0u32, 2, 5]).into_array(),
            PrimitiveArray::from_iter([2u32, 3, 0]).into_array(),
            Validity::from_iter([true, false, true]),
            &mut ctx,
        )?
        .into_array();
        let map_entries = ListViewArray::try_new(
            StructArray::try_new(
                FieldNames::from(["key", "value"]),
                vec![
                    PrimitiveArray::from_iter([1u32, 2, 3, 4, 5]).into_array(),
                    top_nullable.clone(),
                ],
                5,
                Validity::NonNullable,
            )?
            .into_array(),
            PrimitiveArray::from_iter([0u32, 2]).into_array(),
            PrimitiveArray::from_iter([2u32, 3]).into_array(),
            Validity::from_iter([true, false]),
            &mut ctx,
        )?;
        let map_nullable_struct = MapArray::try_new(
            MapDType::try_new(
                DType::Primitive(PType::U32, Nullability::NonNullable),
                top_nullable.dtype().clone(),
                false,
            )?,
            map_entries,
        )?
        .into_array();

        let cases = [
            (top_nullable.clone(), None, None),
            (
                top_nullable,
                Some(pack([("val", col("val"))], Nullability::Nullable)),
                Some(eq(col("id"), lit(3i32))),
            ),
            (all_null_struct, None, Some(eq(col("x"), lit(1i32)))),
            (fieldless_nullable, None, None),
            (
                nested_in_non_nullable,
                Some(pack([("inner", col("inner"))], Nullability::NonNullable)),
                Some(eq(col("outer"), lit(10u32))),
            ),
            (nested_in_nullable, None, Some(eq(col("outer"), lit(10u32)))),
            (fsl_primitives, None, None),
            (fsl_zero_width, None, None),
            (fsl_nullable_struct, None, None),
            (list_nullable_struct, None, None),
            (map_nullable_struct, None, None),
        ];

        let mask = mask_without_dropping([0x55; 40], |name| name.contains("SliceReduceAdaptor"));
        for (array, projection_expr, filter_expr) in cases {
            for (row_block_size, file_statistics) in [(2, true), (8192, false)] {
                let write_settings = default_write_settings(row_block_size, file_statistics);
                let action = FuzzFileAction {
                    array: array.clone(),
                    projection_expr: projection_expr.clone(),
                    filter_expr: filter_expr.clone(),
                    write_settings,
                };
                assert!(FileRoundTrip::File(action).check());
            }

            let session = FuzzFileSession {
                action: FuzzFileAction {
                    array,
                    projection_expr,
                    filter_expr,
                    write_settings: default_write_settings(2, true),
                },
                variants: vec![mask],
            };
            assert!(run_file_session(session)?);
        }

        Ok(())
    }
}
