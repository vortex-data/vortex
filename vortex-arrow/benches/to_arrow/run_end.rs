// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::fmt::Display;
use std::fmt::Formatter;
use std::sync::Arc;

use arrow_array::StringArray;
use arrow_schema::DataType;
use arrow_schema::Field;
use divan::Bencher;
use divan::counter::ItemsCount;
use vortex_array::ArrayRef;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ChunkedArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::DictArray;
use vortex_array::arrays::MaskedArray;
use vortex_array::arrays::PrimitiveArray;
use vortex_array::arrays::RunEnd;
use vortex_array::arrays::VarBinViewArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability::Nullable;
use vortex_array::test_harness::mark_decoded;
use vortex_array::validity::Validity;
use vortex_arrow::ExecuteArrowExt;

use super::SESSION;

#[derive(Clone, Copy)]
enum Case {
    MaskedSingle,
    MaskedChunks,
    MaskedSlicedChunks,
    OneRowRuns,
    OneRowChunks,
    DictionarySingle,
    DictionaryToRunEnd,
    PlainToRunEnd,
    DictionaryToFlat,
    PlainToFlat,
    NestedLateFlat,
}

impl Display for Case {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::MaskedSingle => "masked_single",
            Self::MaskedChunks => "masked_chunks",
            Self::MaskedSlicedChunks => "masked_sliced_chunks",
            Self::OneRowRuns => "one_row_runs",
            Self::OneRowChunks => "one_row_chunks",
            Self::DictionarySingle => "dictionary_single",
            Self::DictionaryToRunEnd => "dictionary_to_run_end",
            Self::PlainToRunEnd => "plain_to_run_end",
            Self::DictionaryToFlat => "dictionary_to_flat",
            Self::PlainToFlat => "plain_to_flat",
            Self::NestedLateFlat => "nested_late_flat",
        })
    }
}

const CASES: &[Case] = &[
    Case::MaskedSingle,
    Case::MaskedChunks,
    Case::MaskedSlicedChunks,
    Case::OneRowRuns,
    Case::OneRowChunks,
    Case::DictionarySingle,
    Case::DictionaryToRunEnd,
    Case::PlainToRunEnd,
    Case::DictionaryToFlat,
    Case::PlainToFlat,
    Case::NestedLateFlat,
];

const LABELS: &[&str] = &["east", "west", "blue", "gold"];

impl Case {
    fn rows(self) -> usize {
        // CodSpeed requires each iteration below 1 ms; retain full workloads for local runs.
        if cfg!(codspeed) {
            if self.tiny_chunks() { 16 } else { 512 }
        } else {
            16_384
        }
    }

    fn tiny_chunks(self) -> bool {
        matches!(self, Self::OneRowChunks | Self::NestedLateFlat)
    }

    fn run_length(self) -> usize {
        match self {
            Self::OneRowRuns | Self::OneRowChunks | Self::NestedLateFlat => 1,
            _ => 127,
        }
    }

    fn value(self, row: usize, total: usize) -> Option<&'static str> {
        match self {
            Self::DictionarySingle
            | Self::DictionaryToRunEnd
            | Self::DictionaryToFlat
            | Self::PlainToRunEnd
            | Self::PlainToFlat => (!row.is_multiple_of(7)).then_some(LABELS[row % LABELS.len()]),
            Self::MaskedSlicedChunks => matches!(row % 1024, 127..135 | 767..889).then_some("west"),
            Self::NestedLateFlat if row == total - 1 => Some("tail"),
            _ => (row / self.run_length())
                .is_multiple_of(2)
                .then_some("west"),
        }
    }

    fn next_run_end(self, row: usize) -> usize {
        if matches!(self, Self::MaskedSlicedChunks) {
            let end = [127, 135, 767, 889, 1024]
                .into_iter()
                .find(|&end| row % 1024 < end)
                .unwrap();
            row / 1024 * 1024 + end
        } else {
            (row / self.run_length() + 1) * self.run_length()
        }
    }

    fn array(self, total: usize) -> ArrayRef {
        let chunk_rows = if self.tiny_chunks() {
            1
        } else if matches!(self, Self::MaskedSingle | Self::DictionarySingle) {
            total
        } else {
            total / 2
        };
        let mut ctx = SESSION.create_execution_ctx();
        let mut chunks: Vec<_> = (0..total)
            .step_by(chunk_rows)
            .enumerate()
            .map(|(index, start)| {
                let end = (start + chunk_rows).min(total);
                match self {
                    Self::DictionarySingle | Self::DictionaryToRunEnd | Self::DictionaryToFlat => {
                        let shift = index % LABELS.len();
                        let values = VarBinViewArray::from_iter_str(
                            (0..LABELS.len()).map(|i| LABELS[(i + shift) % LABELS.len()]),
                        );
                        let codes = PrimitiveArray::from_option_iter((start..end).map(|row| {
                            self.value(row, total).map(|_| {
                                u32::try_from((row + LABELS.len() - shift) % LABELS.len()).unwrap()
                            })
                        }));
                        DictArray::try_new(codes.into_array(), values.into_array())
                            .unwrap()
                            .into_array()
                    }
                    Self::PlainToRunEnd | Self::PlainToFlat => {
                        VarBinViewArray::from_iter_nullable_str(
                            (start..end).map(|row| self.value(row, total)),
                        )
                        .into_array()
                    }
                    Self::NestedLateFlat if end == total => {
                        VarBinViewArray::from_iter_nullable_str([Some("tail")]).into_array()
                    }
                    _ => {
                        let mut ends = Vec::new();
                        let mut bits = Vec::new();
                        let mut row = start;
                        while row < end {
                            bits.push(self.value(row, total).is_some());
                            row = self.next_run_end(row).min(end);
                            ends.push(u32::try_from(row - start).unwrap());
                        }
                        let validity = RunEnd::try_new(
                            PrimitiveArray::from_iter(ends).into_array(),
                            BoolArray::from_iter(bits).into_array(),
                            &mut ctx,
                        )
                        .unwrap();
                        MaskedArray::try_new(
                            ConstantArray::new("west", end - start).into_array(),
                            Validity::Array(validity.into_array()),
                            &mut ctx,
                        )
                        .unwrap()
                        .into_array()
                    }
                }
            })
            .collect();
        if matches!(self, Self::MaskedSingle | Self::DictionarySingle) {
            return chunks.pop().unwrap();
        }
        if matches!(self, Self::NestedLateFlat) {
            chunks = chunks
                .into_iter()
                .map(|chunk| {
                    ChunkedArray::try_new([chunk], DType::Utf8(Nullable))
                        .unwrap()
                        .into_array()
                })
                .collect();
        }
        ChunkedArray::try_new(chunks, DType::Utf8(Nullable))
            .unwrap()
            .into_array()
    }
}

#[divan::bench(args = CASES)]
fn export(bencher: Bencher, case: Case) {
    let rows = case.rows();
    let offset = if matches!(case, Case::MaskedSlicedChunks) {
        7
    } else {
        0
    };
    let total = rows + 2 * offset;
    let source = case.array(total);
    mark_decoded(&source);
    let array = source.slice(offset..offset + rows).unwrap();
    let dtype = if matches!(case, Case::DictionaryToFlat | Case::PlainToFlat) {
        DataType::Utf8
    } else {
        DataType::RunEndEncoded(
            Arc::new(Field::new("run_ends", DataType::Int32, false)),
            Arc::new(Field::new(
                "values",
                DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::Utf8)),
                true,
            )),
        )
    };
    let field = Field::new("value", dtype, true);
    let output = array
        .clone()
        .execute_arrow(Some(&field), &mut SESSION.create_execution_ctx())
        .unwrap();
    assert_eq!(output.data_type(), field.data_type());
    let flat = arrow_cast::cast(&output, &DataType::Utf8).unwrap();
    let expected =
        StringArray::from_iter((offset..offset + rows).map(|row| case.value(row, total)));
    assert_eq!(
        flat.as_any().downcast_ref::<StringArray>().unwrap(),
        &expected
    );

    bencher
        .with_inputs(|| (array.clone(), SESSION.create_execution_ctx()))
        .input_counter(|(array, _)| ItemsCount::new(array.len()))
        .bench_values(|(array, mut ctx)| array.execute_arrow(Some(&field), &mut ctx).unwrap());
}
