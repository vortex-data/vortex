// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use arrow_schema::DataType;
use arrow_schema::Field;
use arrow_schema::Fields;
use arrow_schema::Schema;
use divan::Bencher;
use mimalloc::MiMalloc;
use vortex::dtype::DType;
use vortex::dtype::Nullability;
use vortex::dtype::StructFields;
use vortex::error::VortexError;
use vortex::error::VortexExpect;
use vortex::session::VortexSession;
use vortex_arrow::ArrowSessionExt;
use vortex_datafusion::_benchmarking::calculate_physical_schema;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn main() {
    divan::main();
}

#[divan::bench(args = [8, 256])]
fn reconcile_nested_children(bencher: Bencher, width: usize) {
    let names: Vec<_> = (0..width).map(|i| format!("attribute.{i}")).collect();
    let children = names
        .iter()
        .map(|name| Field::new(name, DataType::Utf8, true))
        .collect::<Fields>();
    let reference = Schema::new(vec![Field::new_struct("attributes", children, false)]);
    let file_children = StructFields::from_iter(
        names
            .iter()
            .step_by(2)
            .map(|name| (name.as_str(), DType::Utf8(Nullability::Nullable))),
    );
    let attributes = DType::Struct(file_children, Nullability::NonNullable);
    let file = DType::Struct(
        StructFields::from_iter([("attributes", attributes)]),
        Nullability::NonNullable,
    );
    let session = VortexSession::empty();
    let arrow = session.arrow();
    bencher
        .with_inputs(|| (&file, &reference, &*arrow))
        .bench_values(|(file, reference, arrow)| {
            calculate_physical_schema(file, reference, arrow)
                .map_err(VortexError::external)
                .vortex_expect("valid nested schema")
        });
}
