// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use vortex::VortexSessionDefault;
use vortex::array::extension::datetime::TimeUnit;
use vortex::dtype::DecimalDType;
use vortex::dtype::Nullability;
use vortex::dtype::PType;
use vortex::error::VortexResult;
use vortex::proto::dtype as pb;
use vortex::session::VortexSession;

use super::*;

#[test]
fn timestamp_labels_preserve_unit_timezone_and_nullability() {
    let dtype = DType::Extension(
        Timestamp::new_with_tz(
            TimeUnit::Microseconds,
            Some(Arc::from("Europe/London")),
            Nullability::Nullable,
        )
        .erased(),
    );
    assert_eq!(dtype_label(&dtype, 12), "ts[µs,tz]?");
    let details = dtype_details(&dtype)
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    assert!(details.contains("timestamp[µs, tz=Europe/London]?"));
    assert!(details.contains("Storage  i64?"));
}

#[test]
fn nested_labels_keep_parent_and_element_nullability_distinct() {
    let element = DType::Primitive(PType::I64, Nullability::Nullable);
    let dtype = DType::List(Arc::new(element), Nullability::Nullable);
    assert_eq!(dtype_label(&dtype, 12), "list<i64?>?");
    assert_eq!(dtype_label(&dtype, 8), "list<i…?");
    let decimal = DType::Decimal(DecimalDType::new(38, -4), Nullability::Nullable);
    assert_eq!(dtype_label(&decimal, 12), "dec(38,-4)?");
}

#[test]
fn foreign_type_labels_fit_display_width() -> VortexResult<()> {
    let session = VortexSession::default();
    session.allow_unknown();
    let dtype = DType::from_proto(
        &pb::DType {
            dtype_type: Some(pb::d_type::DtypeType::Extension(Box::new(pb::Extension {
                id: "example.測定値".to_string(),
                metadata: Some(vec![1, 2]),
                storage_dtype: Some(Box::new((&DType::Utf8(Nullability::Nullable)).try_into()?)),
            }))),
        },
        &session,
    )?;
    for width in 0..20 {
        let label = dtype_label(&dtype, width);
        assert!(Line::from(label.as_str()).width() <= width);
        if width >= 2 {
            assert!(label.ends_with('?'));
        }
    }
    assert!(dtype_summary(&dtype).contains("example.測定値[2B]?"));
    Ok(())
}
