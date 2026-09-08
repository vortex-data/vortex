// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use ratatui::prelude::*;
use vortex::array::extension::datetime::Timestamp;
use vortex::dtype::DType;

#[cfg(test)]
mod tests;

pub(super) fn dtype_color(dtype: &DType) -> Color {
    match dtype {
        DType::Bool(_) => Color::Magenta,
        DType::Primitive(ptype, _) if ptype.is_float() => Color::LightRed,
        DType::Primitive(..) | DType::Decimal(..) => Color::Cyan,
        DType::Utf8(_) | DType::Binary(_) | DType::FixedSizeBinary(..) => Color::LightBlue,
        DType::List(..) | DType::FixedSizeList(..) | DType::Map(..) => Color::LightMagenta,
        DType::Extension(_) => Color::Green,
        _ => Color::Gray,
    }
}

fn type_name(dtype: &DType, depth: usize) -> String {
    let name = match dtype {
        DType::Null => return "null".to_string(),
        DType::Bool(_) => "bool".to_string(),
        DType::Primitive(ptype, _) => ptype.to_string(),
        DType::Decimal(decimal, _) => format!("dec({},{})", decimal.precision(), decimal.scale()),
        DType::Utf8(_) => "utf8".to_string(),
        DType::Binary(_) => "binary".to_string(),
        DType::FixedSizeBinary(size, _) => format!("binary[{size}]"),
        DType::List(element, _) => format!("list<{}>", nested_name(element, depth)),
        DType::FixedSizeList(element, size, _) => {
            format!("list<{};{size}>", nested_name(element, depth))
        }
        DType::Struct(fields, _) => format!("struct{{{}}}", fields.nfields()),
        DType::Map(map, _) => format!(
            "map<{},{}>",
            nested_name(&map.key_dtype(), depth),
            nested_name(&map.value_dtype(), depth)
        ),
        DType::Union(variants, _) => format!("union{{{}}}", variants.len()),
        DType::Variant(_) => "variant".to_string(),
        DType::Extension(ext) => {
            if let Some(timestamp) = ext.metadata_opt::<Timestamp>() {
                let timezone = if timestamp.tz.is_some() { ",tz" } else { "" };
                format!("ts[{}{timezone}]", timestamp.unit)
            } else {
                let id = ext.id();
                let name = id
                    .as_ref()
                    .strip_prefix("vortex.")
                    .unwrap_or_else(|| id.as_ref());
                let metadata = ext.display_metadata().to_string();
                if metadata.is_empty() {
                    name.to_string()
                } else {
                    format!("{name}[{metadata}]")
                }
            }
        }
    };
    format!("{name}{}", if dtype.is_nullable() { "?" } else { "" })
}

fn nested_name(dtype: &DType, depth: usize) -> String {
    if depth >= 2 {
        "…".to_string()
    } else {
        type_name(dtype, depth + 1)
    }
}

pub(super) fn dtype_label(dtype: &DType, width: usize) -> String {
    let name = type_name(dtype, 0);
    if Line::from(name.as_str()).width() <= width {
        return name;
    }
    // Keep nullability visible when a nested or user-defined type does not fit.
    let suffix = if dtype.is_nullable() && width >= 2 {
        "…?"
    } else {
        "…"
    };
    let available = width.saturating_sub(Line::from(suffix).width());
    let mut prefix = String::new();
    let mut used = 0;
    for character in name.chars() {
        let char_width = Span::raw(character.to_string()).width();
        if used + char_width > available {
            break;
        }
        prefix.push(character);
        used += char_width;
    }
    if width > 0 {
        prefix.push_str(suffix);
    }
    prefix
}

pub(super) fn dtype_summary(dtype: &DType) -> String {
    match dtype {
        DType::Struct(fields, _) => format!(
            "struct · {} fields{}",
            fields.nfields(),
            if dtype.is_nullable() {
                " · nullable"
            } else {
                ""
            }
        ),
        DType::Extension(ext) => {
            let id = ext.id();
            let name = id
                .as_ref()
                .strip_prefix("vortex.")
                .unwrap_or_else(|| id.as_ref());
            let metadata = ext.display_metadata().to_string();
            format!(
                "{name}{}{}",
                if metadata.is_empty() {
                    String::new()
                } else {
                    format!("[{metadata}]")
                },
                if dtype.is_nullable() { "?" } else { "" }
            )
        }
        _ => type_name(dtype, 0),
    }
}

pub(super) fn dtype_details(dtype: &DType) -> Vec<Line<'static>> {
    let mut lines = vec![
        Line::from(dtype_summary(dtype))
            .fg(dtype_color(dtype))
            .bold(),
    ];
    match dtype {
        DType::Extension(ext) => {
            lines.push(
                Line::from(format!("Storage  {}", dtype_summary(ext.storage_dtype()))).dark_gray(),
            );
        }
        DType::Struct(fields, _) => {
            for (name, field) in fields.names().iter().zip(fields.fields()).take(6) {
                lines.push(Line::from(vec![
                    Span::raw(format!("  {name}: ")),
                    Span::styled(dtype_summary(&field), dtype_color(&field)),
                ]));
            }
            if fields.nfields() > 6 {
                lines.push(
                    Line::from(format!("  … {} more fields", fields.nfields() - 6)).dark_gray(),
                );
            }
        }
        DType::List(element, _) | DType::FixedSizeList(element, ..) => {
            lines.push(Line::from(format!("Element  {}", dtype_summary(element))));
        }
        DType::Map(map, _) => {
            lines.push(Line::from(format!(
                "Key      {}",
                dtype_summary(&map.key_dtype())
            )));
            lines.push(Line::from(format!(
                "Value    {}",
                dtype_summary(&map.value_dtype())
            )));
            lines.push(Line::from(format!("Sorted   {}", map.keys_sorted())));
        }
        DType::Union(variants, _) => {
            for ((name, child), tag) in variants
                .names()
                .iter()
                .zip(variants.variants())
                .zip(variants.type_ids())
                .take(6)
            {
                lines.push(Line::from(format!(
                    "  {tag} {name}: {}",
                    dtype_summary(&child)
                )));
            }
            if variants.len() > 6 {
                lines.push(
                    Line::from(format!("  … {} more variants", variants.len() - 6)).dark_gray(),
                );
            }
        }
        _ => {}
    }
    lines
}
