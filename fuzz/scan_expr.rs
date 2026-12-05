// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use arbitrary::Error::IncorrectFormat;
use arbitrary::Result as AResult;
use arbitrary::Unstructured;
use itertools::Itertools;
use libfuzzer_sys::Corpus;
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::Xoshiro256PlusPlus;
use rand::seq::IndexedRandom;
use vortex::expr as vx;
use vortex::expr::BoundExpression;
use vortex::expr::Expression;
use vortex::functions::between::BetweenOptions;
use vortex::functions::between::StrictComparison;
use vortex::functions::variant_get::VariantPath;
use vortex_array::ArrayEq;
use vortex_array::ArrayRef;
use vortex_array::EqMode;
use vortex_array::ExecutionCtx;
use vortex_array::IntoArray;
use vortex_array::RecursiveCanonical;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::fns::all_non_distinct::all_non_distinct;
use vortex_array::arrays::ChunkedArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar::arbitrary::random_scalar;
use vortex_array::scalar_fn::builtin::fill_null::FillNull;
use vortex_array::scalar_fn::builtin::literal::Literal;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_panic;
use vortex_expr::ArrayExprExt;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::VortexFile;
use vortex_file::VortexWriteOptions;
use vortex_file::WriteOptionsSessionExt;

use crate::RUNTIME;
use crate::SESSION;
use crate::file::file_input;
use crate::file::has_duplicate_field_names;
use crate::variant::VariantRow;

pub fn run_file_scan_expr<I: Iterator<Item = VortexResult<ArrayRef>>>(
    data: &[u8],
    scan: impl Fn(&VortexFile, BoundExpression, Option<BoundExpression>) -> VortexResult<I>,
) -> Corpus {
    match run(Unstructured::new(data), scan) {
        Ok(true) => Corpus::Keep,
        Ok(false) => Corpus::Reject,
        Err(e) => vortex_panic!("{e}"),
    }
}

fn run<I: Iterator<Item = VortexResult<ArrayRef>>>(
    mut u: Unstructured<'_>,
    scan: impl Fn(&VortexFile, BoundExpression, Option<BoundExpression>) -> VortexResult<I>,
) -> VortexResult<bool> {
    let slots = u.bytes(usize::min(u.len() / 2, 4096)).unwrap_or_default();
    let Ok((array, write_options)) = input(&mut u) else {
        return Ok(false);
    };
    let dtype = array.dtype();
    if has_duplicate_field_names(dtype) {
        return Ok(false);
    }

    let mut buffer = Vec::new();
    write_options
        .blocking(&*RUNTIME)
        .write(&mut buffer, array.to_array_iterator())?;
    let file = SESSION.open_options().open_buffer(buffer)?;

    let leaves = leaves(dtype);
    let mut seeds = Node::new(&leaves, &array, 0, slots, 0, 0);
    let chunk_len = usize::max(slots.len() / SCANS / SLOT_BYTES, 1) * SLOT_BYTES;
    let mut chunks = slots.chunks(chunk_len);
    let mut ctx = SESSION.create_execution_ctx();

    for _ in 0..SCANS {
        let chunk = chunks.next().unwrap_or_default();
        let root = Node::new(&leaves, &array, MAX_DEPTH, chunk, 0, seeds.rng.random());
        let Ok((projection, filter)) = get_projection_filter(root) else {
            continue;
        };
        let mut once = |optimize: bool| -> VortexResult<Vec<ArrayRef>> {
            let (projection, filter) = if optimize {
                let filter = filter.as_ref().map(BoundExpression::optimize_recursive);
                (projection.optimize_recursive()?, filter.transpose()?)
            } else {
                (projection.clone(), filter.clone())
            };
            scan(&file, projection, filter)?
                .map(|batch| {
                    Ok(batch?
                        .execute::<RecursiveCanonical>(&mut ctx)?
                        .0
                        .into_array())
                })
                .collect()
        };
        let plain = once(false);
        let optimized = once(true);
        let difference = match (plain, optimized) {
            (Err(_), Err(_)) => None,
            (Ok(_), Err(error)) => Some(format!("only optimized scan failed: {error}")),
            (Err(error), Ok(_)) => Some(format!("only plain scan failed: {error}")),
            (Ok(plain), Ok(optimized)) => difference(plain, optimized, &mut ctx)?,
        };
        if let Some(difference) = difference {
            let filter = filter.map(|filter| filter.to_string()).unwrap_or_default();
            vortex_bail!("{difference}\nprojection {projection}\nfilter {filter}");
        }
    }
    Ok(true)
}

fn difference(
    plain: Vec<ArrayRef>,
    optimized: Vec<ArrayRef>,
    ctx: &mut ExecutionCtx,
) -> VortexResult<Option<String>> {
    let rows = |chunks: &[ArrayRef]| chunks.iter().map(|chunk| chunk.len()).sum::<usize>();
    if rows(&plain) != rows(&optimized) {
        return Ok(Some(format!(
            "scan has {} rows, optimized scan has {}",
            rows(&plain),
            rows(&optimized)
        )));
    }
    let (Some(first), Some(second)) = (plain.first(), optimized.first()) else {
        return Ok(None);
    };
    if first.dtype() != second.dtype() {
        return Ok(Some(format!(
            "scan has dtype {}, optimized scan has {}",
            first.dtype(),
            second.dtype()
        )));
    }
    let dtype = first.dtype().clone();
    let plain = ChunkedArray::try_new(plain, dtype.clone())?.into_array();
    let optimized = ChunkedArray::try_new(optimized, dtype)?.into_array();
    if plain.array_eq(&optimized, EqMode::Value) || all_non_distinct(&plain, &optimized, ctx)? {
        return Ok(None);
    }
    Ok(Some(format!(
        "scan\n{}\noptimized scan\n{}",
        plain.display_values(ctx),
        optimized.display_values(ctx)
    )))
}

fn input(u: &mut Unstructured<'_>) -> AResult<(ArrayRef, VortexWriteOptions)> {
    if u.peek_bytes(1) == Some(&[0xff]) {
        u.bytes(1)?;
        return Ok((VariantRow::file_array(u)?, SESSION.write_options()));
    }
    let (array, write_settings) = file_input(u)?;
    Ok((array, write_settings.write_options()))
}

fn leaves(scope: &DType) -> Vec<BoundExpression> {
    let mut leaves = vec![BoundExpression::new_root(scope.clone())];
    let mut index = 0;
    while index < leaves.len() && leaves.len() < 64 {
        let parent = leaves[index].clone();
        index += 1;
        let Some(fields) = parent.dtype().as_struct_fields_opt() else {
            continue;
        };
        leaves.extend(
            fields
                .names()
                .iter()
                .unique()
                .filter_map(|name| call(&vx::get_item(name.clone(), hole()), vec![parent.clone()])),
        );
    }
    leaves
}

fn get_projection_filter(
    mut root: Node<'_>,
) -> AResult<(BoundExpression, Option<BoundExpression>)> {
    let goal = root.any();
    let projection = build(root.child(), &goal)?;
    let filter = (root.below(10) != 0).then(|| filter(&mut root));
    Ok((projection, filter.transpose()?))
}

fn filter(root: &mut Node<'_>) -> AResult<BoundExpression> {
    let mut filter = build(root.child(), &BOOL)?;
    for _ in 0..3 {
        let optimized = filter.optimize_recursive();
        if !optimized.is_ok_and(|optimized| optimized.is::<Literal>()) {
            break;
        }
        filter = build(root.child(), &BOOL)?;
    }
    Ok(filter)
}

fn build(mut node: Node<'_>, goal: &DType) -> AResult<BoundExpression> {
    let variant = node.leaves.iter().any(|leaf| leaf.dtype().is_variant());
    let variant_rules = if variant { VARIANT_RULES } else { &[] };
    let rules = [rules(goal), COMMON_RULES, variant_rules].concat();
    let total = rules.iter().map(|(weight, _)| weight).sum::<usize>();
    if node.depth > 0
        && node.below(total + TERMINAL) < total
        && let Ok((_, rule)) = rules.choose_weighted(&mut node.rng, |(weight, _)| *weight)
    {
        let (shape, args) = rule(&mut node, goal);
        if supports(&shape, &args) {
            let fill_null = shape.as_scalar().is_some_and(|f| f.is::<FillNull>());
            let children = args.iter().enumerate().map(|(index, arg)| match index {
                1 if fill_null => fill_value(&mut node, arg),
                _ => node.arg(arg),
            });
            if let Some(expr) = call(&shape, children.collect::<AResult<_>>()?) {
                return Ok(expr);
            }
        }
    }
    let matching = node
        .leaves
        .iter()
        .filter(|leaf| leaf.dtype().eq_ignore_nullability(goal))
        .collect_vec();
    if !matching.is_empty() && node.below(4) != 0 {
        return Ok(node.pick(&matching).clone());
    }
    if !matching.is_empty() && !node.data.is_empty() && node.coin() {
        let leaf = node.pick(&matching);
        let row = node.below(node.data.len());
        let mut ctx = SESSION.create_execution_ctx();
        let value = node.data.clone().apply_bound(leaf);
        if let Ok(value) = value.and_then(|values| values.execute_scalar(row, &mut ctx)) {
            return call(&vx::lit(value), vec![]).ok_or(IncorrectFormat);
        }
    }
    let literal = vx::lit(node.draw(|u| random_scalar(u, goal))?);
    call(&literal, vec![]).ok_or(IncorrectFormat)
}

/// Builds the fill of a `fill_null` call: a non-null literal, whose dtype is `goal` with either
/// nullability.
///
/// `fill_null` fails on a null fill and on a fill that is not constant, and the optimized scan can
/// remove a failing call that the plain scan evaluates. Other fills would make the scans differ.
fn fill_value(node: &mut Node<'_>, goal: &DType) -> AResult<BoundExpression> {
    let value = node.draw(|u| random_scalar(u, &goal.as_nonnullable()))?;
    let nullability = node.nullable();
    let value = value
        .cast(&goal.with_nullability(nullability))
        .map_err(|_| IncorrectFormat)?;
    call(&vx::lit(value), vec![]).ok_or(IncorrectFormat)
}

fn supports(shape: &Expression, args: &[DType]) -> bool {
    let function = shape.as_scalar();
    function.is_some_and(|function| SESSION.kernels().supports(function, args))
}

fn call(shape: &Expression, children: Vec<BoundExpression>) -> Option<BoundExpression> {
    let args = children.iter().map(|child| child.dtype().clone());
    if !supports(shape, &args.collect_vec()) {
        return None;
    }
    let bound = BoundExpression::try_new(shape.as_scalar()?.clone(), children);
    Some(bound.vortex_expect("supported arguments must bind"))
}

fn hole() -> Expression {
    vx::root()
}

const MAX_DEPTH: usize = 6;
const SCANS: usize = 16;
const SLOT_BYTES: usize = 4;
const BRANCHING: u64 = 4;
const TERMINAL: usize = 100;
const BOOL: DType = DType::Bool(Nullability::Nullable);
const MASK: DType = DType::Bool(Nullability::NonNullable);
const UTF8: DType = DType::Utf8(Nullability::Nullable);
const SIZES: [Option<u32>; 4] = [None, Some(0), Some(1), Some(2)];
const FLOATS: [PType; 3] = [PType::F16, PType::F32, PType::F64];

type Call = (Expression, Vec<DType>);
type Rule = (usize, fn(&mut Node<'_>, &DType) -> Call);

const BOOL_RULES: &[Rule] = &[
    (30, |_, goal| (vx::not(hole()), vec![goal.clone()])),
    (20, null_test),
    (15, logic),
    (35, compare),
    (20, between),
    (5, |_, _| (vx::like(hole(), hole()), vec![UTF8, UTF8])),
    (5, |_, _| (vx::ilike(hole(), hole()), vec![UTF8, UTF8])),
    (5, |_, _| (vx::not_like(hole(), hole()), vec![UTF8, UTF8])),
    (5, |_, _| (vx::not_ilike(hole(), hole()), vec![UTF8, UTF8])),
    (5, is_nan),
    (15, list_contains),
];
const COMMON_RULES: &[Rule] = &[
    (15, |_, goal| {
        (vx::fill_null(hole(), hole()), vec![goal.clone(); 2])
    }),
    (5, |_, goal| {
        (vx::mask(hole(), hole()), vec![goal.clone(), MASK])
    }),
    (10, |_, goal| {
        let shape = vx::case_when_no_else(hole(), hole());
        (shape, vec![BOOL, goal.clone()])
    }),
    (20, |_, goal| {
        let shape = vx::zip_expr(hole(), hole(), hole());
        (shape, vec![goal.clone(), goal.clone(), BOOL])
    }),
    (10, |_, goal| {
        let shape = vx::case_when(hole(), hole(), hole());
        (shape, vec![BOOL, goal.clone(), goal.clone()])
    }),
    (10, cast),
];
const VARIANT_RULES: &[Rule] = &[(20, variant_get)];

fn rules(goal: &DType) -> &'static [Rule] {
    match goal {
        DType::Bool(_) => BOOL_RULES,
        DType::Primitive(PType::U64, _) => &[
            (20, numeric),
            (20, list_sum),
            (20, list_length),
            (20, byte_length),
        ],
        DType::Primitive(PType::I64, _) => &[
            (20, numeric),
            (30, list_sum),
            (30, |_, _| (vx::strpos(hole(), hole()), vec![UTF8, UTF8])),
        ],
        DType::Primitive(PType::F64, _) => &[(20, numeric), (60, list_sum)],
        DType::Primitive(..) => &[(20, numeric)],
        DType::Decimal(..) if narrow(goal).is_some() => &[(20, decimal_add)],
        DType::Utf8(_) => &[(60, |_, goal| (vx::lower(hole()), vec![goal.clone()]))],
        DType::Struct(..) => &[(30, pack), (10, select)],
        _ => &[],
    }
}

struct Node<'a> {
    leaves: &'a [BoundExpression],
    data: &'a ArrayRef,
    depth: usize,
    slots: &'a [u8],
    index: u64,
    children: u64,
    rng: Xoshiro256PlusPlus,
}

impl<'a> Node<'a> {
    fn new(
        leaves: &'a [BoundExpression],
        data: &'a ArrayRef,
        depth: usize,
        slots: &'a [u8],
        index: u64,
        seed: u64,
    ) -> Self {
        let seed = usize::try_from(index)
            .ok()
            .and_then(|index| slots.get(index.checked_mul(SLOT_BYTES)?..))
            .and_then(|rest| rest.first_chunk::<SLOT_BYTES>())
            .map_or(seed, |slot| {
                u64::from(u32::from_le_bytes(*slot)) | index << 32
            });
        let rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        Self {
            leaves,
            data,
            depth,
            slots,
            index,
            children: 0,
            rng,
        }
    }

    fn child(&mut self) -> Self {
        self.children += 1;
        let index = self
            .index
            .saturating_mul(BRANCHING)
            .saturating_add(self.children);
        let depth = self.depth.saturating_sub(1);
        Self::new(
            self.leaves,
            self.data,
            depth,
            self.slots,
            index,
            self.rng.random(),
        )
    }

    fn below(&mut self, bound: usize) -> usize {
        self.rng.random_range(0..bound)
    }

    fn pick<T: Clone>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())].clone()
    }

    fn coin(&mut self) -> bool {
        self.below(2) == 0
    }

    fn nullable(&mut self) -> Nullability {
        self.coin().into()
    }

    fn draw<T>(
        &mut self,
        make: impl for<'b> FnOnce(&mut Unstructured<'b>) -> AResult<T>,
    ) -> AResult<T> {
        let mut bytes = [0u8; 256];
        self.rng.fill(&mut bytes);
        make(&mut Unstructured::new(&bytes))
    }

    fn any(&mut self) -> DType {
        if self.below(8) == 0
            && let Ok(dtype) = self.draw(|u| u.arbitrary())
        {
            return dtype;
        }
        let dtype = self.pick(self.leaves).dtype().clone();
        match dtype.as_list_element_opt() {
            Some(element) if self.coin() => element.as_ref().clone(),
            _ => dtype,
        }
    }

    fn arg(&mut self, goal: &DType) -> AResult<BoundExpression> {
        build(self.child(), goal)
    }
}

fn list(element: &DType, size: Option<u32>) -> DType {
    let (element, nullable) = (Arc::new(element.clone()), Nullability::Nullable);
    size.map_or_else(
        || DType::List(Arc::clone(&element), nullable),
        |size| DType::FixedSizeList(Arc::clone(&element), size, nullable),
    )
}

fn narrow(goal: &DType) -> Option<DecimalDType> {
    let decimal = goal.as_decimal_opt()?;
    let precision = decimal.precision().checked_sub(1)?;
    DecimalDType::try_new(precision, decimal.scale()).ok()
}

fn null_test(node: &mut Node<'_>, _: &DType) -> Call {
    let test = if node.coin() {
        vx::is_null
    } else {
        vx::is_not_null
    };
    (test(hole()), vec![node.any()])
}

fn logic(node: &mut Node<'_>, goal: &DType) -> Call {
    let operator = node.pick(&[BooleanOperator::And, BooleanOperator::Or]);
    (vx::boolean(operator, hole(), hole()), vec![goal.clone(); 2])
}

fn compare(node: &mut Node<'_>, _: &DType) -> Call {
    let operator = node.pick(&[
        CompareOperator::Eq,
        CompareOperator::NotEq,
        CompareOperator::Gt,
        CompareOperator::Gte,
        CompareOperator::Lt,
        CompareOperator::Lte,
    ]);
    let any = node.any();
    (vx::compare(operator, hole(), hole()), vec![any; 2])
}

fn between(node: &mut Node<'_>, _: &DType) -> Call {
    let any = node.any();
    let strict = [StrictComparison::Strict, StrictComparison::NonStrict];
    let options = BetweenOptions {
        lower_strict: node.pick(&strict),
        upper_strict: node.pick(&strict),
    };
    (vx::between(hole(), hole(), hole(), options), vec![any; 3])
}

fn is_nan(node: &mut Node<'_>, _: &DType) -> Call {
    let float = DType::Primitive(node.pick(&FLOATS), node.nullable());
    (vx::is_nan(hole()), vec![float])
}

fn list_contains(node: &mut Node<'_>, _: &DType) -> Call {
    let any = node.any();
    (
        vx::list_contains(hole(), hole()),
        vec![list(&any, None), any],
    )
}

fn list_sum(node: &mut Node<'_>, goal: &DType) -> Call {
    let ptypes = match goal {
        DType::Primitive(PType::U64, _) => &[PType::U8, PType::U16, PType::U32, PType::U64][..],
        DType::Primitive(PType::I64, _) => &[PType::I8, PType::I16, PType::I32, PType::I64][..],
        _ => &FLOATS[..],
    };
    let element = DType::Primitive(node.pick(ptypes), node.nullable());
    let size = node.pick(&SIZES);
    (vx::list_sum(hole()), vec![list(&element, size)])
}

fn list_length(node: &mut Node<'_>, _: &DType) -> Call {
    let (any, size) = (node.any(), node.pick(&SIZES));
    (vx::list_length(hole()), vec![list(&any, size)])
}

fn byte_length(node: &mut Node<'_>, _: &DType) -> Call {
    let binary = DType::Binary(node.nullable());
    let child = if node.coin() { UTF8 } else { binary };
    (vx::byte_length(hole()), vec![child])
}

fn numeric(node: &mut Node<'_>, goal: &DType) -> Call {
    let operator = node.pick(&[
        NumericOperator::Add,
        NumericOperator::Sub,
        NumericOperator::Mul,
        NumericOperator::Div,
    ]);
    (vx::numeric(operator, hole(), hole()), vec![goal.clone(); 2])
}

fn decimal_add(node: &mut Node<'_>, goal: &DType) -> Call {
    let narrow = narrow(goal).vortex_expect("rules checks narrow");
    let operand = DType::Decimal(narrow, node.nullable());
    let operator = node.pick(&[NumericOperator::Add, NumericOperator::Sub]);
    (vx::numeric(operator, hole(), hole()), vec![operand; 2])
}

fn pack(node: &mut Node<'_>, goal: &DType) -> Call {
    let fields = goal.as_struct_fields();
    let holes = fields.names().iter().cloned().map(|name| (name, hole()));
    (vx::pack(holes, node.nullable()), fields.fields().collect())
}

fn select(node: &mut Node<'_>, goal: &DType) -> Call {
    let fields = goal.as_struct_fields();
    let names = fields.names().iter().cloned().collect_vec();
    let extra = FieldName::from(format!("{}_", names.iter().join("")));
    let added = [(extra.clone(), node.any())];
    let wide = names.iter().cloned().zip(fields.fields()).chain(added);
    let wide = DType::Struct(wide.collect(), node.nullable());
    let shape = if node.coin() && names.iter().all_unique() {
        vx::select(names, hole())
    } else {
        vx::select_exclude(vec![extra], hole())
    };
    (shape, vec![wide])
}

fn cast(node: &mut Node<'_>, goal: &DType) -> Call {
    if goal.is_nested() {
        let to = goal.with_nullability(node.nullable());
        return (vx::cast(hole(), to), vec![goal.clone()]);
    }
    (vx::cast(hole(), goal.clone()), vec![node.any()])
}

fn variant_get(node: &mut Node<'_>, goal: &DType) -> Call {
    let path = match node.below(3) {
        0 => VariantPath::root(),
        1 => VariantPath::field(node.pick(&["a", "b", ""])),
        _ => VariantPath::from_iter([node.rng.random_range(0..4u64).into()]),
    };
    let dtype = (!goal.is_variant()).then(|| goal.as_nullable());
    let variant = DType::Variant(Nullability::Nullable);
    (vx::variant_get(hole(), path, dtype), vec![variant])
}

#[cfg(test)]
mod tests {
    use libfuzzer_sys::Corpus;

    use super::run_file_scan_expr;
    use crate::RUNTIME;

    /// Fuzz crash #12858: `fill_null` filled with `CASE WHEN true THEN null END`, in a `zip` branch
    /// that the optimized scan removed and the plain scan evaluated on the dictionary values.
    #[test]
    fn fill_null_fill_is_a_non_null_literal() {
        let data = [
            0x49, 0x0a, 0xa1, 0x0a, 0x5d, 0xa1, 0x73, 0x7e, 0xff, 0x40, 0x40, 0x40, 0x40, 0x40,
            0x40, 0x3d, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40, 0x08, 0xff, 0xff, 0xf1,
            0xf1, 0x11, 0xf1,
        ];
        let corpus = run_file_scan_expr(&data, |file, projection, filter| {
            file.scan()?
                .with_projection(projection)
                .with_some_filter(filter)
                .into_array_iter(&*RUNTIME)
        });
        assert!(matches!(corpus, Corpus::Keep));
    }
}
