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
use vortex::expr as vx;
use vortex::expr::BoundExpression;
use vortex::expr::Expression;
use vortex::functions::between::BetweenOptions;
use vortex::functions::between::StrictComparison;
use vortex_array::ArrayRef;
use vortex_array::RecursiveCanonical;
use vortex_array::VortexSessionExecute;
use vortex_array::dtype::DType;
use vortex_array::dtype::DecimalDType;
use vortex_array::dtype::FieldName;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::PType;
use vortex_array::optimizer::kernels::ArrayKernelsExt;
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar::arbitrary::random_scalar;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
use vortex_array::scalar_fn::builtin::operators::CompareOperator;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_panic;
use vortex_file::OpenOptionsSessionExt;
use vortex_file::VortexFile;

use crate::RUNTIME;
use crate::SESSION;
use crate::file::file_input;
use crate::file::has_duplicate_field_names;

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
    let Ok((array, write_settings)) = file_input(&mut u) else {
        return Ok(false);
    };
    let dtype = array.dtype();
    if has_duplicate_field_names(dtype) {
        return Ok(false);
    }

    let mut buffer = Vec::new();
    write_settings
        .write_options()
        .blocking(&*RUNTIME)
        .write(&mut buffer, array.to_array_iterator())?;
    let file = SESSION.open_options().open_buffer(buffer)?;

    let leaves = leaves(dtype);
    let mut seeds = Node::new(&leaves, 0, slots, 0, 0);
    let chunk_len = usize::max(slots.len() / SCANS / SLOT_BYTES, 1) * SLOT_BYTES;
    let mut chunks = slots.chunks(chunk_len);
    let mut ctx = SESSION.create_execution_ctx();

    for _ in 0..SCANS {
        let chunk = chunks.next().unwrap_or_default();
        let root = Node::new(&leaves, MAX_DEPTH, chunk, 0, seeds.rng.random());
        let Ok((projection, filter)) = get_projection_filter(root) else {
            continue;
        };
        let mut once = || -> VortexResult<()> {
            let filter = filter.as_ref().map(BoundExpression::optimize_recursive);
            for batch in scan(&file, projection.optimize_recursive()?, filter.transpose()?)? {
                batch?.execute::<RecursiveCanonical>(&mut ctx)?;
            }
            Ok(())
        };
        once().ok();
    }
    Ok(true)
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
    let filter = (root.below(4) != 0).then(|| build(root.child(), &BOOL));
    Ok((projection, filter.transpose()?))
}

fn build(mut node: Node<'_>, goal: &DType) -> AResult<BoundExpression> {
    if node.depth > 0 && node.below(4) != 0 {
        let rules = [rules(goal), COMMON_RULES].concat();
        let (shape, args) = node.pick(&rules)(&mut node, goal);
        if supports(&shape, &args) {
            let children = args.iter().map(|arg| node.arg(arg));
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
    let literal = vx::lit(node.draw(|u| random_scalar(u, goal))?);
    call(&literal, vec![]).ok_or(IncorrectFormat)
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
const BOOL: DType = DType::Bool(Nullability::Nullable);
const MASK: DType = DType::Bool(Nullability::NonNullable);
const UTF8: DType = DType::Utf8(Nullability::Nullable);
const SIZES: [Option<u32>; 4] = [None, Some(0), Some(1), Some(2)];
const FLOATS: [PType; 3] = [PType::F16, PType::F32, PType::F64];

type Call = (Expression, Vec<DType>);
type Rule = fn(&mut Node<'_>, &DType) -> Call;

const BOOL_RULES: &[Rule] = &[
    |_, goal| (vx::not(hole()), vec![goal.clone()]),
    null_test,
    logic,
    compare,
    between,
    |_, _| (vx::like(hole(), hole()), vec![UTF8, UTF8]),
    |_, _| (vx::ilike(hole(), hole()), vec![UTF8, UTF8]),
    |_, _| (vx::not_like(hole(), hole()), vec![UTF8, UTF8]),
    |_, _| (vx::not_ilike(hole(), hole()), vec![UTF8, UTF8]),
    is_nan,
    list_contains,
];
const COMMON_RULES: &[Rule] = &[
    |_, goal| (vx::fill_null(hole(), hole()), vec![goal.clone(); 2]),
    |_, goal| (vx::mask(hole(), hole()), vec![goal.clone(), MASK]),
    |_, goal| {
        let shape = vx::case_when_no_else(hole(), hole());
        (shape, vec![BOOL, goal.clone()])
    },
    |_, goal| {
        let shape = vx::zip_expr(hole(), hole(), hole());
        (shape, vec![goal.clone(), goal.clone(), BOOL])
    },
    |_, goal| {
        let shape = vx::case_when(hole(), hole(), hole());
        (shape, vec![BOOL, goal.clone(), goal.clone()])
    },
    cast,
];

fn rules(goal: &DType) -> &'static [Rule] {
    match goal {
        DType::Bool(_) => BOOL_RULES,
        DType::Primitive(PType::U64, _) => &[numeric, list_sum, list_length, byte_length],
        DType::Primitive(PType::I64, _) => &[numeric, list_sum, |_, _| {
            (vx::strpos(hole(), hole()), vec![UTF8, UTF8])
        }],
        DType::Primitive(PType::F64, _) => &[numeric, list_sum],
        DType::Primitive(..) => &[numeric],
        DType::Decimal(..) if narrow(goal).is_some() => &[decimal_add],
        DType::Utf8(_) => &[|_, goal| (vx::lower(hole()), vec![goal.clone()])],
        DType::Struct(..) => &[pack, select],
        _ => &[],
    }
}

struct Node<'a> {
    leaves: &'a [BoundExpression],
    depth: usize,
    slots: &'a [u8],
    index: u64,
    children: u64,
    rng: Xoshiro256PlusPlus,
}

impl<'a> Node<'a> {
    fn new(
        leaves: &'a [BoundExpression],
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
        Self::new(self.leaves, depth, self.slots, index, self.rng.random())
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
        if self.below(8) < 3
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
