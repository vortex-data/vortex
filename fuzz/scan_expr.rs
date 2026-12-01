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
use vortex_array::scalar::NumericOperator;
use vortex_array::scalar::arbitrary::random_scalar;
use vortex_array::scalar_fn::builtin::operators::BooleanOperator;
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
        let bind = |expr: &Expression| expr.bind(dtype).and_then(|expr| expr.optimize_recursive());
        let mut once = || -> VortexResult<()> {
            let filter = filter.as_ref().map(bind).transpose()?;
            for batch in scan(&file, bind(&projection)?, filter)? {
                batch?.execute::<RecursiveCanonical>(&mut ctx)?;
            }
            Ok(())
        };
        once().ok();
    }
    Ok(true)
}

fn leaves(scope: &DType) -> Vec<Leaf> {
    let mut leaves = vec![(vx::root(), scope.clone())];
    let mut index = 0;
    while index < leaves.len() && leaves.len() < 64 {
        let (parent, dtype) = leaves[index].clone();
        let Some(fields) = dtype.as_struct_fields_opt() else {
            index += 1;
            continue;
        };
        leaves.extend(fields.names().iter().unique().filter_map(|name| {
            let item = vx::get_item(name.clone(), parent.clone());
            Some((item, fields.field(name)?))
        }));
        index += 1;
    }
    leaves
}

fn get_projection_filter(mut root: Node<'_>) -> AResult<(Expression, Option<Expression>)> {
    let goal = root.any()?;
    let projection = build(root.child(), &goal)?;
    let filter = (root.below(4) != 0).then(|| build(root.child(), &BOOL));
    Ok((projection, filter.transpose()?))
}

fn build(mut node: Node<'_>, goal: &DType) -> AResult<Expression> {
    if node.depth > 0 && node.below(4) != 0 {
        let rules = [rules(goal), COMMON_RULES].concat();
        return node.pick(&rules)(&mut node, goal);
    }
    let matching = node
        .leaves
        .iter()
        .filter(|(_, dtype)| dtype.eq_ignore_nullability(goal))
        .collect_vec();
    if !matching.is_empty() && node.below(4) != 0 {
        return Ok(node.pick(&matching).0.clone());
    }
    Ok(vx::lit(node.draw(|u| random_scalar(u, goal))?))
}

const MAX_DEPTH: usize = 6;
const SCANS: usize = 16;
const SLOT_BYTES: usize = 4;
const BRANCHING: u64 = 4;
const BOOL: DType = DType::Bool(Nullability::Nullable);
const UTF8: DType = DType::Utf8(Nullability::Nullable);
const SIZES: [Option<u32>; 4] = [None, Some(0), Some(1), Some(2)];
const FLOATS: [PType; 3] = [PType::F16, PType::F32, PType::F64];

// We don't want BoundExpression here because a typecheck error panics and
// we don't want to fail the fuzzer in this case
type Leaf = (Expression, DType);
type Rule = fn(&mut Node<'_>, &DType) -> AResult<Expression>;

const BOOL_RULES: &[Rule] = &[
    |node, goal| Ok(vx::not(node.arg(goal)?)),
    |node, _| node.null_test(),
    logic,
    compare,
    between,
    |node, _| Ok(vx::like(node.arg(&UTF8)?, node.arg(&UTF8)?)),
    |node, _| Ok(vx::ilike(node.arg(&UTF8)?, node.arg(&UTF8)?)),
    |node, _| Ok(vx::not_like(node.arg(&UTF8)?, node.arg(&UTF8)?)),
    |node, _| Ok(vx::not_ilike(node.arg(&UTF8)?, node.arg(&UTF8)?)),
    is_nan,
    list_contains,
];
const COMMON_RULES: &[Rule] = &[
    |node, goal| Ok(vx::fill_null(node.arg(goal)?, node.arg(goal)?)),
    |node, goal| Ok(vx::mask(node.arg(goal)?, node.null_test()?)),
    |node, goal| Ok(vx::case_when_no_else(node.arg(&BOOL)?, node.arg(goal)?)),
    |node, goal| {
        Ok(vx::zip_expr(
            node.arg(&BOOL)?,
            node.arg(goal)?,
            node.arg(goal)?,
        ))
    },
    |node, goal| {
        Ok(vx::case_when(
            node.arg(&BOOL)?,
            node.arg(goal)?,
            node.arg(goal)?,
        ))
    },
    cast,
];

fn rules(goal: &DType) -> &'static [Rule] {
    match goal {
        DType::Bool(_) => BOOL_RULES,
        DType::Primitive(PType::U64, _) => &[numeric, list_sum, list_length, byte_length],
        DType::Primitive(PType::I64, _) => &[numeric, list_sum, |node, _| {
            Ok(vx::strpos(node.arg(&UTF8)?, node.arg(&UTF8)?))
        }],
        DType::Primitive(PType::F64, _) => &[numeric, list_sum],
        DType::Primitive(..) => &[numeric],
        DType::Decimal(..) if narrow(goal).is_ok() => &[decimal_add],
        DType::Utf8(_) => &[|node, goal| Ok(vx::lower(node.arg(goal)?))],
        DType::Struct(..) => &[pack, select],
        _ => &[],
    }
}

struct Node<'a> {
    leaves: &'a [Leaf],
    depth: usize,
    slots: &'a [u8],
    index: u64,
    children: u64,
    rng: Xoshiro256PlusPlus,
}

impl<'a> Node<'a> {
    fn new(leaves: &'a [Leaf], depth: usize, slots: &'a [u8], index: u64, seed: u64) -> Self {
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

    fn any(&mut self) -> AResult<DType> {
        if self.below(8) < 3 {
            return self.draw(|u| u.arbitrary());
        }
        let dtype = self.pick(self.leaves).1;
        Ok(match dtype.as_list_element_opt() {
            Some(element) if self.coin() => element.as_ref().clone(),
            _ => dtype,
        })
    }

    fn arg(&mut self, goal: &DType) -> AResult<Expression> {
        build(self.child(), goal)
    }

    fn null_test(&mut self) -> AResult<Expression> {
        let any = self.any()?;
        let child = self.arg(&any)?;
        Ok(if self.coin() {
            vx::is_null(child)
        } else {
            vx::is_not_null(child)
        })
    }
}

fn list(element: &DType, size: Option<u32>) -> DType {
    let (element, nullable) = (Arc::new(element.clone()), Nullability::Nullable);
    size.map_or_else(
        || DType::List(Arc::clone(&element), nullable),
        |size| DType::FixedSizeList(Arc::clone(&element), size, nullable),
    )
}

fn narrow(goal: &DType) -> AResult<DecimalDType> {
    let decimal = goal.as_decimal_opt().ok_or(IncorrectFormat)?;
    let precision = decimal.precision().checked_sub(1).ok_or(IncorrectFormat)?;
    DecimalDType::try_new(precision, decimal.scale()).map_err(|_| IncorrectFormat)
}

fn logic(node: &mut Node<'_>, goal: &DType) -> AResult<Expression> {
    let operator = node.pick(&[BooleanOperator::And, BooleanOperator::Or]);
    Ok(vx::boolean(operator, node.arg(goal)?, node.arg(goal)?))
}

fn compare(node: &mut Node<'_>, _: &DType) -> AResult<Expression> {
    let (any, operator) = (node.any()?, node.draw(|u| u.arbitrary())?);
    Ok(vx::compare(operator, node.arg(&any)?, node.arg(&any)?))
}

fn between(node: &mut Node<'_>, _: &DType) -> AResult<Expression> {
    let any = node.any()?;
    let strict = [StrictComparison::Strict, StrictComparison::NonStrict];
    let options = BetweenOptions {
        lower_strict: node.pick(&strict),
        upper_strict: node.pick(&strict),
    };
    let (value, lower, upper) = (node.arg(&any)?, node.arg(&any)?, node.arg(&any)?);
    Ok(vx::between(value, lower, upper, options))
}

fn is_nan(node: &mut Node<'_>, _: &DType) -> AResult<Expression> {
    let float = DType::Primitive(node.pick(&FLOATS), node.nullable());
    Ok(vx::is_nan(node.arg(&float)?))
}

fn list_contains(node: &mut Node<'_>, _: &DType) -> AResult<Expression> {
    let any = node.any()?;
    let items = node.arg(&list(&any, None))?;
    Ok(vx::list_contains(items, node.arg(&any)?))
}

fn list_sum(node: &mut Node<'_>, goal: &DType) -> AResult<Expression> {
    let ptypes = match goal {
        DType::Primitive(PType::U64, _) => &[PType::U8, PType::U16, PType::U32, PType::U64][..],
        DType::Primitive(PType::I64, _) => &[PType::I8, PType::I16, PType::I32, PType::I64][..],
        _ => &FLOATS[..],
    };
    let element = DType::Primitive(node.pick(ptypes), node.nullable());
    let size = node.pick(&SIZES);
    Ok(vx::list_sum(node.arg(&list(&element, size))?))
}

fn list_length(node: &mut Node<'_>, _: &DType) -> AResult<Expression> {
    let (any, size) = (node.any()?, node.pick(&SIZES));
    Ok(vx::list_length(node.arg(&list(&any, size))?))
}

fn byte_length(node: &mut Node<'_>, _: &DType) -> AResult<Expression> {
    let binary = DType::Binary(node.nullable());
    let child = if node.coin() { UTF8 } else { binary };
    Ok(vx::byte_length(node.arg(&child)?))
}

fn numeric(node: &mut Node<'_>, goal: &DType) -> AResult<Expression> {
    let operator = node.pick(&[
        NumericOperator::Add,
        NumericOperator::Sub,
        NumericOperator::Mul,
        NumericOperator::Div,
    ]);
    Ok(vx::numeric(operator, node.arg(goal)?, node.arg(goal)?))
}

fn decimal_add(node: &mut Node<'_>, goal: &DType) -> AResult<Expression> {
    let operand = DType::Decimal(narrow(goal)?, node.nullable());
    let operator = node.pick(&[NumericOperator::Add, NumericOperator::Sub]);
    let (left, right) = (node.arg(&operand)?, node.arg(&operand)?);
    Ok(vx::numeric(operator, left, right))
}

fn pack(node: &mut Node<'_>, goal: &DType) -> AResult<Expression> {
    let fields = goal.as_struct_fields_opt().ok_or(IncorrectFormat)?;
    let names = fields.names().iter().cloned();
    let values = names
        .zip(fields.fields())
        .map(|(name, dtype)| Ok((name, node.arg(&dtype)?)))
        .collect::<AResult<Vec<_>>>()?;
    Ok(vx::pack(values, node.nullable()))
}

fn select(node: &mut Node<'_>, goal: &DType) -> AResult<Expression> {
    let fields = goal.as_struct_fields_opt().ok_or(IncorrectFormat)?;
    let names = fields.names().iter().cloned().collect_vec();
    let extra = FieldName::from(format!("{}_", names.iter().join("")));
    let added = [(extra.clone(), node.any()?)];
    let wide = names.iter().cloned().zip(fields.fields()).chain(added);
    let wide = DType::Struct(wide.collect(), node.nullable());
    let child = node.arg(&wide)?;
    Ok(if node.coin() && names.iter().all_unique() {
        vx::select(names, child)
    } else {
        vx::select_exclude(vec![extra], child)
    })
}

fn cast(node: &mut Node<'_>, goal: &DType) -> AResult<Expression> {
    if goal.is_nested() {
        let to = goal.with_nullability(node.nullable());
        return Ok(vx::cast(node.arg(goal)?, to));
    }
    let from = node.any()?;
    Ok(vx::cast(node.arg(&from)?, goal.clone()))
}
