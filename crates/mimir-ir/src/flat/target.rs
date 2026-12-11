//! Target folding and effect-aware pruning over the existing flat IR schema.
use super::*;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

#[derive(Debug, thiserror::Error)]
pub enum TargetSpecializationError {
    #[error("unsupported hardware: {0}")]
    UnsupportedHardware(String),
    #[error(transparent)]
    Specialization(#[from] SpecializationError),
}
type Result<T> = std::result::Result<T, TargetSpecializationError>;
fn failure(message: &str) -> TargetSpecializationError {
    SpecializationError(message.into()).into()
}

fn literal(
    o: Operand,
    known: &BTreeMap<ValueId, Literal>,
    constants: &BTreeMap<ConstantId, u32>,
) -> Option<Literal> {
    match o {
        Operand::Literal(l) => Some(l),
        Operand::Value(id) => known.get(&id).copied(),
        Operand::Constant(id) => constants.get(&id).copied().map(Literal::U32),
        _ => None,
    }
}
fn binary(op: BinaryOp, a: Literal, b: Literal) -> Option<Literal> {
    use BinaryOp::*;
    macro_rules! integer {
        ($a:expr,$b:expr,$kind:ident) => {{
            let (a, b) = ($a, $b);
            match op {
                Add => Some(Literal::$kind(a.wrapping_add(b))),
                Sub => Some(Literal::$kind(a.wrapping_sub(b))),
                Mul => Some(Literal::$kind(a.wrapping_mul(b))),
                Div => a.checked_div(b).map(Literal::$kind),
                Rem => a.checked_rem(b).map(Literal::$kind),
                Eq => Some(Literal::Bool(a == b)),
                Ne => Some(Literal::Bool(a != b)),
                Lt => Some(Literal::Bool(a < b)),
                Le => Some(Literal::Bool(a <= b)),
                Gt => Some(Literal::Bool(a > b)),
                Ge => Some(Literal::Bool(a >= b)),
                _ => None,
            }
        }};
    }
    match (a, b) {
        (Literal::U32(a), Literal::U32(b)) => integer!(a, b, U32),
        (Literal::I32(a), Literal::I32(b)) => integer!(a, b, I32),
        (Literal::Bool(a), Literal::Bool(b)) => match op {
            And => Some(Literal::Bool(a && b)),
            Or => Some(Literal::Bool(a || b)),
            Eq => Some(Literal::Bool(a == b)),
            Ne => Some(Literal::Bool(a != b)),
            _ => None,
        },
        _ => None,
    }
}
fn reachable(r: &Routine) -> BTreeSet<BlockId> {
    let blocks: BTreeMap<_, _> = r.body.blocks.iter().map(|b| (b.id, b)).collect();
    let mut seen = BTreeSet::new();
    let mut work = vec![r.body.entry];
    while let Some(id) = work.pop() {
        if seen.insert(id) {
            work.extend(blocks[&id].terminator.edges().iter().map(|e| e.target));
        }
    }
    seen
}
fn dce(r: &mut Routine) {
    let definitions: BTreeMap<_, _> = r
        .body
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter_map(|i| i.result().map(|v| (v, i.operands())))
        .collect();
    let mut phis: BTreeMap<ValueId, Vec<Operand>> = BTreeMap::new();
    let blocks: BTreeMap<_, _> = r.body.blocks.iter().map(|b| (b.id, b)).collect();
    for b in &r.body.blocks {
        for edge in b.terminator.edges() {
            for (&id, &arg) in blocks[&edge.target].arguments.iter().zip(&edge.arguments) {
                phis.entry(id).or_default().push(arg);
            }
        }
    }
    let local: BTreeSet<_> = r
        .header
        .variables
        .iter()
        .filter_map(|v| {
            if let Variable::Storage {
                id,
                space: AddressSpace::Local,
                ..
            } = v
            {
                Some(*id)
            } else {
                None
            }
        })
        .collect();
    let mut stores: BTreeMap<StorageId, Vec<Operand>> = BTreeMap::new();
    let mut work = vec![];
    for b in &r.body.blocks {
        match b.terminator {
            Terminator::Conditional { condition, .. } => work.push(condition),
            Terminator::Return(Some(v)) => work.push(v),
            _ => {}
        }
        for i in &b.instructions {
            match i {
                Instruction::Value { .. } => {}
                Instruction::Store {
                    buffer: Operand::Storage(id),
                    index,
                    value,
                } if local.contains(id) => {
                    stores.entry(*id).or_default().extend([*index, *value]);
                }
                _ => {
                    work.extend(i.operands());
                    if let Some(id) = i.result() {
                        work.push(Operand::Value(id));
                    }
                }
            }
        }
    }
    let mut values = BTreeSet::new();
    let mut storage = BTreeSet::new();
    while let Some(o) = work.pop() {
        match o {
            Operand::Value(id) if values.insert(id) => {
                if let Some(args) = definitions.get(&id) {
                    work.extend(args);
                }
                if let Some(args) = phis.get(&id) {
                    work.extend(args);
                }
            }
            Operand::Storage(id) if storage.insert(id) => {
                if let Some(args) = stores.get(&id) {
                    work.extend(args);
                }
            }
            _ => {}
        }
    }
    let masks: BTreeMap<_, _> = r
        .body
        .blocks
        .iter()
        .map(|b| {
            (
                b.id,
                b.arguments
                    .iter()
                    .map(|id| values.contains(id))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    for b in &mut r.body.blocks {
        b.arguments.retain(|id| values.contains(id));
        for edge in b.terminator.edges_mut() {
            let mut i = 0;
            edge.arguments.retain(|_| {
                let keep = masks[&edge.target][i];
                i += 1;
                keep
            });
        }
        b.instructions.retain(|i| match i {
            Instruction::Value { result, .. } => values.contains(result),
            Instruction::Store {
                buffer: Operand::Storage(id),
                ..
            } if local.contains(id) => storage.contains(id),
            _ => true,
        });
    }
    r.header.variables.retain(|v| match v {
        Variable::Value { id, .. } => values.contains(id),
        Variable::Storage { id, .. } => storage.contains(id),
    });
}
fn prune(
    mut r: Routine,
    inputs: &[u32],
    profile: &TargetProfile,
    keep_inputs: bool,
) -> Result<Routine> {
    if inputs.len() != r.header.constants.len() {
        return Err(failure("kernel constant count mismatch"));
    }
    let mut constants: BTreeMap<_, _> = r
        .header
        .constants
        .iter()
        .copied()
        .zip(inputs.iter().copied())
        .collect();
    // Evaluate the DAG once in dependency order. Invalid expressions are not
    // diagnosed until a surviving use demands them, so discarded allocations
    // and calls cannot reject a valid fallback. This also avoids recursive or
    // exponential re-evaluation of shared constant subexpressions.
    for i in super::validate::constant_order(&r.header).map_err(|e| failure(&e.to_string()))? {
        let d = &r.header.derived_constants[i];
        let get = |a| match a {
            ConstantOperand::Literal(n) => Some(n),
            ConstantOperand::Constant(id) => constants.get(&id).copied(),
        };
        let (Some(a), Some(b)) = (get(d.lhs), get(d.rhs)) else {
            continue;
        };
        let value = match d.op {
            ConstantOp::Add => a.checked_add(b),
            ConstantOp::Sub => a.checked_sub(b),
            ConstantOp::Mul => a.checked_mul(b),
            ConstantOp::Div => a.checked_div(b),
            ConstantOp::Rem => a.checked_rem(b),
            ConstantOp::Min => Some(a.min(b)),
            ConstantOp::Max => Some(a.max(b)),
        };
        if let Some(value) = value {
            constants.insert(d.id, value);
        }
    }
    let witnesses: BTreeSet<_> = r
        .header
        .variables
        .iter()
        .filter_map(|v| {
            if let Variable::Value {
                id,
                ty: Type::Capability(_),
            } = v
            {
                Some(*id)
            } else {
                None
            }
        })
        .collect();
    for b in &mut r.body.blocks {
        if let Terminator::SwitchCap {
            capability,
            capable,
            fallback,
        } = &b.terminator
        {
            let edge = if profile.supports(*capability) {
                capable.clone()
            } else {
                fallback.clone()
            };
            b.terminator = Terminator::Branch(edge);
            b.merge = None;
        }
        b.arguments.retain(|id| !witnesses.contains(id));
        b.instructions.retain(|i| {
            !matches!(i, Instruction::RequireCapability { .. })
                && !i.result().is_some_and(|id| witnesses.contains(&id))
        });
    }
    let mut known = BTreeMap::new();
    loop {
        let live = reachable(&r);
        let previous = known.len();
        let mut folded = false;
        let blocks: BTreeMap<_, _> = r.body.blocks.iter().map(|b| (b.id, b)).collect();
        let mut incoming: BTreeMap<ValueId, Vec<Operand>> = BTreeMap::new();
        for b in r.body.blocks.iter().filter(|b| live.contains(&b.id)) {
            for edge in b.terminator.edges() {
                for (&id, &arg) in blocks[&edge.target].arguments.iter().zip(&edge.arguments) {
                    incoming.entry(id).or_default().push(arg);
                }
            }
        }
        for (id, args) in incoming {
            if let Some(first) = args.first().and_then(|a| literal(*a, &known, &constants)) {
                if args
                    .iter()
                    .all(|a| literal(*a, &known, &constants) == Some(first))
                {
                    known.insert(id, first);
                }
            }
        }
        // Only unaliased local scalar slots with one store are candidates. Entry
        // stores dominate all reachable blocks; other stores fold same-block loads.
        let eligible: BTreeSet<_> = r
            .header
            .variables
            .iter()
            .filter_map(|v| {
                if let Variable::Storage {
                    id,
                    space: AddressSpace::Local,
                    length: ConstantOperand::Literal(1),
                    ..
                } = v
                {
                    Some(*id)
                } else {
                    None
                }
            })
            .collect();
        let mut escaped = BTreeSet::new();
        let mut stores: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for b in r.body.blocks.iter().filter(|b| live.contains(&b.id)) {
            for a in b.terminator.operands() {
                if let Operand::Storage(id) = a {
                    escaped.insert(id);
                }
            }
            for (pos, i) in b.instructions.iter().enumerate() {
                match i {
                    Instruction::Store {
                        buffer: Operand::Storage(id),
                        index: Operand::Literal(Literal::U32(0)),
                        value,
                    } if eligible.contains(id) => {
                        stores.entry(*id).or_default().push((b.id, pos, *value));
                    }
                    Instruction::Value {
                        op:
                            ValueOp::Load {
                                buffer: Operand::Storage(id),
                                index: Operand::Literal(Literal::U32(0)),
                            },
                        ..
                    } if eligible.contains(id) => {}
                    _ => {
                        for a in i.operands() {
                            if let Operand::Storage(id) = a {
                                escaped.insert(id);
                            }
                        }
                    }
                }
            }
        }
        for b in r.body.blocks.iter().filter(|b| live.contains(&b.id)) {
            for (pos, i) in b.instructions.iter().enumerate() {
                if let Instruction::Value { result, op } = i {
                    let get = |o| literal(o, &known, &constants);
                    let value = match op {
                        ValueOp::Copy(a) => get(*a),
                        ValueOp::Binary { op, lhs, rhs } => get(*lhs)
                            .zip(get(*rhs))
                            .and_then(|(a, b)| binary(*op, a, b)),
                        ValueOp::Unary {
                            op: UnaryOp::Not,
                            value,
                        } => {
                            if let Some(Literal::Bool(v)) = get(*value) {
                                Some(Literal::Bool(!v))
                            } else {
                                None
                            }
                        }
                        ValueOp::Unary {
                            op: UnaryOp::Neg,
                            value,
                        } => {
                            if let Some(Literal::I32(v)) = get(*value) {
                                Some(Literal::I32(v.wrapping_neg()))
                            } else {
                                None
                            }
                        }
                        ValueOp::Cast {
                            value,
                            to: ScalarType::U32,
                        } => match get(*value) {
                            Some(Literal::I32(v)) => Some(Literal::U32(v as u32)),
                            Some(Literal::U32(v)) => Some(Literal::U32(v)),
                            _ => None,
                        },
                        ValueOp::Cast {
                            value,
                            to: ScalarType::I32,
                        } => match get(*value) {
                            Some(Literal::U32(v)) => Some(Literal::I32(v as i32)),
                            Some(Literal::I32(v)) => Some(Literal::I32(v)),
                            _ => None,
                        },
                        ValueOp::Load {
                            buffer: Operand::Storage(id),
                            index: Operand::Literal(Literal::U32(0)),
                        } if !escaped.contains(id) => {
                            stores.get(id).filter(|s| s.len() == 1).and_then(|s| {
                                let (block, at, value) = s[0];
                                if (block == b.id && at < pos)
                                    || block == r.body.entry && block != b.id
                                {
                                    get(value)
                                } else {
                                    None
                                }
                            })
                        }
                        _ => None,
                    };
                    if let Some(v) = value {
                        known.insert(*result, v);
                    }
                }
            }
        }
        for b in &mut r.body.blocks {
            if !live.contains(&b.id) {
                continue;
            }
            if let Terminator::Conditional {
                condition,
                then_edge,
                else_edge,
            } = &b.terminator
            {
                if let Some(Literal::Bool(value)) = literal(*condition, &known, &constants) {
                    let edge = if value {
                        then_edge.clone()
                    } else {
                        else_edge.clone()
                    };
                    if !matches!(b.merge,Some(Merge::Loop{merge,..}) if edge.target!=merge) {
                        b.merge = None;
                    }
                    b.terminator = Terminator::Branch(edge);
                    folded = true;
                }
            }
        }
        if !folded && known.len() == previous {
            break;
        }
    }
    let live = reachable(&r);
    for b in r.body.blocks.iter().filter(|b| live.contains(&b.id)) {
        if let Terminator::CompileError(message) = &b.terminator {
            return Err(TargetSpecializationError::UnsupportedHardware(
                message.clone(),
            ));
        }
    }
    let structural: BTreeSet<_> = r
        .body
        .blocks
        .iter()
        .filter(|b| live.contains(&b.id))
        .filter_map(|b| b.merge)
        .flat_map(|m| match m {
            Merge::Selection { merge } => vec![merge],
            Merge::Loop { merge, continuing } => vec![merge, continuing],
        })
        .collect();
    r.body
        .blocks
        .retain(|b| live.contains(&b.id) || structural.contains(&b.id));
    for b in &mut r.body.blocks {
        if !live.contains(&b.id) {
            b.arguments.clear();
            b.instructions.clear();
            b.merge = None;
            b.terminator = Terminator::Unreachable;
            continue;
        }
        for i in &mut b.instructions {
            for a in i.operands_mut() {
                if let Some(v) = literal(*a, &known, &constants) {
                    *a = Operand::Literal(v);
                }
            }
        }
        if let Terminator::Conditional { condition, .. } = &mut b.terminator {
            if let Some(v) = literal(*condition, &known, &constants) {
                *condition = Operand::Literal(v);
            }
        }
        if let Terminator::Return(Some(a)) = &mut b.terminator {
            if let Some(v) = literal(*a, &known, &constants) {
                *a = Operand::Literal(v);
            }
        }
        for edge in b.terminator.edges_mut() {
            for a in &mut edge.arguments {
                if let Some(v) = literal(*a, &known, &constants) {
                    *a = Operand::Literal(v);
                }
            }
        }
    }
    dce(&mut r);
    let evaluate = |a| match a {
        ConstantOperand::Literal(n) => Ok(n),
        ConstantOperand::Constant(id) => constants
            .get(&id)
            .copied()
            .ok_or_else(|| failure("invalid arithmetic in a surviving constant")),
    };
    for b in &mut r.body.blocks {
        for i in &mut b.instructions {
            for a in i.operands_mut() {
                if let Operand::Constant(id) = a {
                    *a = Operand::Literal(Literal::U32(evaluate(ConstantOperand::Constant(*id))?));
                }
            }
            if let Instruction::Call { constants, .. } = i {
                for a in constants {
                    *a = ConstantOperand::Literal(evaluate(*a)?);
                }
            }
        }
    }
    for b in &mut r.body.blocks {
        let resolve = |a: &mut Operand| -> Result<()> {
            if let Operand::Constant(id) = a {
                *a = Operand::Literal(Literal::U32(evaluate(ConstantOperand::Constant(*id))?));
            }
            Ok(())
        };
        match &mut b.terminator {
            Terminator::Conditional { condition, .. } => resolve(condition)?,
            Terminator::Return(Some(a)) => resolve(a)?,
            _ => {}
        }
        for edge in b.terminator.edges_mut() {
            for a in &mut edge.arguments {
                resolve(a)?;
            }
        }
    }
    for v in &mut r.header.variables {
        if let Variable::Storage { length, .. } = v {
            *length = ConstantOperand::Literal(evaluate(*length)?);
        }
    }
    r.header.derived_constants.clear();
    if !keep_inputs {
        r.header.constants.clear();
    }
    Ok(r)
}
impl ValidatedModule {
    pub fn needs_target_specialization(&self, index: usize) -> bool {
        let Some(kernel) = self.module.kernels.get(index) else {
            return false;
        };
        let functions: BTreeMap<_, _> = self
            .module
            .functions
            .iter()
            .map(|f| (f.id, &f.routine))
            .collect();
        let mut seen = BTreeSet::new();
        let mut work = vec![&kernel.routine];
        while let Some(r) = work.pop() {
            for b in &r.body.blocks {
                if matches!(
                    b.terminator,
                    Terminator::SwitchCap { .. } | Terminator::CompileError(_)
                ) {
                    return true;
                }
                for i in &b.instructions {
                    if let Instruction::Call { function, .. } = i {
                        if seen.insert(*function) {
                            work.push(functions[function]);
                        }
                    }
                }
            }
        }
        false
    }
    /// Produce backend-ready target-selected IR without repeating full module
    /// validation. The selected kernel is index zero; callees are instantiated
    /// per tuple of constant values and contain no capability tokens or unsupported branches.
    pub fn specialize_for_target(
        &self,
        index: usize,
        constant_values: &[u32],
        profile: &TargetProfile,
    ) -> Result<Self> {
        let source = self
            .module
            .kernels
            .get(index)
            .ok_or_else(|| failure("unknown kernel index"))?;
        let mut kernel = source.clone();
        kernel.routine = prune(kernel.routine, constant_values, profile, true)?;
        let originals: BTreeMap<_, _> = self.module.functions.iter().map(|f| (f.id, f)).collect();
        let mut instances = BTreeMap::new();
        let mut pending = VecDeque::new();
        fn calls(
            r: &mut Routine,
            instances: &mut BTreeMap<FunctionInstance, FunctionId>,
            pending: &mut VecDeque<FunctionInstance>,
        ) {
            for b in &mut r.body.blocks {
                for i in &mut b.instructions {
                    if let Instruction::Call {
                        function,
                        constants,
                        ..
                    } = i
                    {
                        let instance = FunctionInstance {
                            function: *function,
                            constants: constants
                                .iter()
                                .map(|a| {
                                    if let ConstantOperand::Literal(n) = a {
                                        *n
                                    } else {
                                        unreachable!()
                                    }
                                })
                                .collect(),
                        };
                        let next = FunctionId(instances.len() as u32);
                        let id = *instances.entry(instance.clone()).or_insert_with(|| {
                            pending.push_back(instance);
                            next
                        });
                        *function = id;
                        constants.clear();
                    }
                }
            }
        }
        calls(&mut kernel.routine, &mut instances, &mut pending);
        let mut functions = vec![];
        while let Some(instance) = pending.pop_front() {
            let mut f = (*originals[&instance.function]).clone();
            f.id = instances[&instance];
            f.routine = prune(f.routine, &instance.constants, profile, false)?;
            calls(&mut f.routine, &mut instances, &mut pending);
            functions.push(f);
        }
        Ok(Self {
            module: Module {
                kernels: vec![kernel],
                functions,
            },
        })
    }
}
