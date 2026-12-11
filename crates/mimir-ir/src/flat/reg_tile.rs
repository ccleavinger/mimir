//! Portable subgroup matrix emulation. General tiles use private replicas;
//! small tiles can use scalar SSA lane fragments in a proven full subgroup.
//! No synchronization or launch geometry is chosen by this lowering.
use super::*;
mod subgroup;
use std::collections::BTreeMap;
pub const SUBGROUP_TILE_ELEMENTS_PER_LANE: u32 = 2;

pub fn subgroup_tile_budget(
    routine: &Routine,
    constants: &BTreeMap<ConstantId, u32>,
    subgroup_size: u32,
) -> Result<bool, ValidationError> {
    let evaluator = Lower::shape_evaluator(routine, constants);
    evaluator.fits_subgroup(subgroup_size)
}
fn err(message: &str) -> ValidationError {
    ValidationError(message.into())
}
fn u(n: u32) -> Operand {
    Operand::Literal(Literal::U32(n))
}

/// Resolve the shape agreement of matrix values that flow across CFG edges.
pub fn matrix_argument_shapes(
    routine: &Routine,
    constants: &BTreeMap<ConstantId, u32>,
) -> Result<BTreeMap<ValueId, [u32; 2]>, ValidationError> {
    let is_tile = |id| {
        routine.header.variables.iter().any(|v| {
        matches!(v, Variable::Value { id: value, ty: Type::RegTile { .. } } if *value == id)
    })
    };
    let argument_ids: Vec<_> = routine
        .body
        .blocks
        .iter()
        .flat_map(|b| b.arguments.iter().copied())
        .filter(|id| is_tile(*id))
        .collect();
    if argument_ids.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut shapes = matrix_shapes(routine, constants)?;
    shapes.retain(|id, _| argument_ids.contains(id));
    Ok(shapes)
}

/// Resolve all specialized register tile shapes, including cyclic SSA joins.
pub fn matrix_shapes(
    routine: &Routine,
    constants: &BTreeMap<ConstantId, u32>,
) -> Result<BTreeMap<ValueId, [u32; 2]>, ValidationError> {
    let ids: std::collections::BTreeSet<_> = routine
        .header
        .variables
        .iter()
        .filter_map(|v| match v {
            Variable::Value {
                id,
                ty: Type::RegTile { .. },
            } => Some(*id),
            _ => None,
        })
        .collect();
    let mut seeds = BTreeMap::new();
    let mut links: BTreeMap<ValueId, Vec<ValueId>> = BTreeMap::new();
    let mut link = |id, source| {
        if let Operand::Value(source) = source {
            links.entry(id).or_default().push(source);
            links.entry(source).or_default().push(id);
        }
    };
    let blocks: BTreeMap<_, _> = routine.body.blocks.iter().map(|b| (b.id, b)).collect();
    let evaluator = Lower::shape_evaluator(routine, constants);
    for block in &routine.body.blocks {
        for instruction in &block.instructions {
            if let Instruction::Value { result, op } = instruction {
                match op {
                    ValueOp::MatFill { shape, .. } | ValueOp::MatLoad { shape, .. } => {
                        seeds.insert(*result, evaluator.shape(*shape)?);
                    }
                    ValueOp::Copy(source) if ids.contains(result) => link(*result, *source),
                    ValueOp::MatMulAdd { accumulator, .. } => link(*result, *accumulator),
                    _ => {}
                }
            }
        }
        for edge in block.terminator.edges() {
            for (&id, &source) in blocks[&edge.target].arguments.iter().zip(&edge.arguments) {
                if ids.contains(&id) {
                    link(id, source);
                }
            }
        }
    }
    let mut shapes = BTreeMap::new();
    for (&id, &shape) in &seeds {
        let mut pending = vec![id];
        while let Some(id) = pending.pop() {
            if let Some(known) = shapes.insert(id, shape) {
                if known != shape {
                    return Err(err("matrix shapes must agree across control-flow edges"));
                }
                continue;
            }
            pending.extend(links.get(&id).into_iter().flatten().copied());
        }
    }
    if shapes.len() != ids.len() {
        return Err(err("matrix argument shape has no definition"));
    }
    Ok(shapes)
}
#[derive(Clone, Copy)]
struct Tile {
    storage: Operand,
    extra: Option<Operand>,
    shape: [u32; 2],
    element: ScalarType,
    fragment: bool,
}
struct Lower {
    variables: Vec<Variable>,
    blocks: Vec<Block>,
    current: usize,
    next_value: u32,
    next_storage: u32,
    next_block: u32,
    definitions: BTreeMap<ValueId, ValueOp>,
    constants: BTreeMap<ConstantId, u32>,
    tiles: BTreeMap<ValueId, Tile>,
    subgroup: Option<u32>,
}
impl Lower {
    fn shape_evaluator(routine: &Routine, constants: &BTreeMap<ConstantId, u32>) -> Self {
        let definitions = routine
            .body
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .filter_map(|i| {
                if let Instruction::Value { result, op } = i {
                    Some((*result, op.clone()))
                } else {
                    None
                }
            })
            .collect();
        Self {
            variables: vec![],
            blocks: vec![],
            current: 0,
            next_value: 0,
            next_storage: 0,
            next_block: 0,
            definitions,
            constants: constants.clone(),
            tiles: BTreeMap::new(),
            subgroup: None,
        }
    }

    fn fits_subgroup(&self, size: u32) -> Result<bool, ValidationError> {
        let limit = size.saturating_mul(SUBGROUP_TILE_ELEMENTS_PER_LANE);
        for op in self.definitions.values() {
            if let ValueOp::MatFill { shape, .. } | ValueOp::MatLoad { shape, .. } = op {
                let [rows, cols] = self.shape(*shape)?;
                if rows * cols > limit {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
    fn fragment_operand(&mut self, element: ScalarType) -> Operand {
        let id = ValueId(self.next_value);
        self.next_value += 1;
        self.variables.push(Variable::Value {
            id,
            ty: Type::Scalar(element),
        });
        Operand::Value(id)
    }

    fn phi_tile(&mut self, element: ScalarType, shape: [u32; 2]) -> Tile {
        let Some(size) = self.subgroup else {
            return self.allocate(element, shape);
        };
        Tile {
            storage: self.fragment_operand(element),
            extra: (shape[0] * shape[1] > size).then(|| self.fragment_operand(element)),
            element,
            shape,
            fragment: true,
        }
    }

    fn copy_tile(&mut self, source: Tile, destination: Tile) -> Result<(), ValidationError> {
        self.loop_for(source.shape[0] * source.shape[1], |lower, index| {
            let value = lower.load(source, index);
            lower.store(destination, index, value);
            Ok(())
        })
    }

    fn tile_edges(
        &mut self,
        terminator: &mut Terminator,
        arguments: &BTreeMap<BlockId, Vec<ValueId>>,
        shapes: &BTreeMap<ValueId, [u32; 2]>,
    ) -> Result<(), ValidationError> {
        let from = self.current;
        for edge in terminator.edges_mut() {
            let mut copies = vec![];
            let mut original = std::mem::take(&mut edge.arguments).into_iter();
            for argument in &arguments[&edge.target] {
                let value = original.next().expect("validated edge argument count");
                if shapes.contains_key(argument) {
                    let source = self.tile(value)?;
                    let destination = self.tiles[argument];
                    if destination.fragment {
                        edge.arguments.push(source.storage);
                        edge.arguments.extend(source.extra);
                    } else if source.storage != destination.storage {
                        copies.push((source, destination));
                    }
                } else {
                    edge.arguments.push(value);
                }
            }
            if copies.is_empty() {
                continue;
            }
            // Copies belong to this edge only. In particular a conditional
            // predecessor can feed a different value to each successor.
            let bridge = self.block();
            self.current = bridge;
            let mut staged = vec![];
            for &(source, destination) in &copies {
                let source = if copies
                    .iter()
                    .any(|(_, other)| other.storage == source.storage)
                {
                    let scratch = self.allocate(source.element, source.shape);
                    self.copy_tile(source, scratch)?;
                    scratch
                } else {
                    source
                };
                staged.push((source, destination));
            }
            for (source, destination) in staged {
                self.copy_tile(source, destination)?;
            }
            self.blocks[self.current].terminator =
                Terminator::Branch(std::mem::replace(edge, self.edge(bridge)));
        }
        self.current = from;
        Ok(())
    }

    fn emit(&mut self, i: Instruction) {
        self.blocks[self.current].instructions.push(i)
    }
    fn value(&mut self, t: ScalarType, op: ValueOp) -> Operand {
        let id = ValueId(self.next_value);
        self.next_value += 1;
        self.variables.push(Variable::Value {
            id,
            ty: Type::Scalar(t),
        });
        self.emit(Instruction::Value { result: id, op });
        Operand::Value(id)
    }
    fn binary(&mut self, op: BinaryOp, a: Operand, b: Operand) -> Operand {
        self.value(ScalarType::U32, ValueOp::Binary { op, lhs: a, rhs: b })
    }
    fn load(&mut self, t: Tile, index: Operand) -> Operand {
        self.value(
            t.element,
            ValueOp::Load {
                buffer: t.storage,
                index,
            },
        )
    }
    fn store(&mut self, t: Tile, index: Operand, value: Operand) {
        self.emit(Instruction::Store {
            buffer: t.storage,
            index,
            value,
        })
    }
    fn cast(&mut self, value: Operand, from: ScalarType) -> Operand {
        if from == ScalarType::F32 {
            value
        } else {
            self.value(
                ScalarType::F32,
                ValueOp::Cast {
                    value,
                    to: ScalarType::F32,
                },
            )
        }
    }
    fn block(&mut self) -> usize {
        let id = BlockId(self.next_block);
        self.next_block += 1;
        self.blocks.push(Block {
            id,
            arguments: vec![],
            instructions: vec![],
            merge: None,
            terminator: Terminator::Unreachable,
        });
        self.blocks.len() - 1
    }
    fn edge(&self, i: usize) -> Edge {
        Edge {
            target: self.blocks[i].id,
            arguments: vec![],
        }
    }
    fn branch(&mut self, i: usize) {
        self.blocks[self.current].terminator = Terminator::Branch(self.edge(i));
    }
    fn loop_for(
        &mut self,
        end: u32,
        body: impl FnOnce(&mut Self, Operand) -> Result<(), ValidationError>,
    ) -> Result<(), ValidationError> {
        let head = self.block();
        let run = self.block();
        let cont = self.block();
        let merge = self.block();
        // An SSA induction variable avoids private scalar scratch allocations.
        let id = ValueId(self.next_value);
        self.next_value += 1;
        self.variables.push(Variable::Value {
            id,
            ty: Type::Scalar(ScalarType::U32),
        });
        let mut edge = self.edge(head);
        edge.arguments.push(u(0));
        self.blocks[self.current].terminator = Terminator::Branch(edge);
        self.current = head;
        self.blocks[head].arguments.push(id);
        let index = Operand::Value(id);
        let condition = self.value(
            ScalarType::Bool,
            ValueOp::Binary {
                op: BinaryOp::Lt,
                lhs: index,
                rhs: u(end),
            },
        );
        self.blocks[head].merge = Some(Merge::Loop {
            merge: self.blocks[merge].id,
            continuing: self.blocks[cont].id,
        });
        self.blocks[head].terminator = Terminator::Conditional {
            condition,
            then_edge: self.edge(run),
            else_edge: self.edge(merge),
        };
        self.current = run;
        body(self, index)?;
        self.branch(cont);
        self.current = cont;
        let next = self.binary(BinaryOp::Add, index, u(1));
        let mut back = self.edge(head);
        back.arguments.push(next);
        self.blocks[cont].terminator = Terminator::Branch(back);
        self.current = merge;
        Ok(())
    }
    fn literal(&self, o: Operand, depth: usize) -> Option<u32> {
        if depth > 64 {
            return None;
        }
        match o {
            Operand::Literal(Literal::U32(v)) => Some(v),
            Operand::Constant(id) => self.constants.get(&id).copied(),
            Operand::Value(id) => match self.definitions.get(&id)? {
                ValueOp::Copy(a) => self.literal(*a, depth + 1),
                ValueOp::Binary { op, lhs, rhs } => {
                    let a = self.literal(*lhs, depth + 1)?;
                    let b = self.literal(*rhs, depth + 1)?;
                    match op {
                        BinaryOp::Add => a.checked_add(b),
                        BinaryOp::Sub => a.checked_sub(b),
                        BinaryOp::Mul => a.checked_mul(b),
                        BinaryOp::Div => a.checked_div(b),
                        BinaryOp::Rem => a.checked_rem(b),
                        _ => None,
                    }
                }
                _ => None,
            },
            _ => None,
        }
    }
    fn shape(&self, shape: [Operand; 2]) -> Result<[u32; 2], ValidationError> {
        let a = self
            .literal(shape[0], 0)
            .ok_or_else(|| err("matrix dimensions must resolve to specialization constants"))?;
        let b = self
            .literal(shape[1], 0)
            .ok_or_else(|| err("matrix dimensions must resolve to specialization constants"))?;
        if a == 0 || b == 0 || a.checked_mul(b).is_none() {
            return Err(err(
                "matrix dimensions must be positive and element count must fit u32",
            ));
        }
        Ok([a, b])
    }
    fn tile(&self, o: Operand) -> Result<Tile, ValidationError> {
        if let Operand::Value(id) = o {
            self.tiles
                .get(&id)
                .copied()
                .ok_or_else(|| err("undefined matrix tile"))
        } else {
            Err(err("matrix tile must be local SSA value"))
        }
    }
    fn view_shape(&self, o: Operand, depth: usize) -> Option<[Operand; 2]> {
        if depth > 64 {
            return None;
        }
        let Operand::Value(id) = o else { return None };
        match self.definitions.get(&id)? {
            ValueOp::MemTile { shape, .. } | ValueOp::TileSlice { shape, .. } => Some(*shape),
            ValueOp::TileTranspose { view } => {
                self.view_shape(*view, depth + 1).map(|s| [s[1], s[0]])
            }
            ValueOp::Copy(view) => self.view_shape(*view, depth + 1),
            _ => None,
        }
    }
    fn check_view(&self, view: Operand, shape: [u32; 2]) -> Result<(), ValidationError> {
        if let Some(actual) = self.view_shape(view, 0) {
            for i in 0..2 {
                if let Some(n) = self.literal(actual[i], 0) {
                    if n != shape[i] {
                        return Err(err("matrix and memory tile shapes must match"));
                    }
                }
            }
        }
        Ok(())
    }
    fn allocate(&mut self, element: ScalarType, shape: [u32; 2]) -> Tile {
        let id = StorageId(self.next_storage);
        self.next_storage += 1;
        self.variables.push(Variable::Storage {
            id,
            element,
            space: AddressSpace::Local,
            length: ConstantOperand::Literal(shape[0] * shape[1]),
        });
        Tile {
            storage: Operand::Storage(id),
            extra: None,
            shape,
            element,
            fragment: false,
        }
    }
    fn instruction(
        &mut self,
        i: Instruction,
        types: &BTreeMap<ValueId, Type>,
    ) -> Result<(), ValidationError> {
        if self.subgroup.is_some() && self.subgroup_instruction(&i, types)? {
            return Ok(());
        }
        match i {
            Instruction::Value { result, op }
                if matches!(types.get(&result), Some(Type::RegTile { .. })) =>
            {
                let Type::RegTile { element, .. } = types[&result] else {
                    unreachable!()
                };
                let tile = match op {
                    ValueOp::Copy(source) => self.tile(source)?,
                    ValueOp::MatFill { shape, value } => {
                        let shape = self.shape(shape)?;
                        let t = self.allocate(element, shape);
                        self.loop_for(shape[0] * shape[1], |l, index| {
                            l.store(t, index, value);
                            Ok(())
                        })?;
                        t
                    }
                    ValueOp::MatLoad { shape, view, .. } => {
                        let shape = self.shape(shape)?;
                        self.check_view(view, shape)?;
                        let t = self.allocate(element, shape);
                        self.loop_for(shape[0] * shape[1], |l, index| {
                            let row = l.binary(BinaryOp::Div, index, u(shape[1]));
                            let col = l.binary(BinaryOp::Rem, index, u(shape[1]));
                            let value = l.value(
                                element,
                                ValueOp::TileLoad {
                                    view,
                                    index: [row, col],
                                },
                            );
                            l.store(t, index, value);
                            Ok(())
                        })?;
                        t
                    }
                    ValueOp::MatMulAdd { a, b, accumulator } => {
                        let a = self.tile(a)?;
                        let b = self.tile(b)?;
                        let c = self.tile(accumulator)?;
                        if a.shape[1] != b.shape[0] || c.shape != [a.shape[0], b.shape[1]] {
                            return Err(err(
                                "matrix multiply dimensions must be A[M,K], B[K,N], accumulator[M,N]",
                            ));
                        }
                        let t = self.allocate(element, c.shape);
                        self.loop_for(c.shape[0] * c.shape[1], |l, index| {
                            let initial = l.load(c, index);
                            let row = l.binary(BinaryOp::Div, index, u(c.shape[1]));
                            let col = l.binary(BinaryOp::Rem, index, u(c.shape[1]));
                            let base = l.binary(BinaryOp::Mul, row, u(a.shape[1]));
                            let sum = l.fold_for(a.shape[1], initial, |l, k, old| {
                                let ai = base;
                                let ai = l.binary(BinaryOp::Add, ai, k);
                                let bi = l.binary(BinaryOp::Mul, k, u(b.shape[1]));
                                let bi = l.binary(BinaryOp::Add, bi, col);
                                let av = l.load(a, ai);
                                let av = l.cast(av, a.element);
                                let bv = l.load(b, bi);
                                let bv = l.cast(bv, b.element);
                                let product = l.value(
                                    ScalarType::F32,
                                    ValueOp::Binary {
                                        op: BinaryOp::Mul,
                                        lhs: av,
                                        rhs: bv,
                                    },
                                );
                                let sum = l.value(
                                    ScalarType::F32,
                                    ValueOp::Binary {
                                        op: BinaryOp::Add,
                                        lhs: old,
                                        rhs: product,
                                    },
                                );
                                Ok(sum)
                            })?;
                            l.store(t, index, sum);
                            Ok(())
                        })?;
                        t
                    }
                    _ => return Err(err("invalid register tile definition")),
                };
                self.tiles.insert(result, tile);
            }
            Instruction::MatStore { tile, view } => {
                let tile = self.tile(tile)?;
                self.check_view(view, tile.shape)?;
                let lane = self.value(
                    ScalarType::U32,
                    ValueOp::Builtin {
                        builtin: Builtin::SubgroupLocalId,
                        axis: Axis::X,
                    },
                );
                let leader = self.value(
                    ScalarType::Bool,
                    ValueOp::Binary {
                        op: BinaryOp::Eq,
                        lhs: lane,
                        rhs: u(0),
                    },
                );
                let run = self.block();
                let merge = self.block();
                self.blocks[self.current].merge = Some(Merge::Selection {
                    merge: self.blocks[merge].id,
                });
                self.blocks[self.current].terminator = Terminator::Conditional {
                    condition: leader,
                    then_edge: self.edge(run),
                    else_edge: self.edge(merge),
                };
                self.current = run;
                self.loop_for(tile.shape[0] * tile.shape[1], |l, index| {
                    let row = l.binary(BinaryOp::Div, index, u(tile.shape[1]));
                    let col = l.binary(BinaryOp::Rem, index, u(tile.shape[1]));
                    let value = l.load(tile, index);
                    l.emit(Instruction::TileStore {
                        view,
                        index: [row, col],
                        value,
                    });
                    Ok(())
                })?;
                self.branch(merge);
                self.current = merge;
            }
            other => self.emit(other),
        }
        Ok(())
    }
}
impl ValidatedModule {
    /// Whether the selected kernel or a reachable helper owns matrix values.
    pub fn uses_reg_tiles(&self, index: usize) -> bool {
        let Some(kernel) = self.module.kernels.get(index) else {
            return false;
        };
        let mut work = vec![&kernel.routine];
        let mut seen = std::collections::BTreeSet::new();
        while let Some(r) = work.pop() {
            if r.header.variables.iter().any(|v| {
                matches!(
                    v,
                    Variable::Value {
                        ty: Type::RegTile { .. },
                        ..
                    }
                )
            }) {
                return true;
            }
            for i in r.body.blocks.iter().flat_map(|b| &b.instructions) {
                if let Instruction::Call { function, .. } = i {
                    if seen.insert(*function) {
                        if let Some(f) = self.module.functions.iter().find(|f| f.id == *function) {
                            work.push(&f.routine)
                        }
                    }
                }
            }
        }
        false
    }

    /// Lower portable matrix values to scalar loops. The selected kernel and
    /// reachable function instances are returned in the same IR schema. Native
    /// implementations can replace eligible operations before this baseline.
    pub fn lower_reg_tiles(
        &self,
        index: usize,
        constant_values: &[u32],
    ) -> Result<Option<Self>, ValidationError> {
        self.lower_reg_tiles_impl(index, constant_values, None)
    }
    /// Scalar SSA lane fragments for tiles fitting a known, full subgroup.
    /// The backend must enforce this subgroup size and convergent participation.
    /// Larger tile graphs retain the general scalar representation.
    pub fn lower_reg_tiles_for_subgroup(
        &self,
        index: usize,
        constant_values: &[u32],
        size: u32,
    ) -> Result<Option<Self>, ValidationError> {
        if size == 0 {
            return Err(err("scalar subgroup size must be positive"));
        }
        self.lower_reg_tiles_impl(index, constant_values, Some(size))
    }
    fn lower_reg_tiles_impl(
        &self,
        index: usize,
        constant_values: &[u32],
        subgroup: Option<u32>,
    ) -> Result<Option<Self>, ValidationError> {
        if self.needs_target_specialization(index) {
            return Err(err("run specialize_for_target before matrix lowering"));
        }
        let has_tiles = |r: &Routine| {
            r.header.variables.iter().any(|v| {
                matches!(
                    v,
                    Variable::Value {
                        ty: Type::RegTile { .. },
                        ..
                    }
                )
            })
        };
        if !self.uses_reg_tiles(index) {
            return Ok(None);
        }
        // Reuse target preparation to bake helper constants per call instance and
        // discard unreachable code before allocating emulated matrix storage.
        let prepared = self
            .specialize_for_target(
                index,
                constant_values,
                &TargetProfile::new([CapabilityKind::TileCopy]),
            )
            .map_err(|e| err(&e.to_string()))?;
        let spec = prepared
            .specialize_kernel(0, constant_values)
            .map_err(|e| err(&e.to_string()))?;
        let mut module = prepared.module;
        for (r, constants) in
            std::iter::once((&mut module.kernels[0].routine, spec.kernel.constants)).chain(
                module
                    .functions
                    .iter_mut()
                    .map(|f| (&mut f.routine, BTreeMap::new())),
            )
        {
            if !has_tiles(r) {
                continue;
            }
            let shapes = matrix_argument_shapes(r, &constants)?;
            let block_arguments: BTreeMap<_, _> = r
                .body
                .blocks
                .iter()
                .map(|block| (block.id, block.arguments.clone()))
                .collect();
            let mut types = BTreeMap::new();
            let mut nv = 0;
            let mut ns = 0;
            for v in &r.header.variables {
                match v {
                    Variable::Value { id, ty } => {
                        types.insert(*id, *ty);
                        nv = nv.max(
                            id.0.checked_add(1)
                                .ok_or_else(|| err("no room for matrix value IDs"))?,
                        )
                    }
                    Variable::Storage { id, .. } => {
                        ns = ns.max(
                            id.0.checked_add(1)
                                .ok_or_else(|| err("no room for matrix storage IDs"))?,
                        )
                    }
                }
            }
            // Bound IDs for scalar loops, fragment SSA and parallel edge copies.
            let count = u32::try_from(
                r.body
                    .blocks
                    .iter()
                    .map(|b| {
                        b.instructions.len()
                            + b.arguments.len()
                            + b.terminator
                                .edges()
                                .iter()
                                .map(|edge| edge.arguments.len())
                                .sum::<usize>()
                    })
                    .sum::<usize>(),
            )
            .map_err(|_| err("too many matrix instructions"))?;
            let reserve = count
                .checked_mul(128)
                .ok_or_else(|| err("too many matrix instructions"))?;
            nv.checked_add(reserve)
                .ok_or_else(|| err("no room for matrix value IDs"))?;
            ns.checked_add(reserve)
                .ok_or_else(|| err("no room for matrix storage IDs"))?;
            let next_block = r
                .body
                .blocks
                .iter()
                .map(|b| b.id.0)
                .max()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or_else(|| err("no room for matrix block IDs"))?;
            next_block
                .checked_add(
                    count
                        .checked_mul(32)
                        .ok_or_else(|| err("too many matrix blocks"))?,
                )
                .ok_or_else(|| err("no room for matrix block IDs"))?;
            let mut l = Lower::shape_evaluator(r, &constants);
            l.next_value = nv;
            l.next_storage = ns;
            l.next_block = next_block;
            l.subgroup = subgroup;
            // A whole routine uses one representation so aliases and reused
            // operands retain their snapshot semantics across every consumer.
            if let Some(size) = subgroup {
                if !l.fits_subgroup(size)? {
                    l.subgroup = None;
                }
            }
            for (&id, &shape) in &shapes {
                let Type::RegTile { element, .. } = types[&id] else {
                    unreachable!()
                };
                let tile = l.phi_tile(element, shape);
                l.tiles.insert(id, tile);
            }
            // Dominance order from verifier: repeatedly select blocks whose
            // external register operands have already been lowered.
            let mut remaining = r.body.blocks.clone();
            while !remaining.is_empty() {
                let position = remaining
                    .iter()
                    .position(|b| {
                        let local: std::collections::BTreeSet<_> = b
                            .instructions
                            .iter()
                            .filter_map(Instruction::result)
                            .collect();
                        b.instructions
                            .iter()
                            .flat_map(Instruction::operands)
                            .chain(b.terminator.operands())
                            .all(|o| match o {
                                Operand::Value(id)
                                    if matches!(types.get(&id), Some(Type::RegTile { .. })) =>
                                {
                                    local.contains(&id) || l.tiles.contains_key(&id)
                                }
                                _ => true,
                            })
                    })
                    .ok_or_else(|| err("cyclic register tile dependencies"))?;
                let mut b = remaining.remove(position);
                let current = l.blocks.len();
                l.blocks.push(Block {
                    instructions: vec![],
                    merge: None,
                    terminator: Terminator::Unreachable,
                    ..b.clone()
                });
                l.current = current;
                l.blocks[current].arguments = b
                    .arguments
                    .iter()
                    .flat_map(|id| {
                        if !shapes.contains_key(id) {
                            return [Some(*id), None];
                        }
                        let scalar_id = |operand| match operand {
                            Operand::Value(id) => Some(id),
                            _ => None,
                        };
                        let tile = l.tiles[id];
                        [scalar_id(tile.storage), tile.extra.and_then(scalar_id)]
                    })
                    .flatten()
                    .collect();
                let splits = b.instructions.iter().any(|i| {
                    matches!(
                        i,
                        Instruction::MatStore { .. }
                            | Instruction::Value {
                                op: ValueOp::MatFill { .. }
                                    | ValueOp::MatLoad { .. }
                                    | ValueOp::MatMulAdd { .. },
                                ..
                            }
                    )
                });
                if splits && matches!(b.merge, Some(Merge::Loop { .. })) {
                    return Err(err(
                        "matrix operations must be in a loop body, not its header",
                    ));
                }
                for i in b.instructions {
                    l.instruction(i, &types)?
                }
                l.tile_edges(&mut b.terminator, &block_arguments, &shapes)?;
                l.blocks[l.current].merge = b.merge;
                l.blocks[l.current].terminator = b.terminator;
            }
            r.header.variables.retain(|v| {
                !matches!(
                    v,
                    Variable::Value {
                        ty: Type::RegTile { .. },
                        ..
                    }
                )
            });
            r.header.variables.extend(l.variables);
            r.body.blocks = l.blocks;
        }
        Ok(Some(Self { module }))
    }
}
