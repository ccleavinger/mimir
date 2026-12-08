//! Structured CFG layout, independent of SPIR-V emission and physical table order.

use mimir_ir::flat::{
    Access, AddressSpace, Block, BlockId, Body, Edge, Literal, Merge, ScalarType,
    SpecializedKernel, Terminator, Type, ValueId, Variable,
};
use rspirv::spirv::{
    ExecutionMode, ExecutionModel, FunctionControl, LoopControl, SelectionControl, StorageClass,
};

use crate::{CompileError, Compiler, Result, build, interface, storage_class};
use std::collections::{BTreeMap, BTreeSet};

fn phi_type(c: &mut Compiler, id: ValueId) -> Option<u32> {
    match c.values[&id].1 {
        Type::Scalar(t) => Some(c.ty(t)),
        Type::RegTile { .. } => Some(c.matrix_type(*c.matrices.tiles.get(&id)?)),
        _ => None,
    }
}

pub(crate) fn structured_order(body: &Body) -> Result<Vec<&Block>> {
    enum Frame {
        Enter(BlockId),
        Leave([Option<BlockId>; 2]),
    }

    let blocks = body
        .blocks
        .iter()
        .map(|b| (b.id, b))
        .collect::<BTreeMap<_, _>>();

    let mut seen = BTreeSet::new();
    let mut deferred = BTreeMap::<BlockId, usize>::new();
    let mut work = vec![Frame::Enter(body.entry)];
    let mut ordered = Vec::with_capacity(blocks.len());

    while let Some(frame) = work.pop() {
        match frame {
            Frame::Enter(id) => {
                if deferred.contains_key(&id) || !seen.insert(id) {
                    continue;
                }

                let block = *blocks
                    .get(&id)
                    .ok_or_else(|| CompileError(format!("missing CFG block {id:?}")))?;
                ordered.push(block);

                let targets = match block.merge {
                    Some(Merge::Selection { merge }) => [Some(merge), None],
                    Some(Merge::Loop { merge, continuing }) => [Some(continuing), Some(merge)],
                    None => [None, None],
                };

                for target in targets.into_iter().flatten() {
                    *deferred.entry(target).or_default() += 1;
                }
                work.push(Frame::Leave(targets));

                match &block.terminator {
                    Terminator::Branch(edge) => work.push(Frame::Enter(edge.target)),
                    Terminator::Conditional {
                        then_edge,
                        else_edge,
                        ..
                    } => {
                        work.push(Frame::Enter(else_edge.target));
                        work.push(Frame::Enter(then_edge.target));
                    }
                    _ => {}
                }
            }
            Frame::Leave(targets) => {
                for target in targets.into_iter().flatten() {
                    let count = deferred.get_mut(&target).expect("balanced layout frame");
                    *count -= 1;
                    if *count == 0 {
                        deferred.remove(&target);
                    }
                }
                for target in targets.into_iter().rev().flatten() {
                    work.push(Frame::Enter(target));
                }
            }
        }
    }
    Ok(ordered)
}

#[cfg(test)]
mod tests {
    use mimir_ir::flat::Edge;

    use super::*;

    #[test]
    fn long_cfg_layout_uses_an_explicit_stack() {
        let n = 20000;

        let mut blocks = (0..n)
            .map(|i| Block {
                id: BlockId(i),
                arguments: vec![],
                instructions: vec![],
                merge: None,
                terminator: if i + 1 < n {
                    Terminator::Branch(Edge {
                        target: BlockId(i + 1),
                        arguments: vec![],
                    })
                } else {
                    Terminator::Return(None)
                },
            })
            .collect::<Vec<_>>();
        blocks.reverse();

        let body = Body {
            entry: BlockId(0),
            blocks,
        };

        let order = structured_order(&body).unwrap();

        assert_eq!(order.len(), n as usize);

        for (i, block) in order.iter().enumerate() {
            assert_eq!(block.id, BlockId(i as u32));
        }
    }
}

#[cfg(test)]
mod structured_tests {
    use mimir_ir::flat::{Edge, Literal, Operand};

    use super::*;

    fn edge(id: u32) -> Edge {
        Edge {
            target: BlockId(id),
            arguments: vec![],
        }
    }

    fn block(id: u32, merge: Option<Merge>, terminator: Terminator) -> Block {
        Block {
            id: BlockId(id),
            arguments: vec![],
            instructions: vec![],
            merge,
            terminator,
        }
    }

    #[test]
    fn nested_selection_defers_its_enclosing_continue_and_merge() {
        let condition = Operand::Literal(Literal::Bool(true));

        let mut blocks = vec![
            block(
                0,
                Some(Merge::Loop {
                    merge: BlockId(3),
                    continuing: BlockId(2),
                }),
                Terminator::Conditional {
                    condition,
                    then_edge: edge(1),
                    else_edge: edge(3),
                },
            ),
            block(
                1,
                Some(Merge::Selection { merge: BlockId(2) }),
                Terminator::Conditional {
                    condition,
                    then_edge: edge(4),
                    else_edge: edge(5),
                },
            ),
            block(2, None, Terminator::Branch(edge(0))),
            block(3, None, Terminator::Return(None)),
            block(4, None, Terminator::Branch(edge(2))),
            block(5, None, Terminator::Branch(edge(2))),
        ];
        blocks.reverse();

        let body = Body {
            entry: BlockId(0),
            blocks,
        };

        assert_eq!(
            structured_order(&body)
                .unwrap()
                .iter()
                .map(|b| b.id.0)
                .collect::<Vec<_>>(),
            [0, 1, 4, 5, 2, 3]
        );
    }
}

pub(super) fn emit(
    c: &mut Compiler,
    kernel: &mimir_ir::flat::Kernel,
    specialized: &SpecializedKernel,
    interface: &interface::KernelInterface,
) -> Result<u32> {
    for v in &kernel.routine.header.variables {
        if let Variable::Value { id, ty } = v {
            let word = c.b.id();
            c.values.insert(*id, (word, *ty));
        }
    }

    for a in &specialized.kernel.allocations {
        let memory_type = c.memory_type(a.element, a.space);
        let length = c.literal(Literal::U32(
            c.physical_length(a.element, a.space, a.length),
        ));
        let array = c.b.type_array(memory_type, length);
        let ptr = c.b.type_pointer(None, storage_class(a.space), array);
        let id = if a.space == AddressSpace::Workgroup {
            c.b.variable(ptr, None, StorageClass::Workgroup, None)
        } else {
            c.b.id()
        };
        c.storage.insert(
            a.id,
            (
                id,
                Type::Buffer {
                    element: a.element,
                    space: a.space,
                    access: Access::ReadWrite,
                },
            ),
        );
    }

    for block in &kernel.routine.body.blocks {
        let label = c.b.id();
        c.labels.insert(block.id, label);
    }

    // OpUndef belongs in global declarations, before function-local OpPhi.
    let mut phi_undefined = BTreeMap::new();
    for block in &kernel.routine.body.blocks {
        if let Some(Merge::Loop { continuing, .. }) = block.merge {
            if kernel
                .routine
                .body
                .blocks
                .iter()
                .any(|b| b.id == continuing && matches!(b.terminator, Terminator::Unreachable))
            {
                for arg in &block.arguments {
                    if let Some(ty) = phi_type(c, *arg) {
                        phi_undefined
                            .entry(ty)
                            .or_insert_with(|| c.b.undef(ty, None));
                    }
                }
            }
        }
    }

    let void = c.b.type_void();
    let fn_ty = c.b.type_function(void, []);
    let function = build(c.b.begin_function(void, None, FunctionControl::NONE, fn_ty))?;

    c.b.entry_point(
        ExecutionModel::GLCompute,
        function,
        "main",
        interface.variables.clone(),
    );
    c.b.execution_mode(function, ExecutionMode::LocalSize, c.workgroup);

    let blocks = structured_order(&kernel.routine.body)?;
    for block in blocks {
        build(c.b.begin_block(Some(c.labels[&block.id])))?;

        if block.id == kernel.routine.body.entry {
            for a in &specialized.kernel.allocations {
                if a.space == AddressSpace::Local {
                    let memory_type = c.memory_type(a.element, a.space);
                    let length = c.literal(Literal::U32(
                        c.physical_length(a.element, a.space, a.length),
                    ));
                    let array = c.b.type_array(memory_type, length);
                    let ptr = c.b.type_pointer(None, StorageClass::Function, array);

                    c.b.variable(ptr, Some(c.storage[&a.id].0), StorageClass::Function, None);
                }
            }

            for (i, (id, t)) in interface.scalar_parameters.iter().enumerate() {
                let mem = if *t == ScalarType::Bool || t.is_low_precision() {
                    ScalarType::U32
                } else {
                    *t
                };

                let ptr =
                    c.b.type_pointer(None, StorageClass::PushConstant, c.ty(mem));
                let index = c.literal(Literal::U32(i as u32));
                let ptr = build(c.b.access_chain(ptr, None, interface.push.unwrap(), [index]))?;
                let mut value = build(c.b.load(c.ty(mem), None, ptr, None, []))?;

                if *t == ScalarType::Bool || t.is_low_precision() {
                    let zero = c.literal(Literal::U32(0));
                    if t.is_low_precision() {
                        value = c.decode_low(value, *t)?;
                    } else {
                        value = build(c.b.i_not_equal(c.ty(*t), None, value, zero))?;
                    }
                }

                c.params.insert(*id, (value, Type::Scalar(*t)));
            }
        }
        for (i, arg) in block.arguments.iter().enumerate() {
            let (id, _) = c.values[arg];
            let Some(ty) = phi_type(c, *arg) else {
                return Err(CompileError("buffer block arguments unsupported".into()));
            };

            let mut incoming = vec![];
            for pred in &kernel.routine.body.blocks {
                let edges: Vec<&Edge> = match &pred.terminator {
                    Terminator::Branch(e) => vec![e],
                    Terminator::Conditional {
                        then_edge,
                        else_edge,
                        ..
                    } => vec![then_edge, else_edge],
                    _ => vec![],
                };

                for edge in edges {
                    if edge.target == block.id {
                        incoming.push((c.operand(edge.arguments[i]).0, c.labels[&pred.id]));
                    }
                }
            }

            // Structural continue placeholders acquire an unreachable backedge
            // during SPIR-V emission below. Phi nodes must include that edge,
            // including when a prior call result becomes the next call header.
            if let Some(Merge::Loop { continuing, .. }) = block.merge {
                if kernel
                    .routine
                    .body
                    .blocks
                    .iter()
                    .any(|b| b.id == continuing && matches!(b.terminator, Terminator::Unreachable))
                {
                    let value = phi_undefined[&ty];
                    incoming.push((value, c.labels[&continuing]));
                }
            }

            build(c.b.phi(ty, Some(id), incoming))?;
        }

        for instruction in &block.instructions {
            c.instruction(instruction)?;
        }

        if let Some(merge) = block.merge {
            match merge {
                Merge::Selection { merge } => {
                    build(c.b.selection_merge(c.labels[&merge], SelectionControl::NONE))?;
                }
                Merge::Loop { merge, continuing } => {
                    build(c.b.loop_merge(
                        c.labels[&merge],
                        c.labels[&continuing],
                        LoopControl::NONE,
                        [],
                    ))?;
                }
            }
        }

        match &block.terminator {
            Terminator::Branch(e) => {
                build(c.b.branch(c.labels[&e.target]))?;
            }
            Terminator::Conditional {
                condition,
                then_edge,
                else_edge,
            } => {
                let condition = c.operand(*condition).0;
                build(c.b.branch_conditional(
                    condition,
                    c.labels[&then_edge.target],
                    c.labels[&else_edge.target],
                    [],
                ))?;
            }
            Terminator::Return(None) => {
                build(c.b.ret())?;
            }
            Terminator::Unreachable => {
                if let Some(header) = kernel.routine.body.blocks.iter().find(
                    |b| matches!(b.merge,Some(Merge::Loop{continuing,..}) if continuing==block.id),
                ) {
                    build(c.b.branch(c.labels[&header.id]))?;
                } else {
                    build(c.b.unreachable())?;
                }
            }
            _ => return Err(CompileError("kernel cannot return a value".into())),
        }
    }
    build(c.b.end_function())?;

    Ok(function)
}
