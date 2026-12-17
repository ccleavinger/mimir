use super::*;
use std::collections::{BTreeMap, BTreeSet};

/// Conservative legality proof for subgroup matrix and shuffle lowering.
///
/// Assumes full subgroups at entry and proves workgroup uniformity, which
/// provides the structured merge reconvergence guarantee in Vulkan compute.
/// Memory data is treated as lane-varying,
/// except for private scalar slots written only with uniform values under
/// convergent control flow, such as frontend-generated range counters.
pub fn subgroup_matrices_are_uniform(routine: &Routine) -> bool {
    let blocks: BTreeMap<_, _> = routine.body.blocks.iter().map(|b| (b.id, b)).collect();
    let mut scalar_slots: BTreeSet<_> = routine
        .header
        .variables
        .iter()
        .filter_map(|variable| match variable {
            Variable::Storage {
                id,
                space: AddressSpace::Local,
                length: ConstantOperand::Literal(1),
                ..
            } => Some(*id),
            _ => None,
        })
        .collect();
    for instruction in routine.body.blocks.iter().flat_map(|b| &b.instructions) {
        match instruction {
            Instruction::Value {
                op: ValueOp::Load { .. },
                ..
            }
            | Instruction::Store { .. } => {}
            _ => {
                for operand in instruction.operands() {
                    if let Operand::Storage(id) = operand {
                        scalar_slots.remove(&id);
                    }
                }
            }
        }
    }

    let mut varying = BTreeSet::new();
    let mut divergent = BTreeSet::new();
    let mut varying_slots = BTreeSet::new();
    loop {
        let before = (varying.len(), divergent.len(), varying_slots.len());
        for block in &routine.body.blocks {
            let operand_varies =
                |operand| matches!(operand, Operand::Value(id) if varying.contains(&id));
            if matches!(block.terminator, Terminator::Conditional { condition, .. } if operand_varies(condition))
            {
                let successors = block.terminator.edges().into_iter().map(|edge| edge.target);
                let stop = block.merge.map(Merge::target);
                let mut region = BTreeSet::new();
                let mut pending: Vec<_> = successors.collect();
                // Stop at a structured merge unless some path exits the
                // routine before arriving there.
                let mut exits = false;
                while let Some(id) = pending.pop() {
                    if Some(id) == stop || !region.insert(id) {
                        continue;
                    }
                    let edges = blocks[&id].terminator.edges();
                    exits |= edges.is_empty();
                    pending.extend(edges.into_iter().map(|edge| edge.target));
                }
                if exits {
                    pending.extend(stop);
                    while let Some(id) = pending.pop() {
                        if region.insert(id) {
                            pending.extend(
                                blocks[&id]
                                    .terminator
                                    .edges()
                                    .into_iter()
                                    .map(|edge| edge.target),
                            );
                        }
                    }
                }
                divergent.extend(region);
            }
            let control_varies = divergent.contains(&block.id);
            for inst in &block.instructions {
                let operand_varies =
                    |operand| matches!(operand, Operand::Value(id) if varying.contains(&id));
                match inst {
                    Instruction::Store {
                        buffer: Operand::Storage(id),
                        index,
                        value,
                    } if scalar_slots.contains(id) => {
                        if control_varies || operand_varies(*index) || operand_varies(*value) {
                            varying_slots.insert(*id);
                        }
                    }
                    Instruction::Value { result, op } => {
                        let data_varies = match op {
                            ValueOp::Builtin { builtin, .. } => {
                                !matches!(builtin, Builtin::WorkgroupId | Builtin::WorkgroupSize)
                            }
                            ValueOp::Load {
                                buffer: Operand::Storage(id),
                                index,
                            } => {
                                !scalar_slots.contains(id)
                                    || varying_slots.contains(id)
                                    || operand_varies(*index)
                            }
                            ValueOp::Load { .. }
                            | ValueOp::TileLoad { .. }
                            | ValueOp::SubgroupShuffle { .. } => true,
                            _ => op.operands().into_iter().any(operand_varies),
                        };
                        if control_varies || data_varies {
                            varying.insert(*result);
                        }
                    }
                    Instruction::Call {
                        result: Some(result),
                        ..
                    } => {
                        varying.insert(*result);
                    }
                    _ => {}
                }
            }
            for edge in block.terminator.edges() {
                // Capability edges have already been specialized for codegen.
                let split = matches!(block.terminator, Terminator::Conditional { condition: Operand::Value(id), .. } if varying.contains(&id));
                for (&argument, &value) in
                    blocks[&edge.target].arguments.iter().zip(&edge.arguments)
                {
                    if control_varies
                        || split
                        || matches!(value, Operand::Value(id) if varying.contains(&id))
                    {
                        varying.insert(argument);
                    }
                }
            }
        }
        if before == (varying.len(), divergent.len(), varying_slots.len()) {
            break;
        }
    }

    let tile_values: BTreeSet<_> = routine
        .header
        .variables
        .iter()
        .filter_map(|variable| match variable {
            Variable::Value {
                id,
                ty: Type::RegTile { .. },
            } => Some(*id),
            _ => None,
        })
        .collect();
    routine.body.blocks.iter().all(|block| {
        block
            .arguments
            .iter()
            .all(|id| !tile_values.contains(id) || !varying.contains(id))
            && block.instructions.iter().all(|inst| {
                let uniform = || {
                    !divergent.contains(&block.id)
                    && inst.operands().iter().all(
                        |operand| !matches!(operand, Operand::Value(id) if varying.contains(id)),
                    )
                };
                match inst {
                    Instruction::Value { result, .. } if tile_values.contains(result) => {
                        !varying.contains(result)
                    }
                    Instruction::MatStore { .. } => uniform(),
                    Instruction::TileCopy { .. } => {
                        crate::operations::TILE_COPY.collective.is_none() || uniform()
                    }
                    _ => true,
                }
            })
    })
}
