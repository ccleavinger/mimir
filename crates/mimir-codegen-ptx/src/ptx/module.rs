//! PTX declarations, function signatures, and module serialization.

use super::{Parameter, Register, Space, Statement, Ty};
use crate::Result;
use std::fmt::Write;

#[derive(Clone, Copy)]
pub enum Target {
    Baseline,
    Volta,
    Turing,
    Ampere,
}

pub enum Declaration {
    Register(Register),
    Storage {
        space: Space,
        alignment: u32,
        id: u32,
        bytes: u64,
    },
}

#[derive(Default)]
pub struct Body {
    pub declarations: Vec<Declaration>,
    pub statements: Vec<Statement>,
}

pub struct Function {
    pub name: String,
    pub parameters: Vec<(Parameter, Ty)>,
    pub result: Option<Ty>,
    pub entry: bool,
    pub body: Body,
}

impl Function {
    fn signature(&self, out: &mut String) {
        if self.entry {
            out.push_str(".visible .entry ");
        } else {
            out.push_str(".func ");
            if let Some(ty) = self.result {
                write!(out, "(.param .{ty} return_value) ").unwrap();
            }
        }
        write!(out, "{}(", self.name).unwrap();
        for (i, (param, ty)) in self.parameters.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write!(out, ".param .{ty} {param}").unwrap();
        }
        out.push(')');
    }
}

pub struct Module {
    pub target: Target,
    pub functions: Vec<Function>,
}

impl Module {
    pub fn matrix_form(&self) -> Option<crate::CudaMatrixForm> {
        self.functions
            .iter()
            .flat_map(|f| &f.body.statements)
            .find_map(|statement| match statement {
                Statement::MmaM16N8K16 { .. } => Some(crate::CudaMatrixForm::Mma),
                Statement::WmmaM16N16K16 { .. } => Some(crate::CudaMatrixForm::Wmma),
                _ => None,
            })
    }

    pub fn render(&self) -> Result<String> {
        let mut out = match self.target {
            Target::Baseline => ".version 6.0\n.target sm_50\n.address_size 64\n\n",
            Target::Volta => ".version 6.3\n.target sm_70\n.address_size 64\n\n",
            Target::Turing => ".version 7.0\n.target sm_75\n.address_size 64\n\n",
            Target::Ampere => ".version 7.0\n.target sm_80\n.address_size 64\n\n",
        }
        .to_owned();
        for function in self.functions.iter().filter(|f| !f.entry) {
            function.signature(&mut out);
            out.push_str(";\n");
        }
        for function in &self.functions {
            function.signature(&mut out);
            out.push_str("\n{\n");
            function.body.render_contents(&mut out, self.target)?;
            out.push_str(" }\n");
        }
        Ok(out)
    }
}

impl Body {
    pub fn render_contents(&self, out: &mut String, target: Target) -> Result<()> {
        for declaration in &self.declarations {
            match declaration {
                Declaration::Register(reg) => writeln!(out, "    .reg .{} {reg};", reg.ty).unwrap(),
                Declaration::Storage {
                    space,
                    alignment,
                    id,
                    bytes,
                } => {
                    writeln!(
                        out,
                        "    .{space} .align {alignment} .b8 storage{id}[{bytes}];"
                    )
                    .unwrap();
                }
            }
        }
        for statement in &self.statements {
            statement.render(out, target)?;
        }
        Ok(())
    }
}
