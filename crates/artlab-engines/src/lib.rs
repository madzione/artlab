//! The native engines artlab drives as child processes: stable-diffusion.cpp (`sd-cli`) and
//! pixal3d.cpp (`trellis-cli`, `post-replay`), plus AutoRemesher for Game-ready. Command lines are built by pure functions and
//! log lines parsed by pure functions, so both are unit-tested without a GPU.

pub mod audiocpp;
pub mod autoremesher;
pub mod ben3;
pub mod bs_roformer;
pub mod catalog;
pub mod d3v3;
pub mod disk;
pub mod film;
pub mod gguf;
pub mod hi3d;
pub mod install;
pub mod kimodo;
pub mod lato2;
pub mod llama;
pub mod pixal3d;
pub mod process;
pub mod qwen3_tts;
pub mod sam3;
pub mod sd;
pub mod sd_server;
pub mod skintokens;
pub mod soulx_singer;
pub mod t5_tokenizer;
pub mod torch_pt;
pub mod ultratex;
pub mod unimate;
pub mod video;
pub mod wtivo;

/// One progress update from an engine.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Progress {
    /// What it is doing, in plain words ("Drawing", "Shape", ...).
    pub phase: String,
    /// 0..=1 when known.
    pub fraction: Option<f32>,
    pub eta_secs: Option<f32>,
}

impl Progress {
    pub fn new(phase: impl Into<String>, fraction: Option<f32>) -> Self {
        Self { phase: phase.into(), fraction, eta_secs: None }
    }
}
