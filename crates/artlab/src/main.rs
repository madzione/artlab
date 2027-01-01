//! `artlab`: the studio (no arguments) or the same steps from the command line.

mod cli;
mod film_cli;
mod record_cli;
mod style_cli;
mod voice_cli;

use clap::Parser;

fn main() -> anyhow::Result<()> {
    let args = cli::Args::parse();
    match args.command {
        // The studio logs through Bevy's own logger.
        None => gui(args.hidden),
        Some(cmd) => {
            tracing_subscriber::fmt()
                .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()))
                .with_target(false)
                .init();
            cli::run(cmd, args.settings, args.hidden)
        }
    }
}

#[cfg(feature = "gui")]
fn gui(hidden: bool) -> anyhow::Result<()> {
    artlab_app::run(hidden)
}

#[cfg(not(feature = "gui"))]
fn gui(_hidden: bool) -> anyhow::Result<()> {
    anyhow::bail!("this build has no GUI; see `artlab --help`")
}
