//! `oxil`: unified Apple Silicon CLI and coding-agent launcher for `oxil-server`.

mod agent_kind;
mod agents;
mod args;
mod args_actions;
mod ask;
mod bench;
mod bench_eval;
mod bench_helpers;
mod bench_long;
mod bench_share;
mod cache;
mod checkpoint_info;
mod client;
mod configs;
mod configs_extra;
mod discover;
mod dispatch;
mod doctor;
mod fleet;
mod gguf_pull;
mod hyprex_config;
mod merge;
mod mlx;
mod models;
mod notch;
mod omp_config;
mod pi_config;
mod plan;
mod profiles;
mod quantize;
mod server;
mod sse;
mod stats;
mod update;
mod upgrade;
mod user_config;
mod vibe_config;
mod voice;
mod watch;

#[cfg(test)]
mod tests;

use std::process::ExitCode;

use clap::Parser;

use crate::args::Cli;
use crate::dispatch::is_update_notice_eligible;
use crate::server::ServerConfig;

fn main() -> ExitCode {
    let cli = Cli::parse();
    let cfg = ServerConfig::from_env(
        cli.common.host,
        cli.common.port,
        cli.common.model_dir,
        cli.common.dflash_dir,
        cli.common.no_dflash,
        cli.common.no_mtp,
    );

    let update_handle = update::maybe_begin_check(&cfg, is_update_notice_eligible(&cli.command));
    let res = dispatch::dispatch(&cfg, cli.command);
    update_handle.finish_and_notify(res.is_ok());
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            if msg != "stopped" {
                eprintln!("oxil: {msg}");
            }
            ExitCode::FAILURE
        }
    }
}
