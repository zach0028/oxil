//! `oxil fleet`: multi-seat supervisor wiring.

use std::path::Path;

use oxil_fleet::{RunOptions, load_plan, run};

use crate::discover;
use crate::mlx;

/// Runs the fleet supervisor, or prints the resolved plan on `--dry-run`.
pub(crate) fn cmd_fleet(config: &Path, dry_run: bool, host: &str) -> Result<(), String> {
    let plan = load_plan(config).map_err(|error| error.to_string())?;
    if dry_run {
        print!("{}", plan.render());
        return Ok(());
    }
    let server_bin = discover::find_server_bin()?;
    let child_env = mlx::mlx_library_env().into_iter().collect();
    let options = RunOptions {
        server_bin,
        bind_host: host.to_owned(),
        child_env,
    };
    run(&plan, options).map_err(|error| error.to_string())
}
