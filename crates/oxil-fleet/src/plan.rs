//! Fleet plan loading and rendering.

use std::fmt::Write as _;
use std::path::Path;

use crate::config::FleetConfig;
use crate::error::FleetError;
use crate::memory::{machine_memory_bytes, resolve_ceiling_gb};

/// A validated fleet config with its resolved RAM ceiling.
#[derive(Debug, Clone)]
pub struct FleetPlan {
    /// Parsed and validated config.
    pub config: FleetConfig,
    /// Scheduler ceiling in GiB.
    pub ceiling_gb: u64,
}

impl FleetPlan {
    /// Renders a human-readable seat plan for `oxil fleet --dry-run`.
    #[must_use]
    pub fn render(&self) -> String {
        let mut out = format!(
            "fleet: ceiling={} GiB over_cap={}\n",
            self.ceiling_gb,
            self.config.over_cap.as_str()
        );
        for (id, seat) in &self.config.seats {
            let idle = if seat.idle_timeout == 0 {
                "pinned".to_owned()
            } else {
                format!("{}s", seat.idle_timeout)
            };
            let draft = seat
                .draft_dir
                .as_ref()
                .map_or_else(|| "-".to_owned(), |path| path.display().to_string());
            let flags = if seat.flags.is_empty() {
                "-".to_owned()
            } else {
                seat.flags.join(" ")
            };
            let _ = writeln!(
                out,
                "  {id}: alias={} port={} mem={} GiB idle={idle} ctx={} kv={} engine={} draft={draft} flags={flags}",
                seat.alias,
                seat.port,
                seat.mem_gb,
                seat.ctx,
                seat.kv_tier.as_arg(),
                seat.engine.as_str(),
            );
        }
        out
    }
}

/// Reads, parses, validates, and resolves a seats file.
pub fn load_plan(config_path: &Path) -> Result<FleetPlan, FleetError> {
    let config = FleetConfig::from_path(config_path)?;
    let machine = if config.ceiling_gb.is_none() {
        machine_memory_bytes()
    } else {
        None
    };
    let ceiling_gb = resolve_ceiling_gb(config.ceiling_gb, config.reserve_gb, machine)?;
    config.validate_with_ceiling(ceiling_gb)?;
    Ok(FleetPlan { config, ceiling_gb })
}
