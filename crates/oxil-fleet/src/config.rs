//! Strict JSON schema for a fleet seats file.
//!
//! The schema is deliberately narrow: every seat declares a model directory,
//! alias, port, context budget, KV tier, idle timeout, memory budget, engine,
//! and optional drafter + engine flags. Unknown fields are rejected so typos
//! and operator-private metadata never leak into the shared config.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::error::{FleetError, config_error, io_error};
use crate::memory::DEFAULT_RESERVE_GB;

/// Fixed reserve for the `oxil` engine in v1.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Engine {
    /// Spawn `oxil-server` for this seat.
    Oxil,
}

impl Engine {
    /// Returns the engine label used in config and diagnostics.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Oxil => "oxil",
        }
    }
}

/// KV cache tier for a seat, mapped to `oxil-server --kv-quant`.
#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum KvTier {
    /// `TurboQuant4` live KV quantization.
    Tq4,
    /// Full `bf16` KV cache.
    Bf16,
}

impl KvTier {
    /// Returns the `--kv-quant` argument value for this tier.
    #[must_use]
    pub fn as_arg(self) -> &'static str {
        match self {
            Self::Tq4 => "tq4",
            Self::Bf16 => "bf16",
        }
    }
}

/// Behavior when waking a seat would exceed the RAM ceiling.
#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum OverCapPolicy {
    /// Evict the coldest idle seats until the wake fits, or queue if none fit.
    #[default]
    Evict,
    /// Queue the wake until resident budgets leave enough headroom.
    Queue,
}

impl OverCapPolicy {
    /// Returns the policy label used in config and diagnostics.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Evict => "evict",
            Self::Queue => "queue",
        }
    }
}

/// One seat declaration.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeatConfig {
    /// Model checkpoint directory passed to `oxil-server --model-dir`.
    pub model_dir: PathBuf,
    /// Model alias served by the seat.
    pub alias: String,
    /// Public port the supervisor listens on for this seat.
    pub port: u16,
    /// Declared context length in tokens.
    pub ctx: u32,
    /// KV cache tier.
    pub kv_tier: KvTier,
    /// Seconds of inactivity before reaping; `0` pins the seat resident.
    pub idle_timeout: u64,
    /// Scheduler memory budget in GiB.
    pub mem_gb: u64,
    /// Optional `DFlash2` draft checkpoint passed as `--dflash-dir`.
    #[serde(default)]
    pub draft_dir: Option<PathBuf>,
    /// Engine that serves this seat.
    pub engine: Engine,
    /// Extra engine-specific flags appended verbatim to `oxil-server`.
    #[serde(default)]
    pub flags: Vec<String>,
    /// Optional thinking toggle (`true` -> `--default-reasoning high`, `false` -> `--default-reasoning off`).
    #[serde(default)]
    pub think: Option<bool>,
    /// Optional warmup completion length in tokens; `0` disables warmup.
    #[serde(default)]
    pub warm_tokens: u32,
}

/// A fleet seats file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FleetConfig {
    /// Optional explicit RAM ceiling in GiB; overrides the machine probe.
    #[serde(default)]
    pub ceiling_gb: Option<u64>,
    /// GiB subtracted from machine memory when `ceiling_gb` is omitted.
    #[serde(default = "default_reserve_gb")]
    pub reserve_gb: u64,
    /// Over-cap wake policy.
    #[serde(default)]
    pub over_cap: OverCapPolicy,
    /// Seat definitions keyed by seat id. Duplicate ids are rejected.
    #[serde(deserialize_with = "deserialize_seats")]
    pub seats: BTreeMap<String, SeatConfig>,
}

fn default_reserve_gb() -> u64 {
    DEFAULT_RESERVE_GB
}

/// Deserializes the seat map while rejecting duplicate seat ids.
fn deserialize_seats<'de, D>(deserializer: D) -> Result<BTreeMap<String, SeatConfig>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct SeatsVisitor;

    impl<'de> serde::de::Visitor<'de> for SeatsVisitor {
        type Value = BTreeMap<String, SeatConfig>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a map of seat id to seat config")
        }

        fn visit_map<A>(self, mut access: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut seats = BTreeMap::new();
            while let Some(id) = access.next_key::<String>()? {
                let seat: SeatConfig = access.next_value()?;
                if seats.contains_key(&id) {
                    return Err(serde::de::Error::custom(format!("duplicate seat id {id}")));
                }
                seats.insert(id, seat);
            }
            Ok(seats)
        }
    }

    deserializer.deserialize_map(SeatsVisitor)
}

const MANAGED_FLAGS: [&str; 7] = [
    "--model-dir",
    "--host",
    "--port",
    "--kv-quant",
    "--memory-ceiling-gib",
    "--dflash-dir",
    "--no-dflash",
];

impl FleetConfig {
    /// Parses and validates a seats JSON document.
    pub fn parse(raw: &str) -> Result<Self, FleetError> {
        let config: Self = serde_json::from_str(raw)?;
        config.validate()?;
        Ok(config)
    }

    /// Reads, parses, and validates a seats JSON file.
    pub fn from_path(path: &Path) -> Result<Self, FleetError> {
        let raw = std::fs::read_to_string(path)
            .map_err(|err| io_error(format!("cannot read {}", path.display()), err))?;
        Self::parse(&raw)
    }

    /// Validates field invariants that do not depend on the machine ceiling.
    pub fn validate(&self) -> Result<(), FleetError> {
        if self.seats.is_empty() {
            return Err(config_error("seats must not be empty"));
        }
        let mut ports = BTreeMap::new();
        let mut aliases = BTreeSet::new();
        for (id, seat) in &self.seats {
            Self::validate_seat(id, seat)?;
            if !aliases.insert(seat.alias.clone()) {
                return Err(config_error(format!(
                    "seat {id}: duplicate alias {}",
                    seat.alias
                )));
            }
            if let Some(other) = ports.insert(seat.port, id) {
                return Err(config_error(format!(
                    "seat {id}: port {} is already used by seat {other}",
                    seat.port
                )));
            }
        }
        if let Some(ceiling_gb) = self.ceiling_gb {
            if ceiling_gb == 0 {
                return Err(config_error("ceiling_gb must be greater than zero"));
            }
            self.validate_with_ceiling(ceiling_gb)?;
        }
        Ok(())
    }

    /// Validates that every seat's memory budget fits under a resolved ceiling.
    pub fn validate_with_ceiling(&self, ceiling_gb: u64) -> Result<(), FleetError> {
        let mut pinned_gb = 0u64;
        for (id, seat) in &self.seats {
            if seat.mem_gb > ceiling_gb {
                return Err(config_error(format!(
                    "seat {id}: mem_gb {} exceeds the {ceiling_gb} GiB ceiling",
                    seat.mem_gb
                )));
            }
            if seat.idle_timeout == 0 {
                pinned_gb = pinned_gb.saturating_add(seat.mem_gb);
            }
        }
        if pinned_gb > ceiling_gb {
            return Err(config_error(format!(
                "pinned seats total {pinned_gb} GiB, exceeding the {ceiling_gb} GiB ceiling"
            )));
        }
        Ok(())
    }

    fn validate_seat(id: &str, seat: &SeatConfig) -> Result<(), FleetError> {
        if id.trim().is_empty() {
            return Err(config_error("seat id must not be empty"));
        }
        if seat.alias.trim().is_empty() {
            return Err(config_error(format!("seat {id}: alias must not be empty")));
        }
        if seat.model_dir.as_os_str().is_empty() {
            return Err(config_error(format!(
                "seat {id}: model_dir must not be empty"
            )));
        }
        if seat.port == 0 {
            return Err(config_error(format!("seat {id}: port must be nonzero")));
        }
        if seat.ctx == 0 {
            return Err(config_error(format!("seat {id}: ctx must be nonzero")));
        }
        if seat.mem_gb == 0 {
            return Err(config_error(format!("seat {id}: mem_gb must be nonzero")));
        }
        if seat.warm_tokens > seat.ctx {
            return Err(config_error(format!(
                "seat {id}: warm_tokens {} exceeds ctx {}",
                seat.warm_tokens, seat.ctx
            )));
        }
        for flag in &seat.flags {
            let name = flag.split('=').next().map_or(flag.as_str(), |f| f);
            if MANAGED_FLAGS.contains(&name) {
                return Err(config_error(format!(
                    "seat {id}: flags must not override managed flag {name}"
                )));
            }
            if seat.think.is_some() && name == "--default-reasoning" {
                return Err(config_error(format!(
                    "seat {id}: flags must not override --default-reasoning when think is set"
                )));
            }
        }
        Ok(())
    }
}
