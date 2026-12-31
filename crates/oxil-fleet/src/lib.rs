//! Native multi-seat fleet supervisor for `oxil`.
//!
//! A seats file declares each seat's model directory, alias, public port,
//! context budget, KV tier, idle timeout, memory budget, optional drafter,
//! engine, and engine flags. The supervisor proxies each seat's public port,
//! wakes a seat on the first connection, reaps it after its idle timeout, and
//! keeps the sum of resident memory budgets under the machine ceiling.

mod config;
mod error;
mod http;
mod http_frame;
mod memory;
mod plan;
mod process;
mod proxy;
mod runtime;
mod scheduler;
mod signals;
mod supervisor;
mod supervisor_ops;

pub use config::{Engine, FleetConfig, KvTier, OverCapPolicy, SeatConfig};
pub use error::FleetError;
pub use memory::{DEFAULT_RESERVE_GB, bytes_to_gib, resolve_ceiling_gb};
pub use plan::{FleetPlan, load_plan};
pub use process::{RunOptions, build_server_args};
pub use runtime::run;
pub use scheduler::{
    SeatUsage, WakeDecision, decide_wake, poll_interval_secs, reap_deadline, resident_gb,
    should_reap,
};
