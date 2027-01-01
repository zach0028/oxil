//! Unit tests for supervisor request accounting and generation safety.

use super::*;
use crate::config::{Engine, KvTier};

fn supervisor() -> Supervisor {
    let seat = SeatConfig {
        model_dir: std::path::PathBuf::from("/m"),
        alias: "a".to_owned(),
        port: 9000,
        ctx: 1024,
        kv_tier: KvTier::Tq4,
        idle_timeout: 60,
        mem_gb: 2,
        draft_dir: None,
        engine: Engine::Oxil,
        flags: Vec::new(),
        think: None,
        warm_tokens: 0,
    };
    Supervisor {
        seat_ids: vec!["a".to_owned()],
        seat_cfgs: vec![seat],
        ceiling_gb: 8,
        over_cap: OverCapPolicy::Evict,
        options: RunOptions {
            server_bin: std::path::PathBuf::from("/bin/true"),
            bind_host: "127.0.0.1".to_owned(),
            child_env: Vec::new(),
        },
        log_dir: std::path::PathBuf::from("/tmp"),
        seat_cv: vec![Condvar::new()],
        last_active: vec![AtomicU64::new(0)],
        state: Mutex::new(FleetState {
            seats: vec![SeatRuntime::sleeping()],
        }),
        capacity: Condvar::new(),
        shutdown: AtomicBool::new(false),
    }
}

#[test]
fn stale_generation_release_does_not_decrement_new_busy() {
    let sup = supervisor();
    {
        let mut state = sup.lock_state();
        let runtime = &mut state.seats[0];
        runtime.phase = Phase::Running;
        runtime.generation = 1;
    }
    assert!(sup.begin_request(0, 1));
    assert_eq!(sup.lock_state().seats[0].busy, 1);
    let exited = sup.reap_exited();
    assert_eq!(exited, vec![0]);
    {
        let mut state = sup.lock_state();
        let runtime = &mut state.seats[0];
        runtime.phase = Phase::Running;
        runtime.generation = 3;
    }
    assert!(sup.begin_request(0, 3));
    sup.end_request(0, 1);
    assert_eq!(sup.lock_state().seats[0].busy, 1);
    sup.end_request(0, 3);
    assert_eq!(sup.lock_state().seats[0].busy, 0);
}
