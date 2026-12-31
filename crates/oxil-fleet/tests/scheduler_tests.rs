//! RAM-cap scheduling and idle-timeout tests for the fleet supervisor.

use oxil_fleet::{
    OverCapPolicy, SeatUsage, WakeDecision, decide_wake, poll_interval_secs, reap_deadline,
    resident_gb, should_reap,
};

fn seat(
    id: &str,
    mem_gb: u64,
    resident: bool,
    pinned: bool,
    busy: u32,
    last_active_secs: u64,
) -> SeatUsage {
    SeatUsage {
        id: id.to_owned(),
        mem_gb,
        resident,
        pinned,
        busy,
        last_active_secs,
    }
}

#[test]
fn under_cap_wake_starts_now() {
    let seats = vec![
        seat("orch", 15, true, true, 1, 100),
        seat("judge", 10, true, false, 0, 90),
        seat("exec", 9, false, false, 0, 0),
    ];
    assert_eq!(
        decide_wake(2, &seats, 48, OverCapPolicy::Evict),
        WakeDecision::StartNow
    );
    assert_eq!(resident_gb(&seats), 25);
}

#[test]
fn already_resident_wake_is_a_noop() {
    let seats = vec![seat("exec", 9, true, false, 1, 100)];
    assert_eq!(
        decide_wake(0, &seats, 48, OverCapPolicy::Evict),
        WakeDecision::AlreadyResident
    );
}

#[test]
fn over_cap_evicts_coldest_idle_seat() {
    let seats = vec![
        seat("orch", 10, true, false, 0, 100),
        seat("judge", 9, true, false, 0, 50),
        seat("exec", 10, false, false, 0, 0),
    ];
    let decision = decide_wake(2, &seats, 25, OverCapPolicy::Evict);
    assert_eq!(
        decision,
        WakeDecision::EvictThenStart {
            victims: vec!["judge".to_owned()]
        }
    );
}

#[test]
fn over_cap_skips_busy_and_pinned_seats() {
    let seats = vec![
        seat("pinned", 10, true, true, 0, 10),
        seat("busy", 9, true, false, 1, 20),
        seat("cold", 10, true, false, 0, 30),
        seat("target", 9, false, false, 0, 0),
    ];
    let decision = decide_wake(3, &seats, 30, OverCapPolicy::Evict);
    assert_eq!(
        decision,
        WakeDecision::EvictThenStart {
            victims: vec!["cold".to_owned()]
        }
    );
}

#[test]
fn queue_policy_queues_instead_of_evicting() {
    let seats = vec![
        seat("a", 10, true, false, 0, 10),
        seat("b", 9, true, false, 0, 20),
        seat("target", 10, false, false, 0, 0),
    ];
    assert_eq!(
        decide_wake(2, &seats, 25, OverCapPolicy::Queue),
        WakeDecision::Queue
    );
}

#[test]
fn over_cap_without_evictable_seat_queues() {
    let seats = vec![
        seat("pinned", 10, true, true, 0, 10),
        seat("busy", 9, true, false, 1, 20),
        seat("target", 10, false, false, 0, 0),
    ];
    assert_eq!(
        decide_wake(2, &seats, 25, OverCapPolicy::Evict),
        WakeDecision::Queue
    );
}

#[test]
fn evicts_multiple_seats_when_one_is_not_enough() {
    let seats = vec![
        seat("a", 8, true, false, 0, 10),
        seat("b", 7, true, false, 0, 20),
        seat("c", 6, true, false, 0, 30),
        seat("target", 15, false, false, 0, 0),
    ];
    let decision = decide_wake(3, &seats, 20, OverCapPolicy::Evict);
    assert_eq!(
        decision,
        WakeDecision::EvictThenStart {
            victims: vec!["a".to_owned(), "b".to_owned(), "c".to_owned()]
        }
    );
}

#[test]
fn resident_sum_ignores_sleeping_seats() {
    let seats = vec![
        seat("a", 8, true, false, 0, 10),
        seat("b", 7, false, false, 0, 20),
        seat("c", 6, true, true, 1, 30),
    ];
    assert_eq!(resident_gb(&seats), 14);
}

#[test]
fn reaps_at_idle_timeout_and_not_before() {
    assert!(!should_reap(99, 10, 90, 0));
    assert!(should_reap(100, 10, 90, 0));
    assert!(should_reap(130, 10, 90, 0));
    assert_eq!(reap_deadline(10, 90), Some(100));
    assert_eq!(reap_deadline(u64::MAX, 90), Some(u64::MAX));
}

#[test]
fn pinned_and_busy_seats_are_not_reaped() {
    assert!(!should_reap(10_000, 10, 0, 0));
    assert_eq!(reap_deadline(10, 0), None);
    assert!(!should_reap(10_000, 10, 90, 1));
}

#[test]
fn poll_interval_is_bounded() {
    assert_eq!(poll_interval_secs(0), 0);
    assert_eq!(poll_interval_secs(4), 1);
    assert_eq!(poll_interval_secs(10), 2);
    assert_eq!(poll_interval_secs(1800), 30);
}
