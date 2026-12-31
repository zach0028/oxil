//! Pure RAM-cap and idle-timeout scheduling decisions.
//!
//! The supervisor keeps all mutable seat state behind one mutex and calls
//! these functions with a snapshot, so the arithmetic is easy to test without
//! spawning processes or threads.

use crate::config::OverCapPolicy;

/// Resident budget and activity snapshot for one seat.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeatUsage {
    /// Seat id from the config map.
    pub id: String,
    /// Declared memory budget in GiB.
    pub mem_gb: u64,
    /// Whether the seat currently holds (or is committing) its budget.
    pub resident: bool,
    /// Pinned seats are never evicted and never idle-reaped.
    pub pinned: bool,
    /// In-flight or transitional work count; `0` means idle.
    pub busy: u32,
    /// Unix seconds of the last observed activity.
    pub last_active_secs: u64,
}

/// Decision for a wake request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WakeDecision {
    /// The seat already holds its budget.
    AlreadyResident,
    /// Resident budgets plus this seat fit under the ceiling.
    StartNow,
    /// Stop the named idle seats, then start the requested seat.
    EvictThenStart {
        /// Seat ids to stop, coldest first.
        victims: Vec<String>,
    },
    /// No budget is available without evicting protected seats.
    Queue,
}

/// Sums the declared budgets of resident seats.
#[must_use]
pub fn resident_gb(seats: &[SeatUsage]) -> u64 {
    seats
        .iter()
        .filter(|seat| seat.resident)
        .fold(0u64, |total, seat| total.saturating_add(seat.mem_gb))
}

/// Decides how to wake `target` under `ceiling_gb` and `policy`.
///
/// Under the evict policy, the coldest idle, non-pinned residents are chosen
/// first. If evicting every eligible seat still cannot fit the wake, the
/// decision is `Queue`.
#[must_use]
pub fn decide_wake(
    target: usize,
    seats: &[SeatUsage],
    ceiling_gb: u64,
    policy: OverCapPolicy,
) -> WakeDecision {
    let Some(waking) = seats.get(target) else {
        return WakeDecision::Queue;
    };
    if waking.resident {
        return WakeDecision::AlreadyResident;
    }
    let mut used = resident_gb(seats);
    if used.saturating_add(waking.mem_gb) <= ceiling_gb {
        return WakeDecision::StartNow;
    }
    if policy == OverCapPolicy::Queue {
        return WakeDecision::Queue;
    }

    let mut candidates: Vec<usize> = seats
        .iter()
        .enumerate()
        .filter(|(index, seat)| *index != target && seat.resident && !seat.pinned && seat.busy == 0)
        .map(|(index, _)| index)
        .collect();
    candidates.sort_by(|left, right| {
        let left_seat = seats.get(*left);
        let right_seat = seats.get(*right);
        match (left_seat, right_seat) {
            (Some(a), Some(b)) => a
                .last_active_secs
                .cmp(&b.last_active_secs)
                .then_with(|| a.id.cmp(&b.id)),
            _ => std::cmp::Ordering::Equal,
        }
    });

    let mut victims = Vec::new();
    for index in candidates {
        let Some(seat) = seats.get(index) else {
            continue;
        };
        victims.push(seat.id.clone());
        used = used.saturating_sub(seat.mem_gb);
        if used.saturating_add(waking.mem_gb) <= ceiling_gb {
            return WakeDecision::EvictThenStart { victims };
        }
    }
    WakeDecision::Queue
}

/// Unix second at which a seat becomes reapable, or `None` when pinned.
#[must_use]
pub fn reap_deadline(last_active_secs: u64, idle_timeout: u64) -> Option<u64> {
    if idle_timeout == 0 {
        None
    } else {
        Some(last_active_secs.saturating_add(idle_timeout))
    }
}

/// Returns true when an idle seat has been quiet for its full timeout.
#[must_use]
pub fn should_reap(now_secs: u64, last_active_secs: u64, idle_timeout: u64, busy: u32) -> bool {
    idle_timeout > 0 && busy == 0 && now_secs >= last_active_secs.saturating_add(idle_timeout)
}

/// Reaper poll interval in seconds for a seat timeout, clamped to `[1, 30]`.
#[must_use]
pub fn poll_interval_secs(idle_timeout: u64) -> u64 {
    if idle_timeout == 0 {
        return 0;
    }
    (idle_timeout / 4).clamp(1, 30)
}
