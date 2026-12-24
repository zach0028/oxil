//! Exact-vs-`Quest` QSA routing shared by the `libmlx` and Direct Metal paths.

use std::sync::OnceLock;

use oxil_backend::oxil_metal;

use crate::qwen4::qsa_indexer::{
    QUEST_EXACT_DIRECT_LIMIT, QUEST_LARGE_PAGE_TOPK, QUEST_MID_BLOCKS_LIMIT, QUEST_MID_PAGE_TOPK,
    QUEST_PAGE_BLOCKS,
};

/// Exact ceiling of Direct Metal decode on the tensor units (`65,536` blocks = `262,144` tokens).
pub(crate) const NAX_EXACT_BLOCKS_LIMIT: usize = 65_536;

/// Selection route of one `QSA` layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct QuestRoute {
    /// Stage-1 super-pages kept when `use_quest`.
    pub(crate) page_topk: usize,
    /// `false`: exact 1-stage selection over every pooled block.
    pub(crate) use_quest: bool,
}

/// Routes `eff_blks` pooled blocks. `pages_override`: `Some(0)` forces exact, `Some(k)` forces
/// `Quest` with `k` pages above `16 k` blocks; `exact_limit` applies when there is no override.
pub(crate) const fn quest_route(
    eff_blks: usize,
    block_topk: usize,
    pages_override: Option<usize>,
    exact_limit: usize,
) -> QuestRoute {
    let page_topk = match pages_override {
        Some(k) if k > 0 => k,
        _ if eff_blks <= QUEST_MID_BLOCKS_LIMIT => QUEST_MID_PAGE_TOPK,
        _ => QUEST_LARGE_PAGE_TOPK,
    };
    let use_quest = match pages_override {
        Some(0) => false,
        Some(k) => eff_blks > k.saturating_mul(QUEST_PAGE_BLOCKS),
        None => eff_blks > exact_limit,
    };
    QuestRoute {
        page_topk,
        use_quest: use_quest && block_topk <= page_topk.saturating_mul(QUEST_PAGE_BLOCKS),
    }
}

/// Exact ceiling of Direct Metal decode on this host and process. Prefill and the `libmlx` path
/// keep [`QUEST_EXACT_DIRECT_LIMIT`].
pub(crate) fn direct_exact_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        if crate::qwen4::dflash_direct::prefer_metal4_queue()
            && oxil_metal::probe_caps().has_metal4_nax
        {
            NAX_EXACT_BLOCKS_LIMIT
        } else {
            QUEST_EXACT_DIRECT_LIMIT
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_switches_past_each_ceiling_in_both_directions() {
        for limit in [QUEST_EXACT_DIRECT_LIMIT, NAX_EXACT_BLOCKS_LIMIT] {
            for (blks, quest) in [(limit, false), (limit + 1, true)] {
                assert_eq!(quest_route(blks, 512, None, limit).use_quest, quest);
                assert!(!quest_route(blks, 512, Some(0), limit).use_quest);
            }
        }
        // 40,960 tokens (`10,240` blocks) is no longer a boundary on the tensor units.
        assert!(!quest_route(10_241, 512, None, NAX_EXACT_BLOCKS_LIMIT).use_quest);
        assert_eq!(
            quest_route(65_537, 512, None, NAX_EXACT_BLOCKS_LIMIT).page_topk,
            QUEST_LARGE_PAGE_TOPK
        );
        assert!(quest_route(33, 32, Some(2), NAX_EXACT_BLOCKS_LIMIT).use_quest);
        // Too few pages to cover `block_topk` falls back to exact.
        assert!(!quest_route(10_000, 512, Some(2), QUEST_EXACT_DIRECT_LIMIT).use_quest);
    }
}
