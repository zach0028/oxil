//! Secondary `cxx` FFI bridge for Mistral 5 extended capabilities:
//! - Multi-slot `M5SessionSlot` pool (`HotSessionPool` + `parked_side` + `Esc` rewind + `HotFork`)
//! - Raw GDP/DSA KV snapshot, restore, and NoPE slice load/copy (NVMe `M5S1` + HYPIC-M5)
//! - (Upcoming Steps 4-6: HYPIC-M5 affine GDP, lazy 30-block Vision ViT, Continuous Batching `B=1..32`)

#[allow(
    unsafe_code,
    missing_docs,
    clippy::clone_on_copy,
    clippy::similar_names,
    clippy::too_many_arguments
)]
#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw_m5 {
    /// Exact byte sizes and geometry of a Mistral 5 session slot's recurrent + KV state.
    #[derive(Debug, Clone, Copy, Default)]
    struct M5StateLayout {
        gdp_snapshot_bytes: u64,
        num_gdp_layers: u32,
        num_dsa_layers: u32,
        dsa_kv_row_bytes: u32,
        dsa_idx_row_bytes: u32,
        kv_mode: u32,
        has_mtp: bool,
        dim: u32,
    }

    unsafe extern "C++" {
        include!("oxil_mistral5_state.hpp");

        fn oxil_metal_m5_slot_create(handle: u64, initial_kv_cap: u32) -> Result<u32>;
        fn oxil_metal_m5_slot_destroy(handle: u64, slot_id: u32) -> Result<()>;
        fn oxil_metal_m5_slot_bind(handle: u64, slot_id: u32) -> Result<()>;
        fn oxil_metal_m5_slot_active(handle: u64) -> Result<u32>;
        fn oxil_metal_m5_slot_kv_pos(handle: u64, slot_id: u32) -> Result<u32>;
        fn oxil_metal_m5_slot_mtp_kv_pos(handle: u64, slot_id: u32) -> Result<u32>;
        fn oxil_metal_m5_slot_mem_bytes(handle: u64, slot_id: u32) -> Result<u64>;
        fn oxil_metal_m5_slot_reset(handle: u64, slot_id: u32) -> Result<()>;
        fn oxil_metal_m5_slot_clone_prefix(
            handle: u64,
            src_slot: u32,
            dst_slot: u32,
            prefix_tokens: u32,
        ) -> Result<()>;
        fn oxil_metal_m5_state_layout(handle: u64) -> Result<M5StateLayout>;
        fn oxil_metal_m5_snapshot_gdp(handle: u64, slot_id: u32, out_gdp: &mut [u8]) -> Result<()>;
        fn oxil_metal_m5_restore_gdp(
            handle: u64,
            slot_id: u32,
            in_gdp: &[u8],
            kv_pos: u32,
            mtp_kv_pos: u32,
        ) -> Result<()>;
        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_m5_slice_kv_copy(
            handle: u64,
            slot_id: u32,
            tok_start: u32,
            tok_len: u32,
            include_mtp: bool,
            out_kv: &mut [u8],
            out_idx: &mut [u8],
        ) -> Result<()>;
        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_m5_slice_kv_load(
            handle: u64,
            slot_id: u32,
            tok_dst: u32,
            tok_len: u32,
            include_mtp: bool,
            in_kv: &[u8],
            in_idx: &[u8],
        ) -> Result<()>;

        fn oxil_metal_m5_hypic_begin_chunk(handle: u64, seam_skip_tokens: u32) -> Result<()>;
        fn oxil_metal_m5_hypic_abort_chunk(handle: u64) -> Result<()>;
        fn oxil_metal_m5_snapshot_gdp_probes(
            handle: u64,
            slot_id: u32,
            layer_indices: &[u32],
            out_bf16: &mut [u16],
        ) -> Result<()>;
        fn oxil_metal_m5_hypic_finish_chunk(
            handle: u64,
            slot_id: u32,
            seam_probe_bytes: &[u8],
        ) -> Result<Vec<u8>>;
        fn oxil_metal_m5_hypic_compose_chunk(
            handle: u64,
            slot_id: u32,
            blob: &[u8],
            new_kv_pos: u32,
            new_mtp_kv_pos: u32,
        ) -> Result<()>;
        fn oxil_metal_m5_verify_hypic_gdp() -> f32;
    }
}
