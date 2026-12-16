//! `cxx` bridge exposing the pure Apple Metal 3.1/3.2/4.0 execution runtime.

#[allow(
    unsafe_code,
    missing_docs,
    clippy::clone_on_copy,
    clippy::similar_names,
    clippy::too_many_arguments
)]
#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw {
    struct MetalCapsRaw {
        device_name: String,
        apple_family: u32,
        gpu_cores: u32,
        os_major: u32,
        os_minor: u32,
        os_patch: u32,
        recommended_working_set_bytes: u64,
        has_metal32_bfloat: bool,
        has_metal4_queue: bool,
        has_metal4_nax: bool,
        has_residency_set: bool,
        binary_archive_active: bool,
        tier: u32,
    }

    struct QgemmBenchOut {
        median_us: f64,
        achieved_gb_s: f64,
        used_metal4: bool,
    }

    #[derive(Clone)]
    struct DFlashLinearDesc {
        w_buf: u64,
        w_off: u64,
        s_buf: u64,
        s_off: u64,
        b_buf: u64,
        b_off: u64,
        out_features: u32,
        in_features: u32,
        bits: u32,
        group_size: u32,
        is_f16: bool,
    }

    #[derive(Clone)]
    struct DFlashConvDesc {
        present: bool,
        taps: u32,
        num_groups: u32,
        group_size: u32,
        base_s0_buf: u64,
        base_s0_off: u64,
        base_s1_buf: u64,
        base_s1_off: u64,
        kernel_proj: DFlashLinearDesc,
    }

    #[derive(Clone)]
    struct DFlashLayerDesc {
        input_ln_buf: u64,
        input_ln_off: u64,
        post_attn_ln_buf: u64,
        post_attn_ln_off: u64,
        q_norm_buf: u64,
        q_norm_off: u64,
        k_norm_buf: u64,
        k_norm_off: u64,
        attn_conv: DFlashConvDesc,
        mlp_conv: DFlashConvDesc,
        qkv_proj: DFlashLinearDesc,
        kv_proj: DFlashLinearDesc,
        o_proj: DFlashLinearDesc,
        gate_up_proj: DFlashLinearDesc,
        down_proj: DFlashLinearDesc,
    }

    #[derive(Clone)]
    struct DFlashPlanDesc {
        hidden_size: u32,
        vocab_size: u32,
        intermediate_size: u32,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        block_size: u32,
        mask_token_id: u32,
        selector_rank: u32,
        selector_top_k: u32,
        rope_theta: f32,
        rms_norm_eps: f32,
        output_multiplier: f32,
        softcap: f32,
        is_causal: bool,
        embed_tokens: DFlashLinearDesc,
        lm_head: DFlashLinearDesc,
        fc: DFlashLinearDesc,
        hidden_norm_buf: u64,
        hidden_norm_off: u64,
        norm_buf: u64,
        norm_off: u64,
        sel_hidden_proj: DFlashLinearDesc,
        sel_pred_cb_buf: u64,
        sel_pred_cb_off: u64,
        sel_succ_cb_buf: u64,
        sel_succ_cb_off: u64,
        layers: Vec<DFlashLayerDesc>,
    }

    struct DFlashStepOut {
        cand_ids: Vec<u32>,
        unary_logits: Vec<f32>,
        pair_scores: Vec<f32>,
    }

    unsafe extern "C++" {
        include!("oxil_qgemm.hpp");
        include!("oxil_dflash.hpp");

        fn oxil_metal_probe_caps() -> MetalCapsRaw;
        fn oxil_metal_selftest() -> bool;

        fn oxil_metal_pin_weight(mtl_buf: u64);
        fn oxil_metal_commit_weights();
        fn oxil_metal_clear_weights();
        fn oxil_metal_resident_count() -> u64;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_dflash_step(
            plan: &DFlashPlanDesc,
            ctx_hidden_buf: u64,
            ctx_hidden_off: u64,
            ctx_is_f16: bool,
            n_ctx: u32,
            write_head: u32,
            start_pos: i32,
            ring_k_bufs: &[u64],
            ring_k_offs: &[u64],
            ring_v_bufs: &[u64],
            ring_v_offs: &[u64],
            ring_is_f16: bool,
            max_ctx: u32,
            new_ctx_len: u32,
            anchor_id: u32,
            pos_offset: i32,
            vocab_prefix: u32,
            vocab_tail_start: u32,
            vocab_sub_n: u32,
            prefer_metal4: bool,
        ) -> Result<DFlashStepOut>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_qgemm_raw(
            x_buf: u64,
            x_off: u64,
            w_buf: u64,
            w_off: u64,
            s_buf: u64,
            s_off: u64,
            b_buf: u64,
            b_off: u64,
            y_buf: u64,
            y_off: u64,
            m: u32,
            n: u32,
            k: u32,
            bits: u32,
            gs: u32,
            prefix_rows: u32,
            tail_start: u32,
            prefer_metal4: bool,
        ) -> Result<()>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_lm_head_argmax_raw(
            x_buf: u64,
            x_off: u64,
            w_buf: u64,
            w_off: u64,
            s_buf: u64,
            s_off: u64,
            b_buf: u64,
            b_off: u64,
            m: u32,
            n: u32,
            k: u32,
            bits: u32,
            gs: u32,
            prefer_metal4: bool,
        ) -> Result<Vec<u32>>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_bench_qgemm(
            m: u32,
            n: u32,
            k: u32,
            bits: u32,
            gs: u32,
            iters: u32,
            prefer_metal4: bool,
            variant: u32,
        ) -> Result<QgemmBenchOut>;

        #[allow(clippy::too_many_arguments)]
        fn oxil_metal_verify_parity(
            m: u32,
            n: u32,
            k: u32,
            bits: u32,
            gs: u32,
            prefer_metal4: bool,
            variant: u32,
        ) -> Result<f64>;
    }
}
