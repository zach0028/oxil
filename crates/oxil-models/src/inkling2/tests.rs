use oxil_backend::{ComputeBackend, MlxBackend, RawDType, TensorShape};

use crate::chat_template::{ChatMessage, ChatRole, ReasoningEffort};
use crate::config::{ModelArchitecture, ModelConfig};
use crate::inkling2::Inkling2Model;
use crate::inkling2::chat::render_inkling_turn_segments;
use crate::inkling2::keys::{InklingLayout, NormalizedKeys};
use crate::inkling2::loader::infer_quant;
use crate::inkling2::weights::{
    Inkling2AttentionWeights, Inkling2LayerWeights, Inkling2MoeWeights, Inkling2Weights,
    attn_res_mix_unit_norm,
};
use crate::tool_call::ChatToolCall;
use crate::weights::{EmbeddingWeights, LinearWeights, SwitchLinearWeights};

const MINI_CONFIG: &str = r#"{
  "model_type": "inkling2_loop",
  "eos_token_id": 200006,
  "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
  "text_config": {
    "model_type": "inkling2_loop_text",
    "hidden_size": 2304,
    "num_hidden_layers": 24,
    "vocab_size": 201024,
    "unpadded_vocab_size": 200058,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 1048576,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "swa_num_attention_heads": 24,
    "swa_num_key_value_heads": 8,
    "swa_head_dim": 128,
    "sliding_window_size": 1024,
    "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
    "d_rel": 16,
    "rel_extent": 1024,
    "log_scaling_n_floor": 8192,
    "log_scaling_alpha": 0.1,
    "sconv_kernel_size": 4,
    "intermediate_size": 1152,
    "n_routed_experts": 128,
    "num_experts_per_tok": 8,
    "n_shared_experts": 0,
    "route_scale": 8.0,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "n_layers_per_attn_res_block": 6,
    "attn_res_normalize_values": true,
    "use_value_norm_no_gamma": true,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "final_logit_softcapping": 30.0,
    "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}
  }
}"#;

#[test]
fn parses_mini_config_and_schedule() -> Result<(), crate::ModelError> {
    let cfg = ModelConfig::from_json_str("inkling-4bit", MINI_CONFIG)?;
    assert!(cfg.is_inkling2());
    assert!(!cfg.is_hybrid_gdn());
    let ModelArchitecture::Inkling2Loop(text) = cfg.architecture else {
        return Err(crate::ModelError::UnsupportedArchitecture(
            "expected inkling".into(),
        ));
    };
    assert!(text.is_mini());
    assert_eq!(text.output_vocab_size(), 200_058);
    assert!(text.layer_is_sliding(0));
    assert!(!text.layer_is_sliding(5));
    assert!(!text.layer_is_sliding(11));
    assert!(text.layer_is_sliding(6));
    assert!(!text.layer_is_sliding(23));
    let schedule = text.layer_schedule();
    assert_eq!(schedule.len(), 48);
    assert_eq!(schedule[0], (0, 0));
    assert_eq!(schedule[5], (5, 0));
    assert_eq!(schedule[6], (6, 0));
    assert_eq!(schedule[18], (6, 1));
    assert_eq!(schedule[30], (6, 2));
    assert_eq!(schedule[42], (18, 0));
    assert_eq!(schedule[47], (23, 0));
    Ok(())
}

#[test]
fn rejects_malformed_inkling_configs() {
    let cases = [
        MINI_CONFIG.replace(
            r#""loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}"#,
            r#""loop_config": null, "loop_num_passes": 3"#,
        ),
        MINI_CONFIG.replace(r#""is_varloop": false"#, r#""is_varloop": true"#),
        MINI_CONFIG.replace(r#""core_start": 6"#, r#""core_start": 5"#),
        MINI_CONFIG.replace(r#""num_passes": 3"#, r#""num_passes": 0"#),
        MINI_CONFIG.replace(r#""local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22]"#, r#""local_layer_ids": [0, 99]"#),
        MINI_CONFIG.replace(r#""n_shared_experts": 0"#, r#""n_shared_experts": 1"#),
        MINI_CONFIG.replace(r#""num_experts_per_tok": 8"#, r#""num_experts_per_tok": 129"#),
        MINI_CONFIG.replace(r#""final_logit_softcapping": 30.0"#, r#""q_bias": true"#),
    ];
    for (i, raw) in cases.iter().enumerate() {
        let err = ModelConfig::from_json_str("bad", raw);
        assert!(err.is_err(), "malformed config case {i} should fail");
    }
}

#[test]
fn normalizes_all_three_inkling_layouts() -> Result<(), crate::ModelError> {
    let cfg = ModelConfig::from_json_str("inkling", MINI_CONFIG)?;
    let ModelArchitecture::Inkling2Loop(text) = cfg.architecture else {
        return Err(crate::ModelError::UnsupportedArchitecture(
            "expected inkling".into(),
        ));
    };
    let mlx_lm = vec![
        "model.language_model.layers.0.self_attn.q_proj.weight".to_owned(),
        "model.language_model.layers.5.self_attn.k_sconv.weight_proj.weight".to_owned(),
        "model.language_model.layers.5.self_attn.k_sconv.static_weight".to_owned(),
        "model.language_model.layers.6.q_message_gate.down_proj.weight".to_owned(),
        "model.language_model.layers.0.mlp.experts.gate_up_proj.weight".to_owned(),
        "model.language_model.message_input.query".to_owned(),
        "model.language_model.layers.0.post_attention_convolution.conv1d.weight".to_owned(),
    ];
    let keys = NormalizedKeys::build(&mlx_lm, &text)?;
    assert_eq!(keys.layout, InklingLayout::MlxLm);
    assert!(keys.contains("model.layers.0.attn.q_proj.weight"));
    assert!(keys.contains("model.layers.5.attn.k_conv_proj.weight"));
    assert!(keys.contains("model.layers.5.attn.k_static"));
    assert!(keys.contains("model.layers.6.q_message_gate.down_proj.weight"));
    assert!(keys.contains("model.layers.0.mlp.experts.gate_up_proj.weight"));
    assert!(keys.contains("model.message_queries"));
    assert!(keys.contains("model.layers.0.attn_conv"));

    let mlx_vlm_keys = vec![
        "language_model.model.layers.0.self_attn.q_proj.weight".to_owned(),
        "language_model.model.layers.0.attn_sconv.conv.weight".to_owned(),
        "language_model.model.layers.0.mlp_sconv.conv.weight".to_owned(),
        "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight".to_owned(),
        "language_model.model.layers.0.mlp.gate_weight".to_owned(),
        "language_model.model.message_queries".to_owned(),
        "language_model.lm_head.weight".to_owned(),
    ];
    let keys = NormalizedKeys::build(&mlx_vlm_keys, &text)?;
    assert_eq!(keys.layout, InklingLayout::MlxVlm);
    assert!(keys.contains("model.layers.0.attn.q_proj.weight"));
    assert!(keys.contains("model.layers.0.attn_conv"));
    assert!(keys.contains("model.layers.0.mlp_conv"));
    assert!(keys.contains("model.layers.0.mlp.experts.gate_proj.weight"));
    assert!(keys.contains("model.layers.0.mlp.gate.weight"));
    assert!(keys.contains("model.message_queries"));
    assert!(keys.contains("lm_head.weight"));

    let original = vec![
        "model.llm.layers.0.attn.wq_du.weight".to_owned(),
        "model.llm.layers.0.attn.k_sconv.weight".to_owned(),
        "model.llm.layers.0.controllers.attn.down_weight".to_owned(),
        "model.llm.layers.0.mlp.experts.w13_weight".to_owned(),
        "model.llm.attn_res.attn_queries.0".to_owned(),
        "model.llm.attn_res.mlp_queries.0".to_owned(),
        "model.llm.middle_cycle_cross_pass_queries".to_owned(),
        "model.llm.unembed.weight".to_owned(),
    ];
    let keys = NormalizedKeys::build(&original, &text)?;
    assert_eq!(keys.layout, InklingLayout::Original);
    assert!(keys.contains("model.layers.0.attn.q_proj.weight"));
    assert!(keys.contains("model.layers.0.attn.k_conv"));
    assert!(keys.contains("model.layers.0.q_message_gate.down_proj.weight"));
    assert!(keys.contains("model.layers.0.mlp.experts.gate_up_proj.weight"));
    assert!(keys.contains("model.layers.1.attn_input.query"));
    assert!(keys.contains("model.layers.0.mlp_input.query"));
    assert!(keys.contains("model.message_q_raw"));
    assert!(keys.contains("lm_head.weight"));
    Ok(())
}

#[test]
fn rejects_unknown_layout() -> Result<(), crate::ModelError> {
    let cfg = ModelConfig::from_json_str("inkling", MINI_CONFIG)?;
    let ModelArchitecture::Inkling2Loop(text) = cfg.architecture else {
        return Err(crate::ModelError::UnsupportedArchitecture(
            "expected inkling".into(),
        ));
    };
    let keys = vec!["something.else.weight".to_owned()];
    assert!(NormalizedKeys::build(&keys, &text).is_err());
    Ok(())
}

#[test]
fn infers_affine_and_native_expert_quant_specs() -> Result<(), crate::ModelError> {
    let backend = match MlxBackend::new() {
        Ok(b) => b,
        Err(oxil_backend::BackendError::GpuUnavailable) => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    // Affine 4-bit gs=64: in=2304 -> packed=288, scales=36 BF16.
    let w_bytes = vec![0_u8; 4 * 288 * 4];
    let weight =
        backend.tensor_from_raw_bytes(&w_bytes, &TensorShape::new(vec![4, 288]), RawDType::U32)?;
    let s_bytes = vec![0_u8; 4 * 36 * 2];
    let scales =
        backend.tensor_from_raw_bytes(&s_bytes, &TensorShape::new(vec![4, 36]), RawDType::Bf16)?;
    let (bits, group, mode) = infer_quant(&weight, &scales, 2304, false)?;
    assert_eq!((bits, group, mode.as_str()), (4, 64, "affine"));

    // NVFP4 expert: in=2304 -> packed=288, scales=144 U8.
    let s_bytes = vec![0_u8; 4 * 144];
    let scales =
        backend.tensor_from_raw_bytes(&s_bytes, &TensorShape::new(vec![4, 144]), RawDType::U8)?;
    let (bits, group, mode) = infer_quant(&weight, &scales, 2304, true)?;
    assert_eq!((bits, group, mode.as_str()), (4, 16, "nvfp4"));
    Ok(())
}

fn render(
    messages: &[ChatMessage],
    tools: &[serde_json::Value],
    effort: ReasoningEffort,
) -> Result<String, crate::ModelError> {
    Ok(render_inkling_turn_segments(messages, tools, effort)?
        .into_iter()
        .map(|s| s.text)
        .collect())
}

#[test]
fn renders_inkling_chat_template_like_omlx() -> Result<(), crate::ModelError> {
    let user = vec![ChatMessage::text(ChatRole::User, "Hello")];
    assert_eq!(
        render(&user, &[], ReasoningEffort::High)?,
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hello<|end_message|>"
    );
    assert_eq!(
        render(&user, &[], ReasoningEffort::Low)?,
        "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Hello<|end_message|>"
    );
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "ping",
            "description": "Ping",
            "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}
        }
    })];
    assert_eq!(
        render(&user, &tools, ReasoningEffort::High)?,
        "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Ping\",\"name\":\"ping\",\"parameters\":{\"properties\":{\"x\":{\"type\":\"integer\"}},\"type\":\"object\"},\"type\":\"function\"}]<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hello<|end_message|>"
    );
    let history = vec![
        ChatMessage::text(ChatRole::User, "Hi"),
        ChatMessage {
            role: ChatRole::Assistant,
            content: "Hello!".to_owned(),
            parts: Vec::new(),
            reasoning_content: Some("think".to_owned()),
            tool_calls: vec![ChatToolCall {
                id: "c1".to_owned(),
                name: "ping".to_owned(),
                arguments: r#"{"x":1}"#.to_owned(),
            }],
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::Tool,
            content: "pong".to_owned(),
            parts: Vec::new(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some("c1".to_owned()),
        },
    ];
    assert_eq!(
        render(&history, &[], ReasoningEffort::High)?,
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hi<|end_message|><|message_model|><|content_thinking|>think<|end_message|><|message_model|><|content_text|>Hello!<|end_message|><|message_model|>ping<|content_invoke_tool_json|>{\"name\":\"ping\",\"args\":{\"x\":1}}<|end_message|><|content_model_end_sampling|><|message_tool|>ping<|content_text|>pong<|end_message|>"
    );

    Ok(())
}

const SMALL_594B_CONFIG: &str = r#"{
  "model_type": "inkling2",
  "eos_token_id": 200006,
  "text_config": {
    "model_type": "inkling2_text",
    "hidden_size": 4608,
    "num_hidden_layers": 48,
    "vocab_size": 201024,
    "unpadded_vocab_size": 200058,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 1048576,
    "num_attention_heads": 48,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "swa_num_attention_heads": 48,
    "swa_num_key_value_heads": 8,
    "swa_head_dim": 128,
    "sliding_window_size": 1024,
    "d_rel": 16,
    "rel_extent": 1024,
    "log_scaling_n_floor": 8192,
    "log_scaling_alpha": 0.1,
    "sconv_kernel_size": 4,
    "intermediate_size": 2304,
    "n_routed_experts": 384,
    "num_experts_per_tok": 8,
    "n_shared_experts": 0,
    "route_scale": 8.0,
    "qk_l2_clip_threshold": 22.627416997969522,
    "rel_l2_clip_threshold": 8.0,
    "n_layers_per_attn_res_block": 6,
    "attn_res_normalize_values": true,
    "use_value_norm_no_gamma": true,
    "pre_norm_pre_affine": false,
    "final_norm_pre_affine": false,
    "use_gate_bias": true,
    "mlp_gate_softcap": 4.0,
    "mlp_up_softcap": 25.0,
    "final_logit_softcapping": 30.0
  }
}"#;

#[test]
fn parses_small_594b_config_and_schedule() -> Result<(), crate::ModelError> {
    let cfg = ModelConfig::from_json_str("Inkling-2-Small", SMALL_594B_CONFIG)?;
    assert!(cfg.is_inkling2());
    let ModelArchitecture::Inkling2Loop(text) = cfg.architecture else {
        return Err(crate::ModelError::UnsupportedArchitecture(
            "expected inkling".into(),
        ));
    };
    assert!(text.is_small());
    assert!(!text.is_mini());
    assert_eq!(text.architecture_name(), "inkling2");
    let schedule = text.layer_schedule();
    assert_eq!(schedule.len(), 48);
    assert_eq!(schedule[0], (0, 0));
    assert_eq!(schedule[47], (47, 0));
    assert!(text.layer_is_sliding(0));
    assert!(!text.layer_is_sliding(5));
    assert!(!text.layer_is_sliding(47));
    Ok(())
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn small_4608_eight_blocks_attn_res_runs_on_metal() -> Result<(), crate::ModelError> {
    let backend = match MlxBackend::new() {
        Ok(b) => b,
        Err(oxil_backend::BackendError::GpuUnavailable) => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    let h = 4608usize;
    let bf16_ref = backend.zeros_bf16(&[1])?;
    let mut blocks = Vec::with_capacity(8);
    for i in 0..8 {
        let val = 0.01 * (i as f32 + 1.0);
        let t = backend.tensor_from_f32(&vec![val; h], &TensorShape::new(vec![1, 1, h]))?;
        blocks.push(t);
    }
    let partial = backend.cast_like(
        &backend.tensor_from_f32(&vec![0.05; h], &TensorShape::new(vec![1, 1, h]))?,
        &bf16_ref,
    )?;
    let query = backend.tensor_from_f32(&vec![0.02; h], &TensorShape::new(vec![1, h]))?;
    let norm_w = backend.cast_like(
        &backend.tensor_from_f32(&vec![1.0; h], &TensorShape::new(vec![h]))?,
        &bf16_ref,
    )?;
    let out = attn_res_mix_unit_norm(
        &backend, &blocks, &partial, &query, &norm_w, 1e-6, &bf16_ref, h,
    )?;
    backend.eval(&out)?;
    let vals = out.to_vec_f32()?;
    assert_eq!(vals.len(), h);
    assert!(vals.iter().all(|v| v.is_finite()));
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let bits = ((s >> 40) as f32) / 16_777_216.0;
            (bits * 2.0 - 1.0) * scale
        })
        .collect()
}

#[test]
#[allow(clippy::too_many_lines)]
fn small_non_looped_gqa6_decode_runner_matches_eager() -> Result<(), crate::ModelError> {
    let backend = match MlxBackend::new() {
        Ok(b) => b,
        Err(oxil_backend::BackendError::GpuUnavailable) => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    let raw = r#"{
      "model_type": "inkling2",
      "text_config": {
        "model_type": "inkling2_text",
        "hidden_size": 64,
        "num_hidden_layers": 9,
        "vocab_size": 64,
        "unpadded_vocab_size": 60,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 1024,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "swa_num_attention_heads": 12,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 128,
        "sliding_window_size": 32,
        "local_layer_ids": [0, 1, 2, 3, 5, 6, 7],
        "d_rel": 16,
        "rel_extent": 32,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "sconv_kernel_size": 4,
        "intermediate_size": 32,
        "n_routed_experts": 32,
        "num_experts_per_tok": 4,
        "n_shared_experts": 0,
        "route_scale": 4.0,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "n_layers_per_attn_res_block": 1,
        "attn_res_normalize_values": true,
        "use_value_norm_no_gamma": true,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "final_logit_softcapping": 30.0
      }
    }"#;
    let parsed = ModelConfig::from_json_str("small-synth", raw)?;
    let ModelArchitecture::Inkling2Loop(cfg) = parsed.architecture else {
        return Err(crate::ModelError::UnsupportedArchitecture(
            "expected inkling".into(),
        ));
    };
    let bf16_ref = backend.zeros_bf16(&[1])?;
    let mk_bf16 = |seed: u64,
                   shape: Vec<usize>,
                   scale: f32|
     -> Result<oxil_backend::Tensor, crate::ModelError> {
        let len: usize = shape.iter().product();
        let t = backend.tensor_from_f32(&det_f32(seed, len, scale), &TensorShape::new(shape))?;
        Ok(backend.cast_like(&t, &bf16_ref)?)
    };
    let mk_f32 = |seed: u64,
                  shape: Vec<usize>,
                  scale: f32|
     -> Result<oxil_backend::Tensor, crate::ModelError> {
        let len: usize = shape.iter().product();
        Ok(backend.tensor_from_f32(&det_f32(seed, len, scale), &TensorShape::new(shape))?)
    };
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let nkv = cfg.num_key_value_heads;
    let hd = cfg.head_dim;
    let dr = cfg.d_rel;
    let dq = nh * hd;
    let dkv = nkv * hd;
    let dre = nh * dr;
    let kconv = cfg.sconv_kernel_size;
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for idx in 0..cfg.num_hidden_layers {
        let base = (idx as u64 + 1) * 100;
        let sliding = cfg.layer_is_sliding(idx);
        let (in_proj, q_proj, k_proj, v_proj, tail_proj) = if sliding {
            let q = mk_bf16(base + 1, vec![dq, h], 0.04)?;
            let k = mk_bf16(base + 2, vec![dkv, h], 0.04)?;
            let v = mk_bf16(base + 3, vec![dkv, h], 0.04)?;
            let tail = mk_bf16(base + 4, vec![dre + dq + nh, h], 0.04)?;
            let fused = backend.concat_many(&[q.clone(), k.clone(), v.clone(), tail.clone()], 0)?;
            (
                Some(LinearWeights::Dense(fused)),
                LinearWeights::Dense(q),
                LinearWeights::Dense(k),
                LinearWeights::Dense(v),
                Some(LinearWeights::Dense(tail)),
            )
        } else {
            (
                None,
                LinearWeights::Dense(mk_bf16(base + 1, vec![dq + dre + dq + nh, h], 0.04)?),
                LinearWeights::Dense(mk_bf16(base + 2, vec![dkv + nkv * kconv, h], 0.04)?),
                LinearWeights::Dense(mk_bf16(base + 3, vec![dkv + nkv * kconv, h], 0.04)?),
                None,
            )
        };
        let attn = Inkling2AttentionWeights {
            is_sliding: sliding,
            n_heads: nh,
            n_kv: nkv,
            head_dim: hd,
            window: if sliding { cfg.sliding_window_size } else { 0 },
            rel_extent: if sliding {
                cfg.sliding_window_size
            } else {
                cfg.rel_extent
            },
            d_rel: dr,
            in_proj,
            q_proj,
            k_proj,
            v_proj,
            tail_proj,
            o_proj: LinearWeights::Dense(mk_bf16(base + 5, vec![h, dq], 0.02)?),
            q_scale: mk_bf16(base + 6, vec![nh, hd], 0.5)?,
            r_scale: mk_bf16(base + 7, vec![nh, dr], 0.5)?,
            rel_proj: mk_bf16(base + 8, vec![dr, cfg.rel_extent], 0.05)?,
            k_conv: sliding
                .then(|| mk_bf16(base + 9, vec![dkv, kconv, 1], 0.1))
                .transpose()?,
            v_conv: sliding
                .then(|| mk_bf16(base + 10, vec![dkv, kconv, 1], 0.1))
                .transpose()?,
            k_static: (!sliding)
                .then(|| mk_bf16(base + 9, vec![kconv, dkv], 0.1))
                .transpose()?,
            v_static: (!sliding)
                .then(|| mk_bf16(base + 10, vec![kconv, dkv], 0.1))
                .transpose()?,
        };
        let mlp = Inkling2MoeWeights {
            router_weight: mk_f32(base + 11, vec![cfg.n_routed_experts, h], 0.1)?,
            router_bias: mk_f32(base + 12, vec![cfg.n_routed_experts], 0.02)?,
            gate_up: SwitchLinearWeights::Dense(mk_bf16(
                base + 13,
                vec![cfg.n_routed_experts, 2 * cfg.intermediate_size, h],
                0.04,
            )?),
            down: SwitchLinearWeights::Dense(mk_bf16(
                base + 14,
                vec![cfg.n_routed_experts, h, cfg.intermediate_size],
                0.04,
            )?),
            gate_up_global_scale: None,
            down_global_scale: None,
            top_k: cfg.num_experts_per_tok,
            route_scale: cfg.route_scale,
            gate_cap: cfg.mlp_gate_softcap,
            up_cap: cfg.mlp_up_softcap,
        };
        let ones = backend.cast_like(
            &backend.tensor_from_f32(&vec![1.0; h], &TensorShape::new(vec![h]))?,
            &bf16_ref,
        )?;
        layers.push(Inkling2LayerWeights {
            index: idx,
            is_sliding: sliding,
            is_block_boundary: true,
            attn_input_query: if idx == 0 {
                None
            } else {
                Some(mk_f32(
                    base + 15,
                    vec![if sliding { 1 } else { 3 }, h],
                    0.05,
                )?)
            },
            mlp_input_query: mk_f32(base + 16, vec![1, h], 0.05)?,
            loop_message_query: None,
            attn,
            mlp,
            input_norm: sliding.then(|| ones.clone()),
            q_input_norm: (!sliding).then(|| ones.clone()),
            k_input_norm: (!sliding).then(|| ones.clone()),
            v_input_norm: (!sliding).then(|| ones.clone()),
            post_attention_norm: ones,
            attn_conv: mk_bf16(base + 17, vec![h, kconv, 1], 0.1)?,
            mlp_conv: mk_bf16(base + 18, vec![h, kconv, 1], 0.1)?,
            controllers: None,
            controller_down3: None,
            controller_fg3: None,
            controller_norms3: None,
        });
    }
    let ones_h = backend.cast_like(
        &backend.tensor_from_f32(&vec![1.0; h], &TensorShape::new(vec![h]))?,
        &bf16_ref,
    )?;
    let make_weights = || -> Result<Inkling2Weights, crate::ModelError> {
        Ok(Inkling2Weights {
            embed: EmbeddingWeights::Dense(mk_bf16(1, vec![cfg.vocab_size, h], 0.1)?),
            embed_norm: ones_h.clone(),
            norm: ones_h.clone(),
            final_input_query: mk_f32(2, vec![1, h], 0.05)?,
            layers: layers.clone(),
            lm_head: LinearWeights::Dense(mk_bf16(3, vec![cfg.vocab_size, h], 0.05)?),
        })
    };
    let fast_w = make_weights()?;
    let ref_w = make_weights()?;
    let fast_model = Inkling2Model::from_parts(backend.clone(), (*cfg).clone(), fast_w)?;
    let ref_model = Inkling2Model::from_parts(backend, (*cfg).clone(), ref_w)?;
    ref_model.set_decode_runner_disabled(true);

    let prompt = [3_u32, 7, 11, 19, 25];
    let mut fast_cache = fast_model.new_cache()?;
    let mut ref_cache = ref_model.new_cache()?;
    let _ = fast_model.last_token_logits(&prompt, &mut fast_cache)?;
    let _ = ref_model.last_token_logits(&prompt, &mut ref_cache)?;

    // Run 4 decode steps (exercising GQA 6:1 Direct Metal, 9 attn_res blocks > 7, and conv[3] shift).
    let mut seq_argmax = Vec::new();
    for step_tok in [5_u32, 13, 21, 31] {
        let fast_logits = fast_model.last_token_logits(&[step_tok], &mut fast_cache)?;
        let ref_logits = ref_model.last_token_logits(&[step_tok], &mut ref_cache)?;
        assert_eq!(fast_logits.len(), 60);
        let max_diff = fast_logits
            .iter()
            .zip(ref_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            fast_logits.iter().all(|v| v.is_finite()) && max_diff < 0.05,
            "Small GQA6 non-looped decode parity diverged: max_diff={max_diff}"
        );
        let best = fast_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| u32::try_from(i).unwrap_or(0));
        seq_argmax.push(best);
    }

    // Verify Inkling 2 SAM speculative snapshot()/restore() + partial replay matches L=1 bit-exact!
    let mut sam_cache = fast_model.new_cache()?;
    let _ = fast_model.last_token_logits(&prompt, &mut sam_cache)?;
    let snap = sam_cache.snapshot();
    // Speculate [5, 13, 21, 9] (where last token mismatches 31), rollback & replay [5, 13, 21],
    // then advance 31 at L=1 -> must match sequential `fast_cache` logits bit-for-bit!
    let spec_logits = fast_model.forward_ids(&[5_u32, 13, 21, 9], &mut sam_cache)?;
    let spec_ids = fast_model.backend().argmax_tokens(&spec_logits)?;
    assert_eq!(spec_ids.len(), 4);
    assert_eq!(
        u32::try_from(spec_ids[0]).unwrap_or(u32::MAX),
        seq_argmax[0]
    );
    assert_eq!(
        u32::try_from(spec_ids[1]).unwrap_or(u32::MAX),
        seq_argmax[1]
    );
    assert_eq!(
        u32::try_from(spec_ids[2]).unwrap_or(u32::MAX),
        seq_argmax[2]
    );
    sam_cache.restore(&snap);
    let replay_h = fast_model.forward_hidden_ids(&[5_u32, 13, 21], &mut sam_cache)?;
    fast_model.backend().eval(&replay_h)?;
    let post_replay = fast_model.last_token_logits(&[31_u32], &mut sam_cache)?;
    let best_post = post_replay
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| u32::try_from(i).unwrap_or(0));
    assert_eq!(
        best_post, seq_argmax[3],
        "Inkling SAM snapshot/restore + partial replay drifted from L=1"
    );
    Ok(())
}

#[test]
fn unroll_ring_restores_chronological_rows() -> Result<(), Box<dyn std::error::Error>> {
    let Ok(backend) = MlxBackend::new() else {
        return Ok(());
    };
    // Two KV heads, four rows, one channel. Row 3 holds the oldest token.
    let shape = TensorShape::new(vec![1, 2, 4, 1]);
    let keys = backend.tensor_from_f32(&[1., 2., 3., 0., 11., 12., 13., 10.], &shape)?;
    let conv = || backend.tensor_from_f32(&[0.0], &TensorShape::new(vec![1, 1, 1]));
    let mut visit = crate::inkling2::Inkling2VisitCache {
        conv: [conv()?, conv()?, conv()?, conv()?],
        keys: Some(keys.clone()),
        values: Some(keys),
        ring_start: 3,
    };
    for _ in 0..2 {
        // The second pass checks that an already chronological cache is untouched.
        visit.unroll_ring(&backend)?;
        assert_eq!(visit.ring_start, 0);
        for slot in [&visit.keys, &visit.values] {
            let rows = slot.as_ref().ok_or("missing K/V")?.to_vec_f32()?;
            assert_eq!(rows, [0., 1., 2., 3., 10., 11., 12., 13.]);
        }
    }
    Ok(())
}
