//! Config parsing tests for the fleet seats file.

use oxil_fleet::{Engine, FleetConfig, KvTier, OverCapPolicy};

const FULL: &str = r#"{
  "ceiling_gb": 48,
  "reserve_gb": 16,
  "over_cap": "evict",
  "seats": {
    "glimmer-orch": {
      "model_dir": "/models/glimmer",
      "alias": "glimmer-orch",
      "port": 8000,
      "ctx": 16384,
      "kv_tier": "tq4",
      "idle_timeout": 0,
      "mem_gb": 15,
      "engine": "oxil",
      "flags": ["--no-mtp"],
      "warm_tokens": 20
    },
    "qwen-exec": {
      "model_dir": "/models/qwen3-8b",
      "alias": "qwen-exec",
      "port": 8910,
      "ctx": 16384,
      "kv_tier": "bf16",
      "idle_timeout": 1800,
      "mem_gb": 9,
      "draft_dir": "/models/qwen3-8b-dflash2",
      "engine": "oxil",
      "flags": [],
      "warm_tokens": 60
    }
  }
}"#;

#[test]
fn parses_full_field_set() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = FleetConfig::parse(FULL)?;
    assert_eq!(cfg.ceiling_gb, Some(48));
    assert_eq!(cfg.reserve_gb, 16);
    assert_eq!(cfg.over_cap, OverCapPolicy::Evict);
    assert_eq!(cfg.seats.len(), 2);

    let orch = cfg
        .seats
        .get("glimmer-orch")
        .ok_or("missing glimmer-orch seat")?;
    assert_eq!(orch.model_dir.to_string_lossy(), "/models/glimmer");
    assert_eq!(orch.alias, "glimmer-orch");
    assert_eq!(orch.port, 8000);
    assert_eq!(orch.ctx, 16384);
    assert_eq!(orch.kv_tier, KvTier::Tq4);
    assert_eq!(orch.idle_timeout, 0);
    assert_eq!(orch.mem_gb, 15);
    assert_eq!(orch.draft_dir, None);
    assert_eq!(orch.engine, Engine::Oxil);
    assert_eq!(orch.flags, vec!["--no-mtp".to_owned()]);
    assert_eq!(orch.warm_tokens, 20);

    let exec = cfg.seats.get("qwen-exec").ok_or("missing qwen-exec seat")?;
    assert_eq!(exec.kv_tier, KvTier::Bf16);
    assert_eq!(
        exec.draft_dir.as_deref().map(|p| p.to_string_lossy()),
        Some(std::borrow::Cow::Borrowed("/models/qwen3-8b-dflash2"))
    );
    assert_eq!(exec.flags, Vec::<String>::new());
    Ok(())
}

#[test]
fn rejects_missing_required_fields() {
    let missing_port = r#"{
      "seats": {
        "s": {
          "model_dir": "/m",
          "alias": "s",
          "ctx": 1024,
          "kv_tier": "tq4",
          "idle_timeout": 60,
          "mem_gb": 2,
          "engine": "oxil"
        }
      }
    }"#;
    let err = FleetConfig::parse(missing_port).err();
    assert!(err.is_some());
    if let Some(e) = err {
        assert!(e.to_string().contains("port"), "unexpected error: {e}");
    }

    let missing_engine = r#"{
      "seats": {
        "s": {
          "model_dir": "/m",
          "alias": "s",
          "port": 9000,
          "ctx": 1024,
          "kv_tier": "tq4",
          "idle_timeout": 60,
          "mem_gb": 2
        }
      }
    }"#;
    assert!(FleetConfig::parse(missing_engine).is_err());

    let missing_seats = r#"{"ceiling_gb": 48}"#;
    assert!(FleetConfig::parse(missing_seats).is_err());
}

#[test]
fn rejects_unknown_fields() {
    let unknown_top = r#"{
      "extra": true,
      "seats": {}
    }"#;
    assert!(FleetConfig::parse(unknown_top).is_err());

    let unknown_seat = r#"{
      "seats": {
        "s": {
          "model_dir": "/m",
          "alias": "s",
          "port": 9000,
          "ctx": 1024,
          "kv_tier": "tq4",
          "idle_timeout": 60,
          "mem_gb": 2,
          "engine": "oxil",
          "status": "live"
        }
      }
    }"#;
    let err = FleetConfig::parse(unknown_seat).err();
    assert!(err.is_some());
    if let Some(e) = err {
        assert!(e.to_string().contains("status"), "unexpected error: {e}");
    }
}

#[test]
fn default_top_level_fields_and_queue_policy() -> Result<(), Box<dyn std::error::Error>> {
    let raw = r#"{
      "over_cap": "queue",
      "seats": {
        "s": {
          "model_dir": "/m",
          "alias": "s",
          "port": 9001,
          "ctx": 4096,
          "kv_tier": "tq4",
          "idle_timeout": 30,
          "mem_gb": 3,
          "engine": "oxil"
        }
      }
    }"#;
    let cfg = FleetConfig::parse(raw)?;
    assert_eq!(cfg.ceiling_gb, None);
    assert_eq!(cfg.reserve_gb, oxil_fleet::DEFAULT_RESERVE_GB);
    assert_eq!(cfg.over_cap, OverCapPolicy::Queue);
    assert_eq!(cfg.seats["s"].flags, Vec::<String>::new());
    assert_eq!(cfg.seats["s"].warm_tokens, 0);
    Ok(())
}

#[test]
fn rejects_invalid_values_and_duplicates() {
    let duplicate_port = r#"{
      "ceiling_gb": 48,
      "seats": {
        "a": {
          "model_dir": "/a", "alias": "a", "port": 9000, "ctx": 1024,
          "kv_tier": "tq4", "idle_timeout": 60, "mem_gb": 2, "engine": "oxil"
        },
        "b": {
          "model_dir": "/b", "alias": "b", "port": 9000, "ctx": 1024,
          "kv_tier": "tq4", "idle_timeout": 60, "mem_gb": 2, "engine": "oxil"
        }
      }
    }"#;
    assert!(FleetConfig::parse(duplicate_port).is_err());

    let bad_engine = FULL.replace("\"engine\": \"oxil\"", "\"engine\": \"llama-server\"");
    assert!(FleetConfig::parse(&bad_engine).is_err());

    let bad_tier = FULL.replace("\"kv_tier\": \"tq4\"", "\"kv_tier\": \"q8\"");
    assert!(FleetConfig::parse(&bad_tier).is_err());

    let over_ceiling = FULL.replace("\"mem_gb\": 15", "\"mem_gb\": 64");
    assert!(FleetConfig::parse(&over_ceiling).is_err());

    let bad_warmup = FULL.replace("\"warm_tokens\": 20", "\"warm_tokens\": 20000");
    assert!(FleetConfig::parse(&bad_warmup).is_err());

    let empty_seats = r#"{"seats": {}}"#;
    assert!(FleetConfig::parse(empty_seats).is_err());
}

#[test]
fn rejects_duplicate_seat_ids() {
    let duplicate = r#"{
      "ceiling_gb": 48,
      "seats": {
        "alpha": {
          "model_dir": "/a", "alias": "alpha", "port": 9000, "ctx": 1024,
          "kv_tier": "tq4", "idle_timeout": 0, "mem_gb": 2, "engine": "oxil"
        },
        "alpha": {
          "model_dir": "/b", "alias": "alpha-two", "port": 9001, "ctx": 1024,
          "kv_tier": "tq4", "idle_timeout": 0, "mem_gb": 2, "engine": "oxil"
        }
      }
    }"#;
    let err = FleetConfig::parse(duplicate).err();
    assert!(err.is_some());
    if let Some(e) = err {
        assert!(
            e.to_string().contains("duplicate seat id"),
            "unexpected error: {e}"
        );
    }
}

#[test]
fn rejects_pinned_sum_over_ceiling() {
    let pinned_over = r#"{
      "ceiling_gb": 20,
      "seats": {
        "a": {
          "model_dir": "/a", "alias": "a", "port": 9000, "ctx": 1024,
          "kv_tier": "tq4", "idle_timeout": 0, "mem_gb": 12, "engine": "oxil"
        },
        "b": {
          "model_dir": "/b", "alias": "b", "port": 9001, "ctx": 1024,
          "kv_tier": "tq4", "idle_timeout": 0, "mem_gb": 10, "engine": "oxil"
        }
      }
    }"#;
    let err = FleetConfig::parse(pinned_over).err();
    assert!(err.is_some());
    if let Some(e) = err {
        assert!(
            e.to_string().contains("pinned seats total"),
            "unexpected error: {e}"
        );
    }
}

#[test]
fn rejects_managed_ceiling_and_draft_flags() {
    let ceiling_flag = FULL.replace(
        "\"flags\": [\"--no-mtp\"]",
        "\"flags\": [\"--memory-ceiling-gib\", \"99\"]",
    );
    assert!(FleetConfig::parse(&ceiling_flag).is_err());
    let draft_flag = FULL.replace("\"flags\": [\"--no-mtp\"]", "\"flags\": [\"--no-dflash\"]");
    assert!(FleetConfig::parse(&draft_flag).is_err());

    let conflict_think = FULL.replace(
        "\"flags\": [\"--no-mtp\"]",
        "\"think\": false, \"flags\": [\"--default-reasoning\", \"high\"]",
    );
    assert!(FleetConfig::parse(&conflict_think).is_err());
}
