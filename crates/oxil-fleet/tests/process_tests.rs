//! Server argument construction tests for the fleet supervisor.

use oxil_fleet::{FleetConfig, build_server_args};

const SEATS: &str = r#"{
  "seats": {
    "exec": {
      "model_dir": "/models/qwen3-8b",
      "alias": "exec",
      "port": 8910,
      "ctx": 16384,
      "kv_tier": "tq4",
      "idle_timeout": 1800,
      "mem_gb": 9,
      "draft_dir": "/models/qwen3-8b-dflash2",
      "engine": "oxil",
      "flags": ["--no-mtp", "--vision", "off"],
      "warm_tokens": 60
    }
  }
}"#;

#[test]
fn builds_managed_flags_and_appends_seat_flags() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = FleetConfig::parse(SEATS)?;
    let seat = cfg.seats.get("exec").ok_or("missing exec seat")?;
    let args = build_server_args(seat, 24000);
    let expected = vec![
        "--model-dir",
        "/models/qwen3-8b",
        "--host",
        "127.0.0.1",
        "--port",
        "24000",
        "--kv-quant",
        "tq4",
        "--memory-ceiling-gib",
        "9",
        "--dflash-dir",
        "/models/qwen3-8b-dflash2",
        "--no-mtp",
        "--vision",
        "off",
    ];
    assert_eq!(args, expected);
    Ok(())
}

#[test]
fn disables_draft_auto_discovery_without_a_drafter() -> Result<(), Box<dyn std::error::Error>> {
    let raw = SEATS
        .replace("\"draft_dir\": \"/models/qwen3-8b-dflash2\",", "")
        .replace("\"flags\": [\"--no-mtp\", \"--vision\", \"off\"],", "");
    let cfg = FleetConfig::parse(&raw)?;
    let seat = cfg.seats.get("exec").ok_or("missing exec seat")?;
    let args = build_server_args(seat, 24001);
    assert!(!args.iter().any(|a| a == "--dflash-dir"));
    assert!(args.iter().any(|a| a == "--no-dflash"));
    assert!(args.windows(2).any(|w| w == ["--port", "24001"]));
    assert!(args.windows(2).any(|w| w == ["--memory-ceiling-gib", "9"]));
    Ok(())
}

#[test]
fn maps_seat_think_toggle_to_default_reasoning_flag() -> Result<(), Box<dyn std::error::Error>> {
    let off_raw = SEATS.replace(
        "\"warm_tokens\": 60",
        "\"think\": false, \"warm_tokens\": 60",
    );
    let off_cfg = FleetConfig::parse(&off_raw)?;
    let off_args = build_server_args(off_cfg.seats.get("exec").ok_or("missing exec")?, 24002);
    assert!(
        off_args
            .windows(2)
            .any(|w| w == ["--default-reasoning", "off"])
    );

    let on_raw = SEATS.replace(
        "\"warm_tokens\": 60",
        "\"think\": true, \"warm_tokens\": 60",
    );
    let on_cfg = FleetConfig::parse(&on_raw)?;
    let on_args = build_server_args(on_cfg.seats.get("exec").ok_or("missing exec")?, 24003);
    assert!(
        on_args
            .windows(2)
            .any(|w| w == ["--default-reasoning", "high"])
    );
    Ok(())
}
