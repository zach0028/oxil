//! Command dispatch and update-notice eligibility for `oxil`.

use crate::args::Commands;
use crate::args_actions::{CacheAction, ConfigAction, ModelsAction};
use crate::ask::AskOpts;
use crate::bench_helpers::BenchRunOpts;
use crate::merge::MergeOpts;
use crate::quantize::QuantizeOpts;
use crate::server::ServerConfig;
use crate::{
    agents, ask, bench, bench_long, cache, doctor, fleet, merge, models, notch, profiles, quantize,
    server, stats, upgrade, user_config, voice, watch,
};

pub(crate) fn is_update_notice_eligible(command: &Commands) -> bool {
    match command {
        Commands::Start { .. } | Commands::Restart { .. } | Commands::Doctor => true,
        Commands::Bench { dry_run, .. } | Commands::Setup { dry_run, .. } => !*dry_run,
        Commands::Models { action } => {
            !matches!(action, Some(ModelsAction::Pull { dry_run: true, .. }))
        }
        Commands::Status { watch, once, .. } => !*watch && !*once,
        // `launch list` and `launch editor` return to `main()` without calling `exec()`;
        // all other `launch` tools and `code` replace the process image via `exec()`, so
        // spawning a child would leak a `<defunct>` zombie into the launched agent.
        Commands::Launch {
            dry_run: false,
            tool,
            ..
        } => tool.eq_ignore_ascii_case("list") || tool.eq_ignore_ascii_case("editor"),
        Commands::Launch { dry_run: true, .. }
        | Commands::Code { .. }
        | Commands::Vibe { .. }
        | Commands::Pi { .. }
        | Commands::Omp { .. }
        | Commands::Stop
        | Commands::Logs
        | Commands::Notch { .. }
        | Commands::Voice { .. }
        | Commands::Stats { .. }
        | Commands::Serve { .. }
        | Commands::Fleet { .. }
        | Commands::Cache { .. }
        | Commands::Ask { .. }
        | Commands::Disconnect { .. }
        | Commands::Config { .. }
        | Commands::Quantize { .. }
        | Commands::Merge { .. }
        | Commands::Upgrade { .. } => false,
    }
}

pub(crate) fn dispatch(cfg: &ServerConfig, command: Commands) -> Result<(), String> {
    match command {
        Commands::Start { extra } => server::cmd_start(cfg, &extra, false),
        Commands::Stop => {
            server::cmd_stop(cfg);
            Ok(())
        }
        Commands::Restart { extra } => {
            server::cmd_stop(cfg);
            server::cmd_start(cfg, &extra, false)
        }
        Commands::Status {
            watch: true,
            interval,
            once,
        } => watch::cmd_watch(cfg, interval, once),
        Commands::Status {
            once: true,
            interval,
            ..
        } => watch::cmd_watch(cfg, interval, true),
        Commands::Status { .. } => server::cmd_status(cfg),
        Commands::Logs => server::cmd_logs(cfg),
        Commands::Notch {
            action,
            active_only,
            demo,
            screen,
            voice,
        } => match action.as_deref().unwrap_or("start") {
            "start" => notch::cmd_start(cfg, active_only, demo, screen.as_deref(), voice),
            "stop" => {
                notch::cmd_stop();
                Ok(())
            }
            "status" => {
                notch::cmd_status(cfg);
                Ok(())
            }
            other => Err(format!(
                "unknown `oxil notch` action '{other}' (expected start, stop, or status)"
            )),
        },
        Commands::Voice { action } => voice::dispatch(cfg, action),
        Commands::Stats { limit } => stats::cmd_stats(cfg, limit),
        Commands::Serve { extra } => server::cmd_serve(cfg, &extra),
        Commands::Fleet { config, dry_run } => fleet::cmd_fleet(&config, dry_run, &cfg.host),
        Commands::Doctor => doctor::cmd_doctor(cfg),
        Commands::Setup {
            choice,
            pull,
            dry_run,
        } => profiles::cmd_setup(cfg, choice, pull, dry_run),
        Commands::Models { action } => match action.unwrap_or(ModelsAction::List) {
            ModelsAction::List => {
                models::cmd_list(cfg);
                Ok(())
            }
            ModelsAction::Use { model, no_restart } => models::cmd_use(cfg, &model, no_restart),
            ModelsAction::Pull {
                target,
                file,
                dir,
                dry_run,
                no_use,
                no_dflash,
                no_vision,
                no_audio,
            } => {
                let effective = match file {
                    Some(f) if !f.trim().is_empty() => format!("{}:{}", target.trim(), f.trim()),
                    _ => target,
                };
                models::cmd_pull(
                    &effective,
                    models::PullOpts {
                        dir: dir.as_deref(),
                        dry_run,
                        no_use,
                        no_dflash: no_dflash || cfg.no_dflash,
                        no_vision,
                        no_audio,
                    },
                )
            }
        },
        Commands::Cache { action } => match action.unwrap_or(CacheAction::Status) {
            CacheAction::Status => {
                cache::cmd_status(cfg);
                Ok(())
            }
            CacheAction::Clear { restart } => cache::cmd_clear(cfg, restart),
        },
        Commands::Ask {
            images,
            videos,
            audios,
            system,
            reasoning,
            temperature,
            max_tokens,
            raw,
            prompt,
        } => ask::cmd_ask(
            cfg,
            &AskOpts {
                prompt,
                images,
                videos,
                audios,
                system,
                reasoning,
                temperature,
                max_tokens,
                raw,
            },
        ),
        Commands::Bench {
            quick,
            long,
            context,
            eval,
            no_eval,
            share,
            dry_run,
            yes,
            with_diag,
            no_diag,
            leaderboard_url,
            markdown,
            out_json,
        } => {
            if quick && (long || context.is_some()) {
                return Err(
                    "cannot combine `--quick` with `--long` or `--context`; pick one benchmark mode"
                        .to_owned(),
                );
            }
            if dry_run && !share {
                return Err("`--dry-run` is only valid with `--share`".to_owned());
            }
            if (with_diag || no_diag) && !share {
                return Err("`--with-diag` / `--no-diag` are only valid with `--share`".to_owned());
            }
            if no_eval && !share {
                return Err("`--no-eval` is only valid with `--share`".to_owned());
            }
            let effective_eval = eval || (share && !no_eval);
            if share && !eval && !no_eval {
                eprintln!(
                    "Note: `--share` enables `--eval` automatically for leaderboard quality verification (pass `--no-eval` to skip)."
                );
            }
            let opts = BenchRunOpts {
                markdown,
                out_json: out_json.as_deref(),
                eval: effective_eval,
                share,
                dry_run,
                yes,
                with_diag,
                no_diag,
                leaderboard_url: leaderboard_url.as_deref(),
            };
            if long || context.is_some() {
                bench_long::cmd_bench_long(cfg, context.as_deref(), &opts)
            } else {
                bench::cmd_bench(cfg, quick, &opts)
            }
        }
        Commands::Quantize {
            input,
            output,
            preset,
            code,
            effort,
            cpu,
            cal_dir,
            dry_run,
            no_model_card,
        } => quantize::cmd_quantize(&QuantizeOpts {
            input,
            output,
            preset,
            code,
            effort,
            cpu,
            cal_dir,
            dry_run,
            no_model_card,
        }),
        Commands::Merge {
            base,
            adapter,
            output,
            scale,
            dry_run,
        } => merge::cmd_merge(&MergeOpts {
            base,
            adapter,
            output,
            scale,
            dry_run,
        }),
        Commands::Launch {
            dry_run,
            tool,
            rest,
        } => agents::cmd_launch(cfg, &tool, &rest, dry_run),
        Commands::Code { dry_run, rest } => agents::cmd_launch(cfg, "opencode", &rest, dry_run),
        Commands::Vibe { dry_run, rest } => agents::cmd_launch(cfg, "vibe", &rest, dry_run),
        Commands::Pi { dry_run, rest } => agents::cmd_launch(cfg, "pi", &rest, dry_run),
        Commands::Omp { dry_run, rest } => agents::cmd_launch(cfg, "omp", &rest, dry_run),
        Commands::Disconnect { tool } => agents::cmd_disconnect(&tool),
        Commands::Config { action } => match action.unwrap_or(ConfigAction::Show) {
            ConfigAction::Show => {
                user_config::cmd_show(cfg);
                Ok(())
            }
            ConfigAction::Set { key, value } => user_config::cmd_set(&key, &value),
            ConfigAction::Unset { key } => user_config::cmd_unset(&key),
            ConfigAction::Reset => user_config::cmd_reset(),
            ConfigAction::Path => {
                println!("{}", user_config::config_path().display());
                Ok(())
            }
        },
        Commands::Upgrade {
            check,
            no_restart,
            refresh_cache,
        } => upgrade::cmd_upgrade(cfg, check, no_restart, refresh_cache),
    }
}
