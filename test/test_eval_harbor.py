"""Harbor 评测工具：环境解析、命令生成、结果与遥测汇总。"""

import json
import subprocess

from eval.harbor import preflight, run_eval, summarize


class TestPreflight:
    def test_load_env_file(self, tmp_path):
        path = tmp_path / "env"
        path.write_text(
            "# comment\nexport MIND_MODEL='model-a'\nOPENAI_API_KEY=\"secret\"\n",
            encoding="utf-8",
        )
        assert preflight.load_env_file(path) == {
            "MIND_MODEL": "model-a",
            "OPENAI_API_KEY": "secret",
        }

    def test_build_mounts_only_shares_download_cache(self, tmp_path):
        mounts = preflight.build_mounts(tmp_path / "cache")
        assert mounts == [
            {
                "type": "bind",
                "source": str((tmp_path / "cache").resolve()),
                "target": "/opt/mindagent-cache",
            }
        ]

    def test_preflight_without_network_or_real_docker(self, tmp_path):
        env_file = tmp_path / "env"
        env_file.write_text(
            "MIND_PROVIDER=openai\nMIND_MODEL=model-a\n"
            "OPENAI_BASE_URL=https://api.test.invalid/v1\nOPENAI_API_KEY=key\n",
            encoding="utf-8",
        )

        def docker_ok(*args, **kwargs):
            return subprocess.CompletedProcess(args[0], 0, stdout="27.0\n", stderr="")

        report = preflight.run_preflight(
            env_file=env_file,
            cache_dir=tmp_path / "cache",
            probe_network=False,
            command_runner=docker_ok,
        )
        assert report.ok
        assert {check.name for check in report.checks} == {
            "env_file",
            "provider_variables",
            "docker",
            "cache",
        }
        assert "key" not in preflight.render_report(report)

    def test_missing_provider_key_fails(self, tmp_path):
        env_file = tmp_path / "env"
        env_file.write_text("MIND_MODEL=model-a\n", encoding="utf-8")

        def docker_ok(*args, **kwargs):
            return subprocess.CompletedProcess(args[0], 0, stdout="27.0\n", stderr="")

        report = preflight.run_preflight(
            env_file=env_file,
            cache_dir=tmp_path / "cache",
            probe_network=False,
            command_runner=docker_ok,
        )
        assert not report.ok
        check = next(c for c in report.checks if c.name == "provider_variables")
        assert "OPENAI_API_KEY" in check.message

    def test_model_ids_accepts_openai_shape(self):
        assert preflight._model_ids({"data": [{"id": "a"}, {"name": "b"}, "c"]}) == {
            "a",
            "b",
            "c",
        }


class TestRunEval:
    def test_fixed_sets_are_unique_and_cover_expected_repositories(self):
        terminal = run_eval.read_task_file(run_eval.BENCHMARKS["terminal-bench"].tasks_file)
        swe = run_eval.read_task_file(run_eval.BENCHMARKS["swe-bench-verified"].tasks_file)
        assert len(terminal) == len(set(terminal)) == 6
        assert len(swe) == len(set(swe)) == 12
        assert len({task.split("__", 1)[0] for task in swe}) == 12

    def test_build_fixed_set_command(self, tmp_path):
        tasks = run_eval.read_task_file(run_eval.BENCHMARKS["terminal-bench"].tasks_file)
        command = run_eval.build_harbor_command(
            harbor_executable="harbor",
            benchmark="terminal-bench",
            env_file=tmp_path / "env",
            output_dir=tmp_path / "out",
            cache_dir=tmp_path / "cache",
            provider="openai",
            model="model-a",
            max_turns=100,
            turn_timeout=3300.0,
            token_budget=0,
            n_concurrent=1,
            n_attempts=3,
            agent_timeout_multiplier=4.0,
            tasks=tasks,
        )
        assert command[:3] == ["harbor", "run", "--dataset"]
        assert "terminal-bench@2.0" in command
        assert command.count("--include-task-name") == 6
        assert command[command.index("--n-attempts") + 1] == "3"
        assert command[command.index("--agent") + 1] == run_eval.AGENT_IMPORT_PATH
        assert "MIND_MODEL=model-a" in command
        assert "OPENAI_API_KEY=${OPENAI_API_KEY}" in command

    def test_swe_task_names_get_dataset_prefix(self, tmp_path):
        command = run_eval.build_harbor_command(
            harbor_executable="harbor",
            benchmark="swe-bench-verified",
            env_file=tmp_path / "env",
            output_dir=tmp_path / "out",
            cache_dir=tmp_path / "cache",
            provider="openai",
            model="model-a",
            max_turns=100,
            turn_timeout=3300.0,
            token_budget=0,
            n_concurrent=1,
            n_attempts=1,
            agent_timeout_multiplier=4.0,
            tasks=("psf__requests-1142", "swe-bench/django__django-10097"),
        )
        assert command.count("--include-task-name") == 2
        assert "swe-bench/psf__requests-1142" in command
        assert command.count("swe-bench/django__django-10097") == 1

    def test_passthrough_skips_unset_variables(self, tmp_path):
        command = run_eval.build_harbor_command(
            harbor_executable="harbor",
            benchmark="terminal-bench",
            env_file=tmp_path / "env",
            output_dir=tmp_path / "out",
            cache_dir=tmp_path / "cache",
            provider="openai",
            model="model-a",
            max_turns=100,
            turn_timeout=3300.0,
            token_budget=0,
            n_concurrent=1,
            n_attempts=1,
            agent_timeout_multiplier=4.0,
            tasks=(),
            passthrough=("MIND_MODEL", "OPENAI_API_KEY"),
        )
        assert "MIND_MODEL=model-a" in command
        assert "OPENAI_API_KEY=${OPENAI_API_KEY}" in command
        assert not any("ANTHROPIC" in part or "MIND_CONTEXT_WINDOW" in part for part in command)

    def test_full_swe_command_has_no_task_filter(self, tmp_path):
        command = run_eval.build_harbor_command(
            harbor_executable="harbor",
            benchmark="swe-bench-verified",
            env_file=tmp_path / "env",
            output_dir=tmp_path / "out",
            cache_dir=tmp_path / "cache",
            provider="openai",
            model="model-a",
            max_turns=100,
            turn_timeout=3300.0,
            token_budget=0,
            n_concurrent=4,
            n_attempts=1,
            agent_timeout_multiplier=4.0,
            tasks=(),
        )
        assert "swe-bench/swe-bench-verified" in command
        assert "--include-task-name" not in command


class TestSummarize:
    def test_summary_separates_reward_and_infrastructure_failures(self, tmp_path):
        _write_trial(tmp_path, "passed", reward=1, tokens=(10, 5, 3, 4))
        _write_trial(tmp_path, "failed", reward=0, tokens=(20, 8, 6, 2))
        _write_trial(tmp_path, "infra", reward=None, environment_ok=False)

        summary = summarize.summarize_run(tmp_path)
        assert summary.total_trials == 3
        assert summary.environment_successes == 2
        assert summary.agent_setup_successes == 2
        assert summary.explicit_reward_count == 2
        assert summary.reward_passes == 1
        assert summary.reward_only_pass_rate == 0.5
        assert summary.end_to_end_pass_rate == 1 / 3
        assert summary.failure_categories == {
            "passed": 1,
            "reward_zero": 1,
            "environment_setup": 1,
        }
        assert summary.telemetry["trials_with_telemetry"] == 2
        assert summary.telemetry["average_turns"] == 3
        assert summary.telemetry["total_input_tokens"] == 30
        assert summary.telemetry["total_output_tokens"] == 13
        assert summary.telemetry["total_cache_read_tokens"] == 9
        assert summary.telemetry["model_counts"] == {"model-a": 2}

    def test_compare_runs_reports_percentage_point_deltas(self, tmp_path):
        baseline_dir = tmp_path / "baseline"
        candidate_dir = tmp_path / "candidate"
        _write_trial(baseline_dir, "failed", reward=0)
        _write_trial(candidate_dir, "passed", reward=1)
        baseline = summarize.summarize_run(baseline_dir)
        candidate = summarize.summarize_run(candidate_dir)
        deltas = summarize.compare_runs(baseline, candidate)
        assert deltas["reward_only_pass_rate_delta"] == 1
        assert "+100.00 个百分点" in summarize.render_comparison(baseline, candidate)

    def test_empty_run_has_zero_rates(self, tmp_path):
        summary = summarize.summarize_run(tmp_path)
        assert summary.total_trials == 0
        assert summary.end_to_end_pass_rate == 0
        assert summary.telemetry is None


def _write_trial(
    root,
    name,
    *,
    reward,
    environment_ok=True,
    tokens=None,
):
    trial = root / name
    trial.mkdir(parents=True)
    result = {
        "environment_setup": {"finished_at": "2026-01-01T00:00:00"} if environment_ok else {},
        "agent_setup": {"finished_at": "2026-01-01T00:01:00"} if environment_ok else None,
        "agent_execution": {"finished_at": "2026-01-01T00:02:00"} if environment_ok else None,
        "verifier": {"finished_at": "2026-01-01T00:03:00"} if reward is not None else None,
        "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
        "exception_info": None,
    }
    (trial / "result.json").write_text(json.dumps(result), encoding="utf-8")
    if tokens is not None:
        total_in, total_out, cache_read, turns = tokens
        agent_dir = trial / "agent"
        agent_dir.mkdir()
        events = [
            {"type": "meta", "model": "model-a"},
            {"type": "state", "turns": 0, "total_in": 0},
            {
                "type": "state",
                "turns": turns,
                "total_in": total_in,
                "total_out": total_out,
                "total_cache_read": cache_read,
            },
        ]
        (agent_dir / "mindagent-session.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events),
            encoding="utf-8",
        )
