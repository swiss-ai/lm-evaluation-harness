# AGENTS.md

`swiss-ai/lm-evaluation-harness`: fork of EleutherAI's
[lm-evaluation-harness](README.md) with custom tasks, API/reasoning support,
and Swiss-AI extensions. Keep fork-specific changes minimal and clean to ease
upstream merges.

## Rules

- **Lint and unit tests before proposing a change:** run `ruff check` and
  `ruff format --check` (or `pre-commit` on changed files, which also checks
  `codespell` and `pymarkdown`) and relevant `pytest` suites. Note that locally
  `pytest tests/test_tasks.py` defaults to `arc_easy` only unless
  `API=true` is set (for `lm_eval/api/` changes) or changed task paths are
  listed in `.github/outputs/tasks_all_changed_and_modified_files.txt`.
- **Task conventions:** follow [docs/new_task_guide.md](docs/new_task_guide.md)
  and [docs/interface.md](docs/interface.md). Regenerate
  `lm_eval/tasks/_task_index.json` with `python scripts/build_task_index.py`
  when adding or renaming bundled tasks. Declare `repeat_support:` (and
  `repeat_filter:` when using a multi-sample filter) in task YAML when a task
  will be used with repeat scoring (`--repeats` with `--repeat_scoring`, see
  [docs/repeated_sampling.md](docs/repeated_sampling.md)), and declare any new
  task dependencies under `[project.optional-dependencies]` in `pyproject.toml`.
- **Target the `swiss-ai` fork for PRs:** push branches and open PRs against
  `swiss-ai/lm-evaluation-harness` (not EleutherAI upstream; verify
  `git remote -v` before pushing, as `origin` may point to EleutherAI).
- **No secrets:** never commit or log API keys, tokens, or credentials.

### E2E smoke run for benchmark/task changes

Whenever implementing a new benchmark/task or changing a task implementation
(YAML, filters, prompts, or metrics under `lm_eval/tasks/`), verify it end to
end before opening or finalizing a PR:

1. Run `lm-eval validate --tasks <task>` to confirm the task is discovered and
   registered (after running `python scripts/build_task_index.py` for new
   bundled tasks).
2. Run an offline smoke test with
   `lm-eval run --model dummy --tasks <task> --limit 5` to verify YAML loading,
   dataset access, prompt rendering, filters, and metric plumbing without a
   model.
3. Run a small-`--limit` end-to-end smoke run against a real OpenAI-compatible
   endpoint (`--model local-chat-completions --apply_chat_template` or
   `--model local-completions` with `--model_args model=...,base_url=...`,
   `--output_path <dir>`, and `--log_samples`, or via `evals-post-train` with
   `--harness-branch <branch>`) to verify real responses parse and score
   cleanly. If an endpoint is unavailable in the current environment, state
   that explicitly instead of skipping silently.
