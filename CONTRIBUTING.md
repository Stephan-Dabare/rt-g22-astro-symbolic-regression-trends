# Contributing Guidelines

Every team member must follow these rules. They keep `main` stable and the history clean.

## 1. Branches

| Branch | Purpose |
| --- | --- |
| `main` | Stable code only. Never push to it directly. |
| `develop` | Integration branch. All feature work merges here first. |
| feature branches | Your day-to-day work. Always created from `develop`. |

### Rules

- **Never push directly to `main`.** The pre-push hook blocks it (see [Setup](#4-one-time-setup)).
- **Always branch from `develop`.** Never branch from `main`.
- **Keep `main` stable.** Only tested, reviewed code reaches `main`.

### Start new work

```sh
git checkout develop
git pull origin develop
git checkout -b feat/short-description
```

## 2. Naming conventions

### Branch names

Format: `<type>/<short-description>`. Use lowercase words joined by hyphens.

| Type | Use for | Example |
| --- | --- | --- |
| `feat/` | New features | `feat/pysr-baseline-model` |
| `enhc/` | Improvements to existing features | `enhc/faster-data-loader` |
| `fix/` | Bug fixes | `fix/nan-in-flux-column` |

### Commit messages

Format: `<type>: <what changed>`. Use the same types as branches. Write in the present tense and keep it short.

```text
feat: add PySR baseline for luminosity trend
enhc: cache preprocessed catalogue to disk
fix: drop rows with missing redshift values
```

- One logical change per commit.
- No vague messages like `update`, `changes` or `wip`.

## 3. Pull request flow

```text
feature branch ──PR──▶ develop ──PR──▶ main
```

1. Push your feature branch: `git push -u origin feat/short-description`.
2. Open a pull request **into `develop`**. Never open one from a feature branch into `main`.
3. Add a short description of what changed and why.
4. Wait for at least one teammate to approve. Then merge into `develop`.
5. After approval, open a pull request **from `develop` into `main`** when `develop` is stable.
6. Delete your feature branch after it is merged.

## 4. One-time setup

Run these once after cloning the repo.

### Install the pre-push hook

This hook stops pushes to `main` from your machine. Git does not sync local hooks, so each member must set it up.

```sh
git config core.hooksPath .githooks
```

Check that it is installed:

```sh
git config core.hooksPath   # should print .githooks
```

### Set up Python with uv

This project uses [uv](https://docs.astral.sh/uv/) to manage Python and packages. `pyproject.toml` lists the dependencies. `uv.lock` pins their exact versions, so everyone gets the same environment. `.python-version` pins Python 3.13.

Install uv once:

```sh
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create the environment. This installs Python 3.13 if needed and creates `.venv/`:

```sh
uv sync
```

## 5. Working with uv

| Task | Command |
| --- | --- |
| Install / update env after pulling | `uv sync` |
| Add a package | `uv add numpy` |
| Add a dev-only package | `uv add --dev pytest` |
| Remove a package | `uv remove numpy` |
| Run a script | `uv run python path/to/script.py` |
| Run a tool | `uv run pytest` |

### Rules

- **Never use `pip install`.** It changes your `.venv` but not `pyproject.toml`, so teammates miss the package. Always use `uv add`.
- **Commit `pyproject.toml` and `uv.lock` together** whenever you add or remove a package.
- **Never commit `.venv/`.** It is in `.gitignore`.
- **Run `uv sync` after every `git pull`** that changes `uv.lock`.
- **Lock file conflicts:** do not edit `uv.lock` by hand. Accept either side, then run `uv lock` to rebuild it.
- To use the env in VS Code or Jupyter, select the interpreter at `.venv`.

## 6. AI tools: do not add Claude as a contributor

Claude Code adds a `Co-Authored-By: Claude` line to commits and a "Generated with Claude Code" line to pull requests by default. Do not let it into this repo. Every commit and PR must list only team members as authors.

Turn it off in your Claude Code user settings. Open (or create) the file:

- Windows: `%USERPROFILE%\.claude\settings.json`
- macOS / Linux: `~/.claude/settings.json`

Add this:

```json
{
  "attribution": {
    "commit": "",
    "pr": ""
  },
  "includeCoAuthoredBy": false
}
```

- `attribution` with empty strings removes the Claude lines from commits and PRs.
- `includeCoAuthoredBy: false` does the same on older Claude Code versions. Keeping both is safe.

If the file already has content, merge these keys into the existing JSON object. Do not paste a second `{ }` block.

**Before you push**, check your commits:

```sh
git log -5 --format="%an <%ae>%n%b"
```

If you see a `Co-Authored-By: Claude` line, remove it with `git commit --amend` (last commit only) before you push.
