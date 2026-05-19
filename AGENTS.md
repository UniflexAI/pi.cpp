# AGENTS.md

## Code Style

Zhenfei prefers code that is direct, minimal, and fail-fast.

- Keep the CLI surface small. Do not expose knobs unless they are expected to be used by humans.
- Prefer convention over configuration. Hardcode fixed contracts instead of adding config keys for things that should not vary.
- Hardcode model-specific constants and dataset keys when they are fixed by the model contract.
- Delete compatibility shims, aliases, wrappers, and helper functions that do not carry real behavior.
- Prefer straightforward control flow over generic dispatch layers or framework-like abstractions.
- Keep data close to its source. Preserve runtime metadata directly instead of copying selected fields into parallel summary structures unless there is a clear reason.
- Crash early when invariants are violated. Do not add protective fallback behavior that hides bugs.
- Remove unused code, unused arguments, unused paths, and one-line wrappers.
- Make refactors clean and local: each module should have an obvious purpose, and command files should contain the command implementation rather than a pile of shared indirection.

## Git and Pull Requests

- Follow Conventional Commits 1.0.0: https://www.conventionalcommits.org/en/v1.0.0/.
- Commit messages must include a scope: `type(scope): description`.
- Use the PR title as the expected squash-merge commit message, for example `refactor(pi05): simplify latency path`.
