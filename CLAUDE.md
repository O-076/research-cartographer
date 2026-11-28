@AGENTS.md

## Claude Code notes

- Plan before any edit that touches more than one file, and state the plan before executing.
- Before committing, run `ruff check src` and `pytest` (collects `tests/` only; no network).
- Keep final reports under 25 lines.
- Read line ranges with offset and limit instead of whole files; `graph.js` and `graph_manager.py` are large.
- Never read `.env` or any `.env.*` file except `.env.example`. Deny rules in `.claude/settings.json` enforce part of this.
- Refer to large docs by path in backticks (for example `docs/ARCHITECTURE.md`), not as @imports, so they load only when needed.
- Local-only files go in `scratch/` or `CLAUDE.local.md`, both gitignored.
