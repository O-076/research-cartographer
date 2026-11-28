# Security

This is a public repository. Read this before every `git push`.

## The most important rule

Never commit `.env`. It is gitignored and holds all real credentials. `.env.example` is the committed template and contains variable names only.

## Never allowed in this repo

| Category | Examples |
|----------|----------|
| Credentials and secrets | API keys, tokens, passwords, connection strings |
| Personal data | Names, emails, phone numbers, addresses, IDs |
| Customer or third-party data | Anything belonging to real users or organizations |
| Proprietary code or internal docs | Material owned by an employer, client or third party |

## Pre-commit checklist

```bash
# 1. Review exactly what is staged
git diff --cached

# 2. Look for secret-like strings in the staged diff
git diff --cached | grep -Ei "(key|secret|password|token|api_key)"

# 3. Confirm .env is not staged; unstage it if it is
git status --short | grep -E "\.env$"
git reset HEAD .env
```

## If a secret is committed

Deleting it in a new commit is not enough, because history keeps it.

1. Rotate the exposed credential immediately (regenerate the key, change the password).
2. Remove it from history, for example with `git filter-repo --path .env --invert-paths`, then force-push after coordinating with every collaborator.

## Handling credentials in code

Read values from the environment; never hardcode them, not even in comments.

```python
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("AZURE_OPENAI_KEY")
```

```bash
# .env (gitignored)
AZURE_OPENAI_KEY=your-real-key-here

# .env.example (committed)
AZURE_OPENAI_KEY=
```

## GitHub push protection

GitHub scans pushes for known token formats and blocks a push that contains one. If that happens, do not bypass it: remove the secret, move the value to `.env`, commit the fix and push again.

## Safe to commit

- Source code with no hardcoded values
- `.env.example` with empty or placeholder values
- Configuration that references environment variables
- Documentation without real values
- Test fixtures with synthetic data

## Reporting a vulnerability

Report security issues privately through [GitHub Security Advisories](https://github.com/O-076/research-cartographer/security/advisories/new). Do not open a public issue.

## Account hygiene

- Enable two-factor authentication on your GitHub account.
- Use personal access tokens or SSH keys for git operations, and revoke tokens you no longer need.
- Store recovery codes offline.
