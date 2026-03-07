# Contributing to AISecOps

Thank you for your interest in contributing to AISecOps!  
This guide covers everything you need to get started.

---

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Development Setup](#development-setup)
- [Branch Workflow](#branch-workflow)
- [Making Changes](#making-changes)
- [Pull Request Rules](#pull-request-rules)
- [Reporting Issues](#reporting-issues)
- [Security Vulnerabilities](#security-vulnerabilities)

---

## Code of Conduct

Be respectful, constructive, and inclusive. We expect all contributors to
follow the [Contributor Covenant](https://www.contributor-covenant.org/)
standard. Harassment or discriminatory behaviour will not be tolerated.

---

## Development Setup

### 1. Fork and clone

```bash
git clone https://github.com/YOUR_USERNAME/aisecops.git
cd aisecops
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # Linux/macOS
# or: .venv\Scripts\activate   # Windows
```

### 3. Install all dependencies (including dev extras)

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download ML models

```bash
python scripts/download_models.py
```

### 5. Configure environment

```bash
cp .env.example .env
# Edit .env — at minimum set HF_TOKEN and OLLAMA_BASE_URL
```

### 6. Start the backend

```bash
uvicorn backend.enterprise_api:app --host 0.0.0.0 --port 8000 --reload
```

### 7. Start the frontend (in a second terminal)

```bash
cd dashboard
npm install
npm run dev
```

---

## Branch Workflow

| Branch | Purpose |
|---|---|
| `master` | Stable, released code |
| `public-release` | Current public release candidate |
| `feature/<name>` | New features |
| `fix/<name>` | Bug fixes |
| `docs/<name>` | Documentation improvements |

**Always branch from `master`** unless a maintainer tells you otherwise.

```bash
git checkout master
git pull origin master
git checkout -b feature/my-new-feature
```

---

## Making Changes

### Code style

- Python: follow [PEP 8](https://peps.python.org/pep-0008/). A `.ruff.toml`
  is provided — run `ruff check .` before committing.
- TypeScript/React: follow the project's existing ESLint config.
- Commit messages: use the
  [Conventional Commits](https://www.conventionalcommits.org/) format:
  - `feat:` new feature
  - `fix:` bug fix
  - `docs:` documentation
  - `refactor:` code refactoring
  - `test:` adding or updating tests
  - `chore:` maintenance tasks

### Tests

All pull requests must include tests for new functionality.

```bash
# Run the full test suite
pytest tests/ -v

# Run a specific test file
pytest tests/test_pipeline.py -v

# With coverage
pytest tests/ --cov=backend --cov-report=term-missing
```

### Security

- Never commit secrets, API keys, or credentials.
- Never commit large model binary files (`.pt`, `.pkl`, `.bin` etc.) — they are
  excluded via `.gitignore`. Use `scripts/download_models.py` instead.
- Run `git status` and review changes carefully before committing.

---

## Pull Request Rules

1. **One concern per PR** — keep PRs focused and small.
2. **Tests must pass** — all CI checks must be green before merge.
3. **Describe your changes** — fill in the PR template with:
   - What the PR does
   - How to test it
   - Any breaking changes
4. **No force-pushing** to shared branches after a PR is open.
5. **Maintainer review required** — at least one approval is needed before merge.

### PR title format

Follow Conventional Commits:  
`feat(gateway): add retry logic for upstream timeout`

---

## Reporting Issues

Use [GitHub Issues](https://github.com/your-org/aisecops/issues) to report bugs
or request features.

**Bug reports should include:**
- Steps to reproduce
- Expected vs actual behaviour
- Python version and OS
- Relevant log output

---

## Security Vulnerabilities

**Do not open a public GitHub issue for security vulnerabilities.**

Please report security issues privately by emailing the maintainers directly
(see the GitHub repository's Security tab for the disclosure policy).

We will respond within 72 hours and coordinate a fix before any public disclosure.

---

Thank you for helping make AISecOps better!
