# Archive

This directory contains dead code retained for reference only.  
**Nothing here is imported at runtime.**

| Subdirectory | Contents |
|---|---|
| `fix_scripts/` | One-time AST/string fix scripts run during development |
| `diagnostics/` | Debugging and diagnostic sessions |
| `legacy_api/` | Phase 1-only FastAPI app (`main.py`) — superseded by `enterprise_api.py` |
| `demos/` | Demo and example scripts that were incorrectly placed in `backend/` |
| `backups/` | Manual file backups superseded by git history |

> To recover any file: `git log --follow -- archive/path/to/file.py`
