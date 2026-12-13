## Summary
Briefly describe what this PR changes and why.

## Checklist
- [ ] Tests pass locally (`pytest tests -v`)
- [ ] Both `"zh"` and `"en"` keys in `src/gpudoc/i18n.py` match (`test_i18n.py`)
- [ ] Core commands (`scan`, `can`, `mcp`) remain free of top-level `torch` imports
