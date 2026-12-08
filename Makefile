.PHONY: setup my-issues board brief check-docs check-python check-web demo

PYTHON ?= python

setup:
	git config core.hooksPath .githooks
	chmod +x .githooks/commit-msg scripts/workflow.mjs
	@echo "✓ Local commit-msg hook and workflow CLI enabled."

demo:
	$(PYTHON) scripts/run_demo.py $(DEMO_ARGS)

my-issues:
	node scripts/workflow.mjs my-issues

board:
	node scripts/workflow.mjs board

brief:
	@if [ -z "$(ISSUE)" ]; then echo "Usage: make brief ISSUE=<number>"; exit 1; fi
	node scripts/workflow.mjs brief "$(ISSUE)"

check-docs:
	python3 -c "import json; json.load(open('.github/labels.json'))"
	bash -n .githooks/commit-msg
	@find scripts -name '*.sh' -exec bash -n {} +
	node --check scripts/workflow.mjs
	@echo "✓ Docs & workflow scripts check passed."

check-python:
	@if command -v ruff >/dev/null 2>&1; then ruff check .; else echo "ruff not installed; skip or run pip install ruff"; exit 1; fi
	@if [ -d tests ] && [ -n "$$(find tests -name 'test_*.py' -print -quit)" ]; then pytest -q; else echo "No pytest files yet."; fi

check-web:
	@if [ -f web/package.json ]; then (cd web && npm run check --if-present && npm run build --if-present); else echo "No web/package.json yet."; fi
