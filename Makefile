.PHONY: backend frontend eval install-backend install-frontend test lint

backend:
	cd backend && uvicorn app:app --reload --port 8000

frontend:
	cd frontend && npm run dev

install-backend:
	cd backend && pip install -r requirements.txt

install-frontend:
	cd frontend && npm install

test:
	cd backend && pytest tests/ -v

lint:
	cd backend && python -m mypy pipeline/ models.py --ignore-missing-imports

eval:
	cd eval && python run_eval.py --skip-judge

eval-judge:
	cd eval && python run_eval.py

ablation:
	cd eval && python compare_rerank.py

# Copy example env file if .env doesn't exist
setup-env:
	@test -f .env || (cp .env.example .env && echo "Created .env from .env.example — please fill in your API keys")

# Full setup
install: install-backend install-frontend setup-env
	@echo "Setup complete. Run 'make backend' and 'make frontend' in separate terminals."
