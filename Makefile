PYTHON := C:/Users/Fayzullaev/AppData/Local/Programs/Python/Python311/python.exe
BRIDGE_PORT := 8765

.PHONY: up down logs build restart status

# ── Asosiy buyruq ─────────────────────────────────────────────────────────────
up:
	@bash start_web.sh

# ── To'xtatish ────────────────────────────────────────────────────────────────
down:
	@echo "To'xtatilmoqda..."
	@docker compose down
	@-taskkill //F //IM python.exe //FI "WINDOWTITLE eq CameraBridge*" 2>/dev/null || true
	@echo "Stopped."

# ── Loglar ────────────────────────────────────────────────────────────────────
logs:
	@docker compose logs -f

logs-backend:
	@docker compose logs -f backend

logs-frontend:
	@docker compose logs -f frontend

# ── Qayta qurish ──────────────────────────────────────────────────────────────
build:
	@docker compose build --no-cache

rebuild: down build up

# ── Holat ─────────────────────────────────────────────────────────────────────
status:
	@docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}" | grep chess_ || echo "No chess containers running"

# ── Yordam ────────────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "Chess Vision AI - Make commands:"
	@echo "  make up       - Ishga tushirish (bridge + docker compose)"
	@echo "  make down     - To'xtatish"
	@echo "  make logs     - Loglarni kuzatish"
	@echo "  make build    - Docker imagelarni qayta qurish"
	@echo "  make status   - Container holati"
	@echo ""
