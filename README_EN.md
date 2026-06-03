# Risk-Stratified Watermark Engine

**Risk-Stratified Watermark Engine**

Dynamically selects watermark strength based on clinical scenario risk levels (critical value reports get strong watermarks resistant to deletion; regular reports use weak annotations to minimize workflow interference), balancing compliance traceability with clinical workflow disruption.

## Product Positioning

Target Roles: Information科 Engineer (watermark configuration and daily operations), Medical Affairs Department (compliance system building), Medical Insurance Office (inspection evidence), Clinical Departments (perceiving watermark policy impact).

Trigger Scenarios:
- When AI-generated imaging reports are produced, automatically identify report type (critical vs. regular) and select corresponding watermark strength for embedding
- During medical insurance inspection, operations staff can generate "AI-participation evidence package" with one click, including timestamp chain and original AI report information
- Information科 configures risk stratification rules by department/report type, rule changes take effect automatically without restart

## Core Modules

| Module | Responsibility |
|--------|---------------|
| M1. Rule Configuration Layer | Risk stratification rule library (JSON Schema) + conflict detection + version management |
| M2. Watermark Embedding Engine | Dual-mode watermark (strong watermark frequency domain / weak watermark spatial domain) + metadata injection |
| M3. Watermark Detection API | Receives screenshots/PDFs, detects watermark strength and restores basic AI report information |
| M4. Evidence Package Generator | Aggregates timestamp chain + original AI reports + physician confirmation records, generates PDF/JSON evidence package |
| M5. Audit Log Layer | Full-chain JSONL logs, supports historical queries and inspection evidence |
| M6. HIS Adapter Layer | REST API + CLI dual entry points, supports file-level and API-level integration modes |

## Tech Stack

- Python 3.11+
- FastAPI (API service)
- Typer (CLI command line)
- SQLite (local storage)
- Pillow/OpenCV (image processing)
- ReportLab (PDF generation)

## Quick Start

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Configuration

Copy `.env.example` to `.env` and modify the configuration as needed:

```bash
cp .env.example .env
```

### Start API Service

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

### Use CLI

```bash
# View help
python -m src.cli --help

# Add rule
python -m src.cli rules add --report-type CT --dept radiology --strength strong

# Embed watermark
python -m src.cli embed single --input report.png --output watermarked.png --report-metadata metadata.json

# Generate evidence package
python -m src.cli evidence generate --start-time "2024-01-01" --end-time "2024-01-31" --dept radiology --output evidence.pdf
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/ready` | GET | Service readiness check |
| `/rules` | GET | Query all rules |
| `/rules/{report_type}` | GET | Query rules by report type |
| `/rules/strategy` | GET | Query watermark strategy |
| `/embed` | POST | Embed watermark |
| `/detect` | POST | Detect watermark |
| `/evidence` | POST | Generate evidence package |
| `/audit/logs` | GET | Query audit logs |

## Directory Structure

```
risk-stratified-watermark/
├── src/
│   ├── main.py          # FastAPI main entry
│   ├── cli.py           # Typer CLI entry
│   ├── rule_engine.py   # Rule configuration layer
│   ├── watermark_core.py # Watermark embedding engine
│   ├── detector.py      # Watermark detection
│   ├── evidence.py      # Evidence package generation
│   ├── audit.py         # Audit logs
│   └── his_adapter.py   # HIS adapter layer
├── tests/
├── docs/
├── requirements.txt
├── config.yaml
├── .env.example
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Deployment

### Docker Deployment

```bash
docker-compose up -d
```

### Local Deployment

```bash
pip install -r requirements.txt
uvicorn src.main:app --host 0.0.0.0 --port 8000
```

## Acceptance Testing

```bash
# Health check
curl http://127.0.0.1:8000/health

# Embed detection flow
curl -X POST http://127.0.0.1:8000/embed -F "file=@report.png" -F "metadata=@metadata.json"

# Evidence package generation
curl -X POST http://127.0.0.1:8000/evidence -H "Content-Type: application/json" -d '{"start_time":"2024-01-01","end_time":"2024-01-31","dept":"radiology"}'
```

---

## Support the Author

If you find this project helpful, feel free to buy me a coffee! ☕

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Chain | Address |
|-------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
