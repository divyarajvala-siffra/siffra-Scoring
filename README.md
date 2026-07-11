# Siffra EV Scoring Engine

A Python pipeline that scores every electric vehicle in the Siffra database on a **0–10 scale** and produces a ranked leaderboard. The score reflects a vehicle's overall value to a consumer by combining specs, charging capability, available deals, sales momentum, and online engagement.

---

## How the score works

The engine pulls data from seven sources and converts each field to points within a fixed weight budget. All weights sum to 100, then the final score is divided by 10 to put it on a 0–10 scale.

| Category | Weight | What it measures |
|---|---|---|
| Vehicle specs | 20 | Price, range, performance, battery, safety (LLM-graded) |
| Charging | 8 | Home/public speed, peak kW, bidirectional capability |
| OEM Cash | 10 | Cash incentive savings available |
| OEM Finance | 21 | APR, monthly payment, down payment, finance savings |
| OEM Lease | 21 | Monthly payment, down payment, lease savings |
| Sales volume | 10 | Year-to-date units sold (log scale) |
| User engagement | 10 | VDP views and sessions |

**Lower-is-better fields** (price, monthly payment, APR, 0-60 time) are automatically inverted before normalization — a cheaper car scores higher than an expensive one even though the raw number is lower.

**LLM grading** — the `active_safety` and `driver_assist` text fields in the database are graded by a local [Ollama](https://ollama.ai) model (`llama3.2:1b` by default). The model returns a 0–1 float for each field. Vehicles with empty text get a neutral 0.5 rather than 0, so missing data doesn't unfairly tank a vehicle's score.

---

## Project structure

```
siffraScoring/
├── score_vehicles.py      # Main scoring pipeline — run this
├── check_missing.py       # Data coverage report (run before scoring)
├── siffra_backend.py      # DB introspection and schema reporting
├── car_features_schema.py # Typed feature schema built from DB columns
├── requirements.txt       # Python dependencies
├── .env.example           # Environment variable template
└── scores.txt             # Output — ranked leaderboard (gitignored)
```

---

## Setup

### 1. Prerequisites

- Python 3.9+
- Access to a PostgreSQL database with the `siffra` schema
- [Ollama](https://ollama.ai) running locally (for LLM scoring)

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# edit .env with your actual DB credentials
```

Required variables:

| Variable | Description |
|---|---|
| `DB_HOST` | PostgreSQL host (e.g. your RDS endpoint) |
| `DB_PORT` | Port, default `5432` |
| `DB_NAME` | Database name |
| `DB_USER` | Database user |
| `DB_PASSWORD` | Database password |
| `DB_SCHEMA` | Schema name, default `siffra` |

You can also set `DATABASE_URL` as a full connection string — it takes precedence over the individual vars.

### 4. Pull the LLM model

```bash
ollama pull llama3.2:1b
```

---

## Usage

### Check data coverage first

```bash
python check_missing.py
```

This shows how many vehicles are missing data in each scoring category so you know what to expect before running the full pipeline.

```
Total vehicles: 312

Category                       Missing       %
------------------------------------------------
OEM Finance (APR/payment/down)      45    14.4%
OEM Lease (payment/down)            38    12.2%
OEM Cash incentive                   0     0.0%
Sales (YTD)                          2     0.6%
VDP views/sessions                  12     3.8%
Safety/driver assist (LLM)          89    28.5%
```

### Run the scorer

```bash
python score_vehicles.py
```

This will:
1. Connect to the database and load all vehicles
2. Fetch finance, lease, incentive, sales, and VDP data
3. Compute min/max statistics across the fleet for normalization
4. Call the local LLM to grade safety and driver-assist text
5. Calculate scores and write the ranked output to `scores.txt`

### Inspect the DB schema

```bash
python siffra_backend.py
```

Prints a full diagnostic report: all schemas, tables, columns (with types and constraints), sample rows, and a semantic column categorization. Useful when onboarding a new environment.

---

## Output format

`scores.txt` is a fixed-width text file sorted by total score descending:

```
#     Score   Veh    Chr    Cash   Fin    Lse    Sal    Eng    Year   Make               Model                     Trim
----------------------------------------------------------------------------------------------------------------------
1     8.74    7.20   6.50   9.10   8.80   7.40   6.20   9.00   2024   Tesla              Model 3                   Long Range RWD
2     8.61    6.90   7.80   8.50   9.20   8.10   5.80   7.90   2024   Hyundai            IONIQ 6                   SE Standard Range
...
```

Column meanings: `Veh` = vehicle specs, `Chr` = charging, `Cash` = OEM cash, `Fin` = OEM finance, `Lse` = OEM lease, `Sal` = sales volume, `Eng` = user engagement.

---

## Tuning the weights

Open `score_vehicles.py` and edit the `W` dict at the top of the file. The weights must always sum to exactly 100 — there's an assertion at startup that will catch it if they don't.

```python
W = {
    "price":  3,   # ← bump this to make price matter more
    "range":  3,
    ...
}
```

---

## Running on a different LLM

The LLM client uses the OpenAI SDK pointed at a local Ollama endpoint. To switch models:

```python
# score_vehicles.py
LLM_MODEL = "llama3.2:1b"  # ← change to any model pulled via `ollama pull`
```

To use a cloud model instead, update `batch_llm_scores()` to point at the real OpenAI API and set `OPENAI_API_KEY` in your environment.

---

## License

MIT
