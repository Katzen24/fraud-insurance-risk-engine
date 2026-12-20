# sqlite-risk-insurance-predictor

Three risk signals in one pipeline, stored in a single SQLite file and served through a FastAPI backend with a Streamlit front end:

1. **Transaction fraud**: a classifier over mobile-money transactions.
2. **Claim risk**: a classifier over insurance claims.
3. **Insurance index**: a transparent, weighted blend of the two scores plus monetary exposure.

No database server is needed. Docker is the easiest way to run it, but a plain Python virtualenv works too. Without any downloads the repo runs on a small synthetic sample in about five seconds.

![Dashboard overview](docs/img/01-overview.png)

## Results on the Kaggle data

Full run: 6,362,620 transactions and 100,000 claims, scored on the held-out test window (last 15% of time for both models).

| Model | Test rows | Fraud rate | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Transaction fraud | 918,617 | 0.44% | 1.000 | 1.000 | 1.000 | 0.996 | 0.998 |
| `isFlaggedFraud` rule (baseline) | 918,617 | 0.44% | 0.008 | 0.502 | 1.000 | 0.003 | 0.007 |
| Claim risk | 14,985 | 20.0% | 0.737 | 0.826 | 0.712 | 0.646 | 0.677 |
| Insurance index (high tier) | 14,985 | 20.0% | 0.572 | 0.793 | 0.833 | 0.095 | 0.170 |

How to read it:

- **The transaction score is too good to be a real-world number.** The file is simulated, and in the simulator a fraudulent transfer empties the origin account and leaves the destination balances untouched. The balance-mismatch features pick that up almost perfectly. The model is doing its job; the data is just easy. The built-in rule, by contrast, catches 0.3% of fraud.
- **The claim model is the realistic one**: about 7 in 10 flagged claims are fraud, and it catches about 65% of them, against a 20% base rate.
- **The index ranks worse than the claim score alone** (PR-AUC 0.57 vs. 0.74). Exposure and the amount-band prior add business context (how much money is at stake), not fraud signal. Its high tier is very precise (83%) but small. If the only goal is catching fraud, use `claim_risk`; the index is for deciding what to review first when money matters too.

![Pipeline run on the full data](docs/img/09-pipeline-run.png)

## Architecture

```mermaid
flowchart LR
    A[Transactions CSV] --> I[src/ingest.py]
    B[Claims CSV] --> I
    S[src/sample_data.py] -. fallback .-> I
    I --> DB[(data/risk_engine.db)]
    DB --> T[src/train.py]
    T --> M[models/*.joblib + metrics.json]
    M --> SC[src/score.py]
    DB --> SC
    SC --> DB
    DB --> API[FastAPI api/main.py]
    M --> API
    API --> UI[Streamlit app/dashboard.py]
```

The dashboard never opens the database or loads a model. Every number it shows comes from an HTTP call to the API, so the same endpoints can back a different front end or a batch job.

### SQLite tables

| Table | Written by | Content |
|---|---|---|
| `transactions` | ingest | validated transactions with `tx_id` |
| `claims` | ingest | cleaned claims with `claim_key` |
| `data_quality` | ingest | row counts and failed checks per dataset |
| `run_metadata` | ingest | data source and load time |
| `model_metrics` | train, score | PR-AUC, ROC-AUC, precision, recall, F1 per model and split |
| `model_importance` | train | permutation importance on the validation split |
| `model_pr_curve` | train | precision-recall curve on the test split |
| `claim_split` | train | which split each claim belonged to |
| `transaction_scores` | score | fraud score, percentile, flag, amount band, split |
| `segment_financial_prior` | score | mean fraud percentile per amount band |
| `insurance_scores` | score | claim score, exposure, financial signal, index, tier |

## Data

| Role | Kaggle dataset | Notes |
|---|---|---|
| Transactions | [sriharshaeedala/financial-fraud-detection-dataset](https://www.kaggle.com/datasets/sriharshaeedala/financial-fraud-detection-dataset) | Synthetic mobile-money log (PaySim style): `step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud` |
| Claims | [mobeenfatimah/insurance-claim-fraud-detection-dataset](https://www.kaggle.com/datasets/mobeenfatimah/insurance-claim-fraud-detection-dataset) | Tabular claims with a fraud label |

The raw files are not committed. There are three ways to provide them:

- **Drop them in the repo**: put the transactions CSV in `data/raw/transactions/` and the claims CSV in `data/raw/claims/`. Any file name works; the largest CSV in each folder is used.
- **Point to them**: copy `.env.example` to `.env` and set `TRANSACTIONS_HOST_DIR` and `CLAIMS_HOST_DIR` to the file or folder on your machine. `.env` is personal and git-ignored, so each person keeps their own paths. The local scripts read it directly, and Docker mounts those folders read-only. A path that does not exist on the current machine is ignored. `TRANSACTIONS_CSV` and `CLAIMS_CSV`, set in the shell, take precedence for a one-off run.
- **Download them**: `python -m src.pipeline --source kaggle` uses `kagglehub`, which needs a Kaggle API token in `~/.kaggle/kaggle.json`.

If no transactions file is found the pipeline generates a synthetic sample in `data/sample/`. If transactions are found but claims are not, only the claims are synthetic, and the source shows up as `files+synthetic-claims` in the dashboard.

The claims loader does not hard-code a schema. Column names are converted to snake_case, then the loader looks for a label (`fraud_reported`, `is_fraud`, `fraud`, `fraud_flag`, ...), a claim amount, an annual premium and an incident date. Identifiers, free text, constant columns and anything that looks like a post-decision field (`claim_status`, `investigation_*`, `payout`, `*fraud*`) are dropped. Every dropped column and the reason are listed under `GET /models/claim-schema` and in `models/metrics.json`, so check that list the first time you load a new file.

## Quick start

### Docker

```bash
cp .env.example .env
docker compose up --build
```

- API docs: http://localhost:8000/docs
- Dashboard: http://localhost:8501

The `pipeline` service runs first and exits; the API starts after it finishes and the dashboard after the API is healthy. With `--if-missing` (the default) the pipeline is skipped when `data/risk_engine.db` and `models/metrics.json` already exist. To rebuild after adding new data:

```bash
docker compose run --rm pipeline python -m src.pipeline
docker compose restart api
```

Using the Kaggle files from a folder outside the repo (Windows example, in `.env`):

```env
TRANSACTIONS_HOST_DIR=C:/Users/you/Downloads/financial-fraud
CLAIMS_HOST_DIR=C:/Users/you/Downloads/insurance-claims
```

Run the tests inside the container:

```bash
docker compose run --rm api pytest
```

### Local Python

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

python -m src.pipeline --source sample    # synthetic data, ~5 s
python -m src.pipeline                    # real files if present, sample otherwise
```

The pipeline is three steps, and each one can run on its own:

```bash
python -m src.ingest --source auto
python -m src.train
python -m src.score
```

Then start the two services in separate terminals:

```bash
uvicorn api.main:app --port 8000
API_URL=http://127.0.0.1:8000 streamlit run app/dashboard.py
```

Or start both with one script: `./scripts/run_local.sh` on macOS/Linux, `./scripts/run_local.ps1` on Windows PowerShell. The scripts run the pipeline first if the database or models are missing.

The full Kaggle data (6.36M transactions, 100k claims) takes about 7 minutes on a 4-core machine: 26 s to load, 5.7 min to train (mostly permutation importance on the claims model) and 1 min to score.

## Models

Both classifiers are `HistGradientBoostingClassifier` models with balanced class weights and native categorical support. Gradient boosting on tabular data is a strong baseline that needs no scaling or one-hot encoding, and missing values are handled natively, which matters for the API: any claim attribute the caller leaves out is treated as unknown instead of breaking the request.

### Model 1: transaction fraud

Features are built from a single row, with no look-ahead:

- amount, log amount, transaction type
- hour of day and day of week derived from `step`
- origin and destination balances
- balance mismatches: how far the reported new balance is from `old ± amount`
- `amount / origin balance`, origin emptied, destination balances both zero, destination is a merchant

**Split**: temporal by `step`. The first 70% of time is used for training, the next 15% for validation and the last 15% for testing. Fraud patterns drift, and a random split would let the model see the future.

**Size**: if the training window has more than `MAX_TRAIN_ROWS` rows (1.5M by default), negatives are downsampled and every fraud case is kept. Validation and test are never downsampled, so their metrics reflect the real class balance.

**Baseline**: the dataset ships with `isFlaggedFraud`, a hand-written rule. Its precision and recall on the same test window are stored as `test_rule_baseline`, so the model can be compared with the rule.

### Model 2: claim risk

Uses every claim column that survives the schema checks above, plus `claim_amount / annual_premium` and the incident month and weekday. When the incident date covers at least 90% of the rows the split is temporal by date. Otherwise it is a stratified 70/15/15 split with a fixed seed.

### Model 3: insurance index

The index is not trained. It is a weighted average of three numbers on the same 0-1 scale:

| Component | Default weight | What it is |
|---|---|---|
| Claim | 0.55 | percentile of the claim score against the validation distribution |
| Exposure | 0.25 | mean percentile of the claim amount and the claim-to-premium ratio against the training claims |
| Financial | 0.20 | fraud percentile from the transaction side (see below) |

Scores are turned into percentiles before they are combined because raw probabilities from models trained on different base rates are not comparable. A 0.3 from the fraud model and a 0.3 from the claims model mean very different things, but "riskier than 95% of validation cases" means the same thing for both.

Tiers: `high` at 0.80 and above, `elevated` at 0.60 and above, `low` otherwise. Weights and cutoffs come from environment variables (`WEIGHT_*`, `TIER_*`), and the API returns each component's contribution so the total can always be traced back.

#### Entity link vs. segment link

The two Kaggle datasets share no customer, policy or account key, so there is no honest way to attach a specific transaction to a specific claim. The index handles this in two explicit modes, and every score carries a `link_mode` field:

- **`entity`**: only through `POST /predict`, when the caller sends a transaction and a claim and sets `same_entity: true`. The financial component is that transaction's own fraud percentile. Use this when your own systems know both records belong to the same customer.
- **`segment`**: everywhere else, including the whole batch table. The financial component is the average fraud percentile of all transactions in the same **amount band** as the claim (`<1k`, `1k-5k`, `5k-20k`, `20k-100k`, `100k-500k`, `500k+`). It says "money movements of this size tend to look this risky". It says nothing about the claimant, and the default weight is kept low for that reason.
- **`none`**: no claim amount and no transaction. The financial weight is dropped and the other two are rescaled.

The segment prior is context, not evidence of a causal link between payment fraud and claim fraud. The test-split metrics of the index are stored next to those of the claim score alone (`insurance_index` vs `claim_only_percentile` in `model_metrics`), so you can check whether the extra components help ranking or only add business context.

## Leakage controls

- Splits are temporal wherever a time column exists, and the time split points are stored with the model.
- Thresholds, score percentiles and permutation importance are computed on the validation split; the test split is only scored once.
- Exposure references (claim amount and ratio quantiles) come from training rows only.
- `isFlaggedFraud` is never a feature, only a baseline. Account names are dropped.
- Claim columns that look like outcomes of an investigation are dropped automatically and listed with the reason.
- Feature builders never read the label; there is a unit test for that.
- Batch scores are written for all rows, including training rows, and each row carries its `split`. Use `split=test` in the dashboard or the API for an honest view.

One limitation: the transaction features use the post-transaction balances that the dataset records. That fits a monitoring setting where the ledger has already been updated, not a pre-authorisation decision. Removing the `new_balance_*` and `*_error` features would turn the model into a pre-authorisation one, at a noticeable cost in recall.

## Precision vs. recall

Fraud and claim fraud are rare, so accuracy is useless (predicting "never fraud" is right 99.9% of the time on the transactions file). The pipeline reports **PR-AUC** as the main ranking metric, plus precision, recall and F1 at the operating threshold.

The threshold is the one that maximises F1 on the validation split. That is a neutral default, not a business decision:

- **Lower threshold, higher recall**: more fraud caught, more legitimate customers blocked or claims sent to investigators. Worth it when a missed case is expensive (large transfers, total-loss claims) and review capacity is available.
- **Higher threshold, higher precision**: fewer false alarms and less friction, but more fraud slips through. Better when every alert costs an analyst's time or a customer complaint.

The Models tab plots the full precision-recall curve for the test split with the chosen threshold marked, which makes it easy to read off what a different cutoff would cost. In practice the threshold should come from the cost of a false negative versus a false positive, or from the number of cases the review team can handle each day.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | database and model status |
| GET | `/kpis` | headline counts and rates |
| GET | `/cases/high-risk` | top cases; `domain=claims\|transactions`, `min_score`, `tier`, `tx_type`, `split`, `limit` |
| GET | `/models/metrics` | metrics per model and split, thresholds and split boundaries |
| GET | `/models/importance` | permutation importance, optional `model=` |
| GET | `/models/pr-curve` | precision-recall points, `model=` |
| GET | `/models/claim-schema` | detected claim columns, dropped columns and defaults |
| GET | `/segments` | financial prior per amount band |
| GET | `/data-quality` | ingest checks |
| POST | `/predict` | the three scores for one transaction and/or one claim |

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction": {"step": 2, "type": "TRANSFER", "amount": 250000,
                    "old_balance_orig": 250000, "new_balance_orig": 0},
    "claim": {"claim_amount": 15000, "annual_premium": 900, "incident_date": "2024-03-10",
              "attributes": {"incident_type": "theft", "police_report_available": "NO"}},
    "same_entity": true
  }'
```

The response holds `transaction_fraud`, `claim_risk` and `insurance_index`. Each model score includes the raw probability, the percentile, the flag at the operating threshold and a short `sensitivity` list: how much the score moves when each feature is set to unknown. Requests are validated with Pydantic (non-negative amounts, known transaction types, `same_entity` only when both records are present). Claim attributes the model does not use are ignored and listed in `notes`.

## Dashboard

The dashboard is written for people who are not data scientists. Scores are shown from 0 to 100, every tier has a colour and a plain label, and model quality reads as "out of 10 flagged claims, 7 are fraud" instead of metric names. The last tab keeps the technical view.

**Overview** (screenshot at the top of this page): claims per risk tier and what to do with each, transaction totals, how reliable each model is on the test split, and the claim signals that weigh the most.

**Cases to review**: the riskiest claims or transactions, how many turned out to be confirmed fraud, and CSV export. An advanced option limits the list to the test split.

![High-risk claims](docs/img/02-cases-claims.png)

![High-risk transactions](docs/img/03-cases-transactions.png)

**Score a claim**: a what-if form with the ten most influential claim fields. The result shows the tier, the score, the factors that raise or lower it and how many points each component adds. A transaction from the same customer can be added, which switches the financial signal to the entity link.

![Score a claim](docs/img/04-score-claim.png)

![Score a claim with a linked transaction](docs/img/05-score-claim-with-transaction.png)

**Technical details**: metrics per model and split, the precision-recall curve with the operating threshold, permutation importance, the financial prior per amount band, data-quality checks and the claim columns that were dropped.

![Technical details](docs/img/06-technical.png)

### API

Interactive docs at `/docs`, and a real `POST /predict` response (numbers rounded, sensitivity cut to three features):

![API docs](docs/img/07-api-docs.png)

![Predict response](docs/img/08-predict-response.png)

## Tests

```bash
pytest
```

32 tests cover feature engineering and validation, the split and downsampling logic, the composite index maths, an end-to-end run of the pipeline on the sample, and the API endpoints including payload validation. They run in under ten seconds.

![Tests](docs/img/10-tests.png)

## Project layout

```
api/            FastAPI app and Pydantic schemas
app/            Streamlit dashboard and its API client
src/
  config.py       settings from environment variables
  db.py           SQLite helpers
  ingest.py       CSV -> SQLite with validation
  features.py     feature engineering, claim schema detection, checks
  modeling.py     model artifact, thresholds, metrics, percentiles
  train.py        splits, training, evaluation, artifacts
  composite.py    insurance index maths
  score.py        batch scoring back into SQLite
  pipeline.py     ingest + train + score
  sample_data.py  synthetic fallback data
tests/
scripts/        one-command local start for bash and PowerShell
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `RISK_DATA_DIR` | `data` | base folder for the database, samples and raw files |
| `RISK_DB_PATH` | `data/risk_engine.db` | SQLite file |
| `RISK_MODELS_DIR` | `models` | model artifacts |
| `TRANSACTIONS_CSV`, `CLAIMS_CSV` | unset | explicit input files or folders |
| `MAX_TRAIN_ROWS` | `1500000` | cap on training rows for the transaction model |
| `WEIGHT_CLAIM`, `WEIGHT_EXPOSURE`, `WEIGHT_FINANCIAL` | `0.55`, `0.25`, `0.20` | index weights (normalised to sum 1) |
| `TIER_ELEVATED`, `TIER_HIGH` | `0.60`, `0.80` | tier cutoffs |
| `API_URL` | `http://127.0.0.1:8000` | where the dashboard finds the API |

## Limitations

- Several claim fields that survive the leakage filter (`identity_verified`, `gps_location_match`, `inconsistent_statements`, `repair_shop_verified`, `claim_history_risk`) are among the strongest signals. In a real insurer some of them would only be known after an investigation starts. The dataset does not say when each field is filled in, so they are kept, but a production model should only use fields available when the claim is filed.

- Both Kaggle sources are synthetic or anonymised. Metrics on them say how well the pipeline recovers the generator's patterns, not how it would do on a real portfolio.
- The datasets cannot be joined at entity level, so the batch index uses the segment link only. See the section on link modes.
- The transactions file has almost no repeated accounts, so velocity features (transactions per account per hour, new payees) are not used. They would be the first thing to add with real data.
- The claims loader picks columns by name and type. An unusual schema can still need a manual look at the dropped-column list.
- Percentile references are fixed at training time. If the score distribution drifts in production, the percentiles and the index drift with it until the next retrain.
- The API loads the models once at start-up. Restart it after retraining.
