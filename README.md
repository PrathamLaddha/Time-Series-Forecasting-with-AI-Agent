# Time-Series-Forecasting-with-AI-Agent
First ML project on Github :)

Daily sales for 30 products, on the way to an AI agent that forecasts sales and suggests reorders. The Python package loads the sales file into MySQL and serves past sales through an API. Forecasting is still in `TS_FMCG.ipynb`.

## Set up

You need Python 3.11 or newer and MySQL 8.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Create a MySQL user for the project instead of using `root`. Choose your own password:

```sql
CREATE DATABASE IF NOT EXISTS FMCG_DB;
CREATE USER 'inventory_app'@'localhost' IDENTIFIED BY '<your password>';
GRANT ALL ON FMCG_DB.* TO 'inventory_app'@'localhost';
```

Put that password in `.env`, and put the sales file at `data/FMCG_2022_2024.csv`. Git ignores both.

## Use

| Command | What it does |
| --- | --- |
| `inventory-agent load` | Creates or updates the tables, then loads the sales file |
| `inventory-agent serve` | Starts the API at http://127.0.0.1:8000 (try `/docs`) |
| `inventory-agent migrate` | Creates or updates the tables only |

`GET /api/sales?sku=MI-006&date=2024-12-31` returns units sold, stock and deliveries for a product on a day. Both filters are optional.

To use the notebooks with the same settings, run `pip install -e ".[notebooks]"` and start Jupyter from this folder.

## How loading works

- Loading the same file twice changes nothing. A newer file adds rows and corrects existing ones, and never deletes any.
- Bad rows are written to `<file name>.rejected.csv` with the reason. If more than 2% are bad, nothing is loaded.
- Two rows with the same date, product, region, channel and pack type stop the load, because keeping one would lose sales.
- Negative units, stock and deliveries are loaded as they are, and counted in the output.

## Code

```
src/inventory_agent/
  config.py    settings from .env
  cli.py       the inventory-agent command
  ingest/      reads and checks the sales file, then loads it
  db/          tables, views and migrations
  services/    functions shared by the API and, later, the agent's tools
  api/         the FastAPI app
tests/
```

Code that reads data uses the views: `v_sales` has every source row, and `v_product_daily` has one row per product per day.

## Test

`pytest` runs the tests that need no database. To include the MySQL tests, give your user a separate test database, which is **dropped and recreated** by every test:

```sql
GRANT ALL ON inventory_test.* TO 'inventory_app'@'localhost';
```

```sh
INVENTORY_TEST_DB_NAME=inventory_test pytest
```
