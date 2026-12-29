# Time-Series-Forecasting-with-AI-Agent
First ML project on Github :)

Daily sales for 30 products, on the way to an AI agent that forecasts sales and suggests reorders. The Python package loads the sales file into MySQL and serves past sales through an API. It also trains a sales forecast and runs it when you ask.

## Set up

You need Python 3.11 or newer and MySQL 8. On a Mac, the forecast also needs `brew install libomp`.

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
| `inventory-agent train` | Tests the forecast on past periods, shows its error, then saves a new model |
| `inventory-agent forecast --days 90` | Forecasts every product now. Add `--sku MI-006` for one, or `--csv out.csv` for daily figures |
| `inventory-agent serve` | Starts the API at http://127.0.0.1:8000 (try `/docs`) |
| `inventory-agent migrate` | Creates or updates the tables only |

`GET /api/sales?sku=MI-006&date=2024-12-31` returns units sold, stock and deliveries for a product on a day. Both filters are optional.

To use the notebooks with the same settings, run `pip install -e ".[notebooks]"` and start Jupyter from this folder.

## How loading works

- Loading the same file twice changes nothing. A newer file adds rows and corrects existing ones, and never deletes any.
- Bad rows are written to `<file name>.rejected.csv` with the reason. If more than 2% are bad, nothing is loaded.
- Two rows with the same date, product, region, channel and pack type stop the load, because keeping one would lose sales.
- Negative units, stock and deliveries are loaded as they are, and counted in the output.

## How forecasting works

- Nothing is forecast ahead of time. `forecast` runs the model when you call it, for the days after the last day of sales in the database, up to 92 days.
- Each category has a yearly curve: one Fourier wave, fitted by a small regression. `train` divides sales by it, LightGBM learns what is left, and `forecast` multiplies the curve back in. A category needs a year of sales before it gets a curve.
- The model's inputs are averages of past sales (last 7, 28 and 91 days, and the same season last year), the calendar and how long the product has been on sale. All of them are known on the day the forecast is made.
- A product's history starts at its first sale. Negative units count as zero here; the database keeps them as they are.
- `train` measures error honestly: it picks six past days, trains on the sales up to each one, and compares the next 90 days with what really sold. A model that does not beat "same as last week" at 7, 28 and 90 days is not saved.
- Each model goes in its own folder in `models/`, with its error and the last day of data it saw. `forecast` uses the newest.

Error on `FMCG_2022_2024.csv`, as a share of units sold:

| First | Per product per day: model | Same as last week | Per product, period total: model | Same as last week |
| --- | --- | --- | --- | --- |
| 7 days | 19.6% | 27.4% | 8.3% | 11.5% |
| 28 days | 18.9% | 27.0% | 4.5% | 9.4% |
| 90 days | 19.2% | 29.1% | 3.3% | 13.0% |

## Code

```
src/inventory_agent/
  config.py    settings from .env
  cli.py       the inventory-agent command
  ingest/      reads and checks the sales file, then loads it
  forecast/    trains, tests and runs the sales forecast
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
