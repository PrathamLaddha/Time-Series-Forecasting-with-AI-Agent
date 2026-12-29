# Time-Series-Forecasting-with-AI-Agent
First ML project on Github :)

Daily sales of 33 product families in 54 stores in Ecuador, from 2013 to 2017, on the way to an AI agent that forecasts sales. The Python package loads the data into MySQL and serves past sales through an API. It also trains a sales forecast and runs it when you ask. The first forecast is in `timeseries.ipynb`.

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
CREATE DATABASE store_sales;
CREATE USER 'inventory_app'@'localhost' IDENTIFIED BY '<your password>';
GRANT ALL ON store_sales.* TO 'inventory_app'@'localhost';
```

If the user already exists, skip `CREATE USER`. Put the password in `.env`, and put the source files in `data/`. Git ignores both.

| File | What it holds | Needed |
| --- | --- | --- |
| `stores.csv` | City, state, type and cluster of each store | Yes |
| `train.csv` | Sales and promoted items per store, family and day | Yes |
| `test.csv` | Promotions planned for the 16 days after the sales end | No |
| `transactions.csv` | Number of sales receipts per store and day | No |
| `holidays_events.csv` | National, regional and local holidays and events | No |
| `oil.csv` | Daily oil price | No |

None of the files has stock, deliveries or supplier lead times.

## Use

| Command | What it does |
| --- | --- |
| `inventory-agent load` | Creates or updates the tables, then loads the source files |
| `inventory-agent train` | Tests the forecast on past periods, shows its error, then saves a new model |
| `inventory-agent forecast --days 28` | Forecasts sales now. Add `--store 1` or `--family DAIRY` for part of them, or `--csv out.csv` for daily figures |
| `inventory-agent serve` | Starts the API at http://127.0.0.1:8000 (try `/docs`) |
| `inventory-agent migrate` | Creates or updates the tables only |

`GET /api/sales?store=1&family=DAIRY&start=2017-08-01&end=2017-08-15` returns sales and promoted items per day. Every filter is optional. It returns up to 1,000 rows, or as many as `limit` says (at most 10,000), and `more` is true if there are others.

## How loading works

- Loading the same file twice changes nothing. A newer file adds rows and corrects existing ones, and never deletes any.
- Bad rows are written to `<file name>.rejected.csv` with the reason. If more than 2% of a file's rows are bad, that file is not loaded.
- Two rows for the same thing, such as one store, family and day, stop that file, because keeping one would lose figures.

## How forecasting works

- Nothing is forecast ahead of time. `forecast` runs the model when you call it, for the days after the last day of sales in the database, up to 92 days.
- Each product family has a yearly curve: one Fourier wave, fitted by a small regression. `train` divides sales by it, LightGBM learns what is left, and `forecast` multiplies the curve back in. The result is averaged with the last four weeks' sales by weekday, which made totals more accurate.
- A family gets a curve only after two years of steady sales. Several families jumped between 2013 and 2015, and a curve would mistake that for a season.
- The month after the April 2016 earthquake is left out of what the model learns from.
- LightGBM's inputs are recent averages, the same weeks last year, the store, the calendar, holidays kept in that store's area, and promotions where they are planned.
- `train` picks six past days, trains on the sales up to each one, and compares the next 90 days with what really sold. A model that does not beat "same as last week" at 7, 28 and 90 days is not saved.
- Each model goes in its own folder in `models/`, with its error and the last day of data it saw. `forecast` uses the newest.

Error on this data, as a share of sales:

| First | Per store and family, single day: model | Same as last week | Last four weeks by weekday | Period total: model | Same as last week | Last four weeks by weekday |
| --- | --- | --- | --- | --- | --- | --- |
| 7 days | 12.5% | 18.1% | 14.2% | 6.8% | 9.0% | 7.6% |
| 28 days | 15.1% | 20.8% | 18.0% | 7.8% | 11.1% | 8.9% |
| 90 days | 17.3% | 22.0% | 19.7% | 8.7% | 10.4% | 9.0% |

The yearly curves make no measurable difference here: the same tests without them give 17.2% and 8.6% at 90 days, within the change from one random seed to another.

## Code

```
src/inventory_agent/
  config.py    settings from .env
  cli.py       the inventory-agent command
  ingest/      lists, checks and loads the source files
  forecast/    trains, tests and runs the sales forecast
  db/          tables, the view and migrations
  services/    functions shared by the API and, later, the agent's tools
  api/         the FastAPI app
tests/
```

Code that reads sales uses the view `v_sales`, which adds each store's details.

## Test

`pytest` runs the tests that need no database. To include the MySQL tests, give your user a separate test database, which is **dropped and recreated** by every test:

```sql
GRANT ALL ON inventory_test.* TO 'inventory_app'@'localhost';
```

```sh
INVENTORY_TEST_DB_NAME=inventory_test pytest
```
