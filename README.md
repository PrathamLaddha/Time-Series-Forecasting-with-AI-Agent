# Time-Series-Forecasting-with-AI-Agent
First ML project on Github :)

Daily sales of 33 product families in 54 stores in Ecuador, from 2013 to 2017, on the way to an AI agent that forecasts sales. The Python package loads the data into MySQL and serves past sales through an API. It also trains a sales forecast and runs it when you ask, and it answers questions in plain language. The first forecast is in `timeseries.ipynb`.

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
| `inventory-agent setup` | Adds your Gemini API key and a read-only MySQL login, which `ask` uses |
| `inventory-agent ask "How much dairy did store 1 sell in July 2017?"` | Answers a question. Add `--steps` to see the tools used. Without a question, you can ask several |
| `inventory-agent mcp` | Offers the same tools to another MCP app, over stdin and stdout |
| `inventory-agent serve` | Starts the API at http://127.0.0.1:8000 (try `/docs`) |
| `inventory-agent migrate` | Creates or updates the tables only |

`GET /api/sales?store=1&family=DAIRY&start=2017-08-01&end=2017-08-15` returns sales and promoted items per day. Every filter is optional. It returns up to 1,000 rows, or as many as `limit` says (at most 10,000), and `more` is true if there are others.

`POST /api/ask` with `{"question": "..."}` answers a question too. It returns the answer and the tools it used. The API has no sign-in, so keep it on your own computer.

## Ask questions

1. Get an API key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Run `inventory-agent setup`. It asks for the key and your MySQL `root` password, which it uses once and does not save. Without the root password everything works except `run_sql`.
3. Run `inventory-agent ask`.

Your question and the figures needed to answer it are sent to Google. On Gemini's free tier, Google may use them to improve its products.

How a question is answered:

1. `QueryFacade` gives the AI the question, its rules and what the data covers.
2. The AI picks one of the tools below, and gets the result back. It can do this up to 8 times (`INVENTORY_MAX_TOOL_CALLS`).
3. It writes the answer from those results. The question, answer and tools used are saved in `question_log`.

| MCP tool | What it does |
| --- | --- |
| `describe_data` | Dates, stores, families, and what the data does not have |
| `get_sales` | Past sales, split by store, city, state, store type, cluster, family or period |
| `run_forecast` | Runs the model for the days asked, and saves the result in `forecast_runs` and `forecast_values` |
| `get_accuracy` | How far off the model was in its tests |
| `run_sql` | One read-only query, for anything else. It stops after 15 seconds and returns up to 200 rows |

A store or family that started selling partway through a period is marked with its first day, and is listed apart when you ask what sold the least.

The sales end in 2017, so "last month" and "the next 3 months" are counted from their last day.

To add something:

- **A new kind of question:** write a function in `services/` and add it as a tool in `tools/server.py`.
- **Another AI provider:** write a client beside `query/clients/gemini.py`, then add it to `factory.py` and `config.py`.
- **Another Gemini model:** set `INVENTORY_LLM_MODEL` in `.env`. If the model is overloaded or over its limit, the next one in `SPARE_MODELS` in `gemini.py` answers instead.

`tests/questions/questions.yaml` has 31 questions with known answers. After a change, run `python tests/questions/ask.py --tools` to check the tools, and `python tests/questions/ask.py` to check the AI's answers. The second one uses your API key.

## How loading works

- Loading the same file twice changes nothing. A newer file adds rows and corrects existing ones, and never deletes any.
- Bad rows are written to `<file name>.rejected.csv` with the reason. If more than 2% of a file's rows are bad, that file is not loaded.
- Two rows for the same thing, such as one store, family and day, stop that file, because keeping one would lose figures.

## How forecasting works

- Nothing is forecast ahead of time. `forecast` runs the model when you call it, for the days after the last day of sales in the database, up to 92 days.
- One LightGBM model learns from every store and family. Its forecast is averaged with the last four weeks' sales by weekday, which made totals more accurate.
- The month after the April 2016 earthquake is left out of what the model learns from.
- LightGBM's inputs are recent averages, the same weeks last year, the store, the calendar, holidays kept in that store's area, and promotions where they are planned.
- `train` picks six past days, trains on the sales up to each one, and compares the next 90 days with what really sold. A model that does not beat "same as last week" at 7, 28 and 90 days is not saved.
- Each model goes in its own folder in `models/`, with its error and the last day of data it saw. `forecast` uses the newest.

Error on this data, as a share of sales:

| First | Per store and family, single day: model | Same as last week | Last four weeks by weekday | Period total: model | Same as last week | Last four weeks by weekday |
| --- | --- | --- | --- | --- | --- | --- |
| 7 days | 12.5% | 18.1% | 14.2% | 6.7% | 9.0% | 7.6% |
| 28 days | 15.1% | 20.8% | 18.0% | 7.8% | 11.1% | 8.9% |
| 90 days | 17.2% | 22.0% | 19.7% | 8.6% | 10.4% | 9.0% |

## Code

```
src/inventory_agent/
  config.py    settings from .env
  cli.py       the inventory-agent command
  ingest/      lists, checks and loads the source files
  forecast/    trains, tests and runs the sales forecast
  db/          tables, the view and migrations
  services/    functions shared by the API and the MCP tools
  tools/       the MCP server
  query/       the query engine, with one client per AI provider
  setup.py     adds the API key and the read-only login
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
