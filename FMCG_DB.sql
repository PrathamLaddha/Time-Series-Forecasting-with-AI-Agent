CREATE TABLE sales (forecast_date DATE, sku VARCHAR(7), units_sold DECIMAL(10,2), PRIMARY KEY(sku, forecast_date));
SELECT * FROM sales ORDER BY date ASC, sku;
SELECT forecast_date, SUM(units_sold) AS total_daily_units
FROM sales
GROUP BY forecast_date
ORDER BY total_daily_units DESC;
SELECT sku, SUM(units_sold) AS total_units
FROM sales
GROUP BY sku
ORDER BY total_units DESC;

ALTER TABLE sales 
RENAME COLUMN forecast_date TO date;

SELECT forecast_date, sku, units_sold,
SUM(units_sold) OVER (PARTITION BY sku ORDER BY forecast_date) AS running_total
FROM sales;

SELECT forecast_date, sku, units_sold,
RANK() OVER (PARTITION BY forecast_date ORDER BY units_sold DESC) AS sales_rank
FROM sales;

ALTER TABLE sales 
ADD stock_available INT, ADD delivered_qty INT;



