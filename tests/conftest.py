"""Shared fixtures. All data here is made up; it is not the real sales file."""

import os

import pytest
from sqlalchemy import create_engine, text

from inventory_agent.config import Settings
from inventory_agent.db import upgrade

FILES = {
    "stores.csv": """store_nbr,city,state,type,cluster
1,Quito,Pichincha,D,13
2,Manta,Manabi,C,3
""",
    "train.csv": """id,date,store_nbr,family,sales,onpromotion
0,2017-08-14,1,DAIRY,10,0
1,2017-08-14,1,PRODUCE,2.656,1
2,2017-08-14,2,DAIRY,30,0
3,2017-08-14,2,PRODUCE,0,0
4,2017-08-15,1,DAIRY,11,2
5,2017-08-15,1,PRODUCE,3.5,0
6,2017-08-15,2,DAIRY,31,0
7,2017-08-15,2,PRODUCE,4,0
""",
    "test.csv": """id,date,store_nbr,family,onpromotion
8,2017-08-16,1,DAIRY,5
""",
    "transactions.csv": """date,store_nbr,transactions
2017-08-14,1,770
""",
    "holidays_events.csv": """date,type,locale,locale_name,description,transferred
2017-08-10,Holiday,National,Ecuador,Primer Grito de Independencia,True
2017-08-11,Transfer,National,Ecuador,Traslado Primer Grito de Independencia,False
""",
    "oil.csv": """date,dcoilwtico
2017-08-12,
2017-08-14,47.59
""",
}


@pytest.fixture
def folder(tmp_path):
    """One small made-up copy of each source file."""
    for name, content in FILES.items():
        (tmp_path / name).write_text(content)
    return tmp_path


@pytest.fixture
def engine():
    """An empty MySQL database. It is dropped first, so its name must end in _test."""
    name = os.environ.get("INVENTORY_TEST_DB_NAME")
    if not name:
        pytest.skip("set INVENTORY_TEST_DB_NAME to run the MySQL tests")
    assert name.endswith("_test"), "INVENTORY_TEST_DB_NAME must end in _test"
    url = Settings(db_name=name).db_url
    server = create_engine(url.set(database=""))
    with server.begin() as connection:
        connection.execute(text(f"DROP DATABASE IF EXISTS `{name}`"))
        connection.execute(text(f"CREATE DATABASE `{name}`"))
    server.dispose()
    engine = create_engine(url)
    upgrade(engine)
    yield engine
    engine.dispose()
