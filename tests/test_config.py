from sqlalchemy import make_url

from inventory_agent.config import Settings


def test_password_is_hidden_and_survives_special_characters():
    settings = Settings(db_user="app", db_password="p@ss/w:rd%")
    assert "p@ss" not in repr(settings)
    assert "p@ss" not in str(settings.db_url)
    url = make_url(settings.db_url.render_as_string(hide_password=False))
    assert url.password == "p@ss/w:rd%"
    assert url.host == settings.db_host
