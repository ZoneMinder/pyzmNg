"""Tests for pyzm.zm.db -- ZM database connection with credential overrides."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from pyzm.zm.db import _read_zm_conf, _resolve_conf_path, get_zm_db


class TestReadZmConf:
    """Tests for _read_zm_conf() parsing."""

    def test_parses_zm_conf(self, tmp_path):
        conf = tmp_path / "zm.conf"
        conf.write_text("ZM_DB_USER=myuser\nZM_DB_PASS=mypass\nZM_DB_HOST=dbhost\nZM_DB_NAME=mydb\n")
        (tmp_path / "conf.d").mkdir()

        creds = _read_zm_conf(str(tmp_path))
        assert creds["user"] == "myuser"
        assert creds["password"] == "mypass"
        assert creds["host"] == "dbhost"
        assert creds["database"] == "mydb"

    def test_defaults_when_conf_missing(self, tmp_path):
        creds = _read_zm_conf(str(tmp_path / "nonexistent"))
        assert creds["user"] == "zmuser"
        assert creds["password"] == "zmpass"
        assert creds["host"] == "localhost"
        assert creds["database"] == "zm"

    def test_conf_d_overrides_main(self, tmp_path):
        conf = tmp_path / "zm.conf"
        conf.write_text("ZM_DB_USER=base\n")
        confd = tmp_path / "conf.d"
        confd.mkdir()
        (confd / "01-override.conf").write_text("ZM_DB_USER=overridden\n")

        creds = _read_zm_conf(str(tmp_path))
        assert creds["user"] == "overridden"

    @pytest.mark.parametrize("quote", ['"', "'", ""])
    def test_quoted_values(self, tmp_path, quote):
        """ZoneMinder accepts quoted values and drops the quotes."""
        (tmp_path / "zm.conf").write_text("ZM_DB_PASS=base\nZM_DB_USER = %smyuser%s \n" % (quote, quote))
        (tmp_path / "conf.d").mkdir()
        (tmp_path / "conf.d" / "99-local.conf").write_text("ZM_DB_PASS=%sit's\"ok%s\n" % (quote, quote))

        creds = _read_zm_conf(str(tmp_path))
        assert creds["user"] == "myuser"
        assert creds["password"] == "it's\"ok"


class TestGetZmDb:
    """Tests for get_zm_db() with explicit credential overrides."""

    @patch("pyzm.zm.db._read_zm_conf")
    def test_explicit_overrides_win(self, mock_conf, mock_connect):
        """Explicit params override zm.conf values."""
        mock_conf.return_value = {
            "user": "conf_user", "password": "conf_pass",
            "host": "conf_host", "database": "conf_db",
        }

        get_zm_db(db_user="my_user", db_password="my_pass", db_host="my_host", db_name="my_db")

        mock_connect.assert_called_once_with(
            host="my_host", port=3306,
            user="my_user", password="my_pass", database="my_db",
            connection_timeout=10,
        )

    @patch("pyzm.zm.db._read_zm_conf")
    def test_partial_overrides(self, mock_conf, mock_connect):
        """Only specified overrides replace zm.conf values."""
        mock_conf.return_value = {
            "user": "conf_user", "password": "conf_pass",
            "host": "conf_host", "database": "conf_db",
        }

        get_zm_db(db_user="custom_user")

        call_kwargs = mock_connect.call_args[1]
        assert call_kwargs["user"] == "custom_user"
        assert call_kwargs["password"] == "conf_pass"
        assert call_kwargs["host"] == "conf_host"
        assert call_kwargs["database"] == "conf_db"

    @patch("pyzm.zm.db._read_zm_conf")
    def test_no_overrides_uses_conf(self, mock_conf, mock_connect):
        """No overrides = pure zm.conf values."""
        mock_conf.return_value = {
            "user": "zmuser", "password": "zmpass",
            "host": "localhost", "database": "zm",
        }

        get_zm_db()

        mock_connect.assert_called_once_with(
            host="localhost", port=3306,
            user="zmuser", password="zmpass", database="zm",
            connection_timeout=10,
        )

    def test_conf_path_override(self, mock_connect, tmp_path):
        """conf_path redirects zm.conf reading to a custom directory."""
        conf = tmp_path / "zm.conf"
        conf.write_text("ZM_DB_USER=custom_dir_user\nZM_DB_PASS=p\nZM_DB_HOST=h\nZM_DB_NAME=d\n")
        (tmp_path / "conf.d").mkdir()

        get_zm_db(conf_path=str(tmp_path))

        call_kwargs = mock_connect.call_args[1]
        assert call_kwargs["user"] == "custom_dir_user"

    @patch("pyzm.zm.db._read_zm_conf", side_effect=PermissionError("denied"))
    def test_permission_denied_falls_back(self, mock_conf, mock_connect):
        """When zm.conf is unreadable, defaults are used then overrides applied."""
        get_zm_db(db_user="override_user")

        call_kwargs = mock_connect.call_args[1]
        assert call_kwargs["user"] == "override_user"
        # Other fields should use the built-in fallbacks
        assert call_kwargs["host"] == "localhost"
        assert call_kwargs["database"] == "zm"

    @patch("pyzm.zm.db._read_zm_conf", side_effect=PermissionError("denied"))
    def test_permission_denied_debug_when_explicit(self, mock_conf, mock_connect, caplog):
        """zm.conf failure is debug-level (not warning) when explicit creds provided."""
        import logging
        with caplog.at_level(logging.DEBUG, logger="pyzm.zm"):
            get_zm_db(db_user="u", db_password="p")
        assert any(r.levelno == logging.DEBUG and "explicit credentials" in r.message for r in caplog.records)
        assert not any(r.levelno == logging.WARNING and "zm.conf" in r.message for r in caplog.records)

    @patch("pyzm.zm.db._read_zm_conf", side_effect=PermissionError("denied"))
    def test_permission_denied_warning_when_no_explicit(self, mock_conf, mock_connect, caplog):
        """zm.conf failure is warning-level when no explicit creds provided."""
        import logging
        with caplog.at_level(logging.DEBUG, logger="pyzm.zm"):
            get_zm_db()
        assert any(r.levelno == logging.WARNING and "zm.conf" in r.message for r in caplog.records)

    @patch("pyzm.zm.db._read_zm_conf")
    def test_host_with_port(self, mock_conf, mock_connect):
        """host:port syntax is parsed correctly."""
        mock_conf.return_value = {
            "user": "u", "password": "p",
            "host": "dbhost:3307", "database": "zm",
        }

        get_zm_db()

        mock_connect.assert_called_once_with(
            host="dbhost", port=3307,
            user="u", password="p", database="zm",
            connection_timeout=10,
        )

    @patch("pyzm.zm.db._read_zm_conf")
    def test_host_with_socket(self, mock_conf, mock_connect):
        """host:/path/to/socket syntax is parsed correctly."""
        mock_conf.return_value = {
            "user": "u", "password": "p",
            "host": "localhost:/var/run/mysqld/mysqld.sock", "database": "zm",
        }

        get_zm_db()

        mock_connect.assert_called_once_with(
            user="u", password="p", database="zm",
            unix_socket="/var/run/mysqld/mysqld.sock",
            connection_timeout=10,
        )


class TestClientGetDb:
    """Tests for ZMClient._get_db() helper."""

    @patch("pyzm.client.ZMAPI")
    @patch("pyzm.zm.db.get_zm_db")
    def test_get_db_passes_config_creds(self, mock_get_zm_db, mock_zmapi_cls):
        mock_zmapi_cls.return_value = MagicMock()
        mock_get_zm_db.return_value = MagicMock()

        from pyzm.client import ZMClient
        client = ZMClient(
            api_url="https://zm.example.com/zm/api",
            db_user="myuser",
            db_password="mypass",
            db_host="myhost",
            db_name="mydb",
            conf_path="/custom/path",
        )

        client._get_db()

        mock_get_zm_db.assert_called_once_with(
            db_user="myuser",
            db_password="mypass",
            db_host="myhost",
            db_name="mydb",
            conf_path="/custom/path",
        )

    @patch("pyzm.client.ZMAPI")
    @patch("pyzm.zm.db.get_zm_db")
    def test_get_db_passes_none_when_no_overrides(self, mock_get_zm_db, mock_zmapi_cls):
        mock_zmapi_cls.return_value = MagicMock()
        mock_get_zm_db.return_value = MagicMock()

        from pyzm.client import ZMClient
        client = ZMClient(api_url="https://zm.example.com/zm/api")

        client._get_db()

        mock_get_zm_db.assert_called_once_with(
            db_user=None,
            db_password=None,
            db_host=None,
            db_name=None,
            conf_path=None,
        )

    @patch("pyzm.client.ZMAPI")
    @patch("pyzm.zm.db.get_zm_db")
    def test_get_db_from_config_object(self, mock_get_zm_db, mock_zmapi_cls):
        """DB creds from ZMClientConfig are passed through."""
        mock_zmapi_cls.return_value = MagicMock()
        mock_get_zm_db.return_value = MagicMock()

        from pydantic import SecretStr
        from pyzm.models.config import ZMClientConfig
        from pyzm.client import ZMClient

        cfg = ZMClientConfig(
            api_url="https://zm.example.com/zm/api",
            db_user="cfguser",
            db_password=SecretStr("cfgpass"),
            db_host="cfghost",
        )
        client = ZMClient(config=cfg)
        client._get_db()

        mock_get_zm_db.assert_called_once_with(
            db_user="cfguser",
            db_password="cfgpass",
            db_host="cfghost",
            db_name=None,
            conf_path=None,
        )


class TestResolveConfPath:
    """Tests for _resolve_conf_path() priority and auto-discovery (issue #54)."""

    def test_explicit_conf_path_wins(self, monkeypatch):
        """An explicit conf_path beats PYZM_CONFPATH and discovery."""
        monkeypatch.setenv("PYZM_CONFPATH", "/env/path")
        assert _resolve_conf_path("/explicit") == "/explicit"

    def test_env_var_wins_over_discovery(self, monkeypatch):
        """PYZM_CONFPATH is used when no explicit conf_path is given."""
        monkeypatch.setenv("PYZM_CONFPATH", "/env/path")
        assert _resolve_conf_path() == "/env/path"

    def test_autodiscovers_first_dir_with_zm_conf(self, monkeypatch, tmp_path):
        """Discovery returns the first search path that contains a zm.conf."""
        monkeypatch.delenv("PYZM_CONFPATH", raising=False)
        empty = tmp_path / "empty"
        has_conf = tmp_path / "config"
        empty.mkdir()
        has_conf.mkdir()
        (has_conf / "zm.conf").write_text("ZM_DB_NAME=zm\n")
        monkeypatch.setattr(
            "pyzm.zm.db._CONF_SEARCH_PATHS", (str(empty), str(has_conf))
        )
        assert _resolve_conf_path() == str(has_conf)

    def test_falls_back_to_first_path_when_none_found(self, monkeypatch, tmp_path):
        """With no zm.conf anywhere, fall back to the first search path."""
        monkeypatch.delenv("PYZM_CONFPATH", raising=False)
        a = tmp_path / "a"
        b = tmp_path / "b"
        a.mkdir()
        b.mkdir()
        monkeypatch.setattr("pyzm.zm.db._CONF_SEARCH_PATHS", (str(a), str(b)))
        assert _resolve_conf_path() == str(a)

    def test_get_zm_db_autodiscovers_conf(self, mock_connect, monkeypatch, tmp_path):
        """get_zm_db reads creds from a discovered zm.conf when no path given."""
        monkeypatch.delenv("PYZM_CONFPATH", raising=False)
        confdir = tmp_path / "config"
        confdir.mkdir()
        (confdir / "zm.conf").write_text(
            "ZM_DB_USER=disc_user\nZM_DB_PASS=p\nZM_DB_HOST=disc_host\nZM_DB_NAME=d\n"
        )
        monkeypatch.setattr(
            "pyzm.zm.db._CONF_SEARCH_PATHS", (str(tmp_path / "none"), str(confdir))
        )

        get_zm_db()

        call_kwargs = mock_connect.call_args[1]
        assert call_kwargs["user"] == "disc_user"
        assert call_kwargs["host"] == "disc_host"


_CONF = {"user": "u", "password": "p", "host": "dbhost", "database": "zm"}


class TestDriverSelection:
    """Which MySQL driver get_zm_db uses, and what happens without one (#85)."""

    @patch("pyzm.zm.db._read_zm_conf", return_value=dict(_CONF))
    def test_uses_pymysql_when_connector_missing(self, mock_conf, fake_pymysql):
        conn = get_zm_db()

        assert conn is fake_pymysql.connect.return_value
        fake_pymysql.connect.assert_called_once_with(
            host="dbhost", port=3306, user="u", password="p", database="zm",
            connect_timeout=10,
        )

    @patch("pyzm.zm.db._read_zm_conf", return_value=dict(_CONF))
    def test_prefers_installed_mysql_connector(self, mock_conf, fake_pymysql, fake_mysql_connector):
        """An upgraded install keeps the driver it already had."""
        conn = get_zm_db()

        assert conn is fake_mysql_connector.connect.return_value
        fake_pymysql.connect.assert_not_called()
        assert fake_mysql_connector.connect.call_args.kwargs["connection_timeout"] == 10

    @patch("pyzm.zm.db._read_zm_conf", return_value=dict(_CONF))
    def test_no_driver_returns_none_with_install_hint(self, mock_conf, no_mysql_driver, caplog):
        import logging
        with caplog.at_level(logging.WARNING, logger="pyzm.zm"):
            assert get_zm_db() is None
        assert any('pip install "pyzm[db]"' in r.message for r in caplog.records)

    @patch("pyzm.zm.db._read_zm_conf", return_value=dict(_CONF))
    def test_non_driver_error_on_connect_returns_none(self, mock_conf, fake_pymysql, caplog):
        """PyMySQL raises RuntimeError, not pymysql.Error, when MySQL 8 auth needs cryptography."""
        import logging
        fake_pymysql.connect.side_effect = RuntimeError("'cryptography' package is required")
        with caplog.at_level(logging.WARNING, logger="pyzm.zm"):
            assert get_zm_db() is None
        assert any("cryptography" in r.message for r in caplog.records)


class TestDictCursor:
    """dict_cursor returns dict rows from either driver."""

    def test_pymysql_connection_gets_dict_cursor_class(self, fake_pymysql):
        from pyzm.zm.db import dict_cursor
        conn = fake_pymysql.connect.return_value

        assert dict_cursor(conn) is conn.cursor_obj
        assert conn.cursor_classes == [fake_pymysql.cursors.DictCursor]

    def test_mysql_connector_connection_gets_dictionary_flag(self):
        from pyzm.zm.db import dict_cursor
        conn = MagicMock()

        dict_cursor(conn)

        conn.cursor.assert_called_once_with(dictionary=True)


class TestRealDrivers:
    """connect() against each real driver that's installed, so a kwarg the
    driver rejects fails here instead of hiding behind "DB connect failed"."""

    @pytest.mark.parametrize("module", ["pymysql", "mysql.connector"])
    def test_refused_connection_reports_driver_error(self, module, caplog):
        import logging
        from pyzm.zm import db
        driver = pytest.importorskip(module)

        with patch.object(db, "_load_driver", return_value=driver), \
                caplog.at_level(logging.WARNING, logger="pyzm.zm"):
            assert db.connect("127.0.0.1:1", "u", "p", "zm") is None

        assert any("2003" in r.getMessage() for r in caplog.records), caplog.text
