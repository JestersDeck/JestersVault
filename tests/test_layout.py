"""The one-folder promise: all data under the working folder by default, and backups are restorable."""
import os, sqlite3, subprocess, sys, zipfile
from pathlib import Path

from jestersvault import config

ROOT = Path(__file__).resolve().parents[1]


def test_default_data_folder_is_inside_the_working_folder():
    env = {k: v for k, v in os.environ.items() if k not in ("JESTERSVAULT_DATA", "CARDVAULT_DATA")}
    out = subprocess.run([sys.executable, "-c", "from jestersvault import config; print(config.DATA_DIR)"],
                         cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout.strip()
    assert Path(out) == ROOT / "data"


def test_every_data_path_lives_under_the_data_folder(catalogue):
    config.ensure_dirs()
    for p in (config.DB_PATH, config.IMAGES_DIR, config.INDEX_DIR, config.SCANS_DIR, config.PHOTOS_DIR,
              config.MODELS_DIR, config.BACKUPS_DIR, config.TOKEN_PATH):
        assert config.DATA_DIR in p.parents, p
        if p.suffix == "":
            assert p.exists(), f"{p} should be created by ensure_dirs"


def test_backup_is_a_restorable_snapshot_without_the_big_downloads(catalogue, tmp_path):
    from jestersvault.backup import make_backup
    config.get_token()
    (config.PHOTOS_DIR / "m21_1.jpg").write_bytes(b"photo")
    out = make_backup(tmp_path)
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        assert "jestersvault.db" in names and "token.txt" in names and "test_photos/m21_1.jpg" in names
        assert not any(n.startswith(("images/", "index/")) for n in names), "re-downloadable data must be left out"
        z.extract("jestersvault.db", tmp_path / "restored")
    n = sqlite3.connect(tmp_path / "restored" / "jestersvault.db").execute("select count(*) from printings").fetchone()[0]
    assert n >= 40


def test_old_data_env_var_is_still_honoured(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "JESTERSVAULT_DATA"}
    env["CARDVAULT_DATA"] = str(tmp_path)
    out = subprocess.run([sys.executable, "-c", "from jestersvault import config; print(config.DATA_DIR)"],
                         cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout.strip()
    assert Path(out) == tmp_path


def test_old_database_is_renamed_once_with_nothing_lost(tmp_path, monkeypatch):
    old, new = tmp_path / "cardvault.db", tmp_path / "jestersvault.db"
    monkeypatch.setattr(config, "LEGACY_DB_PATH", old)
    monkeypatch.setattr(config, "DB_PATH", new)
    # a program that died without closing leaves its rows in the write-ahead log only
    subprocess.run([sys.executable, "-c",
                    "import os, sqlite3, sys; c = sqlite3.connect(sys.argv[1]); c.execute('pragma journal_mode=wal');"
                    "c.execute('create table t (x)'); c.execute('insert into t values (7)'); c.commit(); os._exit(0)",
                    str(old)], check=True)
    assert Path(str(old) + "-wal").stat().st_size > 0
    assert config.migrate_legacy_db() is True
    assert new.exists() and not old.exists()
    con = sqlite3.connect(new)
    assert con.execute("select x from t").fetchall() == [(7,)]
    con.close()
    assert config.migrate_legacy_db() is False


def test_migration_never_overwrites_the_new_database(tmp_path, monkeypatch):
    old, new = tmp_path / "cardvault.db", tmp_path / "jestersvault.db"
    old.write_bytes(b"old"), new.write_bytes(b"new")
    monkeypatch.setattr(config, "LEGACY_DB_PATH", old)
    monkeypatch.setattr(config, "DB_PATH", new)
    assert config.migrate_legacy_db() is False
    assert old.read_bytes() == b"old" and new.read_bytes() == b"new"
