import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["DISABLE_SCHEDULER"] = "1"


@pytest.fixture()
def temp_db(tmp_path, monkeypatch):
    from app import db
    from app.config import settings

    monkeypatch.setattr(settings, "DB_PATH", tmp_path / "test.db")
    db.init_db()
    return db
