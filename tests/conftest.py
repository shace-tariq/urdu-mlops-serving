import pandas as pd
import pytest

WORDS = {
    "business": "بازار ڈالر شرح قرض کاروبار بینک",
    "science_tech": "سائنس تحقیق کمپیوٹر خلائی مشن ایپ",
    "sports": "کرکٹ میچ ٹیم کھلاڑی رن وکٹ",
}


def make_split(n: int = 20) -> pd.DataFrame:
    """Separable toy news: each class has its own words."""
    return pd.DataFrame(
        [{"text": f"{w} خبر {i}", "label": label} for label, w in WORDS.items() for i in range(n)]
    )


@pytest.fixture
def toy() -> pd.DataFrame:
    return make_split()


@pytest.fixture
def mlflow_tmp(tmp_path, monkeypatch):
    """A private MLflow store per test; the working directory holds its artifacts."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.chdir(tmp_path)
    return tmp_path
