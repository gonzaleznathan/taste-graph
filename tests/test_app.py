"""Every view, run without a browser against a model built from the fixture."""

import json
from dataclasses import replace

import pytest
from streamlit.testing.v1 import AppTest

from src import config, recommend, small, ui
from src.recommend import METHODS

VIEWS = ["views/explore.py", "views/network.py", "views/comparison.py"]
PICKS = [1, 4, 7]


@pytest.fixture
def built(tmp_path, monkeypatch, model, cfg):
    shown = replace(model, cfg=config.load() | {"embedding": cfg["embedding"]})
    recommend.save(shown, tmp_path / "live", {"data_checksum": "fixture"})
    monkeypatch.setattr(config, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(ui, "EXAMPLES", {"Example": PICKS})
    return tmp_path


def open_view(view: str, liked=(), method="graph", disliked=()) -> AppTest:
    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60)
    app.session_state["liked"], app.session_state["disliked"] = list(liked), list(disliked)
    app.session_state["method"] = method
    app.run()
    if view != VIEWS[0]:
        app.switch_page(view).run()
        assert "TasteGraph" in app.sidebar.markdown[0].value   # the page ran inside app.py
    assert not app.exception, app.exception
    return app


def text(app: AppTest) -> str:
    return " ".join(str(e.value) for kind in ("title", "markdown", "caption", "info", "error", "warning") for e in getattr(app, kind))


def test_compact_model_is_used_when_the_full_one_is_absent(tmp_path, monkeypatch, model, cfg):
    shown = replace(model, cfg=config.load() | {"embedding": cfg["embedding"]})
    small.save(shown, tmp_path / "demo", 40, {"data_checksum": "fixture", "fitted_on": {}, "picks_in_common": {"graph": 0.95}})
    monkeypatch.setattr(config, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(config, "DEMO", tmp_path / "demo")
    liked = model.features.movies.nlargest(3, "likes")["movieId"].tolist()
    app = open_view(VIEWS[0], liked)
    assert "covers the 40 most-liked films" in text(app) and text(app).count("Score **") == 10


def test_missing_model_says_what_to_run(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(config, "DEMO", tmp_path / "demo")
    app = open_view(VIEWS[0])
    assert "not been built" in app.error[0].value and "build_artifacts.py" in app.code[0].value


@pytest.mark.parametrize("view", VIEWS)
def test_too_few_films_prompts_and_example_fills_them(built, view):
    app = open_view(view, liked=[1])
    assert "Pick 2 more films" in text(app)
    app.button(key="example Example").click().run()
    assert not app.exception and app.session_state["liked"] == PICKS and "Pick 2" not in text(app)


@pytest.mark.parametrize("method", METHODS)
def test_explore_lists_ten_unseen_films(built, method):
    app = open_view(VIEWS[0], PICKS, method, disliked=[2])
    assert text(app).count("Score **") == 10
    shown = text(app)
    assert "**10**" in shown and "**The Space Story 0 (1980)**" not in shown


@pytest.mark.parametrize("method", METHODS)
def test_network_draws_and_describes(built, method):
    app = open_view(VIEWS[1], PICKS, method)
    assert "**Group:**" in text(app) and ("fans in common**" in text(app) or "similar descriptions**" in text(app))


def test_comparison_shows_all_methods(built):
    app = open_view(VIEWS[2], PICKS)
    assert [s.value for s in app.subheader][:6] == list(METHODS.values())
    assert all(len(app.dataframe[i].value) == 10 for i in range(6))


def test_films_survive_a_visit_to_research_lab(built):
    app = open_view(VIEWS[0], PICKS)
    app.switch_page("views/research.py").run()
    assert not app.exception
    app.switch_page(VIEWS[0]).run()
    assert app.session_state["liked"] == PICKS and text(app).count("Score **") == 10
    # The browser rebuilds the picker empty unless this run tells it the value.
    assert app.sidebar.multiselect[0].proto.set_value and app.sidebar.multiselect[0].value


def test_research_lab_without_results(built, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "REPORTS", tmp_path / "none")
    app = open_view("views/research.py")
    assert "run_benchmark.py" in app.code[0].value


def test_research_lab_shows_the_saved_numbers():
    saved = json.loads((config.REPORTS / "metrics.json").read_text())
    app = open_view("views/research.py")
    graph = saved["stages"]["test"]["cohorts"]["all"]["methods"]["graph"]
    assert f"NDCG@10 {graph['ndcg']['mean']:.3f} against" in text(app)
    assert f"{saved['stages']['test']['cohorts']['all']['people']:,} people" in text(app)


def test_saved_benchmark_matches_current_settings():
    """The numbers on show were made with the settings in the repository."""
    saved, now = json.loads((config.REPORTS / "metrics.json").read_text()), config.load()
    for part in ("collaborative", "ease", "graph", "hybrid", "calibration", "catalog", "eligibility", "evaluation", "split"):
        assert saved["settings"][part] == now[part], part


def test_fallback_notice_appears_once(built):
    app = open_view(VIEWS[0], PICKS)
    assert sum("TF-IDF" in i.value for i in app.info) == 1
