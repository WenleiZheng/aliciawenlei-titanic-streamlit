from pathlib import Path

from streamlit.testing.v1 import AppTest

from app.model import FEATURES, evaluate, load_data, predict, train_model

PASSENGER = {"Pclass": 3, "Sex": "male", "Age": 30, "SibSp": 0, "Parch": 0, "Fare": 8.0}


def test_missing_age_is_handled_by_the_pipeline():
    df = load_data()
    assert df["Age"].isna().any()
    model = train_model(df)
    assert 0 < predict(model, {**PASSENGER, "Age": None}) < 1


def test_sex_and_class_move_the_prediction_as_in_the_data():
    model = train_model(load_data())
    base = predict(model, PASSENGER)
    assert predict(model, {**PASSENGER, "Sex": "female"}) > base
    assert predict(model, {**PASSENGER, "Pclass": 1}) > base


def test_model_beats_both_baselines():
    scores = evaluate(load_data())
    assert scores["model"]["accuracy"] > scores["sex_only"]["accuracy"]
    assert scores["sex_only"]["accuracy"] > scores["majority_class"]["accuracy"]
    assert "Name" not in FEATURES


def test_app_runs():
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app" / "main.py"), default_timeout=60)
    app.run()
    assert not app.exception
    assert app.metric[0].value.endswith("%")
