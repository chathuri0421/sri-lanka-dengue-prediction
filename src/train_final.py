"""Fit the tuned model on every usable week and save it for the app.

The published test scores come from evaluate_test.py, whose model saw nothing
after 2023. This one uses the same settings with the newest data added.
"""
import json

from features import NUMERIC, ROOT, build, load
from tune_model import PARAMS, DengueModel, usable

MODEL = ROOT / "models/dengue_lightgbm.txt"
META = ROOT / "models/dengue_lightgbm.json"

if __name__ == "__main__":
    table = usable(build(load()))
    model = DengueModel(json.loads(PARAMS.read_text())).fit(table)
    MODEL.parent.mkdir(exist_ok=True)
    model.model.booster_.save_model(MODEL)
    META.write_text(json.dumps({
        "areas": model.areas, "inputs": NUMERIC + ["area"], "target_mode": model.mode,
        "rows": len(table), "last_week_learned": f"{table.target_week.max():%Y-%m-%d}"}, indent=2) + "\n")
    print(META.read_text())
