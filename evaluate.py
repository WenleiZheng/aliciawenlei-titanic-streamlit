"""Write the cross-validated scores to results/evaluation.json."""

import json
from pathlib import Path

from app.model import evaluate, load_data

out = Path(__file__).resolve().parent / "results" / "evaluation.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(evaluate(load_data()), indent=2) + "\n")
print(out.read_text())
