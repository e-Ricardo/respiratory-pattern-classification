"""Week 1: data audit (missing values, duplicates, near-duplicates). Writes results/audit.json."""
import json

from respclf.data import ROOT, audit, load_dataset

if __name__ == "__main__":
    X, y, classes = load_dataset()
    report = {"classes": classes, **audit(X, y)}
    out = ROOT / "results" / "audit.json"
    out.write_text(json.dumps(report, indent=2))
    for key, value in report.items():
        print(f"{key:30s} {value if not isinstance(value, list) or len(value) < 10 else f'{len(value)} items'}")
    print(f"\nSaved {out.relative_to(ROOT)}")
