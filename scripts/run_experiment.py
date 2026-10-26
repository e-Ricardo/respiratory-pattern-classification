"""Run one configuration with repeated stratified k-fold CV and save it to results/<name>.json.

Examples:
    python scripts/run_experiment.py --name baseline
    python scripts/run_experiment.py --name kernel15 --set kernel=15
    python scripts/run_experiment.py --name gap_l2 --set pool=gap l2=1e-4 early_stopping=True
    python scripts/run_experiment.py --name mlp --set model=mlp dropout=0.3
"""
import argparse
import ast
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")    # silence TensorFlow C++ info logs
import tensorflow as tf                                 # noqa: E402

tf.get_logger().setLevel("ERROR")                       # hide tf.function retracing warnings

from respclf.data import ROOT, load_dataset, per_sample_zscore
from respclf.evaluate import cross_validate


def parse_overrides(pairs):
    out = {}
    for pair in pairs:
        key, value = pair.split("=", 1)
        try:
            out[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key] = value          # plain strings such as pool=gap
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override entries of respclf.models.DEFAULT")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    X, y, classes = load_dataset()
    X = per_sample_zscore(X)[..., None]
    res = cross_validate(X, y, n_splits=args.folds, repeats=range(args.repeats),
                         **parse_overrides(args.set))
    res.update(name=args.name, classes=classes)

    out = ROOT / "results" / f"{args.name}.json"
    out.write_text(json.dumps(res, indent=2))
    m, s = res["mean"], res["std"]
    print(f"{args.name}: params={res['params']:,} | acc {m['accuracy']:.3f}±{s['accuracy']:.3f}"
          f" | macro F1 {m['f1_macro']:.3f}±{s['f1_macro']:.3f} | {res['seconds']:.0f}s")
    print(f"Saved {out.relative_to(ROOT)}")
