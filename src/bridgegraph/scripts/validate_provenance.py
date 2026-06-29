import argparse

from bridgegraph.provenance.validation import load_events, validate_events
from bridgegraph.scripts.common import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--min-incidents", type=int, default=1)
    parser.add_argument("--min-categories", type=int, default=1)
    parser.add_argument("--out-report", required=True)
    parser.add_argument("--allow-single-source", action="store_true")
    args = parser.parse_args()

    report = validate_events(
        load_events(args.input),
        min_incidents=args.min_incidents,
        min_categories=args.min_categories,
        two_source_required=not args.allow_single_source,
    )
    write_json(args.out_report, report)
    if not report["valid"]:
        raise SystemExit("; ".join(report["errors"]))


if __name__ == "__main__":
    main()
