"""Convert Krackhardt's high-tech managers data from the NetData R package to CSV.

The CSV files in data/ are already committed, so you only need this script if
you want to rebuild them from the original source.

Source: NetData R package (CRAN, GPL-2), file data/kracknets.rda,
mirrored at https://github.com/cran/NetData

Usage:
    pip install pyreadr
    python scripts/prepare_data.py path/to/kracknets.rda
"""

import sys
from pathlib import Path

import pyreadr

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main(rda_path: str) -> None:
    tables = pyreadr.read_r(rda_path)

    ties = tables["krack_full_data_frame"]
    ties = ties[ties["ego"] != ties["alter"]]  # drop self-pairs
    ties = ties.rename(
        columns={
            "advice_tie": "advice",
            "friendship_tie": "friendship",
            "reports_to_tie": "reports_to",
        }
    )
    ties.to_csv(DATA_DIR / "krackhardt_ties.csv", index=False)

    attrs = tables["attributes"].reset_index().rename(columns={"rownames": "id"})
    attrs.columns = [c.lower() for c in attrs.columns]
    attrs["id"] = attrs["id"].astype(int)
    attrs.to_csv(DATA_DIR / "krackhardt_attributes.csv", index=False)

    print(f"Wrote {len(ties)} dyads and {len(attrs)} managers to {DATA_DIR}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
