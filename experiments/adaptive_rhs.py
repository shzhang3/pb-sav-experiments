"""Count accepted Woodbury right-hand sides and match the two 0.99 rules to SAV."""

import csv
from collections import Counter
from adaptive_ch import CHGrid, integrate
from allen_cahn import RESULTS, write_rows


def accepted_counts():
    counts = Counter()
    with (RESULTS / "adaptive_history.csv").open() as f:
        for row in csv.DictReader(f):
            counts[row["direction"],row["tau"],row["steps"]] += 1 + int(row["active_groups"])
    return counts


def main():
    counts = accepted_counts()
    mesh = CHGrid()
    rows = []
    with (RESULTS / "adaptive_sensitivity.csv").open() as f:
        for row in csv.DictReader(f):
            if row["tau"] != "0.99":
                continue
            n = int(row["steps"])
            count = counts[row["direction"],row["tau"],row["steps"]]
            assert count == round(n*(1+float(row["mean_groups"])))
            # Use the greatest integer number of SAV steps within the same count.
            sav_n = count//2
            field, _ = integrate(mesh,sav_n,"fixed1",0.99)
            rows.append(dict(direction=row["direction"],tau=0.99,adaptive_steps=n,
                             adaptive_accepted_rhs=count,adaptive_final_l2=row["final_l2"],
                             sav_steps=sav_n,sav_rhs=2*sav_n,sav_final_l2=mesh.l2(field-mesh.exact)))
    write_rows("adaptive_matched_rhs.csv",rows)


if __name__ == "__main__":
    main()
