# The present code is developed during a contest called « HI!CKATHON » organized at the
# request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi ! PARIS Center
# License: LGPL v3
"""Independence check of the additions of #68 (length) and #69 (-valence on English). Prints aggregates only.

    python src/check_68_69.py
"""
import numpy as np
import pandas as pd

from build_68 import BASE, A, length_signal, new_part, z
from build_69 import negval_en_signal


def main():
    base = pd.read_csv(BASE, dtype={"id": str})
    b = z(base[A])
    _, c, _ = length_signal(base["id"])
    x, fr = negval_en_signal(base["id"])
    u68, _ = new_part(c, b)
    u69, _ = new_part(x, b)
    en = ~fr
    print(f"corr(addition #68, addition #69): all rows {np.corrcoef(u68, u69)[0, 1]:+.4f}; "
          f"English-speaking {np.corrcoef(u68[en], u69[en])[0, 1]:+.4f}")
    f68 = pd.read_csv(BASE.parent / "submission_68_lengthA.csv", dtype={"id": str})
    f69 = pd.read_csv(BASE.parent / "submission_69_negvalEN.csv", dtype={"id": str})
    print(f"corr(A #68, A #69) = {np.corrcoef(f68[A], f69[A])[0, 1]:.4f}")


if __name__ == "__main__":
    main()
