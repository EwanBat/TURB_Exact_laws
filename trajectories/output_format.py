"""Format shared by the quantities, terms and laws files."""

# Single precision (about 7 digits) and the fastest gzip level.
H5_OPTIONS = {"dtype": "float32", "compression": "gzip", "compression_opts": 1, "shuffle": True}

HALF_LAGS_WARNING = (
    "half_lags = True: only the lags 0 to n_points/2 are saved in the terms and laws files. "
    "The other half cannot be recovered without a new run. It is a copy of the first half "
    "for 1 satellite only; for 4 or 9 satellites it is lag -l, which holds different values."
)
