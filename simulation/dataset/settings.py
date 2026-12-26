"""The four two-model settings in Table 1 (paper Appendix C.3)."""

N = 5000

# Each group is (number of problems, weaker success rate, stronger success rate).
SETTINGS = (
    ("1", ((N, 0.03, 0.20),)),
    ("2", ((N // 2, 0.03, 0.20), (N // 2, 0.15, 0.65))),
    ("3", ((N // 2, 0.03 * 0.1, 0.20 * 0.1), (N // 2, 0.15 * 0.1, 0.65 * 0.1))),
    ("4", ((N // 2, 1 / 256, 2 / 256), (N // 2, 1 - 2 / 256, 1 - 1 / 256))),
)
