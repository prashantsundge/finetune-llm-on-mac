from rescore import fair_match

CASES = [
    ("identical results",
     [("CA", 700.3)], [("CA", 700.3)], True),
    ("extra label column is forgiven",
     [(700.3,)], [("CA", 700.3)], True),
    ("columns in another order",
     [("CA", 5), ("NY", 3)], [(5, "CA"), (3, "NY")], True),
    ("tiny decimal difference",
     [(2.5,)], [(2.50001,)], True),
    ("missing column is not forgiven",
     [("CA", 700.3)], [(700.3,)], False),
    ("values attached to the wrong rows",
     [("Tokyo", 5), ("Seoul", 3)], [("Tokyo", 3), ("Seoul", 5)], False),
    ("extra column that changes the grouping (more rows)",
     [("CA", 30), ("NY", 20)], [("CA", 1, 10), ("CA", 2, 20), ("NY", 3, 20)], False),
    ("duplicate rows must be kept, not merged",
     [(1,), (1,), (2,)], [(1, "a"), (2, "b"), (2, "c")], False),
    ("duplicate rows present in both",
     [(1,), (1,), (2,)], [(1, "a"), (1, "b"), (2, "c")], True),
    ("tied columns: an extra column holds the same values in another order",
     [(1, 2), (2, 3), (3, 1)], [(2, 1, 2), (1, 2, 3), (3, 3, 1)], True),
    ("tied columns but no correct pairing exists",
     [(1, 2), (2, 3), (3, 1)], [(1, 1, 9), (2, 2, 9), (3, 3, 9)], False),
    ("crashed query",
     [(1,)], None, False),
]

failed = 0
for name, gold, pred, expected in CASES:
    got = fair_match(gold, pred)
    mark = "PASS" if got == expected else "FAIL"
    failed += got != expected
    print(f"{mark}  {name}")
print(f"\n{len(CASES) - failed} of {len(CASES)} passed")
raise SystemExit(1 if failed else 0)