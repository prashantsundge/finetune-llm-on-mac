import json
import math
import sys


def load(path):
    return json.load(open(path))["results"]


a_path, b_path = sys.argv[1], sys.argv[2]
a, b = load(a_path), load(b_path)
assert [r["id"] for r in a] == [r["id"] for r in b], "the two runs used different questions"

total = len(a)
a_correct = sum(r["status"] == "correct" for r in a)
b_correct = sum(r["status"] == "correct" for r in b)
fixed = sum(x["status"] != "correct" and y["status"] == "correct" for x, y in zip(a, b))
broken = sum(x["status"] == "correct" and y["status"] != "correct" for x, y in zip(a, b))

# Sign test: if A and B were equally good, each changed question is a coin flip.
changed = fixed + broken
smaller = min(fixed, broken)
p = min(1.0, sum(math.comb(changed, i) for i in range(smaller + 1)) / 2 ** (changed - 1)) if changed else 1.0

print(f"A: {a_path}\n   {a_correct}/{total} = {100 * a_correct / total:.1f}%")
print(f"B: {b_path}\n   {b_correct}/{total} = {100 * b_correct / total:.1f}%")
print(f"B fixed {fixed} questions that A got wrong")
print(f"B broke {broken} questions that A got right")
print(f"Chance of a split this uneven if A and B were equally good: {p:.3f}")
print("Verdict:", "likely a real difference" if p < 0.05 else "could easily be chance")