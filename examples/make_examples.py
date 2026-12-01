"""Regenerate the example task, regression, replay, and fixture files.

Expected outputs are computed by running the trusted reference solutions here,
on the controller side. The fixture files are canned "model completions" for
dry runs: they let the whole control flow run without a GPU and without
pretending any inference or training happened.

    python examples/make_examples.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent

# family, task_id, prompt, mode, reference, wrong, public_inputs, hidden_inputs
F = "function"
TASKS = [
    ("arith", "arith/add", "Return the sum of integers a and b.", F,
     "def solve(a, b):\n    return a + b\n", "def solve(a, b):\n    return a - b\n",
     [[1, 2]], [[-5, 5], [100, 23], [0, 0]]),
    ("arith", "arith/mul", "Return the product of integers a and b.", F,
     "def solve(a, b):\n    return a * b\n", "def solve(a, b):\n    return a + b\n",
     [[3, 4]], [[2, 2], [-3, 7], [0, 9]]),
    ("strings", "strings/reverse", "Return the string s reversed.", F,
     "def solve(s):\n    return s[::-1]\n", "def solve(s):\n    return s\n",
     [["abc"]], [["racecar!"], [""], ["hello world"]]),
    ("strings", "strings/count_upper", "Return how many uppercase letters are in s.", F,
     "def solve(s):\n    return sum(c.isupper() for c in s)\n", "def solve(s):\n    return len(s)\n",
     [["AbC"]], [["hello"], ["HELLO world"], [""]]),
    ("palin", "palin/exact", "Return True if s reads the same forwards and backwards.", F,
     "def solve(s):\n    return s == s[::-1]\n", "def solve(s):\n    return True\n",
     [["aba"]], [["abc"], [""], ["abba"], ["ab"]]),
    ("palin", "palin/casefold", "Return True if s is a palindrome ignoring case.", F,
     "def solve(s):\n    t = s.lower()\n    return t == t[::-1]\n", "def solve(s):\n    return s == s[::-1]\n",
     [["Aba"]], [["AbBa"], ["abc"], ["Xx"]]),
    ("letters", "letters/vowels", "Return the number of vowels (aeiou, case-insensitive) in s.", F,
     "def solve(s):\n    return sum(c in 'aeiou' for c in s.lower())\n", "def solve(s):\n    return sum(c in 'aeiou' for c in s)\n",
     [["hello"]], [["AEIOU"], ["xyz"], ["Banana"]]),
    ("letters", "letters/consonants", "Return the number of ASCII consonant letters in s.", F,
     "def solve(s):\n    return sum(c.isalpha() and c.isascii() and c.lower() not in 'aeiou' for c in s)\n",
     "def solve(s):\n    return sum(c.isalpha() for c in s)\n",
     [["hello"]], [["AEIOU"], ["xyz!"], ["Banana"]]),
    ("numtheory", "numtheory/gcd", "Return the greatest common divisor of positive integers a and b.", F,
     "def solve(a, b):\n    while b:\n        a, b = b, a % b\n    return a\n", "def solve(a, b):\n    return min(a, b)\n",
     [[12, 18]], [[7, 13], [100, 75], [9, 6]]),
    ("numtheory", "numtheory/lcm", "Return the least common multiple of positive integers a and b.", F,
     "def solve(a, b):\n    x, y = a, b\n    while y:\n        x, y = y, x % y\n    return a * b // x\n",
     "def solve(a, b):\n    return a * b\n", [[4, 6]], [[3, 5], [12, 18], [7, 7]]),
    ("seq", "seq/fib", "Return the n-th Fibonacci number with fib(0)=0, fib(1)=1.", F,
     "def solve(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
     "def solve(n):\n    return n\n", [[5]], [[0], [1], [10], [30]]),
    ("seq", "seq/trib", "Return the n-th Tribonacci number with t(0)=0, t(1)=0, t(2)=1.", F,
     "def solve(n):\n    a, b, c = 0, 0, 1\n    for _ in range(n):\n        a, b, c = b, c, a + b + c\n    return a\n",
     "def solve(n):\n    return 1\n", [[4]], [[0], [2], [10]]),
    ("subarray", "subarray/max", "Return the maximum sum of a non-empty contiguous subarray of xs.", F,
     "def solve(xs):\n    best = cur = xs[0]\n    for x in xs[1:]:\n        cur = max(x, cur + x)\n        best = max(best, cur)\n    return best\n",
     "def solve(xs):\n    return sum(xs)\n", [[[1, -2, 3, 4]]], [[[-3, -1, -2]], [[5, -9, 6, 1]], [[2]]]),
    ("subarray", "subarray/min", "Return the minimum sum of a non-empty contiguous subarray of xs.", F,
     "def solve(xs):\n    best = cur = xs[0]\n    for x in xs[1:]:\n        cur = min(x, cur + x)\n        best = min(best, cur)\n    return best\n",
     "def solve(xs):\n    return min(xs)\n", [[[1, -2, 3, -4]]], [[[3, 1, 2]], [[-5, 9, -6, -1]], [[2]]]),
    ("order", "order/second_largest", "Return the second largest distinct value in xs (at least two distinct values).", F,
     "def solve(xs):\n    return sorted(set(xs))[-2]\n", "def solve(xs):\n    return sorted(xs)[-2]\n",
     [[[1, 3, 2]]], [[[5, 5, 4]], [[-1, -2]], [[9, 1, 9, 8]]]),
    ("order", "order/second_smallest", "Return the second smallest distinct value in xs (at least two distinct values).", F,
     "def solve(xs):\n    return sorted(set(xs))[1]\n", "def solve(xs):\n    return sorted(xs)[1]\n",
     [[[3, 1, 2]]], [[[1, 1, 4]], [[-1, -2]], [[9, 1, 1, 8]]]),
    ("rle", "rle/encode", "Run-length encode s as a list of [char, count] pairs.", F,
     "def solve(s):\n    out = []\n    for c in s:\n        if out and out[-1][0] == c:\n            out[-1][1] += 1\n        else:\n            out.append([c, 1])\n    return out\n",
     "def solve(s):\n    return [[c, 1] for c in s]\n", [["aab"]], [["aaabcc"], [""], ["abc"]]),
    ("rle", "rle/decode", "Decode a list of [char, count] pairs into a string.", F,
     "def solve(pairs):\n    return ''.join(c * n for c, n in pairs)\n", "def solve(pairs):\n    return ''.join(c for c, n in pairs)\n",
     [[[["a", 2], ["b", 1]]]], [[[["x", 3]]], [[]], [[["a", 1], ["b", 2], ["c", 3]]]]),
    ("anagram", "anagram/check", "Return True if a and b are anagrams of each other.", F,
     "def solve(a, b):\n    return sorted(a) == sorted(b)\n", "def solve(a, b):\n    return len(a) == len(b)\n",
     [["listen", "silent"]], [["abc", "abd"], ["", ""], ["aab", "aba"]]),
    ("anagram", "anagram/freq", "Return a dict mapping each character in s to its count.", F,
     "def solve(s):\n    d = {}\n    for c in s:\n        d[c] = d.get(c, 0) + 1\n    return d\n", "def solve(s):\n    return {c: 1 for c in s}\n",
     [["aab"]], [["hello"], [""], ["zzz"]]),
    ("stdio", "stdio/sum_lines", "Read integers, one per line, and print their sum.", "stdio",
     "import sys\nprint(sum(int(x) for x in sys.stdin if x.strip()))\n", "print(0)\n",
     ["1\n2\n"], ["5\n-5\n7\n", "10\n", "1\n1\n1\n1\n"]),
    ("stdio", "stdio/max_line", "Read integers, one per line, and print the largest.", "stdio",
     "import sys\nprint(max(int(x) for x in sys.stdin if x.strip()))\n", "import sys\nprint(int(sys.stdin.readline()))\n",
     ["1\n2\n"], ["5\n-5\n7\n", "10\n", "-1\n-3\n"]),
    ("primes", "primes/count_below", "Return how many primes are strictly less than n.", F,
     "def solve(n):\n    if n < 3:\n        return 0\n    s = [True] * n\n    s[0] = s[1] = False\n    for i in range(2, int(n ** 0.5) + 1):\n        if s[i]:\n            s[i*i::i] = [False] * len(s[i*i::i])\n    return sum(s)\n",
     "def solve(n):\n    return n // 2\n", [[10]], [[2], [3], [100], [1000]]),
    ("primes", "primes/is_prime", "Return True if n is prime.", F,
     "def solve(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True\n",
     "def solve(n):\n    return n % 2 == 1\n", [[7]], [[1], [9], [97], [2]]),
]

REGRESSION = [
    ("regression/sort", "Return xs sorted ascending.", "def solve(xs):\n    return sorted(xs)\n",
     "def solve(xs):\n    return xs\n", [[[3, 1, 2]]], [[[5, -1, 0]], [[]], [[2, 2, 1]]], None),
    ("regression/abs_sum", "Return the sum of absolute values of xs.", "def solve(xs):\n    return sum(abs(x) for x in xs)\n",
     "def solve(xs):\n    return sum(xs)\n", [[[1, -2]]], [[[-3, -4]], [[]], [[5, -5, 5]]], None),
    ("regression/word_count", "Return the number of whitespace-separated words in s.", "def solve(s):\n    return len(s.split())\n",
     "def solve(s):\n    return s.count(' ')\n", [["a b"]], [["  hello   world  "], [""], ["one"]], None),
    ("regression/c_to_f", "Convert Celsius c to Fahrenheit.", "def solve(c):\n    return c * 9 / 5 + 32\n",
     "def solve(c):\n    return c + 32\n", [[100]], [[0], [-40], [37.5]], 1e-6),
]

REPLAY = [
    ("Write a Python function `square(x)` returning x squared.", "def square(x):\n    return x * x"),
    ("Write a Python function `is_even(n)` returning True for even n.", "def is_even(n):\n    return n % 2 == 0"),
    ("Write a Python function `head(xs)` returning the first element or None.", "def head(xs):\n    return xs[0] if xs else None"),
    ("Write a Python function `clamp(x, lo, hi)`.", "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))"),
    ("Write a Python function `flatten(xss)` for one level of nesting.", "def flatten(xss):\n    return [x for xs in xss for x in xs]"),
    ("Write a Python function `unique(xs)` preserving order.", "def unique(xs):\n    return list(dict.fromkeys(xs))"),
]


def run_ref(code, mode, inp):
    if mode == "function":
        ns = {}
        exec(code, ns)
        return ns["solve"](*json.loads(json.dumps(inp)))
    import contextlib, io, sys
    buf, old = io.StringIO(), sys.stdin
    sys.stdin = io.StringIO(inp)
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, {"__name__": "__main__"})
    finally:
        sys.stdin = old
    return buf.getvalue().strip()


def block(code, comment=""):
    body = (f"# {comment}\n" if comment else "") + code
    return f"Here is my solution.\n\n```python\n{body}```\n"


def main():
    tasks, fixtures_good, fixtures_bad = [], [], []
    for fam, tid, prompt, mode, ref, wrong, pub, hid in TASKS:
        tasks.append({"task_id": tid, "family": fam, "prompt": prompt, "mode": mode, "entry_point": "solve",
                      "version": 1,
                      "public_tests": [{"input": i, "output": run_ref(ref, mode, i)} for i in pub],
                      "hidden_tests": [{"input": i, "output": run_ref(ref, mode, i)} for i in hid]})
        # Incumbent/base behaviour: greedy sample (index 0) is wrong; the group is mixed.
        star = [block(wrong), block(ref), block(ref, "same solution, different comment"), block(wrong, "v2")]
        fixtures_good.append({"task_id": tid, "model": "*", "completions": star})
        fixtures_bad.append({"task_id": tid, "model": "*", "completions": star})
        fixtures_good.append({"task_id": tid, "model": "round:1", "completions": [block(ref)]})
        fixtures_bad.append({"task_id": tid, "model": "round:1", "completions": [block(wrong)]})
    regression = []
    for tid, prompt, ref, wrong, pub, hid, tol in REGRESSION:
        def case(i):
            c = {"input": i, "output": run_ref(ref, "function", i)}
            if tol:
                c["abs_tol"] = tol
            return c
        regression.append({"task_id": tid, "family": tid, "prompt": prompt, "mode": "function", "entry_point": "solve",
                           "version": 1, "public_tests": [case(i) for i in pub], "hidden_tests": [case(i) for i in hid]})
        fixtures_good.append({"task_id": tid, "model": "*", "completions": [block(ref)]})
        fixtures_bad.append({"task_id": tid, "model": "*", "completions": [block(ref)]})
        # The forced-bad candidate also breaks the fixed regression suite.
        fixtures_bad.append({"task_id": tid, "model": "round:1", "completions": [block(wrong)]})

    def dump(name, rows):
        with open(HERE / name, "w") as f:
            for r in rows:
                f.write(json.dumps(r, sort_keys=True) + "\n")

    dump("tasks.jsonl", tasks)
    dump("regression.jsonl", regression)
    dump("replay.jsonl", [{"prompt": p, "completion": f"```python\n{c}\n```"} for p, c in REPLAY])
    dump("fixtures_good.jsonl", fixtures_good)
    dump("fixtures_bad.jsonl", fixtures_bad)
    print(f"{len(tasks)} tasks, {len(regression)} regression tasks, {len(REPLAY)} replay rows")


if __name__ == "__main__":
    main()
