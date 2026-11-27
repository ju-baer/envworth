"""ENVWORTH environment pack: 26 procedural, verifiable text environments with a difficulty knob.
20 'train' environments (the atlas) + 6 'holdout' environments (never trained on; used as targets).
Every item is a pure function of (namespace, env, difficulty, index) -> unlimited data, disjoint splits by construction.
Pure python, no GPU, no dependencies. Add an environment = write one `g_*(rng, d) -> (question, answer)` and register it."""
from __future__ import annotations
import math, random, re, string
from dataclasses import dataclass, asdict

LET = string.ascii_lowercase
INSTR = "Solve the problem. Think step by step, then give the final answer inside <answer></answer> tags."


@dataclass
class Item:
    env: str
    difficulty: int
    idx: int
    question: str
    answer: str

    def to_dict(self):
        return asdict(self)


def norm(s):
    s = str(s).strip()
    t = s.replace(",", "")
    if re.fullmatch(r"-?\d+", t):
        return str(int(t))
    return re.sub(r"[\s()\[\]'\"`]", "", s).lower().strip(".")


def _ord(k):
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(k, f"{k}th")


# ------------------------------------------------------------------ numeric
def g_arith(rng, d):
    nums = [rng.randint(2, 12) for _ in range(d + 1)]
    ops = [rng.choices(["+", "-", "*"], weights=[4, 3, 3])[0] for _ in range(d)]

    def build(ns, os_):
        if len(ns) == 1:
            return str(ns[0])
        k = rng.randrange(len(os_))
        return "(" + build(ns[:k + 1], os_[:k]) + f" {os_[k]} " + build(ns[k + 1:], os_[k + 1:]) + ")"
    e = build(nums, ops)[1:-1]
    return f"Compute the value of: {e}", str(eval(e, {"__builtins__": {}}, {}))


def g_modchain(rng, d):
    m = rng.randint(5, 9 + 3 * d)
    x = rng.randint(2, 3 * m)
    v, steps = x, []
    for _ in range(d + 1):
        k = rng.randint(2, 9)
        if rng.random() < 0.5:
            v = (v + k) % m; steps.append(f"add {k}")
        else:
            v = (v * k) % m; steps.append(f"multiply by {k}")
    return (f"Start with the number {x}. Perform these steps in order: " + "; ".join(steps) +
            f". After every step, replace the number by its remainder when divided by {m}. What is the final number?"), str(v)


def g_baseconv(rng, d):
    n = rng.randint(2 ** (d + 1), 2 ** (d + 3))
    mode = rng.choice(["d2b", "b2d", "d2h"])
    if mode == "d2b":
        return f"Convert the decimal number {n} to binary.", bin(n)[2:]
    if mode == "b2d":
        return f"Convert the binary number {bin(n)[2:]} to decimal.", str(n)
    return f"Convert the decimal number {n} to hexadecimal (lowercase, no prefix).", format(n, "x")


def g_gcd(rng, d):
    g = rng.randint(2, 9)
    a, b = g * rng.randint(2, 3 + d), g * rng.randint(2, 3 + d)
    if rng.random() < 0.5:
        return f"What is the greatest common divisor of {a} and {b}?", str(math.gcd(a, b))
    return f"What is the least common multiple of {a} and {b}?", str(a * b // math.gcd(a, b))


def _poly(coefs):
    terms = []
    for k in range(len(coefs) - 1, -1, -1):
        c = coefs[k]
        if c == 0:
            continue
        body = (str(abs(c)) if (abs(c) != 1 or k == 0) else "") + ("x" if k >= 1 else "") + (f"^{k}" if k >= 2 else "")
        terms.append(("- " if c < 0 else "+ ") + body)
    s = " ".join(terms)
    return s[2:] if s.startswith("+ ") else "-" + s[2:] if s.startswith("- ") else s


def g_polyeval(rng, d):
    deg = min(1 + d // 2, 4)
    coefs = [rng.randint(-5, 9) for _ in range(deg + 1)]
    coefs[-1] = rng.choice([1, 2, 3, -1, -2, 4])
    x = rng.randint(-3, 4)
    return f"Evaluate {_poly(coefs)} at x = {x}.", str(sum(c * x ** k for k, c in enumerate(coefs)))


# ------------------------------------------------------------------ state tracking
def g_track(rng, d):
    letters = list(LET); rng.shuffle(letters)
    n = d + 2
    chain, dis = letters[:n], letters[n:n + 2]
    vals, lines = {chain[0]: rng.randint(1, 20)}, [f"{chain[0]} = " + "{}"]
    lines = [f"{chain[0]} = {vals[chain[0]]}"]
    for i in range(1, n):
        op = rng.choice(["+", "-", "*"])
        if i >= 2 and rng.random() < 0.3:
            other = chain[rng.randrange(i - 1)]; rhs, ov = other, vals[other]
        else:
            ov = rng.randint(2, 9); rhs = str(ov)
        vals[chain[i]] = eval(f"{vals[chain[i-1]]} {op} {ov}")
        lines.append(f"{chain[i]} = {chain[i-1]} {op} {rhs}")
    p0 = rng.randint(0, len(lines)); lines.insert(p0, f"{dis[0]} = {rng.randint(1, 20)}")
    p1 = rng.randint(p0 + 1, len(lines)); lines.insert(p1, f"{dis[1]} = {dis[0]} + {rng.randint(1, 9)}")
    return ("These assignments are executed in order:\n" + "\n".join(lines) + f"\n\nWhat is the value of {chain[-1]}?"), str(vals[chain[-1]])


def g_perm(rng, d):
    n = min(4 + d // 2, 8)
    items = rng.sample(["apple", "pear", "plum", "fig", "lime", "kiwi", "date", "peach"], n)
    boxes, swaps = items[:], []
    for _ in range(d + 1):
        i, j = rng.sample(range(n), 2)
        boxes[i], boxes[j] = boxes[j], boxes[i]; swaps.append(f"swap the contents of box {i+1} and box {j+1}")
    t = rng.randint(1, n)
    init = ", ".join(f"box {k+1} holds {items[k]}" for k in range(n))
    return f"There are {n} boxes. Initially {init}. Then, in order: " + "; ".join(swaps) + f". What does box {t} hold at the end?", boxes[t - 1]


def g_stack(rng, d):
    ops, st = [], []
    for _ in range(2 * d + 2):
        if st and rng.random() < 0.4:
            ops.append("pop"); st.pop()
        else:
            x = rng.randint(1, 20); ops.append(f"push {x}"); st.append(x)
    if not st:
        ops.append("push 7"); st.append(7)
    return "Start with an empty stack. Operations in order: " + ", ".join(ops) + ". (pop removes the top element.) What is the top element of the stack at the end?", str(st[-1])


# ------------------------------------------------------------------ list / sequence
def g_listops(rng, d):
    for _ in range(80):
        cur = [rng.randint(1, 30) for _ in range(rng.randint(6, 9))]
        start, steps, ok = cur[:], [], True
        for _ in range(d):
            kind = rng.choice(["rm_even", "rm_odd", "add", "mul", "rev", "sort", "first", "gt"])
            if kind == "rm_even": cur = [x for x in cur if x % 2]; steps.append("Remove all even numbers.")
            elif kind == "rm_odd": cur = [x for x in cur if x % 2 == 0]; steps.append("Remove all odd numbers.")
            elif kind == "add": k = rng.randint(1, 9); cur = [x + k for x in cur]; steps.append(f"Add {k} to every element.")
            elif kind == "mul": k = rng.randint(2, 3); cur = [x * k for x in cur]; steps.append(f"Multiply every element by {k}.")
            elif kind == "rev": cur = cur[::-1]; steps.append("Reverse the list.")
            elif kind == "sort": cur = sorted(cur); steps.append("Sort the list in ascending order.")
            elif kind == "first": k = rng.randint(2, 5); cur = cur[:k]; steps.append(f"Keep only the first {k} elements.")
            else: t = rng.randint(5, 40); cur = [x for x in cur if x > t]; steps.append(f"Keep only elements greater than {t}.")
            if not cur:
                ok = False; break
        if ok:
            break
    else:
        start, cur, steps = [3, 5, 8, 13, 21, 34], [34, 21, 13, 8, 5, 3], ["Reverse the list."] * d
    fin = rng.choice(["sum", "max", "min", "count"])
    ans = {"sum": sum(cur), "max": max(cur), "min": min(cur), "count": len(cur)}[fin]
    ftxt = {"sum": "the sum of the final list", "max": "the largest element of the final list",
            "min": "the smallest element of the final list", "count": "the number of elements in the final list"}[fin]
    return f"Start with the list {start}. Apply these operations in order:\n" + "\n".join(f"{i+1}. {s}" for i, s in enumerate(steps)) + f"\n\nWhat is {ftxt}?", str(ans)


def g_kth(rng, d):
    nums = rng.sample(range(1, 60), 5 + d)
    T = rng.randint(5, 25)
    cand = sorted(x for x in nums if x > T)
    if len(cand) < 2:
        T, cand = 0, sorted(nums)
    k = rng.randint(1, min(len(cand), 3 + d // 3))
    return f"Consider the numbers {nums}. Among those greater than {T}, what is the {_ord(k)} smallest?", str(cand[k - 1])


def g_seqnext(rng, d):
    kind = rng.choice(["arith", "geom"] if d <= 3 else ["quad", "fib", "alt"])
    if kind == "arith":
        a, s = rng.randint(-5, 20), rng.randint(2, 9 + d); t = [a + s * i for i in range(6)]
    elif kind == "geom":
        a, r = rng.randint(1, 5), rng.randint(2, 3); t = [a * r ** i for i in range(5)]
    elif kind == "quad":
        a, d1, c = rng.randint(0, 9), rng.randint(1, 5), rng.randint(1, 3); t = [a + d1 * i + c * i * (i - 1) // 2 for i in range(6)]
    elif kind == "fib":
        x0, x1 = rng.randint(1, 5), rng.randint(1, 5); t = [x0, x1]
        while len(t) < 7: t.append(t[-1] + t[-2])
    else:
        a, p, q = rng.randint(1, 9), rng.randint(2, 6), rng.randint(2, 6); t = [a]
        while len(t) < 7: t.append(t[-1] + (p if len(t) % 2 else q))
    return f"What is the next number in the sequence {', '.join(map(str, t[:-1]))}, ...?", str(t[-1])


def g_sortpos(rng, d):
    nums = rng.sample(range(1, 100), 4 + d)
    x, order = rng.choice(nums), rng.choice(["ascending", "descending"])
    s = sorted(nums, reverse=(order == "descending"))
    return f"The numbers are {nums}. Sort them in {order} order. At what position (counting from 1) is {x}?", str(s.index(x) + 1)


# ------------------------------------------------------------------ strings
def g_counting(rng, d):
    L, alpha = 8 + 3 * d, "abcd"[:3 if d < 4 else 4]
    s = "".join(rng.choice(alpha) for _ in range(L))
    if d < 5:
        ch = rng.choice(alpha)
        return f"How many times does the letter '{ch}' appear in the string \"{s}\"?", str(s.count(ch))
    pair = rng.choice(alpha) + rng.choice(alpha)
    return f"How many times does the substring \"{pair}\" occur in \"{s}\"? (Overlapping occurrences count.)", str(sum(s[i:i + 2] == pair for i in range(L - 1)))


def g_caesar(rng, d):
    n, k = min(3 + d // 2, 9), rng.randint(1, 9)
    w = "".join(rng.choice(LET) for _ in range(n))
    enc = "".join(LET[(LET.index(c) + k) % 26] for c in w)
    return f"A Caesar cipher shifts every letter forward by {k} positions (z wraps around to a). The encrypted text is \"{enc}\". What is the original text?", w


def g_rle(rng, d):
    prev, parts, dec = "", [], ""
    for _ in range(min(d + 1, 8)):
        c = rng.choice([x for x in "abcdefg" if x != prev]); n = rng.randint(1, 4)
        parts.append(f"{c}{n}"); dec += c * n; prev = c
    k = rng.randint(1, len(dec))
    return f"The run-length encoded string \"{''.join(parts)}\" expands to a string (each letter is followed by its repeat count). What is character number {k} (counting from 1) of the expanded string?", dec[k - 1]


def _balanced(s):
    st, pair = [], {")": "(", "]": "[", "}": "{"}
    for c in s:
        if c in "([{": st.append(c)
        elif not st or st.pop() != pair[c]: return False
    return not st


def g_parens(rng, d):
    types = ["()"] if d < 5 else ["()", "[]", "{}"]

    def dyck(n):
        if n == 0: return ""
        k = rng.randint(0, n - 1); t = rng.choice(types)
        return t[0] + dyck(k) + t[1] + dyck(n - 1 - k)
    want = rng.random() < 0.5
    for _ in range(40):
        s = dyck(d + 2)
        if not want:
            i = rng.randrange(len(s) - 1); op = rng.choice(["swap", "drop", "flip"])
            if op == "swap": s = s[:i] + s[i + 1] + s[i] + s[i + 2:]
            elif op == "drop": s = s[:i] + s[i + 1:]
            else: s = s[:i] + rng.choice("()[]{}" if d >= 5 else "()") + s[i + 1:]
        if _balanced(s) == want:
            break
    return f"Is the bracket string \"{s}\" balanced (every bracket closed in the correct order)? Answer True or False.", str(_balanced(s))


# ------------------------------------------------------------------ logic / ordering
def g_logic(rng, d):
    names = list("ABCDEFGH")[:min(d + 2, 8)]

    def build(k):
        if k == 0: return rng.choice(names)
        op = rng.choice(["and", "or", "not"])
        if op == "not": return f"(not {build(k - 1)})"
        a = rng.randint(0, k - 1)
        return f"({build(a)} {op} {build(k - 1 - a)})"
    want = rng.random() < 0.5
    for _ in range(60):
        e = build(d)
        if e.startswith("(") and not e.startswith("(not "): e = e[1:-1]
        vals = {n: rng.random() < 0.5 for n in names}
        truth = eval(e, {"__builtins__": {}}, dict(vals))
        if truth == want:
            break
    return f"Given: {', '.join(f'{n} = {vals[n]}' for n in names)}.\nEvaluate the boolean expression: {e}\nIs the result True or False?", str(truth)


def g_order(rng, d):
    n = min(3 + d // 2, 7)
    order = rng.sample(["Ann", "Bob", "Cal", "Dee", "Eve", "Fay", "Gus", "Hal"], n)   # order[0] is tallest
    facts = [f"{order[i]} is taller than {order[i+1]}." for i in range(n - 1)]; rng.shuffle(facts)
    kind = rng.choice(["tallest", "shortest", "kth"])
    if kind == "tallest": q, a = "Who is the tallest?", order[0]
    elif kind == "shortest": q, a = "Who is the shortest?", order[-1]
    else:
        k = rng.randint(2, n - 1); q, a = f"Who is the {_ord(k)} tallest?", order[k - 1]
    return " ".join(facts) + " " + q, a


# ------------------------------------------------------------------ spatial / graph / time
def g_gridwalk(rng, d):
    dirs = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}
    x = y = 0; mv = []
    for _ in range(3 + d):
        nm = rng.choice(list(dirs)); k = rng.randint(1, 6)
        x += dirs[nm][0] * k; y += dirs[nm][1] * k; mv.append(f"{k} {nm}")
    return f"A robot starts at (0, 0); east increases x and north increases y. It moves: {', then '.join(mv)}. What are its final coordinates? Answer as x,y.", f"{x},{y}"


def g_shortest(rng, d):
    n = min(4 + d // 2, 8); nodes = list(string.ascii_uppercase[:n]); edges = {}
    for i in range(1, n):
        j = rng.randrange(i); edges[(nodes[j], nodes[i])] = rng.randint(1, 9)
    for _ in range(d // 2 + 1):
        a, b = rng.sample(nodes, 2)
        if (a, b) not in edges and (b, a) not in edges: edges[(a, b)] = rng.randint(1, 9)
    dist = {u: {v: (0 if u == v else 10 ** 9) for v in nodes} for u in nodes}
    for (a, b), w in edges.items(): dist[a][b] = dist[b][a] = w
    for k in nodes:
        for i in nodes:
            for j in nodes: dist[i][j] = min(dist[i][j], dist[i][k] + dist[k][j])
    s, t = rng.sample(nodes, 2)
    return "An undirected weighted graph has edges: " + ", ".join(f"{a}-{b} (weight {w})" for (a, b), w in edges.items()) + f". What is the length of the shortest path from {s} to {t}?", str(dist[s][t])


def g_clock(rng, d):
    t0 = rng.randint(0, 23) * 60 + rng.randint(0, 59); t = t0; steps = []
    for _ in range(d + 1):
        mins = rng.randint(20, 300); sg = rng.choice([1, -1]); t += sg * mins
        txt = f"{mins // 60} hours {mins % 60} minutes" if mins >= 60 else f"{mins} minutes"
        steps.append(("add " if sg > 0 else "subtract ") + txt)
    t %= 1440
    return f"A 24-hour clock shows {t0 // 60:02d}:{t0 % 60:02d}. Then: " + ", then ".join(steps) + ". What time does it show at the end? Answer as HH:MM.", f"{t // 60:02d}:{t % 60:02d}"


# ------------------------------------------------------------------ HOLDOUT pack
def g_bitops(rng, d):
    L = 4 + d
    a, b = rng.getrandbits(L) | (1 << (L - 1)), rng.getrandbits(L) | (1 << (L - 1))
    op = rng.choice(["XOR", "AND", "OR"]); r = {"XOR": a ^ b, "AND": a & b, "OR": a | b}[op]
    return f"Compute {a:0{L}b} {op} {b:0{L}b} (bitwise operation on binary numbers). Give the result in decimal.", str(r)


def g_components(rng, d):
    n = min(5 + d // 2, 9); m = rng.randint(max(1, n // 3), n)
    edges = set()
    for _ in range(m):
        a, b = sorted(rng.sample(range(1, n + 1), 2)); edges.add((a, b))
    par = list(range(n + 1))

    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in edges: par[f(a)] = f(b)
    comp = len({f(i) for i in range(1, n + 1)})
    return f"An undirected graph has nodes 1 to {n} and edges {sorted(edges)}. How many connected components does it have (isolated nodes count)?", str(comp)


def g_setops(rng, d):
    sz = 3 + d // 2
    A, B, C = (set(rng.sample(range(1, 13), min(sz, 9))) for _ in range(3))
    kind = rng.choice(["(A | B) & C", "(A & B) | C", "(A | B) - C", "(A - B) | (B & C)"])
    txt = kind.replace("|", "∪").replace("&", "∩").replace(" - ", " \\ ")
    return f"A = {sorted(A)}, B = {sorted(B)}, C = {sorted(C)}. How many elements are in {txt}? (∪ union, ∩ intersection, \\ set difference)", str(len(eval(kind)))


def g_dotprod(rng, d):
    n = min(2 + d // 2, 6)
    u, v = [rng.randint(-4, 9) for _ in range(n)], [rng.randint(-4, 9) for _ in range(n)]
    return f"What is the dot product of the vectors {u} and {v}?", str(sum(a * b for a, b in zip(u, v)))


def g_weekday(rng, d):
    days = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    s, N = rng.randrange(7), rng.randint(10, 10 ** (1 + d // 2))
    if rng.random() < 0.5:
        return f"Today is {days[s].capitalize()}. What day of the week will it be {N} days from now?", days[(s + N) % 7]
    return f"Today is {days[s].capitalize()}. What day of the week was it {N} days ago?", days[(s - N) % 7]


ENVS = {  # name: (generator, category, split)
    "arith": (g_arith, "numeric", "train"), "modchain": (g_modchain, "numeric", "train"), "baseconv": (g_baseconv, "numeric", "train"),
    "gcd": (g_gcd, "numeric", "train"), "polyeval": (g_polyeval, "numeric", "train"),
    "track": (g_track, "state", "train"), "perm": (g_perm, "state", "train"), "stack": (g_stack, "state", "train"),
    "listops": (g_listops, "list", "train"), "kth": (g_kth, "list", "train"), "seqnext": (g_seqnext, "list", "train"),
    "counting": (g_counting, "string", "train"), "caesar": (g_caesar, "string", "train"), "rle": (g_rle, "string", "train"), "parens": (g_parens, "string", "train"),
    "logic": (g_logic, "logic", "train"), "order": (g_order, "logic", "train"),
    "gridwalk": (g_gridwalk, "spatial", "train"), "shortest": (g_shortest, "spatial", "train"),
    "clock": (g_clock, "time", "train"),
    "bitops": (g_bitops, "numeric", "holdout"), "dotprod": (g_dotprod, "numeric", "holdout"), "sortpos": (g_sortpos, "list", "holdout"),
    "setops": (g_setops, "logic", "holdout"), "components": (g_components, "spatial", "holdout"), "weekday": (g_weekday, "time", "holdout"),
}
TRAIN_ENVS = [k for k, v in ENVS.items() if v[2] == "train"]
HOLDOUT_ENVS = [k for k, v in ENVS.items() if v[2] == "holdout"]
CATEGORY = {k: v[1] for k, v in ENVS.items()}


def make_item(env, d, idx, ns="train"):
    q, a = ENVS[env][0](random.Random(f"{ns}|{env}|{d}|{idx}"), d)
    return Item(env, d, idx, q, norm(a))


def make_batch(ns, step, n, spec):
    """spec: {env: [lo, hi]}; envs are cycled (equal mixture weights), difficulty uniform in the env's band."""
    names = list(spec); out = []
    for j in range(n):
        rng = random.Random(f"mix|{ns}|{step}|{j}")
        env = names[(step * n + j) % len(names)]
        out.append(make_item(env, rng.randint(*spec[env]), step * n + j, ns=ns))
    return out


def eval_items(env, band, n_items, ns="eval"):
    ds = list(range(band[0], band[1] + 1))
    return [make_item(env, ds[i % len(ds)], i, ns=ns) for i in range(n_items)]


def build_messages(item_or_q, system="You are a careful assistant."):
    q = item_or_q.question if hasattr(item_or_q, "question") else item_or_q
    return [{"role": "system", "content": system}, {"role": "user", "content": INSTR + "\n\nProblem:\n" + q}]


def parse_answer(text):
    m = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S)
    return norm(m[-1]) if m else None


def is_correct(item, text):
    return parse_answer(text) == item.answer
