"""Undervisited Radar: rank the games under 25,000 visits likeliest to pass
100,000 visits within the next 30 days.

Reads every /input/<id>.in snapshot and writes /output/<id>.out as
{"ranked": [...]}. With no input directory it reads stdin and writes stdout.
"""
import glob
import json
import math
import os
import sys

ELIGIBLE = 25000
TARGET = 100000

# Logistic weights fitted offline on the 12 public practice weeks.
# Feature order matches features() below.
W = [-3.7406, 1.6377, 2.9557, 5.4225, 2.2314, 0.7901, 1.7604, 1.2676,
     0.9799, -1.6999, -0.5354, -1.2738, 1.0625, -1.2370, 1.4657, -0.6282,
     -4.7218]

LG = [1 / math.log2(i + 2) for i in range(10)]
IDCG = [0.0] + [sum(LG[:n]) for n in range(1, 11)]
BARS = (0.2, 0.4, 0.6)


def med(a):
    a = sorted(a)
    n = len(a)
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def ols_slope(ys):
    n = len(ys)
    mx = (n - 1) / 2
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in range(n))
    if sxx == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in enumerate(ys)) / sxx


def theil(ys):
    s = sorted((ys[j] - ys[i]) / (j - i)
               for i in range(len(ys)) for j in range(i + 1, len(ys)))
    return med(s) if s else 0.0


def week_drift(games):
    """Median log-slope of old, spike-free games: the platform's drift."""
    v = []
    for g in games:
        d = g["daily_visits"]
        if (g["days_since_release"] >= 60 and len(d) >= 7 and min(d) > 20
                and max(d) <= 3 * med(d)):
            v.append(ols_slope([math.log(x) for x in d]))
    return med(v) if v else 0.0


def find_spike(w):
    for m in range(2, len(w)):
        prev = max(w[m - 1], med(w[max(0, m - 7):m]))
        if w[m] > 3.5 * prev + 30:
            return m
    return -1


def features(g, drift):
    d = g["daily_visits"]
    n = len(d)
    age = max(1, int(g["days_since_release"]))
    act = min(age, n)
    w = d[n - act:]
    need = max(TARGET - g["visits"], 1)
    m = find_spike(w) if act >= 4 else -1
    spike = 1 if m >= 0 else 0
    base = w[:m] if spike else w
    k = min(7, len(base))
    ys = [math.log(max(v, 1)) for v in base[-k:]]
    if k >= 3:
        gs = theil(ys)
    elif k == 2:
        gs = ys[1] - ys[0]
    else:
        gs = 0.0
    lvl = med([ys[i] + gs * (k - 1 - i) for i in range(k)])
    yl = [math.log(max(v, 1)) for v in base]
    gl = ols_slope(yl) if len(base) >= 4 else gs
    if spike:
        lvl = med(ys)
        gs = min(gs, 0.0)
        gl = min(gl, 0.0)
    lv = math.exp(lvl)
    excess = math.log(1 + max(0.0, w[-1] - lv) * 2 / (30 * lv))
    gs = max(-0.4, min(0.5, gs))
    gl = max(-0.4, min(0.5, gl))
    b = math.log(30) + lvl - math.log(need)
    dr = drift * 20
    fav = 10 * g["favorites"] / max(g["visits"], 1)
    ses = math.log(g["avg_session_min"] + 1)
    launch = 1.0 if act <= 4 else 0.0
    young = 1.0 if 4 < act < 14 else 0.0
    return [b, gs, gl, dr, gs * dr, gl * dr, fav, ses, spike, excess,
            launch, launch * dr, young, young * gs, launch * b, launch * gs]


def prob(f):
    z = W[0] + sum(w * x for w, x in zip(W[1:], f))
    z = max(-30.0, min(30.0, z))
    return 1 / (1 + math.exp(-z))


def kind_range(drift):
    """Breakout-count range implied by the week's platform drift.

    Practice weeks cluster near -0.024 (nothing breaks out), -0.010 (quiet),
    0.000 (normal) and +0.025 (viral). The null cut sits a little past the
    midpoint because naming games in an empty week loses the whole test.
    """
    if drift < -0.018:
        return None  # a week where nothing breaks out
    if drift < -0.0055:
        return (2, 4)
    if drift < -0.0025:
        return (2, 8)  # too close to call between quiet and normal
    if drift < 0.009:
        return (4, 8)
    if drift < 0.015:
        return (4, 18)  # too close to call between normal and viral
    return (11, 18)


def choose_k(ps, rng):
    """List length maximising the chance of clearing the pass bars."""
    top = ps[:10]
    rest = ps[10:]
    cap = 40
    dist = [1.0] + [0.0] * cap
    for p in rest:
        for c in range(cap, 0, -1):
            dist[c] = dist[c] * (1 - p) + dist[c - 1] * p
        dist[0] *= 1 - p
    lo, hi = rng
    nt = len(top)
    acc = [0.0] * 11
    for mask in range(1 << nt):
        pr = 1.0
        h = 0
        for i in range(nt):
            if mask >> i & 1:
                pr *= top[i]
                h += 1
            else:
                pr *= 1 - top[i]
        if pr < 1e-12:
            continue
        gains = [0.0]
        for i in range(nt):
            gains.append(gains[-1] + (LG[i] if mask >> i & 1 else 0.0))
        for c in range(cap + 1):
            q = dist[c]
            if q < 1e-12:
                continue
            cnt = h + c
            if cnt < lo or cnt > hi:
                continue
            wgt = pr * q
            tc = min(cnt, 10)
            for k in range(1, nt + 1):
                s = gains[k] / IDCG[max(k, tc)]
                for bar in BARS:
                    if s >= bar - 1e-9:
                        acc[k] += wgt
    if max(acc) <= 0:
        return None
    return max(range(1, nt + 1), key=lambda k: (acc[k], -k))


def rank(snap):
    games = snap.get("games", [])
    drift = week_drift(games)
    rng = kind_range(drift)
    if rng is None:
        return []
    cand = []
    for g in games:
        if g["visits"] >= ELIGIBLE:
            continue
        cand.append((prob(features(g, drift)), str(g["id"])))
    if not cand:
        return []
    cand.sort(key=lambda t: (-t[0], t[1]))
    ps = [p for p, _ in cand]
    k = choose_k(ps, rng)
    if k is None:
        k = choose_k(ps, (1, 10 ** 6)) or 1
    return [i for _, i in cand[:k]]


def answer(text):
    return json.dumps({"ranked": rank(json.loads(text))}) + "\n"


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = sorted(glob.glob(os.path.join(ind, "*.in")))
    if not files:
        sys.stdout.write(answer(sys.stdin.read()))
        return
    os.makedirs(outd, exist_ok=True)
    for path in files:
        cid = os.path.basename(path)[:-3]
        with open(path, encoding="utf-8-sig") as fh:
            text = fh.read()
        try:
            out = answer(text)
        except Exception:
            out = '{"ranked": []}\n'
        with open(os.path.join(outd, cid + ".out"), "w", encoding="utf-8") as fh:
            fh.write(out)


if __name__ == "__main__":
    main()
