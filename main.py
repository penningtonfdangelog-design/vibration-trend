# Vibration trend classification and onset estimation.
# Python 3.13 stdlib only. Reads *.in from MAKEFUN_INPUT_DIR (default /input),
# writes matching *.out to MAKEFUN_OUTPUT_DIR (default /output).
# Input: {"timestamps": [...elapsed days...], "values": [...]}
# Output: {"label": <one of five>, "onset_time": <days number or null>}
import json
import os
from statistics import median


def _line(xs, ys, ws):
    """Weighted least squares y = a + b*(x-xs[0]); returns (a, b, sse)."""
    sw = float(sum(ws))
    x0 = xs[0]
    sx = sy = sxx = sxy = 0.0
    for x, y, w in zip(xs, ys, ws):
        d = x - x0
        sx += w * d
        sy += w * y
        sxx += w * d * d
        sxy += w * d * y
    den = sw * sxx - sx * sx
    b = (sw * sxy - sx * sy) / den if den > 1e-12 else 0.0
    a = (sy - b * sx) / sw if sw else 0.0
    sse = 0.0
    for x, y, w in zip(xs, ys, ws):
        e = y - (a + b * (x - x0))
        sse += w * e * e
    return a, b, sse


def _seg_split(T, L, W):
    """Best two-line split of the windowed profile. Returns (j, sse2, sse1)
    with j the first post-split window index, or None."""
    if len(T) < 6:
        return None
    _, _, sse1 = _line(T, L, W)
    best = None
    for j in range(3, len(T) - 2):
        _, _, s1 = _line(T[:j], L[:j], W[:j])
        _, _, s2 = _line(T[j:], L[j:], W[j:])
        tot = s1 + s2
        if best is None or tot < best[1]:
            best = (j, tot)
    if best is None:
        return None
    return best[0], best[1], sse1


def _cross_onset(t, v, i0, thr):
    """First index >= i0 whose trailing-3 median exceeds thr; onset is the
    midpoint with the previous reading. Returns (onset, k) or (None, -1)."""
    m = len(t)
    for k in range(max(i0, 0), m - 2):
        if median(v[k:k + 3]) > thr:
            if k == 0:
                return t[0], k
            return 0.5 * (t[k - 1] + t[k]), k
    return None, -1


def _solve3(A, b):
    """Solve a 3x3 linear system by Gaussian elimination; None if singular."""
    M = [row[:] + [bb] for row, bb in zip(A, b)]
    for c in range(3):
        p = max(range(c, 3), key=lambda rr: abs(M[rr][c]))
        if abs(M[p][c]) < 1e-12:
            return None
        M[c], M[p] = M[p], M[c]
        for rr in range(3):
            if rr != c:
                f = M[rr][c] / M[c][c]
                for cc in range(4):
                    M[rr][cc] -= f * M[c][cc]
    return [M[i][3] / M[i][i] for i in range(3)]


def _seg3_onset(T, L, W):
    """Three-segment continuous piecewise-linear fit (flat, then a gentle
    slope, then a steeper slope) on the windowed profile. For a linear,
    accelerating or two-stage rise the first kink is the onset; a plain
    two-line fit places the split late because the early rise is almost
    flat. Returns the first kink time, or None."""
    nw = len(T)
    if nw < 8:
        return None
    best = None
    for i in range(2, nw - 4):
        for j in range(i + 2, nw - 1):
            k1, k2 = T[i], T[j]
            A = [[0.0] * 3 for _ in range(3)]
            b = [0.0] * 3
            for t, l, w in zip(T, L, W):
                x1 = min(max(0.0, t - k1), k2 - k1)
                x2 = max(0.0, t - k2)
                xs = (1.0, x1, x2)
                for r in range(3):
                    b[r] += w * xs[r] * l
                    for c in range(3):
                        A[r][c] += w * xs[r] * xs[c]
            p = _solve3(A, b)
            if p is None:
                continue
            c0, s1, s2 = p
            if s1 < 0 or s2 < s1 * 0.8:
                continue
            sse = 0.0
            for t, l, w in zip(T, L, W):
                x1 = min(max(0.0, t - k1), k2 - k1)
                x2 = max(0.0, t - k2)
                pred = c0 + s1 * x1 + s2 * x2
                sse += w * (l - pred) ** 2
            if best is None or sse < best[0]:
                best = (sse, k1, k2)
    if best is None:
        return None
    # refine the first kink on a 1-day grid around the winning window
    _, k1, k2 = best
    best_k1, best_sse = k1, best[0]
    for dk in (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0):
        kk = k1 + dk
        if kk <= T[0] or kk >= k2:
            continue
        A = [[0.0] * 3 for _ in range(3)]
        b = [0.0] * 3
        for t, l, w in zip(T, L, W):
            x1 = min(max(0.0, t - kk), k2 - kk)
            x2 = max(0.0, t - k2)
            xs = (1.0, x1, x2)
            for r in range(3):
                b[r] += w * xs[r] * l
                for c in range(3):
                    A[r][c] += w * xs[r] * xs[c]
        p = _solve3(A, b)
        if p is None:
            continue
        c0, s1, s2 = p
        if s1 < 0 or s2 < s1 * 0.8:
            continue
        sse = 0.0
        for t, l, w in zip(T, L, W):
            x1 = min(max(0.0, t - kk), k2 - kk)
            x2 = max(0.0, t - k2)
            pred = c0 + s1 * x1 + s2 * x2
            sse += w * (l - pred) ** 2
        if sse < best_sse:
            best_sse, best_k1 = sse, kk
    return best_k1


def _slope_onset(t, v, tsplit, a0, b0, x0):
    """Onset of a gradual rise: first time the local slope (regression over
    3-reading window medians inside a trailing ~12-day window) clearly
    exceeds the pre-change slope and the noise of the slope estimate."""
    pts = [(tt, vv) for tt, vv in zip(t, v) if tt <= tsplit + 10]
    if len(pts) < 12:
        return None
    W = []
    for i in range(0, len(pts) - 2, 3):
        ch = pts[i:i + 3]
        W.append((median([c[0] for c in ch]), median([c[1] for c in ch])))
    if len(W) < 6:
        return None
    T = [w[0] for w in W]
    L = [w[1] for w in W]
    # noise of the medians around the pre-change line (fit to the global
    # windows before the split)
    res = [abs(l - (a0 + b0 * (tt - x0))) for tt, l in zip(T, L)
           if tt <= tsplit]
    sig = 1.4826 * median(res) if res else 0.0
    slopes = []
    for i in range(len(W)):
        j = i
        while j > 0 and T[i] - T[j - 1] <= 12.0:
            j -= 1
        if i - j + 1 < 3:
            j = max(0, i - 2)
        if T[i] - T[j] > 25.0:
            continue
        _, b, _ = _line(T[j:i + 1], L[j:i + 1], [1] * (i - j + 1))
        slopes.append((0.5 * (T[j] + T[i]), b, T[i] - T[j]))
    if len(slopes) < 3:
        return None
    span = median([s[2] for s in slopes])
    thr = max(2.5 * b0, 3.0 * sig / span) if span > 0 else 0.0
    for i in range(len(slopes)):
        tt, b, _sp = slopes[i]
        if b > thr:
            if i + 1 >= len(slopes) or slopes[i + 1][1] > 0.75 * thr:
                return tt
    return None


def _refine_onset(t, v, lo_t, hi_t):
    """Local two-line kink fit on small (3-reading) window medians inside
    [lo_t, hi_t]. Returns the kink time or None."""
    pts = [(tt, vv) for tt, vv in zip(t, v) if lo_t <= tt <= hi_t]
    if len(pts) < 12:
        return None
    med = median([p[1] for p in pts])
    pts = [p for p in pts if med / 4.0 < p[1] < med * 4.0]
    if len(pts) < 12:
        return None
    W = []
    for i in range(0, len(pts) - 2, 3):
        ch = pts[i:i + 3]
        W.append((median([c[0] for c in ch]), median([c[1] for c in ch])))
    if len(W) < 6:
        return None
    T = [w[0] for w in W]
    L = [w[1] for w in W]
    Wt = [3] * len(W)
    best = None
    for j in range(3, len(W) - 2):
        _, _, s1 = _line(T[:j], L[:j], Wt[:j])
        _, _, s2 = _line(T[j:], L[j:], Wt[j:])
        tot = s1 + s2
        if best is None or tot < best[1]:
            best = (j, tot)
    if best is None:
        return None
    j = best[0]
    return 0.5 * (T[j - 1] + T[j])


def solve(t, v):
    n = len(t)
    # ---- floor (inactive-period low readings) detection ----
    # Largest multiplicative gap in the sorted values, allowing up to two
    # bridging readings between the floor cluster and the active cluster.
    # Guards: the upper group must hold a real share of the readings (a
    # gap above a couple of glitch outliers is not a floor), and the lower
    # group must look like one cluster, not the whole lower range.
    s = sorted(v)
    bi, br, bk = -1, 1.0, 1
    for i in range(n - 1):
        if i + 1 < 2 or i + 1 > n - 3:
            continue
        if n - (i + 1) < max(4, n // 10):
            continue
        for k in (1, 2, 3):
            if i + k > n - 1:
                break
            if s[i] > 0:
                r = s[i + k] / s[i]
                if r > br:
                    br, bi, bk = r, i, k
    act = list(range(n))
    if br >= 1.5 and bi >= 0:
        thr = (s[bi] * s[bi + bk]) ** 0.5
        lo = [k for k in act if v[k] <= thr]
        hi = [k for k in act if v[k] > thr]
        if len(hi) < 3 or t[hi[-1]] - t[hi[0]] < 14:
            return "insufficient_data", None
        hi_med = median([v[k] for k in hi])
        mag = s[bi] < 0.5 * hi_med
        inside = any(t[hi[0]] < t[k] < t[hi[-1]] for k in lo)
        prefix = all(t[k] < t[hi[0]] for k in lo)
        suffix = all(t[k] > t[hi[-1]] for k in lo)
        if (inside and mag) or (prefix and br >= 8 and mag) \
                or (suffix and br >= 3 and mag):
            act = hi
    ta = [t[k] for k in act]
    va = [v[k] for k in act]
    m = len(act)
    if m < 15 or ta[-1] - ta[0] < 14:
        return "insufficient_data", None
    # ---- windowed robust profile ----
    g = max(3, m // 24)
    T, L, W, MAD = [], [], [], []
    for i in range(0, m, g):
        ch = va[i:i + g]
        lv = median(ch)
        T.append(median(ta[i:i + g]))
        L.append(lv)
        W.append(len(ch))
        MAD.append(median([abs(x - lv) for x in ch]) / lv if lv > 0 else 0.0)
    nw = len(L)
    S = []
    for j in range(nw):
        a = L[j - 1] if j > 0 else L[j]
        b = L[j + 1] if j < nw - 1 else L[j]
        S.append(median([a, L[j], b]))
    r = median(MAD[:max(3, nw // 3)]) if MAD else 0.0
    r = max(r, 0.005)
    THR = max(0.18, 3.0 * r)
    srt = sorted(S)
    B = min(median(S[:3]), srt[max(0, nw // 10)])
    if B <= 0:
        B = srt[0] or 1.0
    P = max(S)
    jpk = S.index(P)
    E = median(S[-3:])
    dep = (P - B) / B
    # Spike peaks are found on the raw window levels L: the 3-window
    # median filter S smears a spike that fills only one window.
    Pk = max(L)
    jpk = L.index(Pk)
    depk = (Pk - B) / B
    # ---- spike: elevation then recovery toward baseline ----
    # Trailing-3 medians of the raw active series define the elevated
    # region: window boundaries can split a short spike so that no single
    # window's median is elevated.
    Med = [median(va[k:k + 3]) for k in range(max(0, m - 2))]
    if depk >= THR:
        # elevated region around the peak: walk back from the peak while the
        # window level stays above the midpoint between baseline and peak
        mid = 0.5 * (B + Pk)
        ja = jpk
        while ja > 0 and L[ja - 1] > mid:
            ja -= 1
        jb = jpk
        while jb < nw - 1 and L[jb + 1] > mid:
            jb += 1
        # local pre-spike level (robust to a low global baseline estimate)
        pre_w = L[max(0, ja - 3):ja] or L[:1]
        Bp = median(pre_w)
        # A spike must tower over its *local* pre-spike level: recurring
        # operating levels (up to ~1.3x) and drift make small bumps that
        # are not spikes. Real spikes are ~1.8x or more.
        if (Pk - Bp) / Bp >= 0.45 and (E - Bp) <= 0.5 * (Pk - Bp):
            # raw readings in the elevated region must be multi-reading,
            # multi-day; expand the region on the trailing-3 medians so a
            # spike split across windows is not underestimated
            i0 = sum(W[:ja])
            i1 = min(m - 1, sum(W[:jb + 1]) - 1)
            thr_e = Bp * (1 + THR)
            k0 = min(i0, len(Med) - 1)
            while k0 > 0 and Med[k0 - 1] > thr_e:
                k0 -= 1
            k1 = min(i1, len(Med) - 1)
            while k1 < len(Med) - 1 and Med[k1 + 1] > thr_e:
                k1 += 1
            elev = [k for k in range(k0, min(m, k1 + 3))
                    if va[k] > thr_e]
            if len(elev) >= 3 and ta[elev[-1]] - ta[elev[0]] >= 1.5:
                onset, k = _cross_onset(ta, va, i0, Bp * (1 + THR))
                if onset is not None:
                    pre = [x for x in ta if x < onset]
                    post = [x for x in ta if x >= onset]
                    if (len(pre) >= 6 and pre[-1] - pre[0] >= 10
                            and len(post) >= 7 and post[-1] - post[0] >= 14):
                        return "spike_recovery", onset
    # ---- rule C: clear upward departure only at the very end ----
    # Runs before the step/rise fit: a late spurious split can otherwise
    # "confirm" a tail that only has a few elevated readings.
    k = 0
    while k < m and va[m - 1 - k] > B * (1 + THR):
        k += 1
    if 2 <= k < m:
        pre_v = va[:m - k]
        tail_v = va[m - k:]
        if (median(pre_v[-3:]) <= B * (1 + 0.5 * THR)
                and tail_v[-1] >= B * (1 + 0.5 * THR)
                and median(tail_v) > B * (1 + THR)):
            # not a return to an earlier high regime
            tail_lvl = median(tail_v)
            earlier = [S[q] for q in range(nw)
                       if T[q] < ta[m - k] - 1.0]
            if not earlier or max(earlier) < tail_lvl - 0.5 * THR * B:
                t_first = ta[m - k]
                t_pre = ta[m - k - 1]
                if ta[-1] - 0.5 * (t_pre + t_first) < 7:
                    return "insufficient_data", None
                # tail too long to be C but too short to confirm: still
                # an unconfirmed end departure, not a flat series
                if ta[-1] - t_first < 14:
                    return "insufficient_data", None
    # ---- step / rise: two-line segmented fit on the windowed profile ----
    seg = _seg_split(T, L, W)
    if seg is not None and dep >= THR:
        j, sse2, sse1 = seg
        # significance: the two-segment fit must beat a single line clearly
        dof = max(1, nw - 4)
        fstat = ((sse1 - sse2) / 2.0) / (sse2 / dof) if sse2 > 0 else 999.0
        a0, b0, _ = _line(T[:j], L[:j], W[:j])
        a1, b1, _ = _line(T[j:], L[j:], W[j:])
        tsplit = 0.5 * (T[j - 1] + T[j])
        lvl_pre = a0 + b0 * (tsplit - T[0])
        lvl_post = a1 + b1 * (tsplit - T[j])
        jump = (lvl_post - lvl_pre) / B if B else 0.0
        post_dur = T[-1] - T[j]
        rise_post = b1 * post_dur / B if B else 0.0
        if fstat > 8.0 and (jump > 0.5 * THR or rise_post > THR):
            # classify first: still rising through the end? Use the
            # post-split regression slope (the whole post region), not a
            # late-vs-early window difference, which recurring operating
            # levels and drift make noisy. A step's post line is flat
            # apart from drift; a rise keeps climbing.
            is_rise = (lvl_post > 0 and b1 * post_dur / lvl_post > 0.12)
            if is_rise:
                onset = (_seg3_onset(T, L, W)
                         or _slope_onset(ta, va, tsplit, a0, b0, T[0])
                         or tsplit)
            else:
                onset = _refine_onset(ta, va, tsplit - 25.0,
                                      tsplit + 25.0) or tsplit
            pre = [x for x in ta if x < onset]
            post = [x for x in ta if x >= onset]
            if len(pre) >= 6 and pre[-1] - pre[0] >= 10:
                if len(post) >= 7 and post[-1] - post[0] >= 14:
                    return ("sustained_rise" if is_rise
                            else "step_stable"), onset
                return "insufficient_data", None
            # change too early: drop the prefix and re-classify the rest
            rest = [k for k in range(m) if ta[k] >= onset]
            if len(rest) >= 15 and ta[rest[-1]] - ta[rest[0]] >= 14:
                return solve([ta[k] for k in rest], [va[k] for k in rest])
            return "no_change", None
    return "no_change", None


def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outp = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    single = os.environ.get("MAKEFUN_INPUT")
    files = []
    if single:
        files = [single]
    else:
        try:
            files = [os.path.join(inp, f) for f in sorted(os.listdir(inp))
                     if f.endswith(".in")]
        except FileNotFoundError:
            files = []
    os.makedirs(outp, exist_ok=True)
    for path in files:
        stem = os.path.basename(path)[:-3]
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            label, onset = solve(t, v)
        except Exception:
            label, onset = "insufficient_data", None
        if onset is not None:
            onset = min(max(onset, t[0]), t[-1])
        ans = {"label": label, "onset_time": onset}
        with open(os.path.join(outp, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
