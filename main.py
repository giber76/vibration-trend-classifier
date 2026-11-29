"""Vibration Trend Classification and Onset Estimation.

Reads an irregularly sampled vibration series (JSON line with
"timestamps" and "values") and writes {"label", "onset_time"}.

Method (standard library only, deterministic):
  1. Work in log space: changes are multiplicative.
  2. Detect inactive (floor) periods: a run of at least two bins far
     below the active level on both sides (the two sides need not
     agree, the level may keep rising across the block). They are
     excluded from level analysis but kept for the active-reading
     counts/spans of rules A/B.
  3. Drop isolated sensor glitches: a reading whose log value sits in
     a value cluster of fewer than 3 readings (operating levels recur,
     glitches do not). Analysis only; counts/spans keep them.
  4. Level series: 2-day bins whose level is the 75th percentile of
     log values in a centred 7-day window, which tracks the upper
     operating level and averages out level mixing.
  5. A spike is an elevated middle stretch (a bump in the binned
     levels) that recovers toward the earlier baseline. Otherwise fit
     two change models: a two-level step and a constant-then-linear
     rise (the flat pre level keeps the fitted change point at the
     true slope change). The better fit decides the label; the fitted
     change point, refined on the raw readings, gives the onset.
  6. Insufficient-data rules A (too few active readings), B (active
     span < 14 days) and C (a clear departure only in the last
     7 days) are applied explicitly.
"""

import bisect
import json
import math
import os
import sys
from statistics import median

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

# --- small numeric helpers -------------------------------------------------

def q75(xs):
    """75th percentile (linear interpolation) of a non-empty list."""
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = 0.75 * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def q90(xs):
    """90th percentile (linear interpolation) of a non-empty list."""
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = 0.90 * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def wmedian(pairs):
    """Weighted median of (value, weight) pairs."""
    items = sorted(p for p in pairs if p[1] > 0 and p[0] == p[0])
    if not items:
        return None
    total = sum(w for _, w in items)
    acc = 0.0
    for v, w in items:
        acc += w
        if acc >= total / 2.0:
            return v
    return items[-1][0]


def theil_sen(xs, ys):
    """Robust slope of ys vs xs (median of pairwise slopes, sampled)."""
    n = len(xs)
    if n < 2:
        return 0.0
    slopes = []
    step = 1 if n <= 60 else max(1, n // 60)
    idx = list(range(0, n, step))
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            dx = xs[j] - xs[i]
            if dx > 1e-9:
                slopes.append((ys[j] - ys[i]) / dx)
    if not slopes:
        return 0.0
    return median(slopes)


# --- floor (inactive period) detection -------------------------------------

def _raw_bins(t, y, width):
    nb = max(1, int(math.ceil((t[-1] - t[0] + 1e-9) / width)))
    buckets = [[] for _ in range(nb)]
    for i, ti in enumerate(t):
        b = min(nb - 1, int((ti - t[0]) / width))
        buckets[b].append(y[i])
    levels = []
    for b in range(nb):
        if buckets[b]:
            levels.append(q75(buckets[b]) if len(buckets[b]) >= 3
                          else median(buckets[b]))
        else:
            levels.append(None)
    return buckets, levels


def detect_floor(t, y):
    """Boolean list: True where the reading is an inactive floor
    reading. A floor block is a run of bins far below the series'
    overall level whose level RETURNS to (nearly) the level it had
    before the block: that return is what separates a floor block
    from a genuine step up out of a low baseline. Runs at the very
    start are left alone (a low early baseline is not a floor), runs
    at the end count when they drop far below the level before."""
    n = len(t)
    if n == 0:
        return []
    span = t[-1] - t[0]
    width = max(2.0, span / 45.0)
    nb = max(1, int(math.ceil((span + 1e-9) / width)))
    bidx = [min(nb - 1, int((ti - t[0]) / width)) for ti in t]
    _, blevel = _raw_bins(t, y, width)
    counts = [0] * nb
    for b in bidx:
        counts[b] += 1
    g = wmedian([(blevel[b], counts[b]) for b in range(nb)
                 if blevel[b] is not None])
    if g is None:
        return [False] * n
    seed = [blevel[b] is not None and blevel[b] < g - 1.2
            for b in range(nb)]
    runs = []
    b = 0
    while b < nb:
        if seed[b]:
            j = b
            while j + 1 < nb and seed[j + 1]:
                j += 1
            # a single 2-day bin can be all low operating level, not a
            # floor block: real inactive blocks span several bins. A
            # 1-bin dip is left to the glitch removal.
            if j - b + 1 >= 2:
                runs.append([b, j])
            b = j + 1
        else:
            b += 1

    def side_level(t_lo, t_hi):
        """Upper level (75th percentile) of the readings in a time
        window: tracks the active level even when the low operating
        level or a rise dominates the median."""
        vals = [y[i] for i in range(n) if t_lo <= t[i] <= t_hi]
        if len(vals) < 3:
            return None
        s = sorted(vals)
        pos = 0.75 * (len(s) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(s) - 1)
        return s[lo] * (1.0 - (pos - lo)) + s[hi] * (pos - lo)

    confirmed = []
    for (a, z) in runs:
        run_lvl = wmedian([(blevel[j], counts[j]) for j in range(a, z + 1)
                           if blevel[j] is not None])
        # a floor block is far below the active level on BOTH sides:
        # the level may keep rising across the block, so the two
        # sides need not agree with each other.
        before = side_level(t[0] + a * width - 21.0, t[0] + a * width)
        after = side_level(t[0] + (z + 1) * width,
                           t[0] + (z + 1) * width + 21.0)
        ok = False
        if before is not None and after is not None:
            ok = run_lvl < before - 1.2 and run_lvl < after - 1.2
        elif before is not None:
            ok = run_lvl < before - 1.5
        if ok:
            confirmed.append((a, z, run_lvl))
    is_floor = [False] * n
    for (a, z, run_lvl) in confirmed:
        for i in range(n):
            if a <= bidx[i] <= z and y[i] < run_lvl + 0.7:
                is_floor[i] = True
    return is_floor


# --- glitch removal (analysis only) ----------------------------------------

def remove_glitches(y):
    """Drop readings whose log value sits in a value cluster of fewer
    than 3 readings: operating levels recur, isolated glitches do not.
    Returns the kept index list."""
    n = len(y)
    if n < 5:
        return list(range(n))
    order = sorted(range(n), key=lambda i: y[i])
    clusters = []
    start = 0
    for k in range(1, n + 1):
        if k == n or y[order[k]] - y[order[k - 1]] > 0.5:
            clusters.append(order[start:k])
            start = k
    keep = set()
    for cl in clusters:
        if len(cl) >= 3:
            keep.update(cl)
    if len(keep) < 5:
        return list(range(n))
    return sorted(keep)


# --- level series ------------------------------------------------------------

def make_bins(t, y, width):
    """2-day bins; each bin's level is the 75th percentile of log
    values in a centred 7-day window, tracking the upper operating
    level. Each bin: dict with centre, start, level, count, first and
    last reading index/time."""
    if not t:
        return []
    t0 = t[0]
    nb = max(1, int(math.ceil((t[-1] - t0 + 1e-9) / width)))
    buckets = [[] for _ in range(nb)]
    for i, ti in enumerate(t):
        b = min(nb - 1, int((ti - t0) / width))
        buckets[b].append(i)
    out = []
    for b in range(nb):
        idxs = buckets[b]
        if not idxs:
            continue
        centre = 0.5 * (t[idxs[0]] + t[idxs[-1]])
        lo = centre - 3.5
        hi = centre + 3.5
        w0 = bisect.bisect_left(t, lo)
        w1 = bisect.bisect_right(t, hi)
        vals = y[w0:w1]
        if len(vals) >= 3:
            lvl = q75(vals)
        elif vals:
            lvl = median(vals)
        else:
            lvl = q75([y[i] for i in idxs])
        out.append({
            "c": centre,
            "start": t0 + b * width,
            "level": lvl,
            "n": len(idxs),
            "i0": idxs[0],
            "i1": idxs[-1],
            "t_first": t[idxs[0]],
            "t_last": t[idxs[-1]],
        })
    return out


# --- segmentation -----------------------------------------------------------

def _seg_loss(bins, a, b):
    items = [(bins[i]["level"], bins[i]["n"]) for i in range(a, b)]
    m = wmedian(items)
    if m is None:
        return 0.0
    return sum(w * abs(v - m) for v, w in items)


def segment_bins(bins, min_bins=3, min_diff=0.18, min_readings=7):
    """Greedy binary segmentation on bin levels. Returns a list of
    (start_bin, end_bin_exclusive, level)."""
    nb = len(bins)
    if nb == 0:
        return []
    counts = [bins[i]["n"] for i in range(nb)]
    prefix = [0] * (nb + 1)
    for i in range(nb):
        prefix[i + 1] = prefix[i] + counts[i]

    def split(a, b, out):
        if b - a < 2 * min_bins:
            out.append((a, b))
            return
        base = _seg_loss(bins, a, b)
        best = None
        for s in range(a + min_bins, b - min_bins + 1):
            if prefix[s] - prefix[a] < min_readings:
                continue
            if prefix[b] - prefix[s] < min_readings:
                continue
            lv_l = wmedian([(bins[i]["level"], bins[i]["n"])
                            for i in range(a, s)])
            lv_r = wmedian([(bins[i]["level"], bins[i]["n"])
                            for i in range(s, b)])
            if lv_l is None or lv_r is None:
                continue
            if abs(lv_r - lv_l) < min_diff:
                continue
            gain = base - (_seg_loss(bins, a, s) + _seg_loss(bins, s, b))
            if best is None or gain > best[0]:
                best = (gain, s)
        if best is not None and best[0] > 0.0:
            split(a, best[1], out)
            split(best[1], b, out)
        else:
            out.append((a, b))

    raw = []
    split(0, nb, raw)
    raw.sort()
    segs = []
    for (a, b) in raw:
        lvl = wmedian([(bins[i]["level"], bins[i]["n"])
                       for i in range(a, b)])
        segs.append([a, b, lvl if lvl is not None else 0.0])
    merged = [segs[0]]
    for s in segs[1:]:
        if abs(s[2] - merged[-1][2]) < 0.12:
            merged[-1][1] = s[1]
            merged[-1][2] = wmedian(
                [(bins[i]["level"], bins[i]["n"])
                 for i in range(merged[-1][0], merged[-1][1])])
        else:
            merged.append(s)
    return [(a, b, lvl) for (a, b, lvl) in merged]


# --- change models ----------------------------------------------------------

def step_fit(bins):
    """Best two-level model. Returns (loss, tau_time, l0, l1).
    A confirmed change needs >=6 readings spanning >=10 days before
    the split and >=7 readings spanning >=7 days after it."""
    nb = len(bins)
    best = None
    pre_n = [0] * (nb + 1)
    for i in range(nb):
        pre_n[i + 1] = pre_n[i] + bins[i]["n"]
    for k in range(2, nb - 1):
        if pre_n[k] < 6:
            continue
        if bins[k - 1]["t_last"] - bins[0]["t_first"] < 10.0:
            continue
        if pre_n[nb] - pre_n[k] < 7:
            continue
        if bins[-1]["t_last"] - bins[k]["t_first"] < 7.0:
            continue
        pre = [(bins[i]["level"], bins[i]["n"]) for i in range(k)]
        post = [(bins[i]["level"], bins[i]["n"]) for i in range(k, nb)]
        l0 = wmedian(pre)
        l1 = wmedian(post)
        if l0 is None or l1 is None:
            continue
        loss = (sum(w * abs(v - l0) for v, w in pre)
                + sum(w * abs(v - l1) for v, w in post))
        if best is None or loss < best[0]:
            best = (loss, bins[k]["start"], l0, l1)
    return best


def broken_line_fit(bins):
    """Best continuous two-slope model: level a at tau, slope b1
    before, slope b2 after. Returns (loss, tau, a, b1, b2)."""
    nb = len(bins)
    best = None
    pre_n = [0] * (nb + 1)
    for i in range(nb):
        pre_n[i + 1] = pre_n[i] + bins[i]["n"]
    for k in range(2, nb - 1):
        tau = bins[k]["start"]
        if pre_n[k] < 6:
            continue
        if bins[k - 1]["t_last"] - bins[0]["t_first"] < 10.0:
            continue
        if pre_n[nb] - pre_n[k] < 7:
            continue
        if bins[-1]["t_last"] - bins[k]["t_first"] < 7.0:
            continue
        s = [[0.0] * 3 for _ in range(3)]
        rhs = [0.0] * 3
        for i in range(nb):
            w = float(bins[i]["n"])
            d = bins[i]["c"] - tau
            x = (1.0, d if d < 0 else 0.0, d if d > 0 else 0.0)
            yy = bins[i]["level"]
            for r in range(3):
                rhs[r] += w * x[r] * yy
                for cc in range(3):
                    s[r][cc] += w * x[r] * x[cc]
        aug = [s[r][:] + [rhs[r]] for r in range(3)]
        ok = True
        for col in range(3):
            piv = max(range(col, 3), key=lambda r: abs(aug[r][col]))
            if abs(aug[piv][col]) < 1e-12:
                ok = False
                break
            aug[col], aug[piv] = aug[piv], aug[col]
            for r in range(col + 1, 3):
                f = aug[r][col] / aug[col][col]
                for cc in range(col, 4):
                    aug[r][cc] -= f * aug[col][cc]
        if not ok:
            continue
        coef = [0.0] * 3
        for r in range(2, -1, -1):
            coef[r] = (aug[r][3] - sum(aug[r][cc] * coef[cc]
                                        for cc in range(r + 1, 3))) / aug[r][r]
        a, b1, b2 = coef
        loss = 0.0
        for i in range(nb):
            d = bins[i]["c"] - tau
            pred = a + (b1 * d if d < 0 else b2 * d)
            loss += bins[i]["n"] * abs(bins[i]["level"] - pred)
        if best is None or loss < best[0]:
            best = (loss, tau, a, b1, b2)
    return best


def local_kink_bins(bins, tau_lo, tau_hi, win=10.0):
    """Sharpest local slope increase (Theil-Sen slopes over win days
    either side) on the binned levels, within [tau_lo, tau_hi].
    Returns (score, tau) or None."""
    best = None
    for k in range(1, len(bins)):
        tau = bins[k]["start"]
        if tau < tau_lo or tau > tau_hi:
            continue
        pre = [b for b in bins if tau - win <= b["c"] < tau]
        post = [b for b in bins if tau <= b["c"] <= tau + win]
        if len(pre) < 3 or len(post) < 3:
            continue
        s1 = theil_sen([b["c"] for b in pre], [b["level"] for b in pre])
        s2 = theil_sen([b["c"] for b in post], [b["level"] for b in post])
        score = s2 - s1
        if best is None or score > best[0]:
            best = (score, tau)
    return best


def kink_fit(bins):
    """Best constant-then-linear model (free pre level, free post
    line). Returns (loss, tau_time, pre_level, slope). The flat pre
    level is the point: a free pre slope lets a broken-line fit absorb
    the rise's early drift and push tau far from the true onset."""
    nb = len(bins)
    best = None
    pre_n = [0] * (nb + 1)
    for i in range(nb):
        pre_n[i + 1] = pre_n[i] + bins[i]["n"]
    for k in range(2, nb - 1):
        tau = bins[k]["start"]
        if pre_n[k] < 6:
            continue
        if bins[k - 1]["t_last"] - bins[0]["t_first"] < 10.0:
            continue
        if pre_n[nb] - pre_n[k] < 7:
            continue
        if bins[-1]["t_last"] - bins[k]["t_first"] < 7.0:
            continue
        pre = [(bins[i]["level"], bins[i]["n"]) for i in range(k)]
        c = wmedian(pre)
        if c is None:
            continue
        sw = sx = sy = sxx = sxy = 0.0
        for i in range(k, nb):
            w = float(bins[i]["n"])
            x = bins[i]["c"] - tau
            yy = bins[i]["level"]
            sw += w
            sx += w * x
            sy += w * yy
            sxx += w * x * x
            sxy += w * x * yy
        den = sw * sxx - sx * sx
        if den <= 1e-12:
            continue
        slope = (sw * sxy - sx * sy) / den
        inter = (sy - slope * sx) / sw
        if slope < 0:
            slope = 0.0
            inter = wmedian([(bins[i]["level"], bins[i]["n"])
                             for i in range(k, nb)]) or c
        loss = 0.0
        for i in range(nb):
            if i < k:
                pred = c
            else:
                pred = inter + slope * (bins[i]["c"] - tau)
            loss += bins[i]["n"] * abs(bins[i]["level"] - pred)
        if best is None or loss < best[0]:
            best = (loss, tau, c, slope)
    return best


# --- onset refinement -------------------------------------------------------

def refine_onset(ta, ya, bins, tau, thresh, sustain=0.10):
    """Midpoint between the last sub-threshold reading and the first
    sustained reading above `thresh` (a log level) around time tau."""
    width = bins[1]["start"] - bins[0]["start"] if len(bins) > 1 else 2.0
    lo_t = tau - width
    hi_t = tau + 2.0 * width
    start_i = 0
    while start_i < len(ta) and ta[start_i] < lo_t:
        start_i += 1
    f = None
    for i in range(start_i, len(ta)):
        if ta[i] > hi_t:
            break
        if ya[i] > thresh:
            nxt = [ya[j] for j in range(i + 1, min(len(ta), i + 5))]
            if nxt and median(nxt) > thresh - 0.05:
                f = i
                break
    if f is None:
        before = [i for i in range(len(ta)) if ta[i] < tau]
        at = [i for i in range(len(ta)) if ta[i] >= tau]
        if before and at:
            return 0.5 * (ta[before[-1]] + ta[at[0]])
        if at:
            return ta[at[0]]
        return ta[-1]
    if f == 0:
        return ta[0]
    return 0.5 * (ta[f - 1] + ta[f])


# --- main classification ----------------------------------------------------

def classify(timestamps, values):
    n = len(timestamps)
    if n == 0:
        return "insufficient_data", None
    order = sorted(range(n), key=lambda i: timestamps[i])
    t = [timestamps[i] for i in order]
    v = [values[i] for i in order]
    y = [math.log(max(vi, 1e-12)) for vi in v]

    is_floor = detect_floor(t, y)
    act_idx = [i for i in range(n) if not is_floor[i]]
    if len(act_idx) < 15:
        return "insufficient_data", None
    t_act = [t[i] for i in act_idx]
    if t_act[-1] - t_act[0] < 14.0:
        return "insufficient_data", None

    y_act = [y[i] for i in act_idx]
    keep = remove_glitches(y_act)
    ta = [t_act[i] for i in keep]
    ya = [y_act[i] for i in keep]
    if len(ta) < 15:
        ta, ya = t_act, y_act
    span = ta[-1] - ta[0]
    width = max(2.0, span / 45.0)
    bins = make_bins(ta, ya, width)
    if len(bins) < 4:
        return "no_change", None

    early = [b for b in bins if b["start"] < ta[0] + 14.0]
    if len(early) < 2:
        early = bins[:3]
    l0 = wmedian([(b["level"], b["n"]) for b in early])
    if l0 is None:
        return "no_change", None

    segs = segment_bins(bins)
    sf = step_fit(bins)
    bl = broken_line_fit(bins)
    kf = kink_fit(bins)

    # --- spike: an elevated middle stretch that recovers ---------------
    # Binary segmentation cannot isolate a short spike (the stretch is
    # too small a share of the series), so scan the binned levels for a
    # bump directly: consecutive bins elevated above a local baseline,
    # with the level after the bump back at the baseline and the bump's
    # peak clearly above the recovered level (so a step with a brief
    # overshoot, which decays onto the new plateau, is not a spike).
    def spike_scan():
        cands = []
        nb = len(bins)
        for a in range(nb):
            # nearest bins before/after the bump (a gap must not empty
            # either side: dev-7's spike is followed by a 41-day gap)
            pre_bins = bins[max(0, a - 5):a]
            if not pre_bins:
                continue
            pre = wmedian([(b["level"], b["n"]) for b in pre_bins])
            if pre is None:
                continue
            z = a
            while z < nb and bins[z]["level"] > pre + 0.35:
                z += 1
            if z == a:
                continue
            t_on = bins[a]["t_first"]
            t_off = bins[z - 1]["t_last"]
            post_bins = bins[z:z + 5]
            if len(post_bins) < 2:
                continue
            post = wmedian([(b["level"], b["n"]) for b in post_bins])
            if post is None:
                continue
            peak = max(b["level"] for b in bins[a:z])
            if peak - pre < 0.45 or peak - post < 0.20:
                continue
            # recovery is relative to the bump's height: the level
            # after the bump must be back at least 40% of the way from
            # the peak toward the pre level (the baseline can drift,
            # e.g. an operating-level mix shift, so an absolute test
            # fails real spikes such as dev-7).
            if post - pre > 0.60 * (peak - pre):
                continue
            thresh = 0.5 * (pre + peak)
            elev = [i for i in range(len(ta))
                    if t_on <= ta[i] <= t_off and ya[i] > thresh]
            if len(elev) >= 5 and ta[elev[-1]] - ta[elev[0]] >= 2.0:
                cands.append((peak - pre, t_on, thresh))
        if not cands:
            return None
        cands.sort(reverse=True)
        _sig, t_on, thresh = cands[0]
        return refine_onset(ta, ya, bins, t_on, thresh)

    onset = spike_scan()
    if onset is not None:
        if ta[-1] - onset < 7.0:
            return "insufficient_data", None
        return "spike_recovery", onset

    # --- step or rise ----------------------------------------------------
    # A rise is a constant-then-line kink: the flat pre level stops the
    # fit absorbing the rise's early drift into a pre slope. The free
    # broken-line fit is kept as a fallback for two-stage rises, where
    # a single post line fits poorly.
    step_sig = sf is not None and sf[3] - sf[2] >= 0.15
    rise_tau = None
    rise_base = None
    if kf is not None:
        _loss, _tau, _c, _slope = kf
        if _slope >= 0.015 and _slope * max(ta[-1] - _tau, 0.0) >= 0.30:
            if sf is None or kf[0] <= sf[0] * 0.98:
                rise_tau = _tau
                rise_base = _c
    if rise_tau is None and bl is not None:
        _loss, _tau, _a, b1, b2 = bl
        if b2 - b1 >= 0.015 and b2 * max(ta[-1] - bl[1], 0.0) >= 0.30:
            if sf is None or bl[0] <= sf[0] * 0.98:
                rise_tau = _tau
                rise_base = _a
    if rise_tau is not None:
        tau = rise_tau
        lk = local_kink_bins(bins, tau - 30.0, tau + 30.0, win=15.0)
        if lk is not None and lk[0] >= 0.015:
            tau = lk[1]
        onset = refine_onset(ta, ya, bins, tau, rise_base + 0.10)
        if ta[-1] - onset < 7.0:
            return "insufficient_data", None
        return "sustained_rise", onset
    if step_sig:
        onset = refine_onset(ta, ya, bins, sf[1],
                             0.5 * (sf[2] + sf[3]))
        if ta[-1] - onset < 7.0:
            return "insufficient_data", None
        return "step_stable", onset

    # --- no sustained change: check rule C on the tail -------------------
    return tail_check(ta, ya, bins, l0)


def tail_check(ta, ya, bins, l0):
    """No sustained change found. Check rule C: a clear upward
    departure only at the very end. Otherwise no_change."""
    nb = len(bins)
    j = nb - 1
    while j >= 0 and bins[j]["level"] > l0 + 0.35:
        j -= 1
    dep_bin = j + 1
    if dep_bin >= nb:
        return "no_change", None
    first_dep_t = bins[dep_bin]["t_first"]
    if ta[-1] - first_dep_t >= 7.0:
        return "no_change", None
    elev = [i for i in range(len(ta))
            if ta[i] >= first_dep_t and ya[i] > l0 + 0.30]
    if len(elev) < 2:
        return "no_change", None
    if bins[-1]["level"] < l0 + 0.30:
        return "no_change", None  # decayed: restart transient
    tail_lvl = wmedian([(b["level"], b["n"]) for b in bins[dep_bin:]])
    earlier = [bb for bb in bins[:dep_bin]
               if abs(bb["level"] - tail_lvl) <= 0.20]
    if len(earlier) >= 3:
        return "no_change", None  # return to an earlier high regime
    pre_i = [i for i in range(len(ta)) if ta[i] < first_dep_t]
    if not pre_i:
        return "no_change", None
    mid = 0.5 * (ta[pre_i[-1]] + ta[elev[0]])
    if ta[-1] - mid < 7.0:
        return "insufficient_data", None
    return "no_change", None


# --- IO ---------------------------------------------------------------------

def solve_one(data):
    timestamps = data.get("timestamps")
    values = data.get("values")
    if (not isinstance(timestamps, list) or not isinstance(values, list)
            or len(timestamps) != len(values) or len(timestamps) == 0):
        return {"label": "insufficient_data", "onset_time": None}
    try:
        ts = [float(x) for x in timestamps]
        vs = [float(x) for x in values]
    except (TypeError, ValueError):
        return {"label": "insufficient_data", "onset_time": None}
    if any(not math.isfinite(x) for x in ts + vs):
        return {"label": "insufficient_data", "onset_time": None}
    label, onset = classify(ts, vs)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = ts[len(ts) // 2]
        onset = min(max(onset, ts[0]), ts[-1])
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = []
    if len(argv) > 1:
        files = argv[1:]
    else:
        try:
            names = sorted(os.listdir(in_dir))
        except OSError:
            return 0
        files = [os.path.join(in_dir, nm) for nm in names
                 if nm.endswith(".in")]
    os.makedirs(out_dir, exist_ok=True)
    for path in files:
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            result = {"label": "insufficient_data", "onset_time": None}
            with open(os.path.join(out_dir, stem + ".out"), "w",
                      encoding="utf-8") as fh:
                fh.write(json.dumps(result) + "\n")
            continue
        result = solve_one(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
