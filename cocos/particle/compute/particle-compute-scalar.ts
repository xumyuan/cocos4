/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import { EasingMethod as Ease, ExtrapolationMode as Extrap, RealCurve, RealInterpolationMode as Interp,
    type RealKeyframeValue, TangentWeightMode } from '../../core/curves/curve';
import { getEasingFn } from '../../core/curves/easing-method';
import { solveCubic } from '../../core/curves/solve-cubic';
import { floatWord, ScalarHeader, ScalarTier, ScalarWrap } from './particle-compute-curve-layout';

type Cubic = [number, number, number, number];

interface Segment {
    start: number;
    end: number;
    c: Cubic;
}

interface WeightedFit {
    parts: Segment[];
    error: number;
}

interface ScalarSamples {
    lo: number;
    hi: number;
    values: number[];
}

const MAX_SEGMENTS = 32;
const FIT_CHECKS = [0.03, 0.2, 0.5, 0.8, 0.97];

// BounceOut in each interval's local 0..1 coordinate (the other variants are mirrors).
const BOUNCE_OUT: Segment[] = [
    { start: 0, end: 1 / 2.75, c: [0, 0, 1, 0] },
    { start: 1 / 2.75, end: 2 / 2.75, c: [1, -1, 1, 0] },
    { start: 2 / 2.75, end: 2.5 / 2.75, c: [1, -0.25, 0.25, 0] },
    { start: 2.5 / 2.75, end: 1, c: [1, -0.0625, 0.0625, 0] },
];
// Split the first high-amplitude oscillation more finely; the IN variant mirrors these cuts.
const ELASTIC = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
const CIRC = [2 ** -10, 2 ** -8, 2 ** -6, 2 ** -4, 0.25, 0.5, 0.75];

function interpolateFour (sample: (u: number) => number): Cubic {
    const a = sample(0);
    // Subtract the offset before performing differences on large, nearly constant curves.
    const b = sample(1 / 3) - a;
    const c = sample(2 / 3) - a;
    const d = sample(1) - a;
    return [a, 9 * b - 4.5 * c + d, -22.5 * b + 18 * c - 4.5 * d, 13.5 * b - 13.5 * c + 4.5 * d];
}

function polynomial (c: Cubic, u: number): number {
    return ((c[3] * u + c[2]) * u + c[1]) * u + c[0];
}

function uniformCuts (count: number): number[] {
    return Array.from({ length: count - 1 }, (_, i) => (i + 1) / count);
}

// The enum orders each family as IN, OUT, IN_OUT, OUT_IN.
function familyCuts (outCuts: readonly number[], variant: number): number[] {
    const inCuts = outCuts.map((t) => 1 - t).reverse();
    if (variant === 0) return inCuts.slice();
    if (variant === 1) return outCuts.slice();

    const first = variant === 2 ? inCuts : outCuts;
    const second = variant === 2 ? outCuts : inCuts;
    return [...first.map((t) => t / 2), 0.5, ...second.map((t) => (1 + t) / 2)];
}

// Reflect both axes: F_out(u) = 1 - F_in(1 - u).
function mirror (segments: Segment[]): Segment[] {
    return segments.map(({ start, end, c: [a, b, c, d] }): Segment => ({
        start: 1 - end, end: 1 - start, c: [1 - (a + b + c + d), b + 2 * c + 3 * d, -c - 3 * d, d],
    })).reverse();
}

function scaledSegments (parts: Segment[], start: number, end: number, a: number, delta: number): Segment[] {
    return parts.map((part) => ({
        start: start + (end - start) * part.start,
        end: part.end === 1 ? end : start + (end - start) * part.end,
        c: [a + delta * part.c[0], delta * part.c[1], delta * part.c[2], delta * part.c[3]],
    }));
}

function cubicEasings (): Map<Ease, Segment[]> {
    const curve = (c: Cubic): Segment[] => [{ start: 0, end: 1, c }];
    const back = (s: number): Segment[] => curve([0, 0, -s, s + 1]);
    const join = (left: Segment[], right: Segment[]): Segment[] => [
        ...scaledSegments(left, 0, 0.5, 0, 0.5), ...scaledSegments(right, 0.5, 1, 0.5, 0.5),
    ];
    const table = new Map<Ease, Segment[]>();
    table.set(Ease.SMOOTH, curve([0, 0, 3, -2]));
    const families: [Ease, Segment[]][] = [
        [Ease.QUAD_IN, curve([0, 0, 1, 0])], [Ease.CUBIC_IN, curve([0, 0, 0, 1])],
        [Ease.BACK_IN, back(1.70158)], [Ease.BOUNCE_IN, mirror(BOUNCE_OUT)],
    ];
    for (const [base, easeIn] of families) {
        const easeOut = base === Ease.BOUNCE_IN ? BOUNCE_OUT : mirror(easeIn);
        const inOut = base === Ease.BACK_IN ? back(1.70158 * 1.525) : easeIn;
        table.set(base, easeIn);
        table.set(base + 1, easeOut);
        table.set(base + 2, join(inOut, mirror(inOut)));
        table.set(base + 3, join(easeOut, easeIn));
    }
    return table;
}

const CUBIC_EASINGS = cubicEasings();

function fitSegments (start: number, end: number, sample: (u: number) => number, cuts: number[]): Segment[] {
    const parts: Segment[] = [];
    let left = 0;
    for (const right of [...cuts, 1]) {
        const origin = left;
        const c = interpolateFour((u) => sample(origin + (right - origin) * u));
        parts.push({ start: start + (end - start) * left, end: right === 1 ? end : start + (end - start) * right, c });
        left = right;
    }
    return parts;
}

function weightedBezierSampler (start: number, end: number, from: RealKeyframeValue, to: RealKeyframeValue, scale: number): (u: number) => number {
    const duration = end - start;
    const handle = (slope: number, weight: number | undefined): [number, number] => {
        const dy = duration * slope;
        const length = weight ?? Math.sqrt(duration * duration + dy * dy) * (1 / 3);
        const angle = Math.atan(slope);
        return [Math.cos(angle) * length, Math.sin(angle) * length];
    };
    const [dx0, dy0] = handle(from.rightTangent, from.tangentWeightMode & TangentWeightMode.RIGHT ? from.rightTangentWeight : undefined);
    const [dx1, dy1] = handle(to.leftTangent, to.tangentWeightMode & TangentWeightMode.LEFT ? to.leftTangentWeight : undefined);

    // Match RealCurve's rounding when normalizing absolute control times on short intervals.
    const x1 = (start + dx0 - start) / duration;
    const x2 = (end - dx1 - start) / duration;
    const c1 = 3 * x1;
    const c2 = 3 * x2 - 6 * x1;
    const c3 = 3 * (x1 - x2) + 1;
    const y0 = from.value;
    const y1 = y0 + dy0;
    const y3 = to.value;
    const y2 = y3 - dy1;
    const roots: [number, number, number] = [0, 0, 0];

    return (u: number): number => {
        if (u === 0) return y0 * scale;
        if (u === 1) return y3 * scale;

        const count = solveCubic(-u, c1, c2, c3, roots);
        let t = roots[0];
        if (count !== 1) {
            // RealCurve selects the largest in-range root when a handle folds time.
            t = 0;
            for (let i = 0; i < count; ++i) {
                if (roots[i] > t && roots[i] <= 1) {
                    t = roots[i];
                }
            }
        }

        const s = 1 - t;
        return (s * s * s * y0 + 3 * s * s * t * y1 + 3 * s * t * t * y2 + t * t * t * y3) * scale;
    };
}

function fitWeighted (start: number, end: number, sample: (u: number) => number, preferFit: (fit: WeightedFit) => boolean): Segment[] | null {
    const trial = (cuts: number[], evaluate: (u: number) => number): WeightedFit => {
        const parts = fitSegments(start, end, evaluate, cuts);
        let error = 0;
        let left = 0;
        for (let i = 0; i < parts.length; ++i) {
            const right = cuts[i] ?? 1;
            for (const u of FIT_CHECKS) {
                error = Math.max(error, Math.abs(polynomial(parts[i].c, u) - evaluate(left + (right - left) * u)));
            }
            left = right;
        }
        return { parts, error };
    };

    // Measure the span on the four interpolation nodes and five check nodes of the first trial.
    let min = Infinity;
    let max = -Infinity;
    const first = trial([], (u) => {
        const v = sample(u);
        min = Math.min(min, v);
        max = Math.max(max, v);
        return v;
    });
    const span = max - min;
    const tolerance = Math.max(1e-5, span * 1e-3);
    if (first.error <= tolerance) return first.parts;

    for (let n = 2; n <= 16; n *= 2) {
        const cuts = uniformCuts(n);
        let best = trial(cuts, sample);
        if (n > 2) {
            const cosine = trial(cuts.map((t) => (1 - Math.cos(Math.PI * t)) / 2), sample);
            if (cosine.error < best.error) {
                best = cosine;
            }
        }
        if (best.error <= tolerance) return best.parts;
        if (n === 16 && best.error <= span * 5e-3 && preferFit(best)) return best.parts;
    }

    // Scripted handles extending beyond the key interval (w > 1) can fold time and introduce a jump.
    return null;
}

function keySegments (curve: RealCurve, key: number, scale: number, preferFit: (fit: WeightedFit) => boolean): Segment[] | null {
    const start = curve.getKeyframeTime(key);
    const end = curve.getKeyframeTime(key + 1);
    const from = curve.getKeyframeValue(key);
    const to = curve.getKeyframeValue(key + 1);
    const a = from.value * scale;
    const delta = (to.value - from.value) * scale;
    const mode = from.interpolationMode;
    const ease = from.easingMethod;
    if (mode === Interp.CUBIC) {
        if ((from.tangentWeightMode & TangentWeightMode.RIGHT) || (to.tangentWeightMode & TangentWeightMode.LEFT)) {
            return fitWeighted(start, end, weightedBezierSampler(start, end, from, to, scale), preferFit);
        }

        const m0 = from.rightTangent * (end - start) * scale;
        const m1 = to.leftTangent * (end - start) * scale;
        return [{ start, end, c: [a, m0, 3 * delta - 2 * m0 - m1, m0 + m1 - 2 * delta] }];
    }

    if (mode !== Interp.LINEAR || ease === Ease.CONSTANT) return [{ start, end, c: [a, 0, 0, 0] }];
    if (ease === Ease.LINEAR) return [{ start, end, c: [a, delta, 0, 0] }];

    const analytic = CUBIC_EASINGS.get(ease);
    if (analytic) return scaledSegments(analytic, start, end, a, delta);

    const easing = getEasingFn(ease);
    const sample = (u: number): number => {
        if (u === 0) return a;
        if (u === 1) return to.value * scale;
        return a + delta * easing(u);
    };
    if (ease >= Ease.CIRC_IN && ease <= Ease.CIRC_OUT_IN) {
        return fitSegments(start, end, sample, familyCuts(CIRC, ease - Ease.CIRC_IN));
    }
    if (ease >= Ease.ELASTIC_IN && ease <= Ease.ELASTIC_OUT_IN) {
        return fitSegments(start, end, sample, familyCuts(ELASTIC, ease - Ease.ELASTIC_IN));
    }

    // Bound compile cost for the remaining non-polynomial easing functions.
    const tolerance = Math.max(1e-5, Math.abs(delta) * 1e-4);
    for (let n = 1; ; n *= 2) {
        const cuts = uniformCuts(n);
        const parts = fitSegments(start, end, sample, cuts);
        if (n === 8) return parts;

        const bounds = [0, ...cuts, 1];
        const fits = parts.every(({ c }, i) => FIT_CHECKS.every((u) => {
            const t = bounds[i] + (bounds[i + 1] - bounds[i]) * u;
            return Math.abs(polynomial(c, u) - sample(t)) <= tolerance;
        }));
        if (fits) return parts;
    }
}

function appendSegment (parts: Segment[], seg: Segment, min: number, max: number): void {
    const start = Math.max(min, seg.start);
    const end = Math.min(max, seg.end);
    if (Math.fround(end) <= Math.fround(start)) return;

    let c = seg.c;
    if (start !== seg.start || end !== seg.end) {
        const width = seg.end - seg.start;
        const u = (start - seg.start) / width;
        const h = (end - start) / width;
        c = [polynomial(c, u), h * (c[1] + u * (2 * c[2] + 3 * u * c[3])), h * h * (c[2] + 3 * u * c[3]), h ** 3 * c[3]];
    }
    const last = parts[parts.length - 1];
    if (last && !last.c[2] && !last.c[3] && !c[2] && !c[3] && last.c[0] + last.c[1] === c[0]
        && last.c[1] / (last.end - last.start) === c[1] / (end - start)) {
        last.c[1] += c[1];
        last.end = end;
    } else {
        parts.push({ start, end, c });
    }
}

function wrapMode (mode: Extrap): number {
    return mode === Extrap.LOOP ? ScalarWrap.LOOP : mode === Extrap.PING_PONG ? ScalarWrap.PING_PONG : ScalarWrap.NONE;
}

function lutValue (values: number[], index: number): number {
    const left = Math.floor(index);
    return values[left] + (values[Math.ceil(index)] - values[left]) * (index - left);
}

function resample (values: number[], count: number): number[] {
    const last = values.length - 1;
    const stride = last / (count - 1);
    if (Number.isInteger(stride)) return Array.from({ length: count }, (_, i) => values[i * stride]);

    return Array.from({ length: count }, (_, i) => Math.fround(lutValue(values, i * last / (count - 1))));
}

function compactSamples (values: number[]): number[] {
    const tolerance = Math.max(1e-5, (Math.max(...values) - Math.min(...values)) * 1e-4);
    if (values.every((v) => Math.abs(v - values[0]) <= tolerance)) return [values[0]];

    const last = values.length - 1;
    const limit = Math.min(values.length, 257);
    // Try nested grids (2^k + 1 points), plus the old power-of-two sizes when exactly aligned.
    for (let n = 2; n < limit; n *= 2) {
        for (const count of [n, n + 1]) {
            if (count >= limit || (count === n && last % (count - 1) !== 0)) {
                continue;
            }

            const candidate = resample(values, count);
            if (values.every((v, i) => Math.abs(v - lutValue(candidate, i * (count - 1) / last)) <= tolerance)) return candidate;
        }
    }
    return values.length > limit ? resample(values, limit) : values;
}

export function sampledScalar (values: number[], min: number, max: number, optimize = false, flags = 0, wrap: number[] = []): number[] {
    if (values.some((v) => !Number.isFinite(v))) {
        throw new RangeError('Particle module data must be finite f32');
    }

    const samples = optimize ? compactSamples(values) : values;
    if (samples.length === 1) return [ScalarTier.CONST, floatWord(samples[0])];

    return [ScalarTier.LUT | flags | (samples.length << ScalarHeader.COUNT_SHIFT), ...wrap,
        floatWord(min), floatWord(max > min ? 1 / (max - min) : 0), ...samples.map(floatWord)];
}

export function compileScalar (curve: RealCurve, scale: number, samples: number, optimize: boolean, trim: boolean): number[] {
    const last = curve.keyFramesCount - 1;
    const value = (t: number): number => curve.evaluate(t) * scale;
    if (last < 1) {
        const v = last < 0 ? 0 : curve.getKeyframeValue(0).value * scale;
        return optimize ? [ScalarTier.CONST, floatWord(v)] : sampledScalar(new Array<number>(samples).fill(v), 0, 1);
    }

    const first = curve.getKeyframeTime(0);
    const end = curve.getKeyframeTime(last);
    const pre = first > 0 ? wrapMode(curve.preExtrapolation) : 0;
    const post = end < 1 ? wrapMode(curve.postExtrapolation) : 0;
    const flags = pre << ScalarHeader.PRE_SHIFT | post << ScalarHeader.POST_SHIFT;
    const wrap = flags ? [floatWord(first), floatWord(end)] : [];
    const min = flags ? (pre || first <= 0 ? first : 0) : 0;
    const max = flags ? (post || end >= 1 ? end : 1) : 1;
    const n = optimize ? 257 : samples;
    if (flags && Math.fround(end) <= Math.fround(first)) {
        // No representable base period. Bake the original CPU wrap on the particle domain.
        return sampledScalar(Array.from({ length: n }, (_, i) => Math.fround(value(i / (n - 1)))), 0, 1, optimize);
    }

    const firstValue = curve.getKeyframeValue(0).value * scale;
    const lastValue = curve.getKeyframeValue(last).value * scale;
    // Outside the keys RealCurve uses the secant or clamps before doing its epsilon key search.
    const external = (t: number, left: boolean): number => {
        const mode = left ? curve.preExtrapolation : curve.postExtrapolation;
        const origin = left ? first : end;
        const v = left ? firstValue : lastValue;
        if (mode !== Extrap.LINEAR || t === origin) return v;

        const adjacent = left ? 1 : last - 1;
        return v + (t - origin) * ((curve.getKeyframeValue(adjacent).value * scale - v) / (curve.getKeyframeTime(adjacent) - origin));
    };

    // Find the two edges without fitting or traversing the dense interior after a fallback.
    const lutDomain = (): [number, number] => {
        if (!trim) return [min, max];

        const flatKey = (i: number): boolean => {
            const from = curve.getKeyframeValue(i);
            const to = curve.getKeyframeValue(i + 1);
            return from.value === to.value && (from.interpolationMode !== Interp.CUBIC || (from.rightTangent === 0 && to.leftTangent === 0));
        };
        let lo = min;
        let hi = max;
        if (min >= first || external(min, true) === firstValue) {
            let i = 0;
            while (i < last && (curve.getKeyframeTime(i + 1) <= min || flatKey(i))) {
                ++i;
            }
            const edge = Math.min(max, Math.max(min, curve.getKeyframeTime(i)));
            // The CPU key search can select a different plateau at coincident keys.
            if (edge > min && value(edge) === value(min)) {
                lo = edge;
            }
        }
        if (max <= end || external(max, false) === lastValue) {
            let i = last;
            while (i > 0 && (curve.getKeyframeTime(i - 1) >= max || flatKey(i - 1))) {
                --i;
            }
            const edge = Math.max(min, Math.min(max, curve.getKeyframeTime(i)));
            if (edge < max && value(edge) === value(max)) {
                hi = edge;
            }
        }
        return lo < hi ? [lo, hi] : [min, max];
    };

    let baked: ScalarSamples | undefined;
    const bake = (): ScalarSamples => {
        if (baked) return baked;

        const [lo, hi] = lutDomain();
        const values = Array.from({ length: n }, (_, i) => Math.fround(value(i + 1 === n ? hi : lo + (hi - lo) * (i / (n - 1)))));
        baked = { lo, hi, values };
        return baked;
    };
    const fallback = (): number[] => {
        const { values, lo, hi } = bake();
        return sampledScalar(values, lo, hi, optimize, flags, wrap);
    };
    if (!optimize) return fallback();

    // On a short interval even the uncompressed LUT can be coarser than the 16-part cubic fit.
    const preferFit = (fit: WeightedFit): boolean => {
        const { lo, hi, values } = bake();
        const width = fit.parts[fit.parts.length - 1].end - fit.parts[0].start;
        if (width >= (hi - lo) / 2) return false;

        return fit.parts.some((part) => FIT_CHECKS.some((u) => {
            const t = part.start + (part.end - part.start) * u;
            if (t < lo || t > hi) return false;

            const at = (t - lo) / (hi - lo) * (values.length - 1);
            return Math.abs(lutValue(values, at) - value(t)) > fit.error;
        }));
    };

    const parts: Segment[] = [];
    if (min < first) {
        const right = Math.min(first, max);
        appendSegment(parts, { start: min, end: right, c: [external(min, true), external(right, true) - external(min, true), 0, 0] }, min, max);
    }
    for (let i = 0; i < last; ++i) {
        if (curve.getKeyframeTime(i) >= max) {
            break;
        }
        if (curve.getKeyframeTime(i + 1) <= min || curve.getKeyframeTime(i + 1) <= curve.getKeyframeTime(i)) {
            continue;
        }
        const segments = keySegments(curve, i, scale, preferFit);
        if (!segments) return fallback();

        for (const segment of segments) {
            appendSegment(parts, segment, min, max);
        }
        if (parts.length > MAX_SEGMENTS + 2) return fallback();
    }
    if (max > end) {
        const left = Math.max(end, min);
        appendSegment(parts, { start: left, end: max, c: [external(left, false), external(max, false) - external(left, false), 0, 0] }, min, max);
    }

    const endValue = max >= end ? external(max, false) : max <= first ? external(max, true) : value(max);
    const flat = (part: Segment): boolean => part.c[1] === 0 && part.c[2] === 0 && part.c[3] === 0;
    if (trim) {
        while (parts.length > 1 && flat(parts[0]) && parts[0].c[0] === parts[1].c[0]) {
            parts.shift();
        }
        while (parts.length > 1 && flat(parts[parts.length - 1]) && parts[parts.length - 1].c[0] === endValue) {
            parts.pop();
        }
    }
    if (!parts.length || (parts.length === 1 && flat(parts[0]) && parts[0].c[0] === endValue)) {
        return [ScalarTier.CONST, floatWord(endValue)];
    }
    if (parts.length > MAX_SEGMENTS) return fallback();

    const lo = Math.fround(parts[0].start);
    const hi = Math.fround(parts[parts.length - 1].end);
    const knots = parts.map((part) => Math.fround(part.start));
    const header = ScalarTier.PIECEWISE | flags | parts.length << ScalarHeader.COUNT_SHIFT;
    const words = [header, ...wrap, floatWord(lo), floatWord(hi), floatWord(endValue), ...knots.map(floatWord)];
    for (const part of parts) {
        words.push(floatWord(1 / (Math.fround(part.end) - Math.fround(part.start))));
    }
    for (const part of parts) {
        words.push(...part.c.map(floatWord));
    }
    return words;
}
