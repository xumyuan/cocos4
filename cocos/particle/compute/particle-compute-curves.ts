/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import CurveRange from '../animator/curve-range';
import GradientRange from '../animator/gradient-range';
import { Gradient } from '../../core/curves/gradient';
import { Color } from '../../core/math/color';
import { ExtrapolationMode, RealCurve, RealInterpolationMode } from '../../core/curves/curve';
import { clamp01, EPSILON } from '../../core/math/utils';

export const DEFAULT_PARTICLE_COMPUTE_CURVE_SAMPLES = 128;
export const PARTICLE_COMPUTE_SCALAR_LUT_REL_TOL = 0.002;
export const PARTICLE_COMPUTE_SCALAR_LUT_ABS_TOL = 1e-5;
export const PARTICLE_COMPUTE_COLOR_LUT_BYTE_TOL = 1;
export const PARTICLE_COMPUTE_MODULE_HEADER_FLOATS = 128;

export const ComputeScalarOffset = {
    LOW: 0,
    HIGH: 1,
    COUNT: 2,
    MIN_TIME: 3,
    INV_RANGE: 4,
    WORDS: 5,
} as const;

export const ComputeColorOffset = {
    MODE: 0,
    FIRST: 1,
    SECOND: 2,
    LUT_COUNT: 3,
    WORDS: 4,
} as const;

export const ComputeColorLutOffset = {
    RG: 0,
    BA: 1,
    WORDS: 2,
} as const;

export const ComputeGradientOffset = {
    COLORS: 0,
    COLOR_COUNT: 1,
    ALPHAS: 2,
    ALPHA_COUNT: 3,
    WORDS: 4,
} as const;

export const ComputeGradientKeyOffset = {
    ALPHA_WORDS: 1,
    COLOR_WORDS: 3,
} as const;

export interface ParticleComputeCurvePackOptions {
    readonly samples?: number;
    readonly optimizeLut?: boolean;
    readonly trimCurveDomain?: boolean;
}

export interface ComputeScalarCurve {
    readonly mode: number;
    evaluate(time: number, randomRatio: number): number;
}

export interface ComputeColor {
    readonly r: number;
    readonly g: number;
    readonly b: number;
    readonly a: number;
}

export interface ComputeGradient {
    readonly mode: number;
    readonly colorKeys: readonly { readonly time: number; readonly color: ComputeColor }[];
    readonly alphaKeys: readonly { readonly time: number; readonly alpha: number }[];
}

export interface ComputeColorRange {
    readonly mode: number;
    readonly color: ComputeColor;
    readonly colorMin: ComputeColor;
    readonly colorMax: ComputeColor;
    readonly gradient: ComputeGradient;
    readonly gradientMin: ComputeGradient;
    readonly gradientMax: ComputeGradient;
}

export type ComputeScalar = ComputeScalarCurve | number;

const evaluateRange = CurveRange.prototype.evaluate;
const evaluateSpline = RealCurve.prototype.evaluate;
const clampedByte = new Uint8ClampedArray(1);

function isStandardSpline (curve: RealCurve): boolean {
    return curve instanceof RealCurve && curve.evaluate === evaluateSpline;
}

function activeBoundary (curve: RealCurve, fromStart: boolean): number {
    const last = curve.keyFramesCount - 1;
    const edge = fromStart ? 0 : last;
    const step = fromStart ? 1 : -1;
    const edgeTime = curve.getKeyframeTime(edge);
    if (fromStart ? edgeTime > 0 : edgeTime < 1) {
        const mode = fromStart ? curve.preExtrapolation : curve.postExtrapolation;
        const flat = mode === ExtrapolationMode.CLAMP || (mode === ExtrapolationMode.LINEAR
            && curve.getKeyframeValue(edge).value === curve.getKeyframeValue(edge + step).value);
        if (!flat) return fromStart ? 0 : 1;
    }

    const opposite = fromStart ? last : 0;
    for (let i = edge; i !== opposite; i += step) {
        const segment = fromStart ? i : i - 1;
        const start = curve.getKeyframeTime(segment);
        const end = curve.getKeyframeTime(segment + 1);
        // RealCurve can snap to either key within its binary search epsilon.
        const padding = end - start <= EPSILON ? EPSILON : 0;
        if (end + padding <= 0 || start - padding >= 1) {
            continue;
        }

        const prev = curve.getKeyframeValue(segment);
        const next = curve.getKeyframeValue(segment + 1);
        if (prev.value !== next.value
            || (prev.interpolationMode === RealInterpolationMode.CUBIC && (prev.rightTangent !== 0 || next.leftTangent !== 0))) {
            return clamp01(fromStart ? start - padding : end + padding);
        }
    }
    return clamp01(curve.getKeyframeTime(opposite));
}

function finite (value: number): number {
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
        throw new RangeError('Particle module data must be finite f32');
    }
    return value;
}

export function quantizeComputeByte (value: number): number {
    clampedByte[0] = value;
    return clampedByte[0];
}

function scalarTolerance (values: readonly number[]): number {
    let min = Infinity;
    let max = -Infinity;
    for (const value of values) {
        if (value < min) min = value;
        if (value > max) max = value;
    }
    return min === max ? 0 : Math.max(PARTICLE_COMPUTE_SCALAR_LUT_ABS_TOL, (max - min) * PARTICLE_COMPUTE_SCALAR_LUT_REL_TOL);
}

function sampleLut (table: readonly number[], t: number): number {
    if (table.length <= 1) return table[0];

    const at = t * (table.length - 1);
    const lo = Math.floor(at);
    const hi = Math.ceil(at);
    return table[lo] + (table[hi] - table[lo]) * (at - lo);
}

/** Build-time parameter compilation, never a per-particle simulation or upload. */
export class ParticleComputeCurvePacker {
    public readonly values: number[];
    public readonly samples: number;

    private readonly _optimize: boolean;
    private readonly _trimCurveDomain: boolean;

    public constructor (
        headerFloats = PARTICLE_COMPUTE_MODULE_HEADER_FLOATS,
        options: number | ParticleComputeCurvePackOptions = {},
    ) {
        const settings = typeof options === 'number' ? { samples: options } : options;
        const samples = settings.samples ?? DEFAULT_PARTICLE_COMPUTE_CURVE_SAMPLES;
        if (!Number.isInteger(samples) || samples < 2 || samples > 4096) {
            throw new RangeError('Curve samples must be in [2, 4096]');
        }

        this.values = new Array(headerFloats).fill(0);
        this.samples = samples;
        this._optimize = settings.optimizeLut ?? true;
        this._trimCurveDomain = settings.trimCurveDomain ?? true;
    }

    public append (values: readonly number[]): number {
        const offset = this.values.length;
        for (const value of values) {
            this.values.push(finite(value));
        }
        return offset;
    }

    // Bake at configured resolution and compress to the smallest power-of-two table within tolerance (UE-style OptimizeLUT).
    private bake (evaluate: (time: number) => number[], isColor: boolean): number[][] {
        const n = this.samples;
        const fullRows = Array.from({ length: n }, (_, i) => evaluate(i / (n - 1)));
        const full = fullRows[0].map((_, c) => fullRows.map((row) => row[c]));
        if (!this._optimize) {
            return full;
        }

        const tolerances = full.map((channel) => (isColor ? PARTICLE_COMPUTE_COLOR_LUT_BYTE_TOL : scalarTolerance(channel)));
        for (let m = 1; m < n; m *= 2) {
            const rows = Array.from({ length: m }, (_, i) => evaluate(m === 1 ? 0 : i / (m - 1)));
            const candidate = rows[0].map((_, c) => rows.map((row) => row[c]));
            let ok = true;
            for (let i = 0; i < n && ok; ++i) {
                const t = i / (n - 1);
                for (let c = 0; c < candidate.length; ++c) {
                    const sample = sampleLut(candidate[c], t);
                    const value = isColor ? quantizeComputeByte(sample) : sample;
                    if (Math.abs(value - full[c][i]) > tolerances[c]) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                return candidate;
            }
        }
        return full;
    }

    public scalar (curve: ComputeScalar | null | undefined, fallback = 0): number {
        const Mode = CurveRange.Mode;
        const source = curve ?? fallback;
        const mode = typeof source === 'number' ? Mode.Constant : source.mode;

        if (source instanceof CurveRange && source.evaluate === evaluateRange
            && ((mode === Mode.Curve && isStandardSpline(source.spline))
                || (mode === Mode.TwoCurves && isStandardSpline(source.splineMin) && isStandardSpline(source.splineMax)))) {
            const curves = mode === Mode.Curve ? [source.spline] : [source.splineMin, source.splineMax];
            const evaluate = (t: number): number[] => curves.map((spline) => Math.fround(finite(spline.evaluate(t) * source.multiplier)));
            if (!this._trimCurveDomain) {
                if (this._optimize && curves.every((spline) => spline.keyFramesCount <= 1)) {
                    return this.scalarTables(evaluate(0).map((v) => [v]));
                }
                return this.scalarTables(this.bake(evaluate, false));
            }

            let minTime = 1;
            let maxTime = 0;
            for (const spline of curves) {
                if (spline.keyFramesCount <= 1) {
                    continue;
                }
                const start = activeBoundary(spline, true);
                const end = activeBoundary(spline, false);
                if (start < end) {
                    minTime = Math.min(minTime, start);
                    maxTime = Math.max(maxTime, end);
                }
            }

            if (minTime >= maxTime) {
                const count = this._optimize ? 1 : this.samples;
                return this.scalarTables(evaluate(0).map((v) => new Array<number>(count).fill(v)));
            }

            // Clipping at 0 or 1 can also leave a sub-epsilon interval.
            if (maxTime - minTime < EPSILON) {
                minTime = Math.max(0, minTime - EPSILON);
                maxTime = Math.min(1, maxTime + EPSILON);
            }
            // Anchor the bake to the stored f32 origin, rounding outward to include the first active key.
            minTime = Math.fround(Math.fround(minTime) > minTime ? minTime * (1 - 2 ** -24) : minTime);
            const range = maxTime - minTime;
            const tables = this.bake((u) => evaluate(u === 1 ? maxTime : minTime + u * range), false);
            return this.scalarTables(tables, minTime, 1 / range);
        }

        const evaluate = (t: number, random: number): number => finite(
            typeof source === 'number' ? source : source.evaluate(t, random),
        );
        const count = mode === Mode.Constant || mode === Mode.TwoConstants ? 1 : this.samples;
        const low: number[] = [];
        const high: number[] = [];
        for (let i = 0; i < count; ++i) {
            const time = count === 1 ? 0 : i / (count - 1);
            low.push(evaluate(time, 0));
            if (mode === Mode.TwoCurves || mode === Mode.TwoConstants) {
                high.push(evaluate(time, 1));
            }
        }

        const tables = high.length ? [low, high] : [low];
        if (this._optimize && count > 1) {
            const tolerances = tables.map(scalarTolerance);
            // A 128-point grid has 127 intervals (prime), so only its endpoints form a smaller uniform subset.
            const maxCandidate = count === 128 ? 2 : count - 1;
            for (let n = 1; n <= maxCandidate; n *= 2) {
                if (n > 1 && (count - 1) % (n - 1) !== 0) {
                    continue;
                }
                const subsets = tables.map((table) => Array.from({ length: n }, (_, i) => table[n === 1 ? 0 : i * (count - 1) / (n - 1)]));
                if (tables.every((table, c) => table.every((v, i) => Math.abs(sampleLut(subsets[c], i / (count - 1)) - v) <= tolerances[c]))) {
                    return this.scalarTables(subsets);
                }
            }
        }
        return this.scalarTables(tables);
    }

    private scalarTables (tables: number[][], minTime = 0, invRange = 1): number {
        const [low, high] = tables;
        const a = this.append(low);
        const b = high && high.some((v, i) => v !== low[i]) ? this.append(high) : a;

        const offsets = ComputeScalarOffset;
        const descriptor = new Array<number>(offsets.WORDS);
        descriptor[offsets.LOW] = a;
        descriptor[offsets.HIGH] = b;
        descriptor[offsets.COUNT] = low.length;
        descriptor[offsets.MIN_TIME] = low.length === 1 ? 0 : minTime;
        descriptor[offsets.INV_RANGE] = low.length === 1 ? 0 : invRange;
        return this.append(descriptor);
    }

    public gradient (gradient: ComputeGradient): number {
        const colors: number[] = [];
        const alphas: number[] = [];
        for (const key of gradient.colorKeys) {
            colors.push(key.color.r / 255, key.color.g / 255, key.color.b / 255);
        }
        for (const key of gradient.alphaKeys) {
            alphas.push(key.alpha / 255);
        }

        const offsets = ComputeGradientOffset;
        const descriptor = new Array<number>(offsets.WORDS);
        descriptor[offsets.COLORS] = this.append(colors);
        descriptor[offsets.COLOR_COUNT] = gradient.colorKeys.length;
        descriptor[offsets.ALPHAS] = this.append(alphas);
        descriptor[offsets.ALPHA_COUNT] = gradient.alphaKeys.length;
        return this.append(descriptor);
    }

    public color (range?: ComputeColorRange | null): number {
        const Mode = GradientRange.Mode;
        const rgba = (color: ComputeColor): number[] => [color.r / 255, color.g / 255, color.b / 255, color.a / 255];
        let mode = Mode.Color;
        let first: number;
        let second = 0;
        let count = 0;
        if (range?.mode === Mode.TwoColors) {
            mode = range.mode;
            first = this.append(rgba(range.colorMin));
            second = this.append(rgba(range.colorMax));
        } else if (range?.mode === Mode.Gradient || range?.mode === Mode.TwoGradients) {
            mode = range.mode;
            const gradients = range.mode === Mode.Gradient ? [range.gradient] : [range.gradientMin, range.gradientMax];
            const channels = this.bakeGradients(gradients);
            count = channels[0].length;
            first = this.appendColorLut(channels, 0);
            if (gradients.length === 2) {
                second = this.appendColorLut(channels, 4);
            }
        } else if (range?.mode === Mode.RandomColor) {
            mode = range.mode;
            if (!range.gradient.colorKeys.length || !range.gradient.alphaKeys.length) {
                throw new RangeError('RandomColor needs both color and alpha keys');
            }
            first = this.gradient(range.gradient);
        } else {
            first = this.append(range ? rgba(range.color) : [1, 1, 1, 1]);
        }

        const offsets = ComputeColorOffset;
        const descriptor = new Array<number>(offsets.WORDS);
        descriptor[offsets.MODE] = mode;
        descriptor[offsets.FIRST] = first;
        descriptor[offsets.SECOND] = second;
        descriptor[offsets.LUT_COUNT] = count;
        return this.append(descriptor);
    }

    private bakeGradients (gradients: ComputeGradient[]): number[][] {
        const evaluators = gradients.map(({ colorKeys, alphaKeys, mode }) => {
            for (const { time, color } of colorKeys) {
                finite(time);
                finite(color.r);
                finite(color.g);
                finite(color.b);
            }
            for (const { time, alpha } of alphaKeys) {
                finite(time);
                finite(alpha);
            }

            // Use the engine evaluator for both deserialized gradients and structural inputs.
            return Object.assign(new Gradient(), { colorKeys, alphaKeys, mode });
        });
        const scratch = new Color();
        const evaluate = (t: number): number[] => {
            const channels: number[] = [];
            for (const gradient of evaluators) {
                gradient.evaluateFast(scratch, t);
                channels.push(scratch.r, scratch.g, scratch.b, scratch.a);
            }
            return channels;
        };
        if (this._optimize && gradients.every((g) => g.colorKeys.length <= 1 && g.alphaKeys.length <= 1)) {
            return evaluate(0).map((value) => [value]);
        }
        return this.bake(evaluate, true);
    }

    private appendColorLut (channels: number[][], base: number): number {
        const offset = this.values.length;
        for (let i = 0; i < channels[base].length; ++i) {
            this.values.push(channels[base][i] | (channels[base + 1][i] << 8), channels[base + 2][i] | (channels[base + 3][i] << 8));
        }
        return offset;
    }

    public finish (): Float32Array {
        return new Float32Array(this.values);
    }
}
