/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import CurveRange from '../animator/curve-range';
import GradientRange from '../animator/gradient-range';
import { Gradient } from '../../core/curves/gradient';
import { Color } from '../../core/math/color';
import { RealCurve } from '../../core/curves/curve';
import { compileScalar, sampledScalar } from './particle-compute-scalar';
import { floatWord, ScalarTier } from './particle-compute-curve-layout';

export const DEFAULT_PARTICLE_COMPUTE_CURVE_SAMPLES = 128;
export const PARTICLE_COMPUTE_MODULE_HEADER_WORDS = 128;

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

export function quantizeComputeByte (value: number): number {
    if (!Number.isFinite(value)) {
        throw new RangeError('Particle color must be finite');
    }
    clampedByte[0] = value;
    return clampedByte[0];
}

function rgbWord (c: ComputeColor): number {
    return quantizeComputeByte(c.r) | quantizeComputeByte(c.g) << 8 | quantizeComputeByte(c.b) << 16;
}

function rgba (c: ComputeColor): number {
    return (rgbWord(c) | quantizeComputeByte(c.a) << 24) >>> 0;
}

function sameGradient (a: ComputeGradient, b: ComputeGradient): boolean {
    if (a === b) return true;
    if (a.mode !== b.mode || a.colorKeys.length !== b.colorKeys.length || a.alphaKeys.length !== b.alphaKeys.length) return false;

    return a.colorKeys.every((key, i) => key.time === b.colorKeys[i].time && rgbWord(key.color) === rgbWord(b.colorKeys[i].color))
        && a.alphaKeys.every((key, i) => key.time === b.alphaKeys[i].time && key.alpha === b.alphaKeys[i].alpha);
}

function gradientChannel (times: number[], values: number[], fixed: boolean): number[] {
    const knots: number[] = [];
    const inv: number[] = [];
    const left: number[] = [];
    const right: number[] = [];
    for (let i = 1; i < times.length; ++i) {
        if (times[i] > times[i - 1]) {
            knots.push(times[i - 1]);
            inv.push(floatWord(1 / (times[i] - times[i - 1])));
            left.push(values[fixed ? i : i - 1]);
            right.push(values[i]);
        }
    }

    const first = times[0];
    const last = times[times.length - 1];
    const meta = knots.length | Number(times.length === 1) << 16;
    return [meta, floatWord(first), floatWord(last), values[0], values[values.length - 1],
        floatWord(first > 0 ? 1 / first : 0), floatWord(last < 1 ? 1 / (1 - last) : 0),
        ...knots.map(floatWord), ...inv, ...left, ...right];
}

/** Compile an emitter's read-only mixed u32/f32 parameter buffer. Offset zero is reserved. */
export class ParticleComputeCurvePacker {
    public readonly values: number[];
    public readonly samples: number;
    private readonly _optimize: boolean;
    private readonly _trim: boolean;

    public constructor (headerWords = PARTICLE_COMPUTE_MODULE_HEADER_WORDS, options: number | ParticleComputeCurvePackOptions = {}) {
        const settings = typeof options === 'number' ? { samples: options } : options;
        this.samples = settings.samples ?? DEFAULT_PARTICLE_COMPUTE_CURVE_SAMPLES;
        if (!Number.isInteger(this.samples) || this.samples < 2 || this.samples > 4096) {
            throw new RangeError('Curve samples must be in [2, 4096]');
        }

        this.values = new Array<number>(Math.max(1, headerWords)).fill(0);
        this._optimize = settings.optimizeLut ?? true;
        this._trim = settings.trimCurveDomain ?? true;
    }

    public append (words: readonly number[]): number {
        const offset = this.values.length;
        for (const word of words) {
            this.values.push(word);
        }
        return offset;
    }

    public scalar (curve: ComputeScalar | null | undefined, fallback = 0): number {
        const source = curve ?? fallback;
        const mode = typeof source === 'number' ? CurveRange.Mode.Constant : source.mode;
        const two = mode === CurveRange.Mode.TwoCurves || mode === CurveRange.Mode.TwoConstants;
        let low: number[];
        let high: number[] | undefined;
        if (typeof source === 'number') {
            low = [ScalarTier.CONST, floatWord(source)];
        } else if (mode === CurveRange.Mode.Constant || mode === CurveRange.Mode.TwoConstants) {
            low = [ScalarTier.CONST, floatWord(source.evaluate(0, 0))];
            if (two) {
                high = [ScalarTier.CONST, floatWord(source.evaluate(0, 1))];
            }
        } else {
            const native = source instanceof CurveRange && source.evaluate === evaluateRange;
            const min = native ? (two ? source.splineMin : source.spline) : null;
            const max = native && two ? source.splineMax : null;
            if (native && min && isStandardSpline(min) && (!two || (max && isStandardSpline(max)))) {
                const compile = (spline: RealCurve): number[] => compileScalar(
                    spline,
                    source.multiplier,
                    this.samples,
                    this._optimize,
                    this._trim,
                );
                low = compile(min);
                if (max) {
                    high = compile(max);
                }
            } else {
                const lows: number[] = [];
                const highs: number[] = [];
                // Opaque callbacks can observe both the number and the order of invocations.
                for (let i = 0; i < this.samples; ++i) {
                    const t = i / (this.samples - 1);
                    lows.push(Math.fround(source.evaluate(t, 0)));
                    if (two) {
                        highs.push(Math.fround(source.evaluate(t, 1)));
                    }
                }
                low = sampledScalar(lows, 0, 1, this._optimize);
                if (two) {
                    high = sampledScalar(highs, 0, 1, this._optimize);
                }
            }
        }

        const lowDesc = this.append(low);
        let highDesc = 0;
        if (high) {
            if (low.length !== high.length || high.some((word, i) => word !== low[i])) {
                highDesc = this.append(high);
            }
        }
        return this.append([lowDesc, highDesc]);
    }

    private gradient (g: ComputeGradient): number {
        const rgbTimes = g.colorKeys.map((k) => Math.fround(k.time));
        const alphaTimes = g.alphaKeys.map((k) => Math.fround(k.time));
        const sorted = (keys: readonly { time: number }[]): boolean => keys.every((k, i) => !i || k.time >= keys[i - 1].time);
        for (const times of [rgbTimes, alphaTimes]) {
            if (times.some((t) => !Number.isFinite(t))) {
                throw new RangeError('Gradient key time must be finite f32');
            }
        }
        const colorSorted = sorted(g.colorKeys);
        const alphaSorted = sorted(g.alphaKeys);
        const rgb = g.colorKeys.map((k) => rgbWord(k.color));
        const alpha = g.alphaKeys.map((k) => floatWord(k.alpha));
        // Count non-zero-width intervals before allocating segment arrays for very large gradients.
        const segments = (times: number[]): number => times.reduce((n, t, i) => n + Number(i > 0 && t > times[i - 1]), 0);
        const words = (n: number): number => 7 + 4 * n;
        if (this._optimize && colorSorted && alphaSorted && 3 + words(segments(rgbTimes)) + words(segments(alphaTimes)) <= 131) {
            const fixed = g.mode === Gradient.Mode.Fixed;
            const colors = this.append(gradientChannel(rgb.length ? rgbTimes : [0], rgb.length ? rgb : [0xffffff], fixed));
            const alphaValues = alpha.length ? alpha : [floatWord(255)];
            const alphas = this.append(gradientChannel(alpha.length ? alphaTimes : [0], alphaValues, fixed));
            return this.append([0, colors, alphas]);
        }

        const source = Object.assign(new Gradient(), g);
        const out = new Color();
        const count = this._optimize ? 129 : this.samples;
        return this.append([1, count, ...Array.from({ length: count }, (_, i) => rgba(source.evaluateFast(out, i / (count - 1))))]);
    }

    public color (range?: ComputeColorRange | null): number {
        const Mode = GradientRange.Mode;
        let mode = range?.mode ?? Mode.Color;
        let first = 0xffffffff;
        let second = 0;
        if (range) {
            switch (mode) {
            case Mode.TwoColors:
                first = rgba(range.colorMin);
                second = rgba(range.colorMax);
                break;
            case Mode.Gradient:
                first = this.gradient(range.gradient);
                break;
            case Mode.TwoGradients:
                first = this.gradient(range.gradientMin);
                second = sameGradient(range.gradientMin, range.gradientMax) ? 0 : this.gradient(range.gradientMax);
                break;
            case Mode.RandomColor: {
                const { colorKeys, alphaKeys } = range.gradient;
                if (!colorKeys.length || !alphaKeys.length) {
                    throw new RangeError('RandomColor needs both color and alpha keys');
                }
                const rgb = this.append(colorKeys.map((k) => rgbWord(k.color)));
                const alpha = this.append(alphaKeys.map((k) => quantizeComputeByte(k.alpha)));
                first = this.append([rgb, colorKeys.length, alpha, alphaKeys.length]);
                break;
            }
            default:
                mode = Mode.Color;
                first = rgba(range.color);
            }
        }
        return this.append([mode, first, second, 0]);
    }

    public finish (): Uint32Array {
        return new Uint32Array(this.values);
    }
}
