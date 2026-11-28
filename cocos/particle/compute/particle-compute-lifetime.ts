/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import { EasingMethod, ExtrapolationMode, RealInterpolationMode, TangentWeightMode } from '../../core/curves/curve';
import { ComputeBirthOffset, type ParticleComputeBirthBatch } from './particle-compute-birth';
import { ComputeKeyOffset as Key, ComputeScalarOffset as Scalar, ComputeSplineOffset as Spline } from './particle-compute-curves';
import { ComputeModuleOffset } from './particle-compute-modules';

interface BirthCohort {
    expires: number;
    count: number;
}

// Bound the same packed f32 curve the shader uses, including cubic and easing overshoot.
function splineBound (data: Float32Array, spline: number, time: number, scale: number): number {
    const first = data[spline + Spline.KEYS];
    const count = data[spline + Spline.COUNT];
    if (!count) return 0;

    const last = first + (count - 1) * Key.WORDS;
    const before = time < data[first + Key.TIME];
    const outside = before || time > data[last + Key.TIME];
    if (outside || count === 1) {
        const end = before ? first : last;
        const mode = data[spline + (before ? Spline.PRE_EXTRAPOLATION : Spline.POST_EXTRAPOLATION)];
        const value = data[end + Key.VALUE];
        if (count === 1 || mode === ExtrapolationMode.CLAMP) return value * scale;
        if (mode === ExtrapolationMode.LINEAR) {
            const other = end + (before ? Key.WORDS : -Key.WORDS);
            const delta = Math.fround(data[other + Key.VALUE] - value);
            const dt = Math.fround(data[other + Key.TIME] - data[end + Key.TIME]);
            const offset = Math.fround(Math.fround(time - data[end + Key.TIME]) * delta);
            return Math.fround(value + Math.fround(offset / dt)) * scale;
        }
    }

    let start = first;
    let end = last;
    if (!outside) {
        // Match the shader's binary search and f32 key snap before selecting a segment.
        let lo = 0;
        let hi = count - 1;
        const lower = Math.fround(time - 1e-6);
        const upper = Math.fround(time + 1e-6);
        while (lo <= hi) {
            const mid = Math.floor((lo + hi) / 2);
            const key = first + mid * Key.WORDS;
            if (data[key + Key.TIME] > upper) {
                hi = mid - 1;
            } else if (data[key + Key.TIME] < lower) {
                lo = mid + 1;
            } else {
                return data[key + Key.VALUE] * scale;
            }
        }
        start = first + (lo - 1) * Key.WORDS;
        end = start + Key.WORDS;
    }

    // For wrapped time include every segment: f32 wrapping can land either side of a discontinuity.
    let upper = -Infinity;
    for (let a = start; a < end; a += Key.WORDS) {
        const b = a + Key.WORDS;
        const left = data[a + Key.VALUE] * scale;
        const right = data[b + Key.VALUE] * scale;
        const mode = data[a + Key.INTERPOLATION];
        if (!outside && mode !== RealInterpolationMode.CUBIC
            && (mode === RealInterpolationMode.CONSTANT || data[a + Key.EASING] === EasingMethod.LINEAR)) {
            const f = Math.fround((time - data[a + Key.TIME]) / (data[b + Key.TIME] - data[a + Key.TIME]));
            const t = Math.max(0, Math.min(f, 1));
            const value = mode === RealInterpolationMode.CONSTANT ? left : left * (1 - t) + right * t;
            return value + (Math.abs(left) + Math.abs(right)) * 0.000001;
        }

        upper = Math.max(upper, left, right);
        if (mode === RealInterpolationMode.CUBIC) {
            const dt = data[b + Key.TIME] - data[a + Key.TIME];
            const leftExtent = data[a + Key.WEIGHT_MODE] & TangentWeightMode.RIGHT
                ? Math.abs(data[a + Key.RIGHT_WEIGHT] * scale) : data[a + Key.RIGHT_TANGENT] * scale * dt / 3;
            const rightExtent = data[b + Key.WEIGHT_MODE] & TangentWeightMode.LEFT
                ? Math.abs(data[b + Key.LEFT_WEIGHT] * scale) : -data[b + Key.LEFT_TANGENT] * scale * dt / 3;
            upper = Math.max(upper, left + leftExtent, right + rightExtent);
        } else if (mode === RealInterpolationMode.LINEAR && data[a + Key.EASING] !== EasingMethod.LINEAR) {
            // Elastic and back easing can go outside [0, 1]; all built-in easing weights stay within [-1, 2].
            upper = Math.max(upper, Math.max(left, right) + Math.abs(right - left));
        }
    }
    return upper;
}

function lifetimeBound (data: Float32Array, time: number): number {
    const descriptor = data[ComputeModuleOffset.START_LIFE];
    const count = data[descriptor + Scalar.COUNT];
    const low = data[descriptor + Scalar.LOW];
    const high = data[descriptor + Scalar.HIGH];
    if (count < 0) {
        const scale = data[descriptor + Scalar.MODE_OR_MULTIPLIER];
        const first = splineBound(data, low, time, scale);
        return low === high ? first : Math.max(first, splineBound(data, high, time, scale));
    }

    const at = Math.fround(Math.max(0, Math.min(time, 1)) * (count - 1));
    const a = Math.floor(at);
    const b = Math.ceil(at);
    const t = at - a;
    return Math.max(data[low + a] * (1 - t) + data[low + b] * t, data[high + a] * (1 - t) + data[high + b] * t);
}

/** Upper bound at the start of the next GPU step. A min-heap expires mixed lifetimes in death order. */
export class ParticleLifetimeWindow {
    private readonly _cohorts: BirthCohort[] = [];
    private _time = 0;
    private _count = 0;

    public get count (): number { return this._count; }

    public clear (): void {
        this._cohorts.length = 0;
        this._count = 0;
        this._time = 0;
    }

    public advance (batches: readonly ParticleComputeBirthBatch[], modules: Float32Array, dt: number): void {
        const heap = this._cohorts;
        for (const batch of batches) {
            const bound = lifetimeBound(modules, batch.data[ComputeBirthOffset.NORMALIZED_TIME]);
            const emitDt = batch.data[ComputeBirthOffset.EMIT_DT];
            // Round outward for shader interpolation, addition and compensated f32 age subtraction.
            const margin = (Math.abs(bound) + Math.abs(emitDt) + 1) * 0.000001;
            const deadline = this._time + bound + emitDt + margin;
            const cohort = { expires: Number.isFinite(deadline) ? deadline : Infinity, count: batch.count };
            let index = heap.length;
            while (index > 0) {
                const parent = Math.floor((index - 1) / 2);
                if (heap[parent].expires <= cohort.expires) {
                    break;
                }
                heap[index] = heap[parent];
                index = parent;
            }
            heap[index] = cohort;
            this._count += cohort.count;
        }

        this._time += Math.fround(dt);
        while (heap.length && heap[0].expires < this._time) {
            this._count -= heap[0].count;
            const tail = heap.pop()!;
            if (!heap.length) {
                break;
            }
            let index = 0;
            for (let child = 1; child < heap.length; child = 2 * index + 1) {
                if (child + 1 < heap.length && heap[child + 1].expires < heap[child].expires) {
                    ++child;
                }
                if (tail.expires <= heap[child].expires) {
                    break;
                }
                heap[index] = heap[child];
                index = child;
            }
            heap[index] = tail;
        }
        if (!heap.length) {
            this._time = 0;
        }
    }
}
