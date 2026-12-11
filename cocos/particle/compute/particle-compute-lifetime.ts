/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import { ComputeBirthOffset, type ParticleComputeBirthBatch } from './particle-compute-birth';
import { Piecewise, ScalarHeader, ScalarLut, ScalarPair, ScalarTier } from './particle-compute-curve-layout';
import { ComputeModuleOffset } from './particle-compute-modules';

interface BirthCohort {
    expires: number;
    count: number;
}

// Folded f32 times close to a seam can select opposite ends of a discontinuous period.
// Bound the whole packed period in that case. For ordinary curves keep birth-time precision.
function channelBound (words: Uint32Array, f: Float32Array, desc: number, time: number): number {
    const header = words[desc];
    const tier = header & 3;
    if (tier === ScalarTier.CONST) return f[desc + 1];

    const count = (header >>> ScalarHeader.COUNT_SHIFT) & ScalarHeader.COUNT_MASK;
    const wrapped = ((header >>> ScalarHeader.PRE_SHIFT) & 15) !== 0;
    const p = desc + (wrapped ? 3 : 1);
    if (tier === ScalarTier.LUT) {
        const samples = p + ScalarLut.SAMPLES;
        if (wrapped) return Math.max(...f.subarray(samples, samples + count));

        const u = Math.fround(Math.fround(time - f[p + ScalarLut.MIN]) * f[p + ScalarLut.INV_RANGE]);
        const at = Math.fround(Math.max(0, Math.min(u, 1)) * (count - 1));
        const i = Math.min(count - 2, Math.floor(at));
        const a = f[samples + i];
        const b = f[samples + i + 1];
        return a + (b - a) * (at - i) + (Math.abs(a) + Math.abs(b)) * 1e-6;
    }

    const end = f[p + Piecewise.END];
    if (!wrapped && time >= f[p + Piecewise.MAX]) return end;

    const knots = p + Piecewise.KNOTS;
    const inv = knots + count;
    const coeffs = inv + count;
    let bound = wrapped ? end : -Infinity;
    for (let i = 0; i < count; ++i) {
        if (!wrapped && ((i > 0 && time < f[knots + i]) || (i + 1 < count && time >= f[knots + i + 1]))) {
            continue;
        }
        const c = coeffs + 4 * i;
        const a = f[c];
        const b = f[c + 1];
        const d = f[c + 2];
        const e = f[c + 3];
        const u = Math.min(1, Math.max(0, Math.fround(Math.fround(time - f[knots + i]) * f[inv + i])));
        const value = wrapped ? a + Math.max(0, b) + Math.max(0, d) + Math.max(0, e) : ((e * u + d) * u + b) * u + a;
        // Allow for rounding of u and all three multiply-adds, including cancellation.
        bound = Math.max(bound, value + (Math.abs(a) + Math.abs(b) + Math.abs(d) + Math.abs(e)) * 1e-6);
    }
    return bound;
}

function lifetimeBound (words: Uint32Array, floats: Float32Array, time: number): number {
    const pair = words[ComputeModuleOffset.START_LIFE];
    const low = channelBound(words, floats, words[pair + ScalarPair.LOW], time);
    const high = words[pair + ScalarPair.HIGH];
    return high ? Math.max(low, channelBound(words, floats, high, time)) : low;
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

    public advance (batches: readonly ParticleComputeBirthBatch[], modules: Uint32Array, dt: number): void {
        const heap = this._cohorts;
        const floats = batches.length ? new Float32Array(modules.buffer, modules.byteOffset, modules.length) : null;
        for (const batch of batches) {
            const bound = lifetimeBound(modules, floats!, batch.data[ComputeBirthOffset.NORMALIZED_TIME]);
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
