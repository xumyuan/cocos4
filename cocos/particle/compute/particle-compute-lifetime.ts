/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import { ComputeBirthOffset, type ParticleComputeBirthBatch } from './particle-compute-birth';
import { ComputeScalarOffset as Scalar } from './particle-compute-curves';
import { ComputeModuleOffset } from './particle-compute-modules';

interface BirthCohort {
    expires: number;
    count: number;
}

function lifetimeBound (data: Float32Array, time: number): number {
    const descriptor = data[ComputeModuleOffset.START_LIFE];
    const count = data[descriptor + Scalar.COUNT];
    const low = data[descriptor + Scalar.LOW];
    const high = data[descriptor + Scalar.HIGH];
    if (count <= 1) return Math.max(data[low], data[high]);

    const delta = Math.fround(time - data[descriptor + Scalar.MIN_TIME]);
    const u = Math.fround(delta * data[descriptor + Scalar.INV_RANGE]);
    const at = Math.fround(Math.max(0, Math.min(u, 1)) * (count - 1));
    const a = Math.floor(at);
    const b = Math.ceil(at);
    const t = at - a;
    const first = data[low + a] * (1 - t) + data[low + b] * t;
    return low === high ? first : Math.max(first, data[high + a] * (1 - t) + data[high + b] * t);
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
