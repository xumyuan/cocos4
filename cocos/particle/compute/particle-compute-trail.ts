/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import { cclegacy } from '../../core';
import { Mat4 } from '../../core/math';
import {
    API, Buffer, BufferInfo, BufferUsageBit,
    DescriptorSet, DescriptorSetInfo, Device, DispatchInfo, MemoryUsageBit,
} from '../../gfx';
import type { Pass } from '../../render-scene';
import type { MacroRecord } from '../../render-scene/core/pass-utils';
import type { ComputeCommand } from '../../rendering/custom/executor';
import type { ProgramLibrary } from '../../rendering/custom/private';
import GradientRange from '../animator/gradient-range';
import { ParticleSpace } from '../enum';
import { MAX_COMPUTE_TRAIL_POINTS, validateComputeTrailPointCount } from '../renderer/particle-system-renderer-data';
import {
    ComputeColorOffset, ComputeColorRange, ComputeScalar, DEFAULT_PARTICLE_COMPUTE_CURVE_SAMPLES,
    PACKED_SCALAR_CURVE_COUNT_OFFSET, ParticleComputeCurvePacker,
} from './particle-compute-curves';
import {
    ComputeDrawOffset, createParticleComputeDispatch, flushParticleComputeCommands, getParticleComputeBindingLayout,
    getParticleComputeProgram, migrateParticleBuffers, PARTICLE_COMPUTE_WORKGROUP_SIZE, prepareParticleComputeWrite,
    runParticleComputePass, validateParticleComputeBuffer, validateParticleComputeCapacity,
} from './particle-compute-effect';
import type { Disposable, ParticleComputeBindingLayout } from './particle-compute-effect';
import type { ParticleComputeSimulation } from './particle-compute-simulation';

export const ComputeTrailOffset = {
    WIDTH: 0,
    COLOR_OVERTIME: 1,
    COLOR_OVER_TRAIL: 2,
    WIDTH_FROM_PARTICLE: 3,
    COLOR_FROM_PARTICLE: 4,
    MIN_DISTANCE_SQUARED: 5,
    SHADER_FEATURES: 6,
    HEADER_WORDS: 16,
} as const;

export const ComputeTrailControlOffset = {
    ...ComputeDrawOffset,
    OVERFLOW: 5,
    HEADER_WORDS: 8,
} as const;

export const ComputeTrailMetaOffset = {
    GENERATION: 0,
    PHASE: 1,
    HEAD: 2,
    COUNT: 3,
    INDEX_COUNT: 4,
    INDEX_PREFIX: 5,
    TIP_WIDTH: 6,
    TIP_COLOR: 7,
    WORDS: 8,
} as const;

const ComputeTrailShaderFeature = {
    WIDTH_SPLINE: 1 << 0,
    COLOR_OVERTIME_GRADIENT: 1 << 1,
    COLOR_OVER_TRAIL_GRADIENT: 1 << 2,
} as const;

const TRAIL_SHADERS: ReadonlyArray<{ name: string; singleGroup?: boolean }> = [
    { name: 'clear' },
    { name: 'map-live' },
    { name: 'update-history' },
    { name: 'scan-counts' },
    { name: 'scan-sums', singleGroup: true },
    { name: 'emit-geometry' },
];

export interface ParticleComputeTrailSource {
    readonly lifeTime?: ComputeScalar;
    readonly minParticleDistance?: number;
    readonly widthRatio?: ComputeScalar;
    readonly widthFromParticle?: boolean;
    readonly colorFromParticle?: boolean;
    readonly colorOvertime?: ComputeColorRange;
    readonly colorOverTrail?: ComputeColorRange;
    readonly space?: ParticleSpace;
}

export interface CompiledParticleComputeTrail {
    readonly data: Float32Array;
    readonly lifeTime: ComputeScalar;
    readonly space: ParticleSpace;
}

interface TrailOptions {
    samples?: number;
}

/**
 * @engineInternal
 * Compile module data once; this performs no per-particle CPU work.
 */
export function compileParticleComputeTrail (
    source: ParticleComputeTrailSource = {},
    options: TrailOptions = {},
): CompiledParticleComputeTrail {
    const minDistance = source.minParticleDistance ?? 0.1;
    if (!Number.isFinite(minDistance) || minDistance < 0 || !Number.isFinite(Math.fround(minDistance * minDistance))) {
        throw new RangeError('Trail minimum distance must be finite and nonnegative');
    }

    const packer = new ParticleComputeCurvePacker(
        ComputeTrailOffset.HEADER_WORDS,
        options.samples ?? DEFAULT_PARTICLE_COMPUTE_CURVE_SAMPLES,
    );
    const { values } = packer;
    const offsets = ComputeTrailOffset;
    values[offsets.WIDTH] = packer.scalar(source.widthRatio, 1);
    values[offsets.COLOR_OVERTIME] = packer.color(source.colorOvertime);
    values[offsets.COLOR_OVER_TRAIL] = packer.color(source.colorOverTrail);
    values[offsets.WIDTH_FROM_PARTICLE] = source.widthFromParticle === false ? 0 : 1;
    values[offsets.COLOR_FROM_PARTICLE] = source.colorFromParticle ? 1 : 0;
    values[offsets.MIN_DISTANCE_SQUARED] = minDistance * minDistance;

    const hasSpline = values[values[offsets.WIDTH] + PACKED_SCALAR_CURVE_COUNT_OFFSET] < 0;
    const isGradient = (slot: number): boolean => {
        const mode = values[values[slot] + ComputeColorOffset.MODE];
        return mode !== GradientRange.Mode.Color && mode !== GradientRange.Mode.TwoColors;
    };
    const feature = ComputeTrailShaderFeature;
    values[offsets.SHADER_FEATURES] = (hasSpline ? feature.WIDTH_SPLINE : 0)
        | (isGradient(offsets.COLOR_OVERTIME) ? feature.COLOR_OVERTIME_GRADIENT : 0)
        | (isGradient(offsets.COLOR_OVER_TRAIL) ? feature.COLOR_OVER_TRAIL_GRADIENT : 0);

    const space = source.space ?? ParticleSpace.World;
    if (space !== ParticleSpace.Local && space !== ParticleSpace.World) {
        throw new Error('Trail supports Local and World spaces');
    }
    return { data: packer.finish(), lifeTime: source.lifeTime ?? 1, space };
}

const TRAIL_RESOURCES = [
    'TrailParams', 'SimulationState', 'SimulationCounters', 'TrailControl', 'TrailHistory', 'TrailModules', 'TrailIndices',
] as const;

type TrailShared = ParticleComputeBindingLayout<typeof TRAIL_RESOURCES[number]>;

const sharedTrailResources = new WeakMap<Device, TrailShared>();

function getSharedTrailResources (device: Device): TrailShared {
    const existing = sharedTrailResources.get(device);
    if (existing) return existing;

    const program = getParticleComputeProgram(device, 'trail', 'clear');
    const layout = getParticleComputeBindingLayout(program, TRAIL_RESOURCES);
    for (const kernel of TRAIL_SHADERS) {
        getParticleComputeProgram(device, 'trail', kernel.name);
    }
    sharedTrailResources.set(device, layout);
    return layout;
}

/**
 * @engineInternal
 * GPU history and pulled vertex state for the Particles/Stretch trail module.
 */
export class ParticleComputeTrail {
    public static readonly MAX_POINTS = MAX_COMPUTE_TRAIL_POINTS;

    /** Validate enabled device limits for trail storage buffers without allocating GPU memory. */
    public static validateBudget (device: Device, capacity: number, maxPoints: number): {
        readonly groups: number;
        readonly groupDispatch: DispatchInfo;
        readonly controlBytes: number;
        readonly historyBytes: number;
        readonly indexBytes: number;
    } {
        validateParticleComputeCapacity(capacity);
        validateComputeTrailPointCount(maxPoints);
        const groups = Math.ceil(capacity / PARTICLE_COMPUTE_WORKGROUP_SIZE);
        const groupDispatch = createParticleComputeDispatch(device, groups);
        const historyBytes = capacity * maxPoints * 48;
        const indexBytes = capacity * maxPoints * 6 * 4;
        validateParticleComputeBuffer(device, historyBytes, 'Compute trail history');
        validateParticleComputeBuffer(device, indexBytes, 'Compute trail indices');
        const controlWords = ComputeTrailControlOffset.HEADER_WORDS + groups + capacity * (1 + ComputeTrailMetaOffset.WORDS);
        const controlBytes = controlWords * Uint32Array.BYTES_PER_ELEMENT;
        validateParticleComputeBuffer(device, controlBytes, 'Compute trail control');
        return { groups, groupDispatch, controlBytes, historyBytes, indexBytes };
    }

    private readonly _owned: Disposable[] = [];
    private readonly _shared: TrailShared;
    private readonly _state: Buffer;
    private readonly _counters: Buffer;
    private readonly _paramFloats = new Float32Array(24);
    private readonly _paramWords = new Uint32Array(this._paramFloats.buffer);
    private readonly _groups: number;
    private readonly _groupDispatch: DispatchInfo;
    private readonly _mapDispatch: DispatchInfo;
    private readonly _singleDispatch = new DispatchInfo(1, 1, 1);
    private _compiled: CompiledParticleComputeTrail;
    private _params!: Buffer;
    private _moduleData!: Buffer;
    private _control!: Buffer;
    private _history!: Buffer;
    private _indices!: Buffer;
    private _set!: DescriptorSet;
    private readonly _boundPasses = new Map<Pass, Array<{ binding: number; buffer: Buffer }>>();
    private _mayHaveHistory = false;
    private _destroyed = false;
    private _tick = 0;

    public constructor (
        private readonly _device: Device,
        private readonly _simulation: ParticleComputeSimulation,
        public readonly maxPoints: number,
        compiled: CompiledParticleComputeTrail = compileParticleComputeTrail(),
    ) {
        if (_device.gfxAPI !== API.WEBGPU) {
            throw new Error('ParticleComputeTrail requires WebGPU');
        }
        const { capacity } = _simulation;
        this._state = _simulation.stateBuffer;
        this._counters = _simulation.counterBuffer;
        const { groups, groupDispatch, controlBytes, historyBytes, indexBytes } = ParticleComputeTrail.validateBudget(_device, capacity, maxPoints);
        this._groups = groups;
        this._groupDispatch = groupDispatch;
        this._mapDispatch = groups === 1 ? this._singleDispatch : new DispatchInfo(0, 0, 0, _simulation.liveDispatchBuffer);
        this._compiled = compiled;
        validateParticleComputeBuffer(_device, compiled.data.byteLength, 'Compute trail modules');

        this._shared = getSharedTrailResources(_device);
        const own = <T extends Disposable>(value: T): T => {
            this._owned.push(value);
            return value;
        };
        const buffer = (size: number, usage: BufferUsageBit, stride = 4): Buffer => {
            const flags = usage | BufferUsageBit.TRANSFER_DST | BufferUsageBit.TRANSFER_SRC;
            return own(_device.createBuffer(new BufferInfo(flags, MemoryUsageBit.DEVICE, size, stride)));
        };

        try {
            this._params = buffer(this._paramWords.byteLength, BufferUsageBit.UNIFORM);
            this._control = buffer(controlBytes, BufferUsageBit.STORAGE | BufferUsageBit.INDIRECT);
            this._history = buffer(historyBytes, BufferUsageBit.STORAGE, 48);
            this._indices = buffer(indexBytes, BufferUsageBit.STORAGE | BufferUsageBit.INDEX, 4);
            this._moduleData = buffer(compiled.data.byteLength, BufferUsageBit.STORAGE);
            this._moduleData.update(compiled.data);
            this._set = own(_device.createDescriptorSet(new DescriptorSetInfo(this._shared.setLayout)));
            const buffers = [this._params, this._state, this._counters, this._control, this._history, this._moduleData, this._indices];
            TRAIL_RESOURCES.forEach((name, i) => this._set.bindBuffer(this._shared.bindings[name], buffers[i]));
            this._set.update();
            this._paramWords.set([capacity, maxPoints, this._groups, 0]);
            this._params.update(this._paramWords.buffer);
            this.clear();
        } catch (error) {
            this.destroy();
            throw error;
        }
    }

    public get capacity (): number {
        return this._simulation.capacity;
    }

    public get hasHistory (): boolean {
        return this._mayHaveHistory;
    }

    public grow (simulation: ParticleComputeSimulation): ParticleComputeTrail {
        this._assertAlive();
        if (simulation.capacity <= this.capacity) {
            throw new RangeError('Particle trail grow target must exceed current capacity');
        }
        flushParticleComputeCommands(this._device, this._state);
        const next = new ParticleComputeTrail(this._device, simulation, this.maxPoints, this._compiled);
        try {
            const params = new Uint32Array([
                this.capacity, simulation.capacity, this.maxPoints, 0,
                this._groups, next._groups, 0, 0,
                0, 0, 0, 0,
            ]);
            migrateParticleBuffers(this._device, 'trail', next._state, this.capacity, params, {
                OldData: this._history,
                OldControl: this._control,
                NewData: next._history,
                NewControl: next._control,
            });
            next._tick = this._tick;
            next._mayHaveHistory = this._mayHaveHistory;
            return next;
        } catch (error) {
            next.destroy();
            throw error;
        }
    }

    public get indexBuffer (): Buffer {
        this._assertAlive();
        return this._indices;
    }

    /** First 20 bytes contain indexed draw args; word 5 records this step's history overflow. */
    public get indirectBuffer (): Buffer {
        this._assertAlive();
        return this._control;
    }

    public bindDrawBuffers (passes: readonly Pass[]): void {
        this._assertAlive();
        const library = cclegacy.rendering?.programLib as ProgramLibrary | undefined;
        if (!library) return;

        const buffers: Record<string, Buffer> = {
            TrailDrawParams: this._params,
            TrailDrawState: this._state,
            TrailDrawControl: this._control,
            TrailDrawHistory: this._history,
        };
        for (const pass of passes) {
            const info = library.getShaderInfo(pass.phaseID, pass.program);
            const bindings: Array<{ binding: number; buffer: Buffer }> = [];
            for (const entry of [...info.blocks, ...info.buffers]) {
                const buffer = buffers[entry.name];
                if (buffer) {
                    pass.descriptorSet.bindBuffer(entry.binding, buffer);
                    bindings.push({ binding: entry.binding, buffer });
                }
            }
            if (bindings.length > 0) {
                this._boundPasses.set(pass, bindings);
            }
            pass.descriptorSet.update();
        }
    }

    public configure (compiled: CompiledParticleComputeTrail): void {
        this._assertAlive();
        validateParticleComputeBuffer(this._device, compiled.data.byteLength, 'Compute trail modules');
        flushParticleComputeCommands(this._device, this._state);
        this._compiled = compiled;
        if (this._moduleData.size !== compiled.data.byteLength) {
            const next = this._device.createBuffer(new BufferInfo(
                BufferUsageBit.STORAGE | BufferUsageBit.TRANSFER_DST | BufferUsageBit.TRANSFER_SRC,
                MemoryUsageBit.DEVICE,
                compiled.data.byteLength,
                4,
            ));
            const old = this._moduleData;
            this._owned[this._owned.indexOf(old)] = next;
            this._moduleData = next;
            this._set.bindBuffer(this._shared.bindings.TrailModules, next);
            this._set.update();
            old.destroy();
        }
        this._moduleData.update(compiled.data);
    }

    public update (
        dt: number,
        worldMatrix: Readonly<Mat4> = Mat4.IDENTITY,
        systemTime = 0,
        simulationSpace = ParticleSpace.World,
    ): void {
        this._assertAlive();
        if (simulationSpace !== ParticleSpace.Local && simulationSpace !== ParticleSpace.World) {
            throw new Error('Unsupported trail simulation space');
        }
        const activeBound = this._simulation.activeBound;
        const source = this._compiled.lifeTime;
        const lifetime = typeof source === 'number' ? source : source.evaluate(systemTime, 1);

        const clampedLive = Math.min(this.capacity, Math.max(0, activeBound));
        if (clampedLive === 0 && !this._mayHaveHistory) {
            this._tick++;
            return;
        }
        this._mayHaveHistory = clampedLive > 0;

        const floats = this._paramFloats;
        const toWorld = simulationSpace === ParticleSpace.Local && this._compiled.space === ParticleSpace.World;
        this._paramWords[3] = toWorld ? 1 : 0;
        floats[4] = dt;
        floats[5] = Number.isFinite(Math.fround(lifetime)) ? Math.max(0, lifetime) : 0;
        floats[6] = systemTime;
        floats[7] = this._tick++;
        if (toWorld) {
            Mat4.toArray(floats, worldMatrix, 8);
        }

        prepareParticleComputeWrite(this._device, this._state, this);
        this._params.update(this._paramWords.buffer);
        this._submit();
    }

    /** Reset with the particle system's clear/reset; does not upload history or wait for the GPU. */
    public clear (): void {
        this._assertAlive();
        this._tick = 0;
        this._mayHaveHistory = false;
        this._clear(false);
    }

    /** Disable/reenable keeps particle birth-delay progress, as CPU TrailModule.onDisable does. */
    public clearHistory (): void {
        this._assertAlive();
        this._mayHaveHistory = false;
        this._clear(true);
    }

    private _clear (keepDelay: boolean): void {
        const { pipeline } = getParticleComputeProgram(this._device, 'trail', 'clear', { CC_PARTICLE_KEEP_TRAIL_DELAY: keepDelay });
        runParticleComputePass(this._device, 'trail', this._state, null, [{
            pipeline,
            slot: this._shared.setIndex,
            set: this._set,
            info: this._groupDispatch,
        }]);
    }

    private _submit (): void {
        const feature = ComputeTrailShaderFeature;
        const features = this._compiled.data[ComputeTrailOffset.SHADER_FEATURES] | 0;
        const commands: ComputeCommand[] = [];
        for (const kernel of TRAIL_SHADERS) {
            if (kernel.name === 'clear' || (this._groups === 1 && (kernel.name === 'scan-sums' || kernel.name === 'map-live'))) {
                continue;
            }
            const defines: MacroRecord = kernel.name === 'update-history' || kernel.name === 'emit-geometry' ? {
                CC_PARTICLE_HAS_SPLINE: Boolean(features & feature.WIDTH_SPLINE),
                CC_PARTICLE_HAS_GRADIENT: Boolean(features & (kernel.name === 'update-history'
                    ? feature.COLOR_OVERTIME_GRADIENT : feature.COLOR_OVER_TRAIL_GRADIENT)),
            } : {};
            const { pipeline } = getParticleComputeProgram(this._device, 'trail', kernel.name, defines);
            const info = kernel.name === 'map-live' ? this._mapDispatch : kernel.singleGroup ? this._singleDispatch : this._groupDispatch;
            commands.push({ pipeline, set: this._set, slot: this._shared.setIndex, info });
        }
        runParticleComputePass(this._device, 'trail', this._state, this, commands);
    }

    public destroy (): void {
        if (this._destroyed) return;

        this._destroyed = true;
        flushParticleComputeCommands(this._device, this._state);
        for (const [pass, bindings] of this._boundPasses) {
            const set = pass.descriptorSet;
            if (!set || !set.layout || typeof set.getBuffer !== 'function') {
                continue;
            }
            const passBuffers = (pass as unknown as { _buffers?: Buffer[] })._buffers;
            for (const { binding, buffer } of bindings) {
                if (set.getBuffer(binding) === buffer) {
                    set.bindBuffer(binding, passBuffers?.[binding] ?? null!);
                }
            }
        }
        this._boundPasses.clear();
        for (let i = this._owned.length - 1; i >= 0; --i) {
            this._owned[i].destroy();
        }
        this._owned.length = 0;
    }

    private _assertAlive (): void {
        if (this._destroyed) {
            throw new Error('ParticleComputeTrail has been destroyed');
        }
    }
}
