/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import { Mat4, nextPow2, Quat } from '../../core';
import { ParticleSpace } from '../enum';
import { calculateTransform } from '../particle-general-function';
import type { ParticleSystem } from '../particle-system';
import {
    Buffer, BufferInfo, BufferUsageBit, DescriptorSet,
    DescriptorSetInfo, Device, DispatchInfo, MemoryUsageBit, PipelineState,
} from '../../gfx';
import { resetIndexedIndirectDraw } from '../../gfx/compute-utils';
import { ComputeBirthBatchOffset, MAX_BIRTH_BATCHES, PARTICLE_COMPUTE_BIRTH_FLOATS, ParticleComputeBirthBatch } from './particle-compute-birth';
import {
    afterParticleComputeSubmit, createParticleComputeDispatch, flushParticleComputeCommands, getParticleComputeBindingLayout,
    getParticleComputeProgram, migrateParticleBuffers, PARTICLE_COMPUTE_STATE_STRIDE, PARTICLE_COMPUTE_WORKGROUP_SIZE,
    prepareParticleComputeWrite, readParticleComputeCount, runParticleComputePass,
    validateParticleComputeBuffer, validateParticleComputeCapacity,
} from './particle-compute-effect';
import type { Disposable, ParticleComputeBindingLayout } from './particle-compute-effect';
import { ComputeModuleFlag, ComputeModuleOffset } from './particle-compute-modules';
import { PARTICLE_COMPUTE_STORAGE_BINDINGS, supportsParticleCompute } from '../particle-compute-support';

export const ComputeSimControlOffset = {
    // LAST_SLOT contains the word offset of the most recent simulation result.
    LAST_SLOT: 0,
    GROUP_OFFSETS: 1,
    RING: 2,
    SLOT_COUNT: 3,
    SLOT_WORDS: 5,
    SLOT_LIVE_COUNT: 0,
    SLOT_EMITTED: 1,
    SLOT_ARC_TOTAL: 2,
    SLOT_ARC_LAST_TIME: 3,
    SLOT_SPAWN_CURSOR: 4,
    HEADER_WORDS: 17,
} as const;

const spaceMatrix = new Mat4();
const spaceRotation = new Quat();

const INITIAL_BIRTH_BATCHES = 8;
const BIRTH_BATCH_WORDS = ComputeBirthBatchOffset.HEADER_WORDS + PARTICLE_COMPUTE_BIRTH_FLOATS; // 4 + 64 = 68
const DEFAULT_GRAVITY: readonly [number, number, number] = [0, -9.8, 0];

const enum FrameParamWord {
    CAPACITY, REQUESTED, BATCH_COUNT, RING,
    GRAVITY_X, GRAVITY_Y, GRAVITY_Z, DT,
    SYSTEM_TIME, INITIAL_TIME, PRESERVE_ARC,
    TICK = 12, EPOCH, SEED,
    STRIDE = 16, TEXTURE, SIMULATION_SPACE,
    SPACE_ROTATION = 20,
    LENGTH = 24,
}

const SIMULATION_RESOURCES = [
    'FrameParams', 'StateBuffer', 'Control', 'BirthWords', 'ModuleWords', 'InstanceVertices', 'IndirectArguments',
] as const;

interface SimulationShared extends ParticleComputeBindingLayout<typeof SIMULATION_RESOURCES[number]> {
    readonly initialize: PipelineState;
}

const sharedSimulationResources = new WeakMap<Device, SimulationShared>();
let nextSimulationInstanceID = 1;

function getSharedSimulationResources (device: Device): SimulationShared {
    const existing = sharedSimulationResources.get(device);
    if (existing) return existing;

    const program = getParticleComputeProgram(device, 'simulation', 'initialize');
    const shared = { ...getParticleComputeBindingLayout(program, SIMULATION_RESOURCES), initialize: program.pipeline };
    sharedSimulationResources.set(device, shared);
    return shared;
}

export interface ParticleRenderOutput {
    readonly dynamicVertices: Buffer | null;
    readonly drawArguments: Buffer | null;
    readonly indexCount: number;
    readonly textureAnimation: boolean;
}

interface SimulationBudget {
    readonly fullDispatch: DispatchInfo;
    readonly stateBytes: number;
    readonly controlBytes: number;
}

/**
 * @engineInternal
 * GPU implementation of existing particle state; a bitmask tracks occupied slots across ticks.
 */
export class ParticleComputeSimulation {
    private readonly _owned: Disposable[] = [];
    private _state!: Buffer;
    private _frameSet!: DescriptorSet;
    private readonly _stepPipelines = new Map<boolean, PipelineState>();
    private _lastSlot = ComputeSimControlOffset.SLOT_COUNT - 1;
    private _pendingPoolWrite = false;
    private _pendingMigrationTarget: Buffer | null = null;
    private readonly _dummyVertices: Buffer;
    private readonly _dummyArguments: Buffer;
    private _outputVertices: Buffer;
    private _outputArguments: Buffer;
    private readonly _shared: SimulationShared;
    private readonly _fullDispatch: DispatchInfo;
    private _parameters!: Buffer;
    private _control!: Buffer;
    private _births!: Buffer;
    private _modules!: Buffer;
    private _lastModuleRef: Uint32Array | null = null;
    private _lastModuleVersion?: number;
    private _tick = 0;
    private _epoch = 0;
    private _activeBound = 0;
    private _totalRequested = 0;
    private _destroyed = false;
    private readonly _paramWords: Uint32Array;
    private readonly _paramFloats: Float32Array;
    private _birthWords = new Uint32Array(INITIAL_BIRTH_BATCHES * BIRTH_BATCH_WORDS);
    private _birthFloats = new Float32Array(this._birthWords.buffer);
    private readonly _seed: number;

    public static validateBudget (device: Device, capacity: number): SimulationBudget {
        validateParticleComputeCapacity(capacity);
        const maxStorageBindings = device.capabilities?.maxShaderStorageBufferBindings ?? 0;
        if (maxStorageBindings > 0 && maxStorageBindings < PARTICLE_COMPUTE_STORAGE_BINDINGS) {
            throw new RangeError(
                `Particle simulation requires ${PARTICLE_COMPUTE_STORAGE_BINDINGS} storage buffer bindings; `
                + `the enabled device maxShaderStorageBufferBindings is ${maxStorageBindings}`,
            );
        }
        const groupCount = Math.ceil(capacity / PARTICLE_COMPUTE_WORKGROUP_SIZE);
        const fullDispatch = createParticleComputeDispatch(device, groupCount);

        const stateBytes = capacity * PARTICLE_COMPUTE_STATE_STRIDE;
        // Paused geometry rebuilds recover draw order from one offset per workgroup.
        const controlBytes = (ComputeSimControlOffset.HEADER_WORDS + Math.ceil(capacity / 32) + groupCount) * 4;
        validateParticleComputeBuffer(device, stateBytes, 'Particle simulation state');
        validateParticleComputeBuffer(device, controlBytes, 'Particle simulation control');

        return { fullDispatch, stateBytes, controlBytes };
    }

    public constructor (
        private readonly _device: Device,
        public readonly capacity: number,
        initialTime = 0,
        seed: number | undefined = undefined,
    ) {
        const budget = ParticleComputeSimulation.validateBudget(_device, capacity);
        if (!supportsParticleCompute(_device)) {
            throw new Error('This device does not support compute particles');
        }
        this._fullDispatch = budget.fullDispatch;
        const randomSalt = Math.floor(Math.random() * 0x100000000) >>> 0;
        const instanceMix = Math.imul(nextSimulationInstanceID++, 0x9e3779b1) >>> 0;
        this._seed = (seed === undefined ? randomSalt ^ instanceMix : seed) >>> 0;

        const own = <T extends Disposable>(r: T): T => {
            this._owned.push(r);
            return r;
        };
        const buffer = (bytes: number, usage = BufferUsageBit.STORAGE, stride = 4): Buffer => {
            if (usage & BufferUsageBit.STORAGE) {
                validateParticleComputeBuffer(_device, bytes, 'Particle simulation');
            }
            const bufferUsage = usage | BufferUsageBit.TRANSFER_DST;
            return own(_device.createBuffer(new BufferInfo(bufferUsage, MemoryUsageBit.DEVICE, bytes, stride)));
        };

        this._paramWords = new Uint32Array(FrameParamWord.LENGTH);
        this._paramFloats = new Float32Array(this._paramWords.buffer);
        this._paramWords[FrameParamWord.CAPACITY] = capacity;
        this._paramWords[FrameParamWord.SEED] = this._seed;

        try {
            this._shared = getSharedSimulationResources(_device);
            this._state = buffer(budget.stateBytes, BufferUsageBit.STORAGE, PARTICLE_COMPUTE_STATE_STRIDE);
            this._control = buffer(budget.controlBytes, BufferUsageBit.STORAGE | BufferUsageBit.TRANSFER_SRC);
            this._parameters = buffer(this._paramWords.byteLength, BufferUsageBit.UNIFORM);
            this._births = buffer(this._birthWords.byteLength);
            this._modules = buffer(4096);
            this._dummyVertices = buffer(4);
            this._dummyArguments = buffer(20);
            this._outputVertices = this._dummyVertices;
            this._outputArguments = this._dummyArguments;
            this._frameSet = this._createFrameSet();
            this.clear(initialTime, false);
        } catch (error) {
            this.destroy();
            throw error;
        }
    }

    /** State is indexed by stable particle handle. */
    public get stateBuffer (): Buffer {
        this._assertAlive();
        return this._state;
    }

    public get counterBuffer (): Buffer {
        this._assertAlive();
        return this._control;
    }

    /** The public name matches the tickId field returned by ParticleSystem.getParticleCountInfo. */
    public get tickId (): number {
        return this._tick;
    }

    /** Conservative upper bound on GPU live particle count, tightened on async readback. */
    public get activeBound (): number {
        return this._activeBound;
    }

    /** @engineInternal */
    public syncTick (tickId: number): void {
        this._tick = tickId;
    }

    public grow (capacity: number): ParticleComputeSimulation {
        this._assertAlive();
        validateParticleComputeCapacity(capacity);
        if (capacity <= this.capacity) {
            throw new RangeError('Particle simulation grow target must exceed current capacity');
        }
        return this._resize(capacity, false);
    }

    /** Start with no live handles, keeping the emitter's arc state and the surviving slots' texture rows. */
    public createEmptyPool (capacity: number): ParticleComputeSimulation {
        this._assertAlive();
        return this._resize(capacity, true);
    }

    private _flushPendingMigration (destroying = false): void {
        if (!this._pendingMigrationTarget) return;

        // Resize reads this pool but must run after Initialize in the destination group.
        flushParticleComputeCommands(this._device, this._pendingMigrationTarget);
        if (!destroying) {
            // A submission callback may have retired the source pool.
            this._assertAlive();
        }
    }

    private _resize (capacity: number, emptyPool: boolean): ParticleComputeSimulation {
        this._flushPendingMigration();
        flushParticleComputeCommands(this._device, this._state);
        const next = new ParticleComputeSimulation(this._device, capacity, 0, this._seed);
        try {
            const params = new Uint32Array([this.capacity, capacity, Number(emptyPool), 0]);
            const copyCount = emptyPool ? Math.min(this.capacity, capacity) : capacity;
            migrateParticleBuffers(this._device, next._state, copyCount, params, {
                OldData: this._state,
                OldControl: this._control,
                NewData: next._state,
                NewControl: next._control,
            });
            if (emptyPool) {
                // Submit the copy before the caller releases the old control buffer.
                flushParticleComputeCommands(this._device, next._state);
                next._epoch = this._epoch + 1;
                return next;
            }

            const target = next._state;
            this._pendingMigrationTarget = target;
            const detach = (): void => {
                if (this._pendingMigrationTarget === target) {
                    this._pendingMigrationTarget = null;
                }
            };
            afterParticleComputeSubmit(this._device, target, detach, detach);

            next._lastSlot = this._lastSlot;
            next._tick = this._tick;
            next._epoch = this._epoch;
            next._activeBound = this._activeBound;
            next._totalRequested = this._totalRequested;
            return next;
        } catch (error) {
            next.destroy();
            throw error;
        }
    }

    public tick (
        dt: number,
        batches: readonly ParticleComputeBirthBatch[],
        moduleData: Uint32Array,
        systemTime: number,
        gravity?: readonly [number, number, number],
        moduleVersion?: number,
        output?: ParticleRenderOutput,
        system?: ParticleSystem,
    ): void {
        this._assertAlive();
        if (batches.length > MAX_BIRTH_BATCHES) {
            throw new RangeError('Too many emit batches in one particle update');
        }

        this._ensureBirthCapacity(batches.length);
        let requested = 0;
        let offset = batches.length * ComputeBirthBatchOffset.HEADER_WORDS;
        for (let i = 0; i < batches.length; i++) {
            const batch = batches[i];
            const count = Math.min(batch.count, this.capacity - requested);
            const header = i * ComputeBirthBatchOffset.HEADER_WORDS;
            this._birthWords[header + ComputeBirthBatchOffset.BEGIN] = requested;
            requested += count;
            this._birthWords[header + ComputeBirthBatchOffset.END] = requested;
            this._birthWords[header + ComputeBirthBatchOffset.SNAPSHOT] = offset;
            this._birthFloats.set(batch.data, offset);
            offset += PARTICLE_COMPUTE_BIRTH_FLOATS;
        }

        const simBound = Math.min(this.capacity, this._activeBound + requested);
        if (simBound === 0) {
            this._tick++;
            return;
        }

        const flags = moduleData[ComputeModuleOffset.FLAGS];
        const hasNoise = (flags & ComputeModuleFlag.NOISE) !== 0;
        const pipeline = this._getStepPipeline(hasNoise);
        this._flushPendingMigration();
        if (this._pendingPoolWrite) {
            // Finish initialization before reusing its parameter buffer and descriptor set.
            flushParticleComputeCommands(this._device, this._state);
            this._pendingPoolWrite = false;
        } else {
            prepareParticleComputeWrite(this._device, this._state, this);
        }
        const vertices = output?.dynamicVertices ?? this._dummyVertices;
        const args = output?.drawArguments ?? this._dummyArguments;
        this._bindOutput(vertices, args);
        if (args !== this._dummyArguments) {
            resetIndexedIndirectDraw(args, output?.indexCount);
        }
        const slot = (this._lastSlot + 1) % ComputeSimControlOffset.SLOT_COUNT;
        this._paramWords[FrameParamWord.STRIDE] = vertices === this._dummyVertices ? 0 : vertices.stride / 4;
        this._paramWords[FrameParamWord.TEXTURE] = Number(output?.textureAnimation ?? false);
        this._paramWords[FrameParamWord.RING] = slot;
        this._paramWords[FrameParamWord.REQUESTED] = requested;
        this._paramWords[FrameParamWord.BATCH_COUNT] = batches.length;
        this._paramFloats.set(gravity ?? DEFAULT_GRAVITY, FrameParamWord.GRAVITY_X);
        this._paramFloats[FrameParamWord.DT] = dt;
        this._paramFloats[FrameParamWord.SYSTEM_TIME] = systemTime;
        this._paramWords[FrameParamWord.TICK] = this._tick;
        this._paramWords[FrameParamWord.EPOCH] = this._epoch + 1;

        // All mismatched Local/World modules share the same module-to-simulation rotation.
        const space = system?.simulationSpace ?? ParticleSpace.Local;
        const offsets = ComputeModuleOffset;
        const transform = ((flags & ComputeModuleFlag.FORCE) && moduleData[offsets.FORCE_SPACE] !== space)
            || ((flags & ComputeModuleFlag.VELOCITY) && moduleData[offsets.VELOCITY_SPACE] !== space)
            || ((flags & ComputeModuleFlag.LIMIT) && moduleData[offsets.LIMIT_AXES] && moduleData[offsets.LIMIT_SPACE] !== space);
        if (system && transform) {
            const otherSpace = space === ParticleSpace.World ? ParticleSpace.Local : ParticleSpace.World;
            calculateTransform(space, otherSpace, system.getParticleWorldMatrix(spaceMatrix), spaceRotation);
        }
        this._paramWords[FrameParamWord.SIMULATION_SPACE] = space;
        Quat.toArray(this._paramFloats, system && transform ? spaceRotation : Quat.IDENTITY, FrameParamWord.SPACE_ROTATION);

        this._parameters.update(this._paramWords);
        if (batches.length) {
            this._births.update(this._birthWords.buffer, offset * 4);
        }
        this._uploadModules(moduleData, moduleVersion);

        runParticleComputePass(this._device, 'simulation', this._state, this, [{
            pipeline,
            set: this._frameSet,
            slot: this._shared.setIndex,
            info: this._fullDispatch,
        }]);
        this._lastSlot = slot;
        this._activeBound = simBound;
        this._totalRequested += requested;
        this._tick++;
    }

    public async readCount (): Promise<number> {
        this._assertAlive();
        if (this._activeBound === 0) return 0;

        const epoch = this._epoch;
        const requestedAtStart = this._totalRequested;
        // Capture the slot before deferring the copy. Skipped ticks do not advance the ring.
        const layout = ComputeSimControlOffset;
        const word = layout.RING + this._lastSlot * layout.SLOT_WORDS + layout.SLOT_LIVE_COUNT;
        const bytes = await readParticleComputeCount(this._device, this._control, word * Uint32Array.BYTES_PER_ELEMENT, this._state);
        const count = new Uint32Array(bytes)[0];
        if (!this._destroyed && this._epoch === epoch) {
            const addedAfter = this._totalRequested - requestedAtStart;
            this._activeBound = Math.min(this._activeBound, Math.min(this.capacity, count + addedAfter));
        }
        return count;
    }

    public clear (initialTime = 0, preserveArc = true): void {
        this._assertAlive();
        if (!Number.isFinite(initialTime)) {
            throw new RangeError('Invalid particle initial time');
        }
        this._flushPendingMigration();
        flushParticleComputeCommands(this._device, this._state);
        this._bindOutput(this._dummyVertices, this._dummyArguments);
        this._lastSlot = ComputeSimControlOffset.SLOT_COUNT - 1;
        this._pendingPoolWrite = true;
        this._epoch++;
        this._tick = 0;
        this._activeBound = 0;
        this._totalRequested = 0;
        this._paramFloats[FrameParamWord.PRESERVE_ARC] = preserveArc ? 1 : 0;
        this._paramFloats[FrameParamWord.INITIAL_TIME] = initialTime;
        this._parameters.update(this._paramWords);

        runParticleComputePass(this._device, 'simulation', this._state, null, [{
            pipeline: this._shared.initialize,
            set: this._frameSet,
            slot: this._shared.setIndex,
            info: this._fullDispatch,
        }]);
    }

    public destroy (): void {
        if (this._destroyed) return;

        this._destroyed = true;
        try {
            this._flushPendingMigration(true);
            flushParticleComputeCommands(this._device, this._state);
        } finally {
            this._stepPipelines.clear();
            for (let i = this._owned.length - 1; i >= 0; --i) {
                this._owned[i].destroy();
            }
            this._owned.length = 0;
            this._lastModuleRef = null;
        }
    }

    private _bindOutput (vertices: Buffer, args: Buffer): void {
        if (vertices !== this._outputVertices || args !== this._outputArguments) {
            this._frameSet.bindBuffer(this._shared.bindings.InstanceVertices, vertices);
            this._frameSet.bindBuffer(this._shared.bindings.IndirectArguments, args);
            this._frameSet.update();
            this._outputVertices = vertices;
            this._outputArguments = args;
        }
    }

    private _createFrameSet (): DescriptorSet {
        const { bindings, setLayout } = this._shared;
        const set = this._device.createDescriptorSet(new DescriptorSetInfo(setLayout));
        this._owned.push(set);
        set.bindBuffer(bindings.FrameParams, this._parameters);
        set.bindBuffer(bindings.StateBuffer, this._state);
        set.bindBuffer(bindings.Control, this._control);
        set.bindBuffer(bindings.BirthWords, this._births);
        set.bindBuffer(bindings.ModuleWords, this._modules);
        set.bindBuffer(bindings.InstanceVertices, this._dummyVertices);
        set.bindBuffer(bindings.IndirectArguments, this._dummyArguments);
        set.update();
        return set;
    }

    private _getStepPipeline (hasNoise: boolean): PipelineState {
        let pipeline = this._stepPipelines.get(hasNoise);
        if (!pipeline) {
            pipeline = getParticleComputeProgram(this._device, 'simulation', 'step', {
                CC_PARTICLE_HAS_NOISE: hasNoise,
            }).pipeline;
            this._stepPipelines.set(hasNoise, pipeline);
        }
        return pipeline;
    }

    private _ensureBirthCapacity (batchCount: number): void {
        if (batchCount * BIRTH_BATCH_WORDS <= this._birthWords.length) return;

        const capacity = nextPow2(batchCount);
        const words = new Uint32Array(capacity * BIRTH_BATCH_WORDS);
        this._births = this._replaceStorage(this._births, words.byteLength, this._shared.bindings.BirthWords);
        this._birthWords = words;
        this._birthFloats = new Float32Array(words.buffer);
    }

    private _replaceStorage (old: Buffer, size: number, binding: number): Buffer {
        validateParticleComputeBuffer(this._device, size, 'Particle simulation');
        flushParticleComputeCommands(this._device, this._state);
        const next = this._device.createBuffer(new BufferInfo(BufferUsageBit.STORAGE | BufferUsageBit.TRANSFER_DST, MemoryUsageBit.DEVICE, size, 4));
        this._frameSet.bindBuffer(binding, next);
        this._frameSet.update();
        this._owned[this._owned.indexOf(old)] = next;
        old.destroy();
        return next;
    }

    private _uploadModules (data: Uint32Array, version?: number): void {
        if (this._lastModuleRef === data && this._lastModuleVersion === version) return;

        if (data.byteLength > this._modules.size) {
            const size = 2 ** Math.ceil(Math.log2(data.byteLength));
            this._modules = this._replaceStorage(this._modules, size, this._shared.bindings.ModuleWords);
        }
        this._modules.update(data);
        this._lastModuleRef = data;
        this._lastModuleVersion = version;
    }

    private _assertAlive (): void {
        if (this._destroyed) {
            throw new Error('Particle simulation has been destroyed');
        }
    }
}
