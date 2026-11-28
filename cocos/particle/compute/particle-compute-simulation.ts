/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import {
    API, Buffer, BufferInfo, BufferUsageBit, BufferViewInfo, DescriptorSet,
    DescriptorSetInfo, Device, DispatchInfo, MemoryUsageBit, PipelineState,
} from '../../gfx';
import type { ComputeCommand } from '../../rendering/custom/executor';
import { ComputeBirthBatchOffset, PARTICLE_COMPUTE_BIRTH_FLOATS, ParticleComputeBirthBatch } from './particle-compute-birth';
import {
    createParticleComputeDispatch, flushParticleComputeCommands, getParticleComputeBindingLayout,
    getParticleComputeProgram, migrateParticleBuffers, PARTICLE_COMPUTE_STATE_STRIDE, PARTICLE_COMPUTE_WORKGROUP_SIZE,
    prepareParticleComputeWrite, readParticleComputeCount, runParticleComputePass,
    setParticleComputeDispatch, validateParticleComputeBuffer, validateParticleComputeCapacity,
} from './particle-compute-effect';
import type { Disposable, ParticleComputeBindingLayout } from './particle-compute-effect';
import { ComputeModuleOffset, ComputeShaderFeature } from './particle-compute-modules';

export const ComputeSimControlOffset = {
    LIVE_COUNT: 0,
    ACCEPTED: 1,
    ACTIVE_COUNT: 2,
    SURVIVOR_COUNT: 3,
    FREE_COUNT: 4,
    ALIVE_OFFSET: 5,
    NEXT_ALIVE_OFFSET: 6,
    EMITTED_TOTAL: 7,
    FREE_TOP_BEFORE: 8,
    FREE_TOP_AFTER: 9,
    ARC_TOTAL: 10,
    ARC_LAST_TIME: 11,
    HEADER_WORDS: 16,
} as const;

const MAX_BATCHES = 1024;
const INITIAL_BIRTH_BATCHES = 8;
const BIRTH_BATCH_WORDS = ComputeBirthBatchOffset.HEADER_WORDS + PARTICLE_COMPUTE_BIRTH_FLOATS; // 4 + 64 = 68
const DEFAULT_GRAVITY: readonly [number, number, number] = [0, -9.8, 0];

const enum FrameParamWord {
    CAPACITY, REQUESTED, BATCH_COUNT, SCAN_LEVELS,
    GRAVITY_X, GRAVITY_Y, GRAVITY_Z, DT,
    SYSTEM_TIME, INITIAL_TIME, PRESERVE_ARC,
    TICK = 12, EPOCH, SEED, MAX_GROUPS_X,
    PREFIX = 16, SUMS, FREE, ALIVE_A,
    GENERATIONS = 20, ALIVE_B, ARCS, ROWS,
    SCAN_LEVEL = 24, SCAN_OFFSET, SCAN_PARENT,
    LENGTH = 28,
}

const FRAME_PARAM_SIZE = FrameParamWord.LENGTH * Uint32Array.BYTES_PER_ELEMENT; // 28 * 4 = 112
const SIMULATION_RESOURCES = [
    'FrameParams', 'StateBuffer', 'Control', 'BirthWords', 'ModuleWords', 'WorkDispatch', 'LiveDispatch',
] as const;
type SimulationShared = ParticleComputeBindingLayout<typeof SIMULATION_RESOURCES[number]>;
const FIXED_KERNELS = ['initialize', 'prepare', 'scan-sums', 'scan-add', 'scatter'] as const;
const SINGLE_DISPATCH = new DispatchInfo(1, 1, 1);
const sharedSimulationResources = new WeakMap<Device, SimulationShared>();
let nextSimulationInstanceID = 1;

function getSharedSimulationResources (device: Device): SimulationShared {
    const existing = sharedSimulationResources.get(device);
    if (existing) return existing;

    const program = getParticleComputeProgram(device, 'simulation', 'initialize');
    const shared = getParticleComputeBindingLayout(program, SIMULATION_RESOURCES);
    sharedSimulationResources.set(device, shared);
    return shared;
}

interface ScanLevel {
    readonly set: DescriptorSet;
    readonly sumsDispatch: DispatchInfo;
    readonly addDispatch: DispatchInfo | null;
}

interface SimulationBudget {
    readonly groupCount: number;
    readonly fullDispatch: DispatchInfo;
    readonly scanLevelCount: number;
    readonly offsets: readonly number[];
    readonly stateBytes: number;
    readonly controlBytes: number;
}

/**
 * @engineInternal
 * GPU implementation of existing particle state; consumers resolve stable handles through the current alive list.
 */
export class ParticleComputeSimulation {
    private readonly _owned: Disposable[] = [];
    private _state!: Buffer;
    private _frameSet!: DescriptorSet;
    private readonly _corePipelines = {} as Record<typeof FIXED_KERNELS[number], PipelineState>;
    private readonly _spawnPipelines = new Map<number, PipelineState>();
    private readonly _updatePipelines = new Map<number, PipelineState>();
    private readonly _scanLevels: ScanLevel[] = [];
    private readonly _spawnDispatch = new DispatchInfo(1, 1, 1);
    private _workDispatch!: DispatchInfo;
    private readonly _shared: SimulationShared;
    private readonly _fullDispatch: DispatchInfo;
    private _parameters!: Buffer;
    private _control!: Buffer;
    private _births!: Buffer;
    private _modules!: Buffer;
    private _workArgs!: Buffer;
    private _liveArgs!: Buffer;
    private _lastModuleRef: Float32Array | null = null;
    private _lastModuleVersion?: number;
    private _tick = 0;
    private _epoch = 0;
    private _activeBound = 0;
    private _totalRequested = 0;
    private _knownEmpty = true;
    private _destroyed = false;
    private readonly _paramStride: number;
    private readonly _paramWords: Uint32Array;
    private readonly _paramFloats: Float32Array;
    private _birthWords = new Uint32Array(INITIAL_BIRTH_BATCHES * BIRTH_BATCH_WORDS);
    private _birthFloats = new Float32Array(this._birthWords.buffer);
    private readonly _seed: number;
    private readonly _enableStateReadback: boolean;

    public static validateBudget (device: Device, capacity: number): SimulationBudget {
        validateParticleComputeCapacity(capacity);
        const groupCount = Math.ceil(capacity / PARTICLE_COMPUTE_WORKGROUP_SIZE);
        const fullDispatch = createParticleComputeDispatch(device, groupCount);

        // Single-group pools (<= 64) compact in shared memory inside simulation-update without prefix/scan scratch.
        const prefix = ComputeSimControlOffset.HEADER_WORDS;
        const sums = groupCount > 1 ? prefix + capacity : prefix;
        let free = sums + groupCount;
        let scanLevelCount = groupCount > 1 ? 1 : 0;
        let count = groupCount;
        while (count > PARTICLE_COMPUTE_WORKGROUP_SIZE) {
            count = Math.ceil(count / PARTICLE_COMPUTE_WORKGROUP_SIZE);
            free += count;
            ++scanLevelCount;
        }
        const generations = free + capacity;
        const aliveA = generations + capacity;
        const aliveB = aliveA + capacity;
        const arcs = aliveB + capacity;
        const rows = arcs + MAX_BATCHES;
        const stateBytes = capacity * PARTICLE_COMPUTE_STATE_STRIDE;
        const controlBytes = (rows + capacity) * Uint32Array.BYTES_PER_ELEMENT;
        validateParticleComputeBuffer(device, stateBytes, 'Particle simulation state');
        validateParticleComputeBuffer(device, controlBytes, 'Particle simulation control');

        const offsets = [prefix, sums, free, aliveA, generations, aliveB, arcs, rows];
        return { groupCount, fullDispatch, scanLevelCount, offsets, stateBytes, controlBytes };
    }

    public constructor (
        private readonly _device: Device,
        public readonly capacity: number,
        initialTime = 0,
        seed: number | undefined = undefined,
        enableStateReadback = false,
    ) {
        this._enableStateReadback = enableStateReadback;
        if (_device.gfxAPI !== API.WEBGPU) {
            throw new Error('Compute particles require WebGPU');
        }

        const budget = ParticleComputeSimulation.validateBudget(_device, capacity);
        const { scanLevelCount } = budget;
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

        const alignment = _device.capabilities.uboOffsetAlignment;
        this._paramStride = Math.ceil(FRAME_PARAM_SIZE / alignment) * alignment;
        this._paramWords = new Uint32Array((scanLevelCount * this._paramStride + FRAME_PARAM_SIZE) / Uint32Array.BYTES_PER_ELEMENT);
        this._paramFloats = new Float32Array(this._paramWords.buffer);
        this._paramWords[FrameParamWord.CAPACITY] = capacity;
        this._paramWords[FrameParamWord.SCAN_LEVELS] = scanLevelCount;
        this._paramWords[FrameParamWord.SEED] = this._seed;
        this._paramWords[FrameParamWord.MAX_GROUPS_X] = _device.capabilities?.maxComputeWorkGroupCount?.x || 65535;
        this._paramWords.set(budget.offsets, FrameParamWord.PREFIX);

        let scanOffset = this._paramWords[FrameParamWord.SUMS];
        let scanCount = budget.groupCount;
        for (let level = 0; level < scanLevelCount; ++level) {
            const slice = (level + 1) * this._paramStride / Uint32Array.BYTES_PER_ELEMENT;
            const nextOffset = scanOffset + scanCount;
            const isTop = level === scanLevelCount - 1;
            this._paramWords.set(this._paramWords.subarray(0, FrameParamWord.LENGTH), slice);
            this._paramWords[slice + FrameParamWord.SCAN_LEVEL] = level;
            this._paramWords[slice + FrameParamWord.SCAN_OFFSET] = scanOffset;
            this._paramWords[slice + FrameParamWord.SCAN_PARENT] = isTop ? ComputeSimControlOffset.SURVIVOR_COUNT : nextOffset;
            scanOffset = nextOffset;
            scanCount = Math.ceil(scanCount / PARTICLE_COMPUTE_WORKGROUP_SIZE);
        }

        try {
            this._shared = getSharedSimulationResources(_device);
            const stateUsage = enableStateReadback ? BufferUsageBit.STORAGE | BufferUsageBit.TRANSFER_SRC : BufferUsageBit.STORAGE;
            const indirectUsage = BufferUsageBit.STORAGE | BufferUsageBit.INDIRECT | BufferUsageBit.TRANSFER_SRC;
            this._state = buffer(budget.stateBytes, stateUsage, PARTICLE_COMPUTE_STATE_STRIDE);
            this._control = buffer(budget.controlBytes, BufferUsageBit.STORAGE | BufferUsageBit.TRANSFER_SRC);
            this._parameters = buffer(this._paramWords.byteLength, BufferUsageBit.UNIFORM);
            this._births = buffer(this._birthWords.byteLength);
            this._modules = buffer(4096);
            this._workArgs = buffer((3 + scanLevelCount * 6) * 4, indirectUsage);
            this._liveArgs = buffer(12, indirectUsage);
            this._workDispatch = new DispatchInfo(0, 0, 0, this._workArgs, 0);
            this._parameters.update(this._paramWords.buffer);
            this._frameSet = this._createFrameSet(0);
            for (let level = 0; level < scanLevelCount; ++level) {
                this._scanLevels.push({
                    set: this._createFrameSet((level + 1) * this._paramStride),
                    sumsDispatch: new DispatchInfo(0, 0, 0, this._workArgs, (3 + level * 6) * 4),
                    addDispatch: level < scanLevelCount - 1
                        ? new DispatchInfo(0, 0, 0, this._workArgs, (6 + level * 6) * 4)
                        : null,
                });
            }
            for (const kernel of FIXED_KERNELS) {
                this._corePipelines[kernel] = getParticleComputeProgram(_device, 'simulation', kernel).pipeline;
            }
            this.clear(initialTime, false);
        } catch (error) {
            this.destroy();
            throw error;
        }
    }

    /** State is indexed by handle. The current draw order is stored in the counter buffer at ALIVE_OFFSET. */
    public get stateBuffer (): Buffer {
        this._assertAlive();
        return this._state;
    }

    public get counterBuffer (): Buffer {
        this._assertAlive();
        return this._control;
    }

    public get liveDispatchBuffer (): Buffer {
        this._assertAlive();
        return this._liveArgs;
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

    private _resize (capacity: number, emptyPool: boolean): ParticleComputeSimulation {
        flushParticleComputeCommands(this._device, this._state);
        const next = new ParticleComputeSimulation(this._device, capacity, 0, this._seed, this._enableStateReadback);
        try {
            const oldWords = this._paramWords;
            const newWords = next._paramWords;
            const maxGroupsX = this._device.capabilities?.maxComputeWorkGroupCount?.x || 65535;
            const params = new Uint32Array([
                this.capacity, capacity, oldWords[FrameParamWord.FREE], newWords[FrameParamWord.FREE],
                oldWords[FrameParamWord.GENERATIONS], newWords[FrameParamWord.GENERATIONS],
                oldWords[FrameParamWord.ROWS], newWords[FrameParamWord.ROWS],
                newWords[FrameParamWord.ALIVE_A], newWords[FrameParamWord.ALIVE_B], maxGroupsX, Number(emptyPool),
            ]);
            const copyCount = emptyPool ? Math.min(this.capacity, capacity) : capacity;
            migrateParticleBuffers(this._device, 'simulation', next._state, copyCount, params, {
                OldData: this._state,
                OldControl: this._control,
                NewData: next._state,
                NewControl: next._control,
                ResizeLiveArgs: next._liveArgs,
            });
            if (emptyPool) {
                // Submit the copy before the caller releases the old control buffer.
                flushParticleComputeCommands(this._device, next._state);
                next._epoch = this._epoch + 1;
                return next;
            }
            next._tick = this._tick;
            next._epoch = this._epoch;
            next._activeBound = this._activeBound;
            next._totalRequested = this._totalRequested;
            next._knownEmpty = this._knownEmpty;
            return next;
        } catch (error) {
            next.destroy();
            throw error;
        }
    }

    public tick (
        dt: number,
        batches: readonly ParticleComputeBirthBatch[],
        moduleData: Float32Array,
        systemTime: number,
        gravity: readonly [number, number, number] = DEFAULT_GRAVITY,
        moduleVersion: number | undefined = undefined,
    ): void {
        this._assertAlive();
        if (batches.length > MAX_BATCHES) {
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

        const features = moduleData[ComputeModuleOffset.SHADER_FEATURES] | 0;
        const spawnPipeline = requested ? this._getPipeline('spawn', features) : null;
        const updatePipeline = this._getPipeline('update', features);

        prepareParticleComputeWrite(this._device, this._state, this);
        if (spawnPipeline) {
            setParticleComputeDispatch(this._device, this._spawnDispatch, Math.ceil(requested / PARTICLE_COMPUTE_WORKGROUP_SIZE));
        }
        const maxGroupsX = this._device.capabilities?.maxComputeWorkGroupCount?.x || 65535;
        this._paramWords[FrameParamWord.REQUESTED] = requested;
        this._paramWords[FrameParamWord.BATCH_COUNT] = batches.length;
        this._paramFloats.set(gravity, FrameParamWord.GRAVITY_X);
        this._paramFloats[FrameParamWord.DT] = dt;
        this._paramFloats[FrameParamWord.SYSTEM_TIME] = systemTime;
        this._paramWords[FrameParamWord.TICK] = this._tick;
        this._paramWords[FrameParamWord.EPOCH] = this._epoch + 1;
        this._paramWords[FrameParamWord.SEED] = this._seed;
        if (this._paramWords[FrameParamWord.MAX_GROUPS_X] !== maxGroupsX) {
            this._paramWords[FrameParamWord.MAX_GROUPS_X] = maxGroupsX;
            for (let level = 0; level < this._scanLevels.length; ++level) {
                const slice = (level + 1) * this._paramStride / Uint32Array.BYTES_PER_ELEMENT;
                this._paramWords[slice + FrameParamWord.MAX_GROUPS_X] = maxGroupsX;
            }
            this._parameters.update(this._paramWords.buffer);
        } else {
            this._parameters.update(this._paramWords.buffer, FRAME_PARAM_SIZE);
        }
        if (batches.length) {
            this._births.update(this._birthWords.buffer, offset * 4);
        }
        this._uploadModules(moduleData, moduleVersion);

        const slot = this._shared.setIndex;
        const set = this._frameSet;
        const commands: ComputeCommand[] = [
            { pipeline: this._corePipelines.prepare, set, slot, info: SINGLE_DISPATCH },
        ];
        if (spawnPipeline) {
            commands.push({ pipeline: spawnPipeline, set, slot, info: this._spawnDispatch });
        }
        commands.push({ pipeline: updatePipeline, set, slot, info: this._workDispatch });
        if (this._scanLevels.length > 0) {
            for (let level = 0; level < this._scanLevels.length; ++level) {
                const scan = this._scanLevels[level];
                commands.push({ pipeline: this._corePipelines['scan-sums'], set: scan.set, slot, info: scan.sumsDispatch });
            }
            for (let level = this._scanLevels.length - 2; level >= 0; --level) {
                const scan = this._scanLevels[level];
                commands.push({ pipeline: this._corePipelines['scan-add'], set: scan.set, slot, info: scan.addDispatch! });
            }
            commands.push({ pipeline: this._corePipelines.scatter, set, slot, info: this._workDispatch });
        }

        runParticleComputePass(this._device, 'simulation', this._state, this, commands);
        if (requested > 0) {
            this._knownEmpty = false;
        }
        this._activeBound = simBound;
        this._totalRequested += requested;
        this._tick++;
    }

    public async readCount (): Promise<number> {
        this._assertAlive();
        if (this._knownEmpty) return 0;

        const epoch = this._epoch;
        const requestedAtStart = this._totalRequested;
        const wordBytes = Uint32Array.BYTES_PER_ELEMENT;
        const bytes = await readParticleComputeCount(this._device, this._control, ComputeSimControlOffset.LIVE_COUNT * wordBytes, this._state);
        const count = new Uint32Array(bytes)[0];
        if (!this._destroyed && this._epoch === epoch) {
            const addedAfter = this._totalRequested - requestedAtStart;
            this._activeBound = Math.min(this._activeBound, Math.min(this.capacity, count + addedAfter));
            if (count === 0 && addedAfter === 0) {
                this._knownEmpty = true;
            }
        }
        return count;
    }

    public clear (initialTime = 0, preserveArc = true): void {
        this._assertAlive();
        if (!Number.isFinite(initialTime)) {
            throw new RangeError('Invalid particle initial time');
        }
        flushParticleComputeCommands(this._device, this._state);
        this._epoch++;
        this._tick = 0;
        this._activeBound = 0;
        this._totalRequested = 0;
        this._knownEmpty = true;
        this._paramFloats[FrameParamWord.PRESERVE_ARC] = preserveArc ? 1 : 0;
        this._paramFloats[FrameParamWord.INITIAL_TIME] = initialTime;
        this._parameters.update(this._paramWords.buffer, FRAME_PARAM_SIZE);

        runParticleComputePass(this._device, 'simulation', this._state, null, [{
            pipeline: this._corePipelines.initialize,
            set: this._frameSet,
            slot: this._shared.setIndex,
            info: this._fullDispatch,
        }]);
    }

    public destroy (): void {
        if (this._destroyed) return;

        this._destroyed = true;
        flushParticleComputeCommands(this._device, this._state);
        this._scanLevels.length = 0;
        this._spawnPipelines.clear();
        this._updatePipelines.clear();
        for (let i = this._owned.length - 1; i >= 0; --i) {
            this._owned[i].destroy();
        }
        this._owned.length = 0;
        this._lastModuleRef = null;
    }

    private _createFrameSet (byteOffset: number): DescriptorSet {
        const { bindings, setLayout } = this._shared;
        const view = this._device.createBuffer(new BufferViewInfo(this._parameters, byteOffset, FRAME_PARAM_SIZE));
        this._owned.push(view);
        const set = this._device.createDescriptorSet(new DescriptorSetInfo(setLayout));
        this._owned.push(set);
        set.bindBuffer(bindings.FrameParams, view);
        set.bindBuffer(bindings.StateBuffer, this._state);
        set.bindBuffer(bindings.Control, this._control);
        set.bindBuffer(bindings.BirthWords, this._births);
        set.bindBuffer(bindings.ModuleWords, this._modules);
        set.bindBuffer(bindings.WorkDispatch, this._workArgs);
        set.bindBuffer(bindings.LiveDispatch, this._liveArgs);
        set.update();
        return set;
    }

    private _getPipeline (kernel: 'spawn' | 'update', features: number): PipelineState {
        const spawn = kernel === 'spawn';
        const spline = spawn ? ComputeShaderFeature.BIRTH_SPLINE : ComputeShaderFeature.UPDATE_SPLINE;
        const gradient = spawn ? ComputeShaderFeature.BIRTH_GRADIENT : ComputeShaderFeature.UPDATE_GRADIENT;
        const key = features & (spline | gradient | (spawn ? 0 : ComputeShaderFeature.NOISE));
        const cache = spawn ? this._spawnPipelines : this._updatePipelines;
        let pipeline = cache.get(key);
        if (!pipeline) {
            const defines = {
                CC_PARTICLE_HAS_SPLINE: Boolean(key & spline),
                CC_PARTICLE_HAS_GRADIENT: Boolean(key & gradient),
            };
            const macros = spawn ? defines : { ...defines, CC_PARTICLE_HAS_NOISE: Boolean(key & ComputeShaderFeature.NOISE) };
            pipeline = getParticleComputeProgram(this._device, 'simulation', kernel, macros).pipeline;
            cache.set(key, pipeline);
        }
        return pipeline;
    }

    private _ensureBirthCapacity (batchCount: number): void {
        if (batchCount * BIRTH_BATCH_WORDS <= this._birthWords.length) return;

        const capacity = 2 ** Math.ceil(Math.log2(batchCount));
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
        for (const { set } of this._scanLevels) {
            set.bindBuffer(binding, next);
            set.update();
        }
        this._owned[this._owned.indexOf(old)] = next;
        old.destroy();
        return next;
    }

    private _uploadModules (data: Float32Array, version?: number): void {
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
