/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import { cclegacy } from '../../core';
import {
    AccessFlagBit, BufferInfo, BufferUsageBit, DescriptorSetInfo, Device, DispatchInfo, GeneralBarrierInfo, MemoryUsageBit, PipelineState,
} from '../../gfx';
import type { Buffer, CommandBuffer, DescriptorSet, DescriptorSetLayout } from '../../gfx';
import { type ComputeContext, createComputeContext, submitComputeBatch } from '../../gfx/compute-utils';
import type { MacroRecord } from '../../render-scene/core/pass-utils';
import type { ComputeProgram } from '../../rendering/custom/compute-program';
import { PARTICLE_COMPUTE_WORKGROUP_SIZE } from '../particle-compute-support';

export { PARTICLE_COMPUTE_WORKGROUP_SIZE };

export const ComputeDrawOffset = {
    INDEX_COUNT: 0,
    INSTANCE_COUNT: 1,
    FIRST_INDEX: 2,
    BASE_VERTEX: 3,
    FIRST_INSTANCE: 4,
} as const;

// Match the ParticleState layout in the compute shaders.
export const ComputeStateOffset = { START_ROW: 15, WORDS: 36 } as const;
export const ComputeStateFlag = { ROTATION_INITIALIZED: 1, SEPARATE_VELOCITY: 2 } as const;
export const PARTICLE_COMPUTE_STATE_STRIDE = ComputeStateOffset.WORDS * Uint32Array.BYTES_PER_ELEMENT;

/** Particle handles, counters and shader array indices use unsigned 32-bit values. */
export function validateParticleComputeCapacity (capacity: number): void {
    if (!Number.isSafeInteger(capacity) || capacity < 1 || capacity > 0xFFFFFFFF) {
        throw new RangeError('Compute particle capacity must be a positive uint32 integer');
    }
}

/** Check enabled device limits before allocating GPU-owned particle storage. */
export function validateParticleComputeBuffer (device: Device, bytes: number, label: string): void {
    if (!Number.isSafeInteger(bytes) || bytes < 4 || bytes % 4 !== 0 || bytes / 4 > 0xFFFFFFFF) {
        throw new RangeError(`${label} requires ${bytes} bytes, outside the shader's uint32 word address range`);
    }
    const caps = device.capabilities;
    const limits = [
        ['maxBufferSize', caps?.maxBufferSize],
        ['maxShaderStorageBlockSize', caps?.maxShaderStorageBlockSize],
    ] as const;
    for (const [name, limit] of limits) {
        if (limit > 0 && bytes > limit) {
            throw new RangeError(`${label} requires ${bytes} bytes; the enabled device ${name} is ${limit} bytes`);
        }
    }
}

/** Spread large pools over two dispatch dimensions instead of imposing a pool-size cap. */
export function createParticleComputeDispatch (device: Device, groups: number): DispatchInfo {
    const dispatch = new DispatchInfo(1, 1, 1);
    setParticleComputeDispatch(device, dispatch, groups);
    return dispatch;
}

export function setParticleComputeDispatch (device: Device, dispatch: DispatchInfo, groups: number): void {
    if (!Number.isSafeInteger(groups) || groups < 1) {
        throw new RangeError('Invalid particle compute workgroup count');
    }
    const limits = device.capabilities?.maxComputeWorkGroupCount;
    const x = limits?.x > 0 ? Math.min(groups, limits.x) : groups;
    const y = Math.ceil(groups / x);
    if (limits?.y > 0 && y > limits.y) {
        throw new RangeError(`Particle compute requires ${groups} workgroups; the device supports ${limits.x} x ${limits.y}`);
    }
    dispatch.groupCountX = x;
    dispatch.groupCountY = y;
    dispatch.groupCountZ = 1;
}

export interface Disposable {
    destroy(): void;
}

export type ParticleComputeFamily = 'simulation' | 'render';

interface ComputeCommand {
    readonly pipeline: PipelineState;
    readonly set: DescriptorSet;
    readonly slot: number;
    readonly info: DispatchInfo;
}

interface ParticlePass {
    readonly family: ParticleComputeFamily;
    readonly group: Buffer;
    readonly owner: object | null;
    readonly commands: readonly ComputeCommand[];
}

interface SubmitCallback {
    readonly group: Buffer;
    readonly start: () => void;
    readonly fail?: (error: unknown) => void;
}

interface DeviceComputeBatch {
    readonly context: ComputeContext;
    passes: ParticlePass[];
    afterSubmit: SubmitCallback[];
}

const deviceBatches = new WeakMap<Device, DeviceComputeBatch>();
const pendingDevices = new Set<Device>();
let hookedDirector: unknown = null;
let inDirectorFrame = false;

function getBatch (device: Device): DeviceComputeBatch {
    let batch = deviceBatches.get(device);
    if (!batch) {
        const compute = AccessFlagBit.COMPUTE_SHADER_READ_OTHER | AccessFlagBit.COMPUTE_SHADER_WRITE;
        const draw = AccessFlagBit.INDIRECT_BUFFER | AccessFlagBit.VERTEX_BUFFER;
        const writes = AccessFlagBit.TRANSFER_WRITE | AccessFlagBit.COMPUTE_SHADER_WRITE;
        batch = {
            context: createComputeContext(
                device,
                new GeneralBarrierInfo(writes | draw, compute | AccessFlagBit.COMPUTE_SHADER_READ_UNIFORM_BUFFER),
                new GeneralBarrierInfo(compute, draw | AccessFlagBit.TRANSFER_READ | AccessFlagBit.TRANSFER_WRITE),
            ),
            passes: [],
            afterSubmit: [],
        };
        deviceBatches.set(device, batch);
    }
    return batch;
}

export function discardParticleRenderPrepare (device: Device, owner: object): void {
    const batch = deviceBatches.get(device);
    if (batch) {
        batch.passes = batch.passes.filter((pass) => pass.family !== 'render' || pass.owner !== owner);
    }
}

// Group independent emitters by pipeline. Keep submission order for pool migration and dependent passes.
function batchIndependentSteps (passes: ParticlePass[]): void {
    const pipeline = passes[0].commands[0]?.pipeline;
    if (passes.every((pass) => pass.commands[0]?.pipeline === pipeline)) return;

    const groups = new Set<Buffer>();
    for (const pass of passes) {
        if (!pass.owner || pass.family !== 'simulation' || pass.commands.length !== 1 || groups.has(pass.group)) return;

        groups.add(pass.group);
    }

    passes.sort((a, b) => a.commands[0].pipeline.objectID - b.commands[0].pipeline.objectID);
}

export function flushParticleComputeCommands (device?: Device | null, group?: Buffer): void {
    let failure: { error: unknown } | undefined;
    for (const active of device ? [device] : Array.from(pendingDevices)) {
        const batch = deviceBatches.get(active);
        if (!batch) {
            continue;
        }

        // Detach both lists before recording. Reentrant work belongs to a subsequent submission.
        const passes = group ? batch.passes.filter((pass) => pass.group === group) : batch.passes;
        const callbacks = group ? batch.afterSubmit.filter((callback) => callback.group === group) : batch.afterSubmit;
        batch.passes = group ? batch.passes.filter((pass) => pass.group !== group) : [];
        batch.afterSubmit = group ? batch.afterSubmit.filter((callback) => callback.group !== group) : [];
        if (!batch.passes.length && !batch.afterSubmit.length) {
            pendingDevices.delete(active);
        }

        const result = passes.length
            ? submitComputeBatch(active, batch.context, (cmd) => recordParticlePasses(cmd, batch.context, passes, !group))
            : undefined;
        failure ??= result;
        for (const callback of callbacks) {
            try {
                if (result && !result.submitted) {
                    callback.fail?.(result.error);
                } else {
                    callback.start();
                }
            } catch (error) {
                failure ??= { error };
            }
        }
    }

    if (failure) {
        throw failure.error;
    }
}

function recordParticlePasses (cmd: CommandBuffer, context: ComputeContext, passes: ParticlePass[], sort: boolean): void {
    if (sort && passes.length > 1) {
        batchIndependentSteps(passes);
    }

    const { barriers } = context;
    // Independent pools share the initial barrier. Synchronize a pool before a dependent dispatch.
    const written = barriers && (passes.length > 1 || passes[0].commands.length > 1) ? new Set<Buffer>() : null;
    let previous: ComputeCommand | undefined;
    for (const pass of passes) {
        for (const command of pass.commands) {
            if (barriers && (!previous || written?.has(pass.group))) {
                cmd.pipelineBarrier(barriers.before);
                written?.clear();
            }

            context.bindPipeline(command.pipeline, previous?.pipeline);
            if (previous?.slot !== command.slot || previous.set !== command.set) {
                cmd.bindDescriptorSet(command.slot, command.set);
            }
            cmd.dispatch(command.info);
            previous = command;
            written?.add(pass.group);
        }
    }

    if (barriers) {
        cmd.pipelineBarrier(barriers.after);
    }
}

function ensureFrameHooks (): void {
    const director = cclegacy.director;
    const Director = cclegacy.Director;
    if (!director || !Director || hookedDirector === director) return;

    hookedDirector = director;
    const finish = (): void => {
        inDirectorFrame = false;
        flushParticleComputeCommands();
    };
    director.on(Director.EVENT_BEGIN_FRAME, () => {
        inDirectorFrame = true;
    });
    // Submit all emitters before the first draw. Frames without cameras still drain at END_FRAME.
    director.on(Director.EVENT_BEFORE_RENDER, finish);
    director.on(Director.EVENT_END_FRAME, finish);
    director.on(Director.EVENT_RESET, finish);
}

ensureFrameHooks();

export function prepareParticleComputeWrite (device: Device, group: Buffer, owner: object): void {
    const batch = deviceBatches.get(device);
    if (batch?.passes.some((pass) => pass.owner === owner)) {
        flushParticleComputeCommands(device, group);
    }
}

export function afterParticleComputeSubmit (device: Device, group: Buffer, start: () => void, fail?: (error: unknown) => void): void {
    ensureFrameHooks();
    const batch = deviceBatches.get(device);
    if (!batch?.passes.some((pass) => pass.group === group)) {
        start();
        return;
    }
    batch.afterSubmit.push({ group, start, fail });
}

export function readParticleComputeCount (device: Device, buffer: Buffer, offset: number, group: Buffer): Promise<ArrayBuffer> {
    ensureFrameHooks();
    // If this pool has already been submitted, copy now before another tick can overwrite its count.
    if (!inDirectorFrame || !deviceBatches.get(device)?.passes.some((pass) => pass.group === group && pass.family === 'simulation')) {
        return device.readBuffer(buffer, offset, 4);
    }

    return new Promise((resolve, reject) => {
        afterParticleComputeSubmit(device, group, () => {
            try {
                device.readBuffer(buffer, offset, 4).then(resolve, reject);
            } catch (error) {
                reject(error);
            }
        }, reject);
    });
}

export function runParticleComputePass (
    device: Device,
    family: ParticleComputeFamily,
    group: Buffer,
    owner: object | null,
    commands: readonly ComputeCommand[],
): void {
    ensureFrameHooks();
    const batch = getBatch(device);
    batch.passes.push({ family, group, owner, commands });
    pendingDevices.add(device);
    if (!inDirectorFrame) {
        flushParticleComputeCommands(device, group);
    }
}

export function migrateParticleBuffers (
    device: Device,
    group: Buffer,
    count: number,
    params: Uint32Array,
    buffers: Record<string, Buffer>,
): void {
    const names = Object.keys(buffers);
    const program = getParticleComputeProgram(device, 'resize', 'simulation');
    const layout = getParticleComputeBindingLayout(program, ['ResizeParams', ...names]);
    const ubo = device.createBuffer(new BufferInfo(
        BufferUsageBit.UNIFORM | BufferUsageBit.TRANSFER_DST,
        MemoryUsageBit.DEVICE,
        params.byteLength,
        params.byteLength,
    ));
    let set: DescriptorSet | null = null;
    const release = (): void => {
        set?.destroy();
        ubo.destroy();
    };
    try {
        set = device.createDescriptorSet(new DescriptorSetInfo(layout.setLayout));
        ubo.update(params);
        set.bindBuffer(layout.bindings.ResizeParams, ubo);
        for (const name of names) {
            set.bindBuffer(layout.bindings[name], buffers[name]);
        }
        set.update();
        const info = createParticleComputeDispatch(device, Math.ceil(count / PARTICLE_COMPUTE_WORKGROUP_SIZE));
        runParticleComputePass(device, 'simulation', group, null, [{
            pipeline: program.pipeline,
            set,
            slot: layout.setIndex,
            info,
        }]);
    } catch (error) {
        release();
        throw error;
    }
    afterParticleComputeSubmit(device, group, release, release);
}

export interface ParticleComputeBindingLayout<Resource extends string> {
    readonly setLayout: DescriptorSetLayout;
    readonly setIndex: number;
    readonly bindings: Record<Resource, number>;
}

export function getParticleComputeProgram (
    device: Device,
    family: string,
    kernel: string,
    defines: MacroRecord = {},
): ComputeProgram {
    const rendering = cclegacy.rendering;
    if (!rendering?.enableEffectImport) {
        throw new Error('Compute particles require the custom render pipeline');
    }
    const pass = `particle-compute-${family}`;
    const name = `particles/particle-compute|${family}-${kernel}`;
    const invalidID = rendering.INVALID_ID as number;
    const passID = rendering.getPassID(pass) as number;
    const phaseID = passID === invalidID ? invalidID : rendering.getPhaseID(passID, kernel) as number;
    const program = rendering.getComputeProgram(device, phaseID, name, defines) as ComputeProgram | null;
    if (!program) {
        throw new Error(`Compute particle program ${name} is not registered; reimport the particle compute effects`);
    }
    return program;
}

export function getParticleComputeBindingLayout<Resource extends string> (
    { pipeline, shaderInfo, setLayouts }: ComputeProgram,
    names: readonly Resource[],
): ParticleComputeBindingLayout<Resource> {
    const resources = [...shaderInfo.blocks, ...shaderInfo.buffers];
    const bindings = {} as Record<Resource, number>;
    let setIndex = -1;
    for (const name of names) {
        const resource = resources.find((entry) => entry.name === name);
        if (!resource || (setIndex !== -1 && setIndex !== resource.set)) {
            throw new Error(`Invalid Compute particle binding ${name} in ${pipeline.shader.name}`);
        }
        setIndex = resource.set;
        bindings[name] = resource.binding;
    }
    const setLayout = setLayouts[setIndex];
    if (!setLayout) {
        throw new Error(`Missing Compute particle descriptor set in ${pipeline.shader.name}`);
    }
    return { setLayout, setIndex, bindings };
}
