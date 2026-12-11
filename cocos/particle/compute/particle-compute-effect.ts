/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import { cclegacy } from '../../core';
import {
    BufferInfo, BufferUsageBit, CommandBuffer, CommandBufferInfo, DescriptorSetInfo,
    Device, DispatchInfo, MemoryUsageBit, PipelineBindPoint, PipelineState, PipelineStateInfo,
} from '../../gfx';
import type { Buffer, DescriptorSet, DescriptorSetLayout, Shader, ShaderInfo } from '../../gfx';
import type { MacroRecord } from '../../render-scene/core/pass-utils';
import type { ComputeCommand } from '../../rendering/custom/executor';
import type { ProgramLibrary } from '../../rendering/custom/private';
import type { WebPipeline } from '../../rendering/custom/web-pipeline';

export const ComputeDrawOffset = {
    INDEX_COUNT: 0,
    INSTANCE_COUNT: 1,
    FIRST_INDEX: 2,
    BASE_VERTEX: 3,
    FIRST_INSTANCE: 4,
} as const;

// Match local_size_x and the ParticleState layout in the compute shaders.
export const PARTICLE_COMPUTE_WORKGROUP_SIZE = 64;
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

interface ParticlePass {
    readonly family: ParticleComputeFamily;
    readonly group: Buffer;
    readonly owner: object | null;
    readonly commands: readonly ComputeCommand[];
}

interface DeviceComputeBatch {
    readonly cmd: CommandBuffer;
    passes: ParticlePass[];
    afterSubmit: Array<{ group: Buffer; start: () => void }>;
}

const deviceBatches = new WeakMap<Device, DeviceComputeBatch>();
const pendingDevices = new Set<Device>();
let hookedDirector: unknown = null;
let inDirectorFrame = false;

function getBatch (device: Device): DeviceComputeBatch {
    let batch = deviceBatches.get(device);
    if (!batch) {
        batch = {
            cmd: device.createCommandBuffer(new CommandBufferInfo(device.queue)),
            passes: [],
            afterSubmit: [],
        };
        deviceBatches.set(device, batch);
    }
    return batch;
}

function recordTasks (pipeline: WebPipeline): void {
    const batch = deviceBatches.get(pipeline.device);
    if (!batch?.passes.length) return;

    for (const family of ['simulation', 'render'] as const) {
        const tasks = batch.passes.filter((task) => task.family === family);
        if (!tasks.length) {
            continue;
        }
        const passName = family === 'simulation' ? 'ParticleSimulation' : 'ParticleRenderPrepare';
        const queue = pipeline.addRawComputePass(passName).addQueue('');
        const nextWave = new Map<Buffer, number>();
        const waves: ComputeCommand[][] = [];
        for (const task of tasks) {
            let index = nextWave.get(task.group) ?? 0;
            for (const command of task.commands) {
                (waves[index] ??= []).push(command);
                ++index;
            }
            nextWave.set(task.group, index);
        }
        for (const wave of waves) {
            wave.sort((a, b) => a.pipeline.objectID - b.pipeline.objectID);
            for (const command of wave) {
                queue.addRawDispatch(command);
            }
        }
    }
    batch.passes.length = 0;
}

export function discardParticleRenderPrepare (device: Device, owner: object): void {
    const batch = deviceBatches.get(device);
    if (batch) {
        batch.passes = batch.passes.filter((pass) => pass.family !== 'render' || pass.owner !== owner);
    }
}

export function flushParticleComputeCommands (device?: Device | null, group?: Buffer): void {
    if (!device) {
        Array.from(pendingDevices).forEach((active) => flushParticleComputeCommands(active));
        return;
    }
    const batch = deviceBatches.get(device);
    if (!batch) return;

    const passes = group ? batch.passes.filter((pass) => pass.group === group) : batch.passes;
    batch.passes = group ? batch.passes.filter((pass) => pass.group !== group) : [];
    if (passes.length) {
        const cmd = batch.cmd;
        cmd.begin();
        try {
            let previous: ComputeCommand | undefined;
            for (const pass of passes) {
                for (const command of pass.commands) {
                    if (previous?.pipeline !== command.pipeline) {
                        cmd.bindPipelineState(command.pipeline);
                    }
                    if (previous?.slot !== command.slot || previous.set !== command.set) {
                        cmd.bindDescriptorSet(command.slot, command.set);
                    }
                    cmd.dispatch(command.info);
                    previous = command;
                }
            }
            cmd.submitComputePass();
        } finally {
            cmd.end();
        }
    }

    const callbacks = batch.afterSubmit.filter((callback) => !group || callback.group === group);
    batch.afterSubmit = batch.afterSubmit.filter((callback) => Boolean(group) && callback.group !== group);
    for (const callback of callbacks) {
        callback.start();
    }
    if (!batch.passes.length && !batch.afterSubmit.length) {
        pendingDevices.delete(device);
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
    if (Director.EVENT_BEFORE_PIPELINE_SETUP) {
        director.on(Director.EVENT_BEFORE_PIPELINE_SETUP, recordTasks);
    }
    director.on(Director.EVENT_BEFORE_RENDER, () => {
        if (!director.root?.customPipeline?.addRawComputePass) {
            finish();
        }
    });
    if (Director.EVENT_AFTER_RENDER) {
        director.on(Director.EVENT_AFTER_RENDER, finish);
    }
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

export function afterParticleComputeSubmit (device: Device, group: Buffer, start: () => void): void {
    ensureFrameHooks();
    if (!inDirectorFrame) {
        start();
        return;
    }
    getBatch(device).afterSubmit.push({ group, start });
    pendingDevices.add(device);
}

export function readParticleComputeCount (device: Device, buffer: Buffer, offset: number, group: Buffer): Promise<ArrayBuffer> {
    ensureFrameHooks();
    if (!inDirectorFrame || !cclegacy.director?.root?.customPipeline?.addRawComputePass) {
        flushParticleComputeCommands(device, group);
        return device.readBuffer(buffer, offset, 4);
    }
    return new Promise((resolve, reject) => {
        afterParticleComputeSubmit(device, group, () => {
            try {
                device.readBuffer(buffer, offset, 4).then(resolve, reject);
            } catch (error) {
                reject(error);
            }
        });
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
        set?.destroy();
        ubo.destroy();
        throw error;
    }
    const submittedSet = set;
    afterParticleComputeSubmit(device, group, () => {
        submittedSet.destroy();
        ubo.destroy();
    });
}

interface ParticleComputeProgram {
    readonly pipeline: PipelineState;
    readonly shaderInfo: ShaderInfo;
}

export interface ParticleComputeBindingLayout<Resource extends string> {
    readonly setLayout: DescriptorSetLayout;
    readonly setIndex: number;
    readonly bindings: Record<Resource, number>;
}

const computePrograms = new WeakMap<Shader, ParticleComputeProgram>();

export function getParticleComputeProgram (
    device: Device,
    family: string,
    kernel: string,
    defines: MacroRecord = {},
): ParticleComputeProgram {
    const rendering = cclegacy.rendering;
    if (!rendering?.enableEffectImport) {
        throw new Error('Compute particles require the custom render pipeline');
    }
    const library = rendering.programLib as ProgramLibrary;
    const pass = `particle-compute-${family}`;
    const name = `particles/particle-compute|${family}-${kernel}`;
    const invalidID = rendering.INVALID_ID as number;
    const passID = rendering.getPassID(pass) as number;
    const phaseID = passID === invalidID ? invalidID : rendering.getPhaseID(passID, kernel) as number;
    const variant = phaseID === invalidID ? null : library.getProgramVariant(device, phaseID, name, defines);
    if (!variant) {
        throw new Error(`Compute particle program ${name} is not registered; reimport the particle compute effects`);
    }
    const existing = computePrograms.get(variant.shader);
    if (existing) return existing;

    const shaderInfo = library.getShaderInfo(phaseID, name);
    const info = new PipelineStateInfo();
    info.shader = variant.shader;
    info.pipelineLayout = library.getPipelineLayout(device, phaseID, name);
    info.bindPoint = PipelineBindPoint.COMPUTE;
    const program = { pipeline: device.createPipelineState(info), shaderInfo };
    computePrograms.set(variant.shader, program);
    return program;
}

export function getParticleComputeBindingLayout<Resource extends string> (
    { pipeline, shaderInfo }: ParticleComputeProgram,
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
    const setLayout = pipeline.pipelineLayout.setLayouts[setIndex];
    if (!setLayout) {
        throw new Error(`Missing Compute particle descriptor set in ${pipeline.shader.name}`);
    }
    return { setLayout, setIndex, bindings };
}
