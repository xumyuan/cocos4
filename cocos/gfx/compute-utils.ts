/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import { API, CommandBufferInfo, Feature } from './base/define';
import { Buffer } from './index';
import type { CommandBuffer, Device, GeneralBarrier, GeneralBarrierInfo, PipelineState } from './index';

interface NativeComputeBuffer extends Buffer {
    readUint32 (offset: number, callback: (value: number | null) => void): void;
    resetIndexedIndirect (indexCount: number): void;
}

/** Check the native bridge before querying a feature index older libraries do not have. */
export function supportsComputeIndirectCounter (device: Device, storageBindings: number, workgroupSize: number): boolean {
    const api = device.gfxAPI;
    const caps = device.capabilities;
    const storage = caps?.maxShaderStorageBufferBindings ?? 0;
    if (api === API.WEBGPU) {
        // Some WebGPU environments do not report a storage binding limit.
        if (storage !== 0 && storage < storageBindings) return false;
    } else {
        if (api !== API.VULKAN && api !== API.METAL && api !== API.GLES3) return false;
        const proto = Buffer.prototype as Partial<NativeComputeBuffer>;
        if (typeof proto.readUint32 !== 'function' || typeof proto.resetIndexedIndirect !== 'function') return false;
        if (!caps || storage < storageBindings || !(caps.maxComputeWorkGroupInvocations >= workgroupSize)
            || !(caps.maxComputeWorkGroupSize?.x >= workgroupSize)) {
            return false;
        }
    }

    return device.hasFeature(Feature.COMPUTE_SHADER) && device.hasFeature(Feature.GPU_INDEXED_INDIRECT);
}

const indexedArgs = new Uint32Array(5);

/** JSB's legacy update adapter interprets every INDIRECT update as a DrawInfo list. */
export function resetIndexedIndirectDraw (buffer: Buffer, indexCount = 0): void {
    const nativeBuffer = buffer as Partial<NativeComputeBuffer>;
    if (typeof nativeBuffer.resetIndexedIndirect === 'function') {
        nativeBuffer.resetIndexedIndirect(indexCount);
        return;
    }

    indexedArgs[0] = indexCount;
    buffer.update(indexedArgs);
}

export interface ComputeContext {
    cmd: CommandBuffer | null;
    readonly barriers: Readonly<{ before: GeneralBarrier, after: GeneralBarrier }> | null;
    bindPipeline (pipeline: PipelineState, previous?: PipelineState): void;
}

export function createComputeContext (device: Device, before: GeneralBarrierInfo, after: GeneralBarrierInfo): ComputeContext {
    const api = device.gfxAPI;
    return {
        cmd: null,
        barriers: api === API.VULKAN || api === API.GLES3 ? {
            before: device.getGeneralBarrier(before),
            after: device.getGeneralBarrier(after),
        } : null,

        bindPipeline (pipeline: PipelineState, previous?: PipelineState): void {
            // Metal currently ends its compute encoder after each dispatch.
            if (api === API.METAL || pipeline !== previous) {
                this.cmd!.bindPipelineState(pipeline);
            }
        },
    };
}

interface ComputeSubmissionFailure {
    readonly error: unknown;
    readonly submitted: boolean;
}

export function submitComputeBatch (
    device: Device,
    context: ComputeContext,
    record: (cmd: CommandBuffer) => void,
): ComputeSubmissionFailure | undefined {
    // Metal records private buffer uploads on the primary command buffer.
    const borrowed = device.gfxAPI === API.METAL;
    let recording = false;
    let submitted = false;
    try {
        context.cmd ??= borrowed ? device.commandBuffer : device.createCommandBuffer(new CommandBufferInfo(device.queue));
        const { cmd } = context;
        cmd.begin();
        recording = true;
        record(cmd);
        if (device.gfxAPI === API.WEBGPU) {
            // end() clears the WebGPU dispatch list. A later cleanup error cannot undo this submission.
            cmd.submitComputePass();
            submitted = true;
        }

        recording = false;
        cmd.end();
        if (!submitted) {
            const commands = [cmd];
            device.flushCommands(commands);
            device.queue.submit(commands);
        }
        return undefined;
    } catch (error) {
        const { cmd } = context;
        // Vulkan end() queues a native command buffer. Never reuse a failed recording's FIFO.
        if (!borrowed) {
            context.cmd = null;
        }
        try {
            if (recording && cmd) {
                cmd.end();
                if (borrowed) {
                    // Order recorded references before the agent destroys resources. Do not submit a partial batch.
                    device.flushCommands([cmd]);
                }
            }
            if (!borrowed) {
                cmd?.destroy();
            }
        } catch {
            // Preserve the original failure.
        }
        return { error, submitted };
    }
}
