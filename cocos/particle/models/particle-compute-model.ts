/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import { JSB } from 'internal:constants';
import { Mesh } from '../../3d/assets/mesh';
import { Material, RenderingSubMesh } from '../../asset/assets';
import {
    Attribute, AttributeName, Buffer, BufferFlagBit, BufferInfo, BufferUsageBit, DescriptorSet, DescriptorSetInfo,
    Device, DispatchInfo, Format, FormatInfos, MemoryUsageBit, PipelineState, PrimitiveMode,
} from '../../gfx';
import { resetIndexedIndirectDraw } from '../../gfx/compute-utils';
import ParticleBatchModel from './particle-batch-model';
import {
    discardParticleRenderPrepare, flushParticleComputeCommands, getParticleComputeBindingLayout,
    getParticleComputeProgram, PARTICLE_COMPUTE_WORKGROUP_SIZE, prepareParticleComputeWrite,
    runParticleComputePass, setParticleComputeDispatch, validateParticleComputeBuffer, validateParticleComputeCapacity,
} from '../compute/particle-compute-effect';
import type { ParticleComputeBindingLayout } from '../compute/particle-compute-effect';

export const ComputeRenderVertexOffset = {
    POSITION_X: 0,
    POSITION_Y: 1,
    POSITION_Z: 2,
    FRAME: 3,
    SIZE_X: 4,
    SIZE_Y: 5,
    SIZE_Z: 6,
    ROTATION_X: 7,
    ROTATION_Y: 8,
    ROTATION_Z: 9,
    COLOR: 10,
    WORDS: 11,
    VELOCITY_X: 11,
    VELOCITY_Y: 12,
    VELOCITY_Z: 13,
    STRETCHED_WORDS: 14,
} as const;

const PARTICLE_COMPUTE_RENDER_STRIDE = ComputeRenderVertexOffset.WORDS * Uint32Array.BYTES_PER_ELEMENT;
const PARTICLE_COMPUTE_STRETCHED_RENDER_STRIDE = ComputeRenderVertexOffset.STRETCHED_WORDS * Uint32Array.BYTES_PER_ELEMENT;
const RENDER_RESOURCES = ['RenderParams', 'SimulationState', 'SimulationCounters', 'InstanceVertices', 'IndirectArguments'] as const;

interface RenderPrepareShared extends ParticleComputeBindingLayout<typeof RENDER_RESOURCES[number]> {
    readonly pipeline: PipelineState;
}

const sharedRenderPipelines = new WeakMap<Device, RenderPrepareShared>();

function getSharedRenderPipeline (device: Device): RenderPrepareShared {
    const existing = sharedRenderPipelines.get(device);
    if (existing) return existing;

    const program = getParticleComputeProgram(device, 'render', 'prepare');
    const shared = { ...getParticleComputeBindingLayout(program, RENDER_RESOURCES), pipeline: program.pipeline };
    sharedRenderPipelines.set(device, shared);
    return shared;
}

/**
 * @engineInternal
 * Scene model for GPU simulation using the CPU particle material/attribute ABI.
 * Inherits the legacy model's public shape for renderer compatibility, but never
 * allocates or uploads its CPU per-particle arrays.
 */
export default class ParticleComputeModel extends ParticleBatchModel {
    private _computeCapacity = 0;
    private _computeMesh: Mesh | null = null;
    private _computeAttributes: Attribute[] | null = null;
    private _computeMaterial: Material | null = null;
    private _computeSubMesh: RenderingSubMesh | null = null;
    private _dynamicVertices: Buffer | null = null;
    private _indexedArguments: Buffer | null = null;
    private _computeIndexCount = 6;
    private _prepareParams: Buffer | null = null;
    private _prepareSet: DescriptorSet | null = null;
    private _boundState: Buffer | null = null;
    private _boundCounters: Buffer | null = null;
    private readonly _prepareParamData = new Uint32Array(4);
    private readonly _directDispatch = new DispatchInfo(1, 1, 1);
    private _simulationState: Buffer | null = null;
    private _simulationCounters: Buffer | null = null;
    private _simulationRevision = 0;
    private _simulationActiveBound: number | undefined = undefined;
    private _renderDirty = true;
    private _textureAnimation = false;

    public get dynamicVertices (): Buffer | null { return this._dynamicVertices; }

    public get drawArguments (): Buffer | null { return this._indexedArguments; }

    public get indexCount (): number { return this._computeIndexCount; }

    public get textureAnimation (): boolean { return this._textureAnimation; }

    public markRendered (): void {
        this._renderDirty = false;
    }

    public setCapacity (capacity: number): void {
        if (capacity !== 0) {
            validateParticleComputeCapacity(capacity);
        }
        if (capacity === this._computeCapacity) return;

        const previous = this._computeCapacity;
        this._computeCapacity = capacity;
        try {
            this._rebuildComputeGeometry();
        } catch (error) {
            this._computeCapacity = previous;
            throw error;
        }
    }

    public setVertexAttributes (mesh: Mesh | null, attributes: Attribute[]): void {
        this._computeMesh = mesh;
        this._computeAttributes = attributes;
        this._rebuildComputeGeometry();
    }

    public updateMaterial (material: Material): void {
        this._computeMaterial = material;
        if (this._computeSubMesh) {
            this.setSubModelMaterial(0, material);
        } else {
            this._rebuildComputeGeometry();
        }
    }

    /** Keep the previous SubModel intact if rebuilding the new one fails mid-initialization. */
    public override initSubModel (idx: number, subMeshData: RenderingSubMesh, mat: Material): void {
        if (JSB) {
            // Native Model reinitializes its existing SubModel in place and owns its lifetime.
            super.initSubModel(idx, subMeshData, mat);
            return;
        }

        const previous = this._subModels[idx] ?? null;
        if (previous) {
            this._subModels[idx] = null!;
        }
        try {
            super.initSubModel(idx, subMeshData, mat);
        } catch (error) {
            const partial = this._subModels[idx];
            if (previous) {
                this._subModels[idx] = previous;
            } else if (idx === this._subModels.length - 1) {
                this._subModels.pop();
            } else {
                this._subModels[idx] = null!;
            }
            if (partial && partial !== previous) {
                partial.descriptorSet?.destroy();
                partial.inputAssembler?.destroy();
                partial.worldBoundDescriptorSet?.destroy();
            }
            throw error;
        }
        previous?.destroy();
    }

    public setSimulationBuffers (
        state: Buffer,
        counters: Buffer,
        revision?: number,
        activeBound?: number,
    ): void {
        const nextRevision = revision ?? this._simulationRevision;
        if (this._simulationState !== state
            || this._simulationCounters !== counters
            || this._simulationRevision !== nextRevision) {
            this._renderDirty = true;
        }
        this._simulationState = state;
        this._simulationCounters = counters;
        this._simulationRevision = nextRevision;
        this._simulationActiveBound = activeBound;
    }

    public setTextureAnimationEnabled (enabled: boolean): void {
        if (this._textureAnimation !== enabled) {
            this._textureAnimation = enabled;
            this._renderDirty = true;
        }
    }

    /** Count is deliberately ignored: the GPU writes the real indirect count. */
    public updateIA (_count: number): void {
        if (!this._dynamicVertices || !this._indexedArguments
            || !this._simulationState || !this._simulationCounters || !this._renderDirty) {
            return;
        }
        this._prepareRenderData(
            this._simulationState,
            this._simulationCounters,
            this._textureAnimation,
            this._simulationActiveBound ?? this._computeCapacity,
        );
        this._renderDirty = false;
    }

    protected _prepareRenderData (
        state: Buffer,
        counters: Buffer,
        textureAnimation: boolean,
        activeBound: number,
    ): void {
        const vertexBuffer = this._dynamicVertices!;
        const indirectBuffer = this._indexedArguments!;
        if (vertexBuffer.stride !== PARTICLE_COMPUTE_RENDER_STRIDE
            && vertexBuffer.stride !== PARTICLE_COMPUTE_STRETCHED_RENDER_STRIDE) {
            throw new Error('Unsupported Compute particle instance stride');
        }
        const shared = getSharedRenderPipeline(this._device);
        const { bindings } = shared;
        if (this._boundState && (this._boundState !== state || this._boundCounters !== counters)) {
            flushParticleComputeCommands(this._device, this._boundState);
        } else {
            prepareParticleComputeWrite(this._device, state, this);
        }

        const textureFlag = textureAnimation ? 1 : 0;
        if (!this._prepareParams) {
            this._prepareParams = this._device.createBuffer(new BufferInfo(
                BufferUsageBit.UNIFORM | BufferUsageBit.TRANSFER_DST,
                MemoryUsageBit.DEVICE,
                16,
                16,
            ));
            this._prepareParamData.set([Math.max(1, this._computeCapacity), this._computeIndexCount, vertexBuffer.stride / 4, textureFlag]);
            this._prepareParams.update(this._prepareParamData);
        } else if (this._prepareParamData[3] !== textureFlag) {
            this._prepareParamData[3] = textureFlag;
            this._prepareParams.update(this._prepareParamData);
        }

        if (!this._prepareSet) {
            const set = this._device.createDescriptorSet(new DescriptorSetInfo(shared.setLayout));
            set.bindBuffer(bindings.RenderParams, this._prepareParams);
            set.bindBuffer(bindings.InstanceVertices, vertexBuffer);
            set.bindBuffer(bindings.IndirectArguments, indirectBuffer);
            set.bindBuffer(bindings.SimulationState, state);
            set.bindBuffer(bindings.SimulationCounters, counters);
            set.update();
            this._prepareSet = set;
            this._boundState = state;
            this._boundCounters = counters;
        } else if (this._boundState !== state || this._boundCounters !== counters) {
            this._prepareSet.bindBuffer(bindings.SimulationState, state);
            this._prepareSet.bindBuffer(bindings.SimulationCounters, counters);
            this._prepareSet.update();
            this._boundState = state;
            this._boundCounters = counters;
        }

        const capacity = activeBound > 0 ? this._computeCapacity : 0;
        const groups = Math.max(1, Math.ceil(capacity / PARTICLE_COMPUTE_WORKGROUP_SIZE));
        setParticleComputeDispatch(this._device, this._directDispatch, groups);

        runParticleComputePass(this._device, 'render', state, this, [{
            pipeline: shared.pipeline,
            set: this._prepareSet,
            slot: shared.setIndex,
            info: this._directDispatch,
        }]);
    }

    public clear (): void {
        if (this._simulationState) {
            flushParticleComputeCommands(this._device, this._simulationState);
        }
        discardParticleRenderPrepare(this._device, this);
        if (this._indexedArguments) {
            resetIndexedIndirectDraw(this._indexedArguments);
        }
        this._renderDirty = false;
    }

    public doDestroy (): void {
        this._destroyPrepareResources();
        this._computeSubMesh?.destroy();
        this._computeSubMesh = null;
        this._dynamicVertices = null;
        this._indexedArguments = null;
        this._computeAttributes = null;
        this._computeMaterial = null;
        this._computeMesh = null;
        this._simulationState = null;
        this._simulationCounters = null;
        super.doDestroy();
    }

    private _destroyPrepareResources (): void {
        if (this._simulationState) {
            flushParticleComputeCommands(this._device, this._simulationState);
        }
        discardParticleRenderPrepare(this._device, this);
        if (this._boundState) {
            flushParticleComputeCommands(this._device, this._boundState);
        }
        this._prepareSet?.destroy();
        this._prepareSet = null;
        this._prepareParams?.destroy();
        this._prepareParams = null;
        this._boundState = null;
        this._boundCounters = null;
    }

    private _rebuildComputeGeometry (): void {
        const attributes = this._computeAttributes;
        const material = this._computeMaterial;
        if (!attributes || !material) return;

        if (this._boundState) {
            flushParticleComputeCommands(this._device, this._boundState);
        }
        const prevSubMesh = this._computeSubMesh;

        let dynamicStride = 0;
        let staticStride = 0;
        const staticOffsets = new Map<string, number>();
        for (const attribute of attributes) {
            if (attribute.stream === 0 && attribute.isInstanced) {
                dynamicStride += FormatInfos[attribute.format].size;
            } else if (attribute.stream === 1 && !attribute.isInstanced) {
                staticOffsets.set(attribute.name, staticStride);
                staticStride += FormatInfos[attribute.format].size;
            } else {
                throw new Error('Compute particles require the instanced CPU particle vertex layout');
            }
        }
        if (dynamicStride !== PARTICLE_COMPUTE_RENDER_STRIDE && dynamicStride !== PARTICLE_COMPUTE_STRETCHED_RENDER_STRIDE) {
            throw new Error('Unsupported Compute particle instance stride');
        }
        const mesh = this._computeMesh;
        const primitive = mesh?.struct.primitives[0];
        const vertexCount = mesh && primitive ? mesh.struct.vertexBundles[primitive.vertexBundelIndices[0]].view.count : 4;
        const indexCount = primitive ? (primitive.indexView?.count ?? vertexCount) : 6;
        if (vertexCount < 1 || staticStride < 1) {
            throw new Error('Compute particle geometry is empty');
        }
        const vertices = new ArrayBuffer(staticStride * vertexCount);
        if (mesh) {
            const copy = (source: AttributeName, target: AttributeName): boolean => {
                const offset = staticOffsets.get(target);
                return offset !== undefined && mesh.copyAttribute(0, source, vertices, staticStride, offset);
            };
            copy(AttributeName.ATTR_TEX_COORD, AttributeName.ATTR_TEX_COORD);
            copy(AttributeName.ATTR_POSITION, AttributeName.ATTR_TEX_COORD3);
            copy(AttributeName.ATTR_NORMAL, AttributeName.ATTR_NORMAL);
            if (!copy(AttributeName.ATTR_COLOR, AttributeName.ATTR_COLOR1)) {
                const offset = staticOffsets.get(AttributeName.ATTR_COLOR1);
                const color = attributes.find((attribute) => attribute.name === AttributeName.ATTR_COLOR1 && attribute.stream === 1);
                if (offset !== undefined && color) {
                    const view = new DataView(vertices);
                    for (let i = 0; i < vertexCount; ++i) {
                        if (color.format === Format.RGBA8) {
                            view.setUint32(i * staticStride + offset, 0xFFFFFFFF, true);
                        } else {
                            throw new Error('Missing mesh color requires the RGBA8 white fallback layout');
                        }
                    }
                }
            }
        } else {
            new Float32Array(vertices).set([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]);
        }

        const indexStride = vertexCount > 65535 || primitive?.indexView?.stride === 4 ? 4 : 2;
        const indices = indexStride === 4 ? new Uint32Array(indexCount) : new Uint16Array(indexCount);
        if (mesh && primitive?.indexView) {
            mesh.copyIndices(0, indices);
        } else if (mesh) {
            for (let i = 0; i < indexCount; ++i) {
                indices[i] = i;
            }
        } else {
            indices.set([0, 1, 2, 3, 2, 1]);
        }

        const allocated: Buffer[] = [];
        let nextSubMesh: RenderingSubMesh | null = null;
        const create = (usage: BufferUsageBit, size: number, stride: number, flags = BufferFlagBit.NONE): Buffer => {
            if (usage & BufferUsageBit.STORAGE) {
                validateParticleComputeBuffer(this._device, size, 'Compute particle model buffer');
            }
            const buffer = this._device.createBuffer(new BufferInfo(usage | BufferUsageBit.TRANSFER_DST, MemoryUsageBit.DEVICE, size, stride, flags));
            allocated.push(buffer);
            return buffer;
        };
        try {
            const dynamicBuffer = create(
                BufferUsageBit.STORAGE | BufferUsageBit.VERTEX,
                Math.max(1, this._computeCapacity) * dynamicStride,
                dynamicStride,
            );
            const staticBuffer = create(BufferUsageBit.VERTEX, vertices.byteLength, staticStride);
            staticBuffer.update(vertices);
            const indexBuffer = create(BufferUsageBit.INDEX, indices.byteLength, indexStride);
            indexBuffer.update(indices);
            const argumentsBuffer = create(BufferUsageBit.STORAGE | BufferUsageBit.INDIRECT, 20, 20, BufferFlagBit.GPU_INDEXED_INDIRECT);
            resetIndexedIndirectDraw(argumentsBuffer);
            nextSubMesh = new RenderingSubMesh(
                [dynamicBuffer, staticBuffer],
                attributes,
                PrimitiveMode.TRIANGLE_LIST,
                indexBuffer,
                argumentsBuffer,
            );
            this.initSubModel(0, nextSubMesh, material);
            this._destroyPrepareResources();
            this._dynamicVertices = dynamicBuffer;
            this._indexedArguments = argumentsBuffer;
            this._computeIndexCount = indexCount;
            this._computeSubMesh = nextSubMesh;
            this._renderDirty = true;

            prevSubMesh?.destroy();
        } catch (error) {
            if (nextSubMesh) {
                nextSubMesh.destroy();
            } else {
                allocated.forEach((buffer) => buffer.destroy());
            }
            throw error;
        }
    }
}

export { ParticleComputeModel };
