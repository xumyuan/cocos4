/*
 Copyright (c) 2020-2023 Xiamen Yaji Software Co., Ltd.

 https://www.cocos.com/

 Permission is hereby granted, free of charge, to any person obtaining a copy
 of this software and associated documentation files (the "Software"), to deal
 in the Software without restriction, including without limitation the rights to
 use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
 of the Software, and to permit persons to whom the Software is furnished to do so,
 subject to the following conditions:

 The above copyright notice and this permission notice shall be included in
 all copies or substantial portions of the Software.

 THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 THE SOFTWARE.
*/

import { ccclass, tooltip, displayOrder, type, serializable, disallowAnimation, visible } from 'cc.decorator';
import { Mesh } from '../../3d';
import { Material, Texture2D } from '../../asset/assets';
import { ParticleAlignmentSpace, ParticleRenderMode, ParticleSimulationBackend } from '../enum';
import ParticleSystemRendererCPU from './particle-system-renderer-cpu';
import ParticleSystemRendererGPU from './particle-system-renderer-gpu';
import { director } from '../../game/director';
import { API, Device, Format, FormatFeatureBit } from '../../gfx';
import { errorID, warnID, cclegacy } from '../../core';

import type { ParticleSystem } from '../particle-system';
import type { ParticleSystemRendererBase } from './particle-system-renderer-base';

type ComputeRendererFactory = (info: ParticleSystemRenderer) => ParticleSystemRendererBase;
let computeRendererFactory: ComputeRendererFactory | null = null;

/** The optional particle-compute feature registers itself without coupling legacy particle builds to WebGPU. */
export function registerParticleComputeRendererFactory (factory: ComputeRendererFactory): void {
    computeRendererFactory = factory;
}

const MIN_COMPUTE_STORAGE_BUFFER_BINDINGS = 6;

function resolveComputeBackend (requested: ParticleSimulationBackend): ParticleSimulationBackend {
    if (requested !== ParticleSimulationBackend.ComputeGPU) return requested;

    const device = director.root?.device;
    if (device?.gfxAPI !== API.WEBGPU) return ParticleSimulationBackend.CPU;

    const maxStorageBindings = device.capabilities?.maxShaderStorageBufferBindings ?? 0;
    if (maxStorageBindings > 0 && maxStorageBindings < MIN_COMPUTE_STORAGE_BUFFER_BINDINGS) {
        return ParticleSimulationBackend.CPU;
    }

    if (!computeRendererFactory) {
        throw new Error('Compute particles require the particle-compute engine feature');
    }
    return ParticleSimulationBackend.ComputeGPU;
}

function isSupportGPUParticle (): boolean {
    const device: Device = director.root!.device;
    if (device.capabilities.maxVertexTextureUnits >= 8 && (device.getFormatFeatures(Format.RGBA32F)
        & (FormatFeatureBit.RENDER_TARGET | FormatFeatureBit.SAMPLED_TEXTURE))) {
        return true;
    }

    cclegacy.warn('Maybe the device has restrictions on vertex textures or does not support float textures.');
    return false;
}

@ccclass('cc.ParticleSystemRenderer')
export default class ParticleSystemRenderer {
    /**
     * @zh 设定粒子生成模式。
     */
    @type(ParticleRenderMode)
    @displayOrder(0)
    @tooltip('i18n:particleSystemRenderer.renderMode')
    public get renderMode (): number {
        return this._renderMode;
    }

    public set renderMode (val) {
        if (this._renderMode === val) {
            return;
        }
        this._renderMode = val;
        if (this._particleSystem) {
            this._particleSystem.processor.updateRenderMode();
        }
    }

    /**
     * @zh 在粒子生成方式为 StrecthedBillboard 时,对粒子在运动方向上按速度大小进行拉伸。
     */
    @displayOrder(1)
    @tooltip('i18n:particleSystemRenderer.velocityScale')
    public get velocityScale (): number {
        return this._velocityScale;
    }

    public set velocityScale (val) {
        this._velocityScale = val;
        if (this._particleSystem) {
            this._particleSystem.processor.updateMaterialParams();
        }
        // this._updateModel();
    }

    /**
     * @zh 在粒子生成方式为 StrecthedBillboard 时,对粒子在运动方向上按粒子大小进行拉伸。
     */
    @displayOrder(2)
    @tooltip('i18n:particleSystemRenderer.lengthScale')
    public get lengthScale (): number {
        return this._lengthScale;
    }

    public set lengthScale (val) {
        this._lengthScale = val;
        if (this._particleSystem) {
            this._particleSystem.processor.updateMaterialParams();
        }
        // this._updateModel();
    }

    @type(ParticleRenderMode)
    @serializable
    private _renderMode = ParticleRenderMode.Billboard;

    @serializable
    private _velocityScale = 1;

    @serializable
    private _lengthScale = 1;

    @serializable
    private _mesh: Mesh | null = null;

    /**
     * @zh 粒子发射的模型。
     */
    @type(Mesh)
    @displayOrder(7)
    @tooltip('i18n:particleSystemRenderer.mesh')
    public get mesh (): Mesh | null {
        return this._mesh;
    }

    public set mesh (val) {
        this._mesh = val;
        if (this._particleSystem) {
            this._particleSystem.processor.setVertexAttributes();
        }
    }

    /**
     * @zh 粒子使用的材质。
     */
    @type(Material)
    @displayOrder(8)
    @disallowAnimation
    @visible(false)
    @tooltip('i18n:particleSystemRenderer.particleMaterial')
    public get particleMaterial (): Material | null {
        if (!this._particleSystem) {
            return null;
        }
        return this._particleSystem.getSharedMaterial(0) as Material;
    }

    public set particleMaterial (val: Material | null) {
        if (this._particleSystem) {
            this._particleSystem.setSharedMaterial(val, 0);
        }
    }

    /**
     * @en particle cpu material
     * @zh 粒子使用的cpu材质。
     */
    @type(Material)
    @displayOrder(8)
    @disallowAnimation
    public get cpuMaterial (): Material | null {
        return this._cpuMaterial;
    }

    public set cpuMaterial (val: Material | null) {
        if (val) {
            const effectName = val.effectName;
            if (effectName.indexOf('particle') === -1 || effectName.indexOf('particle-gpu') !== -1) {
                warnID(6035);
                return;
            }
        }
        this._cpuMaterial = val;
        this.particleMaterial = this._cpuMaterial;
    }

    @serializable
    private _cpuMaterial: Material | null = null;

    /**
     * @en particle gpu material
     * @zh 粒子使用的gpu材质。
     */
    @type(Material)
    @displayOrder(8)
    @disallowAnimation
    public get gpuMaterial (): Material | null {
        return this._gpuMaterial;
    }

    public set gpuMaterial (val: Material | null) {
        if (val) {
            const effectName = val.effectName;
            if (effectName.indexOf('particle-gpu') === -1) {
                warnID(6035);
                return;
            }
        }
        this._gpuMaterial = val;
        this.particleMaterial = this._gpuMaterial;
    }

    @serializable
    private _gpuMaterial: Material | null = null;

    /**
     * @en particle trail material
     * @zh 拖尾使用的材质。
     */
    @type(Material)
    @displayOrder(9)
    @disallowAnimation
    @tooltip('i18n:particleSystemRenderer.trailMaterial')
    public get trailMaterial (): Material | null {
        if (!this._particleSystem) {
            return null;
        }
        return this._particleSystem.getSharedMaterial(1) as Material;
    }

    public set trailMaterial (val: Material | null) {
        if (this._particleSystem) {
            this._particleSystem.setSharedMaterial(val, 1);
        }
    }

    @serializable
    private _mainTexture: Texture2D | null = null;

    public get mainTexture (): Texture2D | null {
        return this._mainTexture;
    }

    public set mainTexture (val) {
        this._mainTexture = val;
    }

    @serializable
    private _useGPU = false;

    @serializable
    private _simulationBackend = ParticleSimulationBackend.Legacy;

    @type(ParticleSimulationBackend)
    @displayOrder(10)
    public get simulationBackend (): ParticleSimulationBackend { return this._simulationBackend; }

    public set simulationBackend (value: ParticleSimulationBackend) {
        if (value === this._simulationBackend && !this._processorInitFailed) return;
        if (![ParticleSimulationBackend.Legacy, ParticleSimulationBackend.CPU,
            ParticleSimulationBackend.AnalyticGPU, ParticleSimulationBackend.ComputeGPU].includes(value)) {
            throw new RangeError('Unknown particle simulation backend');
        }
        const backend = resolveComputeBackend(value);
        this._simulationBackend = value;
        if (backend !== value && this._particleSystem?.processor instanceof ParticleSystemRendererCPU) return;

        this._switchProcessor(backend);
    }

    private _createProcessor (backend: ParticleSimulationBackend): ParticleSystemRendererBase {
        if (backend === ParticleSimulationBackend.ComputeGPU) {
            return computeRendererFactory!(this);
        }
        const analytic = backend === ParticleSimulationBackend.AnalyticGPU
            || (backend === ParticleSimulationBackend.Legacy && this._useGPU);
        return analytic && isSupportGPUParticle() ? new ParticleSystemRendererGPU(this) : new ParticleSystemRendererCPU(this);
    }

    /** Actual processor, including compatibility fallbacks. */
    public get activeSimulationBackend (): ParticleSimulationBackend {
        const processor = this._particleSystem?.processor;
        if (processor?.supportsBatchEmission) return ParticleSimulationBackend.ComputeGPU;
        return processor instanceof ParticleSystemRendererGPU ? ParticleSimulationBackend.AnalyticGPU : ParticleSimulationBackend.CPU;
    }

    @displayOrder(10)
    @tooltip('i18n:particleSystemRenderer.useGPU')
    public get useGPU (): boolean {
        return this._simulationBackend === ParticleSimulationBackend.AnalyticGPU
            || (this._simulationBackend === ParticleSimulationBackend.Legacy && this._useGPU);
    }

    public set useGPU (val) {
        if (this._simulationBackend === ParticleSimulationBackend.Legacy && this._useGPU === val) {
            return;
        }

        this._simulationBackend = ParticleSimulationBackend.Legacy;

        if (!isSupportGPUParticle()) {
            this._useGPU = false;
        } else {
            this._useGPU = val;
        }

        this._switchProcessor(ParticleSimulationBackend.Legacy);
    }

    /**
     * @en Particle alignment space option. Includes world, local and view.
     * @zh 粒子对齐空间选择。包括世界空间，局部空间和视角空间。
     */
    @type(ParticleAlignmentSpace)
    @displayOrder(10)
    @tooltip('i18n:particle_system.alignSpace')
    public get alignSpace (): number {
        return this._alignSpace;
    }

    public set alignSpace (val: number) {
        this._alignSpace = val;
        this._particleSystem.processor.updateAlignSpace(this._alignSpace);
    }

    @serializable
    private _alignSpace = ParticleAlignmentSpace.View;

    public static AlignmentSpace = ParticleAlignmentSpace;
    public static SimulationBackend = ParticleSimulationBackend;

    private _particleSystem: ParticleSystem = null!;
    private _processorInitFailed = false;

    create (ps: ParticleSystem): void {
        // if particle system is null we run the old routine
        // else if particle system is not null we do nothing
        if (this._particleSystem === null) {
            this._particleSystem = ps;
        } else if (this._particleSystem !== ps) {
            errorID(6033);
        }
    }

    onInit (ps: ParticleSystem): void {
        this.create(ps);
        let processor: ParticleSystemRendererBase;
        try {
            processor = this._createProcessor(resolveComputeBackend(this._simulationBackend));
            const useGPU = processor instanceof ParticleSystemRendererGPU;
            if (!this._particleSystem.processor) {
                this._particleSystem.processor = processor;
                this._particleSystem.processor.updateAlignSpace(this.alignSpace);
                this._particleSystem.processor.onInit(ps);
            } else {
                errorID(6034);
            }
            this._processorInitFailed = false;
            if (!useGPU) {
                if (this.particleMaterial && this.particleMaterial.effectName.indexOf('particle-gpu') !== -1) {
                    this.particleMaterial = null;
                    warnID(6035);
                }
                this.cpuMaterial = this.particleMaterial;
            } else {
                this.gpuMaterial = this.particleMaterial;
            }
        } catch (error) {
            this._processorInitFailed = !this._particleSystem.processor;
            throw error;
        }
    }

    private _switchProcessor (backend: ParticleSimulationBackend): void {
        if (!this._particleSystem || (!this._particleSystem.processor && !this._processorInitFailed)) return;

        try {
            const processor = this._createProcessor(backend);
            const previous = this._particleSystem.processor;
            if (previous) {
                if (this._particleSystem._trailModule) {
                    this._particleSystem._trailModule._detachFromScene();
                    this._particleSystem._trailModule.destroy();
                }
                previous.detachFromScene();
                // Compute clear() can allocate a smaller pool that would be destroyed immediately.
                if (this.activeSimulationBackend !== ParticleSimulationBackend.ComputeGPU) {
                    previous.clear();
                }
                previous.onDestroy();
                this._particleSystem.processor = null!;
            }
            const useGPU = processor instanceof ParticleSystemRendererGPU;
            this.particleMaterial = useGPU ? this.gpuMaterial : this.cpuMaterial;
            this._particleSystem.processor = processor;
            this._particleSystem._shapeModule?.onInit(this._particleSystem);
            this._particleSystem.processor.updateAlignSpace(this.alignSpace);
            this._particleSystem.processor.onInit(this._particleSystem);
            this._processorInitFailed = false;
            if (processor instanceof ParticleSystemRendererCPU && this._particleSystem._trailModule?.enable) {
                this._particleSystem._trailModule.onInit(this._particleSystem);
                this._particleSystem._trailModule.updateMaterial();
            }
            (this._particleSystem as any).bindModule();
            if (this._particleSystem._resumePendingEnable()) return;

            if (this._particleSystem.enabledInHierarchy) {
                this._particleSystem.processor.onEnable();
            } else {
                // Trail initialization attaches its model even when the component is disabled.
                this._particleSystem._trailModule?._detachFromScene();
            }
        } catch (error) {
            this._processorInitFailed = !this._particleSystem.processor;
            throw error;
        }
    }
}
