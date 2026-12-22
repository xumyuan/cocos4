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
import { Device, Format, FormatFeatureBit } from '../../gfx';
import { supportsParticleCompute } from '../particle-compute-support';
import { error, errorID, warnID, cclegacy } from '../../core';

import type { ParticleSystem } from '../particle-system';
import type { ParticleSystemRendererBase } from './particle-system-renderer-base';

type ComputeRendererFactory = (info: ParticleSystemRenderer) => ParticleSystemRendererBase;

// Older assets omit _simulationBackend or explicitly store the former Legacy value.
const LEGACY_PARTICLE_BACKEND = 3;

let computeRendererFactory: ComputeRendererFactory | null = null;

/** The optional particle-compute feature registers itself independently of legacy particle builds. */
export function registerParticleComputeRendererFactory (factory: ComputeRendererFactory): void {
    computeRendererFactory = factory;
}

function resolveBackend (requested: ParticleSimulationBackend): ParticleSimulationBackend {
    if (requested === ParticleSimulationBackend.AnalyticGPU) {
        return isSupportGPUParticle() ? requested : ParticleSimulationBackend.CPU;
    }

    if (requested !== ParticleSimulationBackend.ComputeGPU || !supportsParticleCompute(director.root?.device)) {
        return ParticleSimulationBackend.CPU;
    }

    if (!computeRendererFactory) {
        error('ComputeGPU requires the particle-compute engine feature. Falling back to CPU.');
        return ParticleSimulationBackend.CPU;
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
    private _simulationBackend: ParticleSimulationBackend | typeof LEGACY_PARTICLE_BACKEND = LEGACY_PARTICLE_BACKEND;

    /** Requested backend. Reading a legacy asset leaves its serialized fields untouched. */
    @type(ParticleSimulationBackend)
    @displayOrder(10)
    public get simulationBackend (): ParticleSimulationBackend {
        if (this._simulationBackend !== LEGACY_PARTICLE_BACKEND) return this._simulationBackend;

        return this._useGPU ? ParticleSimulationBackend.AnalyticGPU : ParticleSimulationBackend.CPU;
    }

    public set simulationBackend (value: ParticleSimulationBackend) {
        if (value !== ParticleSimulationBackend.CPU
            && value !== ParticleSimulationBackend.AnalyticGPU
            && value !== ParticleSimulationBackend.ComputeGPU) {
            throw new RangeError('Unknown particle simulation backend');
        }

        // Prefab overrides can run before the device and processor exist.
        const processor = this._particleSystem?.processor;
        const backend = (processor || this._processorInitStarted) ? resolveBackend(value) : null;

        this._simulationBackend = value;
        this._useGPU = value === ParticleSimulationBackend.AnalyticGPU;

        if (backend === null || (processor && this.activeSimulationBackend === backend)) return;

        this._switchProcessor(backend);
    }

    private _initProcessor (backend: ParticleSimulationBackend, syncMaterial: boolean): ParticleSystemRendererBase {
        if (backend === ParticleSimulationBackend.ComputeGPU) {
            let compute: ParticleSystemRendererBase | undefined;
            try {
                compute = computeRendererFactory!(this);
                this._installProcessor(compute, syncMaterial);
                return compute;
            } catch (cause) {
                compute?.onDestroy();
                const reason = cause instanceof Error ? cause.message : String(cause);
                error(`ComputeGPU initialization failed: ${reason}. Falling back to CPU.`);
            }
        }

        const processor = backend === ParticleSimulationBackend.AnalyticGPU
            ? new ParticleSystemRendererGPU(this)
            : new ParticleSystemRendererCPU(this);
        this._installProcessor(processor, syncMaterial);
        return processor;
    }

    private _installProcessor (processor: ParticleSystemRendererBase, syncMaterial: boolean): void {
        const ps = this._particleSystem;
        // Material changes notify the current processor synchronously.
        ps.processor = processor;
        if (syncMaterial) {
            this.particleMaterial = processor instanceof ParticleSystemRendererGPU ? this.gpuMaterial : this.cpuMaterial;
        }

        processor.updateAlignSpace(this.alignSpace);
        processor.onInit(ps);
    }

    /** Actual processor, including compatibility fallbacks. */
    public get activeSimulationBackend (): ParticleSimulationBackend {
        const processor = this._particleSystem?.processor;
        if (processor?.supportsBatchEmission) return ParticleSimulationBackend.ComputeGPU;
        return processor instanceof ParticleSystemRendererGPU ? ParticleSimulationBackend.AnalyticGPU : ParticleSimulationBackend.CPU;
    }

    /** @deprecated Use simulationBackend to select a backend. This flag only represents AnalyticGPU. */
    @visible(false)
    public get useGPU (): boolean {
        const backend = this._particleSystem?.processor ? this.activeSimulationBackend : this.simulationBackend;
        return backend === ParticleSimulationBackend.AnalyticGPU;
    }

    public set useGPU (val: boolean) {
        this.simulationBackend = val ? ParticleSimulationBackend.AnalyticGPU : ParticleSimulationBackend.CPU;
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
    private _processorInitStarted = false;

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
        // Allow backend changes to retry even if resolving or creating the first processor fails.
        this._processorInitStarted = true;

        if (ps.processor) {
            errorID(6034);
            return;
        }

        const processor = this._initProcessor(resolveBackend(this.simulationBackend), false);
        if (!(processor instanceof ParticleSystemRendererGPU)) {
            if (this.particleMaterial && this.particleMaterial.effectName.indexOf('particle-gpu') !== -1) {
                this.particleMaterial = null;
                warnID(6035);
            }
            this.cpuMaterial = this.particleMaterial;
        } else {
            this.gpuMaterial = this.particleMaterial;
        }
    }

    private _switchProcessor (backend: ParticleSimulationBackend): void {
        const previous = this._particleSystem.processor;
        if (previous) {
            this._particleSystem._trailModule?.destroy();
            previous.detachFromScene();
            // Compute clear() can allocate a smaller pool that would be destroyed immediately.
            if (this.activeSimulationBackend !== ParticleSimulationBackend.ComputeGPU) {
                previous.clear();
            }
            previous.onDestroy();
        }

        this._particleSystem._shapeModule?.onInit(this._particleSystem);
        const processor = this._initProcessor(backend, true);

        if (processor instanceof ParticleSystemRendererCPU && this._particleSystem._trailModule?.enable) {
            this._particleSystem._trailModule.onInit(this._particleSystem);
            this._particleSystem._trailModule.updateMaterial();
        }
        this._particleSystem._onProcessorChanged();

        if (this._particleSystem.enabledInHierarchy) {
            this._particleSystem.processor.onEnable();
        } else {
            // Trail initialization attaches its model even when the component is disabled.
            this._particleSystem._trailModule?.onDisable();
        }
    }
}
