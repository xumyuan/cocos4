import { director, game } from '../../cocos/game';
import { DirectorEvent } from '../../cocos/game/director';
import { Node, Scene } from '../../cocos/scene-graph';
import { applyPropertyOverrides, PropertyOverrideInfo } from '../../cocos/scene-graph/prefab/utils';
import { API, DeviceCaps, Feature, FormatFeatureBit, type Device } from '../../cocos/gfx';
import { RecyclePool, Vec4 } from '../../cocos/core';
import { scalableContainerManager } from '../../cocos/core/memop/scalable-container';
import { captureErrors, captureWarns } from '../utils/log-capture';
import { ParticleCuller } from '../../cocos/particle/particle-culler';
import { ParticleSystem } from '../../cocos/particle/particle-system';
import { ParticleSimulationBackend, ParticleSpace } from '../../cocos/particle/enum';
import ParticleSystemRendererCPU from '../../cocos/particle/renderer/particle-system-renderer-cpu';
import ParticleSystemRendererCompute from '../../cocos/particle/renderer/particle-system-renderer-compute';
import TrailModule from '../../cocos/particle/renderer/trail';
import { registerParticleComputeRendererFactory } from '../../cocos/particle/renderer/particle-system-renderer-data';
import type ParticleSystemRenderer from '../../cocos/particle/renderer/particle-system-renderer-data';
import { ParticleComputeSimulation } from '../../cocos/particle/compute/particle-compute-simulation';
import { ComputeModuleOffset } from '../../cocos/particle/compute/particle-compute-modules';
import CurveRange from '../../cocos/particle/animator/curve-range';
import ForceOvertimeModule from '../../cocos/particle/animator/force-overtime';
import LimitVelocityOvertimeModule from '../../cocos/particle/animator/limit-velocity-overtime';
import VelocityOvertimeModule from '../../cocos/particle/animator/velocity-overtime';
import SizeOvertimeModule from '../../cocos/particle/animator/size-overtime';
import TextureAnimationModule from '../../cocos/particle/animator/texture-animation';
import { deserialize } from '../../cocos/serialization/deserialize';

interface MockSim {
    capacity: number;
    stateBuffer: object;
    counterBuffer: object;
    tickId: number;
    epoch: number;
    activeBound: number;
    lastBatches?: Array<{ count: number; data: Float32Array }>;
    tick: jest.Mock;
    syncTick: jest.Mock;
    createEmptyPool: jest.Mock;
    grow: jest.Mock;
    clear: jest.Mock;
    destroy: jest.Mock;
    readCount: jest.Mock;
}

jest.mock('../../cocos/particle/compute/particle-compute-simulation', () => ({
    ParticleComputeSimulation: Object.assign(jest.fn().mockImplementation((device: Device, capacity: number): MockSim => {
        const Ctor = jest.requireMock('../../cocos/particle/compute/particle-compute-simulation').ParticleComputeSimulation;
        return {
            capacity, stateBuffer: {}, counterBuffer: {}, tickId: 0, epoch: 0, activeBound: 0,
            tick: jest.fn(function (this: MockSim, _dt: number, batches: Array<{ count: number; data: Float32Array }>) {
                this.tickId += 1;
                this.lastBatches = batches.map((b) => ({ count: b.count, data: b.data.slice() }));
            }),
            syncTick: jest.fn(function (this: MockSim, tick: number) { this.tickId = tick; }),
            createEmptyPool: jest.fn((target: number) => new Ctor(device, target)),
            grow: jest.fn((target: number) => new Ctor(device, target)),
            clear: jest.fn(), destroy: jest.fn(), readCount: jest.fn().mockResolvedValue(0),
        };
    }), {
        validateBudget: jest.requireActual('../../cocos/particle/compute/particle-compute-simulation').ParticleComputeSimulation.validateBudget,
    }),
}));

const SimMock = ParticleComputeSimulation as unknown as jest.Mock;
const createdNodes: Node[] = [];

function mockWebGPUDevice (device: Device): void {
    const protoHasFeature = (Object.getPrototypeOf(device) as Device).hasFeature;
    jest.spyOn(device, 'gfxAPI', 'get').mockReturnValue(API.WEBGPU);
    jest.spyOn(device, 'hasFeature').mockImplementation((feature) => feature === Feature.COMPUTE_SHADER
        || feature === Feature.DRAW_INDEXED_INDIRECT || protoHasFeature.call(device, feature));
}

function deferred<T> (): { promise: Promise<T>; resolve: (value: T) => void } {
    let resolve!: (value: T) => void;
    const promise = new Promise<T>((done) => { resolve = done; });
    return { promise, resolve };
}

function latestSim (): MockSim {
    return SimMock.mock.results[SimMock.mock.results.length - 1].value as MockSim;
}

function createParticle (): ParticleSystem {
    const scene = new Scene('compute-backend-test');
    director.runSceneImmediate(scene);
    const node = new Node('particles');
    createdNodes.push(node);
    scene.addChild(node);
    const particle = node.addComponent(ParticleSystem);
    particle.stop();
    return particle;
}

function enableCompute (particle: ParticleSystem): void {
    registerParticleComputeRendererFactory((info) => new ParticleSystemRendererCompute(info));
    mockWebGPUDevice(director.root!.device);
    particle.renderer.simulationBackend = ParticleSimulationBackend.ComputeGPU;
}

afterEach(() => {
    if (createdNodes.length > 0) {
        while (createdNodes.length > 0) {
            const node = createdNodes.pop()!;
            if (node.isValid) {
                node.destroy();
            }
        }
        game.step();
    }
    registerParticleComputeRendererFactory(null as unknown as (info: ParticleSystemRenderer) => ParticleSystemRendererCompute);
    SimMock.mockClear();
    jest.restoreAllMocks();
});

describe('legacy asset, prefab override and fallback without Compute registration', () => {
    test('keeps play before activation and updates culled CPU particles while simulating', () => {
        const scene = new Scene('early-play');
        director.runSceneImmediate(scene);
        const node = new Node('emitter');
        createdNodes.push(node);
        const particle = node.addComponent(ParticleSystem);
        particle.playOnAwake = false;
        particle.prewarm = true;
        particle.play();

        scene.addChild(node);
        expect(particle.isPlaying).toBe(true);
        particle.renderCulling = true;
        particle.cullingMode = ParticleSystem.CullingMode.AlwaysSimulate;
        const beforeRender = jest.spyOn(particle.processor, 'beforeRender');
        director.tick(0.25);
        director.emit(DirectorEvent.BEFORE_COMMIT);
        expect(particle.getParticleCount()).toBeGreaterThan(0);
        expect(beforeRender).toHaveBeenCalled();
    });

    test('deserializes legacy fields without mutating assets and supports prefab overrides', () => {
        for (const [data, expected] of [
            [{}, ParticleSimulationBackend.CPU], [{ _useGPU: true }, ParticleSimulationBackend.AnalyticGPU],
            [{ _simulationBackend: 3, _useGPU: true }, ParticleSimulationBackend.AnalyticGPU],
            [{ _simulationBackend: 2, _useGPU: true }, ParticleSimulationBackend.ComputeGPU],
        ] as Array<[Record<string, unknown>, ParticleSimulationBackend]>) {
            const renderer = deserialize({ __type__: 'cc.ParticleSystemRenderer', ...data }) as ParticleSystemRenderer;
            expect(renderer.simulationBackend).toBe(expected);
            expect(renderer).toMatchObject({ _simulationBackend: 3, _useGPU: false, ...data });
        }
        const editable = deserialize({ __type__: 'cc.ParticleSystemRenderer', _simulationBackend: 2 }) as ParticleSystemRenderer;
        editable.useGPU = true;
        expect(editable).toMatchObject({ _simulationBackend: 1, _useGPU: true });

        const legacy = new ParticleSystem();
        const explicit = new ParticleSystem();
        explicit.renderer.simulationBackend = ParticleSimulationBackend.ComputeGPU;
        const rawOverride = Object.assign(new PropertyOverrideInfo(), {
            targetInfo: { localID: ['ps'] }, propertyPath: ['renderer', '_useGPU'], value: true,
        });
        applyPropertyOverrides(new Node(), [rawOverride], { ps: legacy });
        applyPropertyOverrides(new Node(), [rawOverride], { ps: explicit });
        expect([legacy.renderer.simulationBackend, explicit.renderer.simulationBackend])
            .toEqual([ParticleSimulationBackend.AnalyticGPU, ParticleSimulationBackend.ComputeGPU]);
        const pubOverride = Object.assign(new PropertyOverrideInfo(), {
            targetInfo: { localID: ['ps'] }, propertyPath: ['renderer', 'useGPU'], value: true,
        });
        applyPropertyOverrides(new Node(), [pubOverride], { ps: explicit });
        expect([explicit.renderer.simulationBackend, explicit.processor]).toEqual([ParticleSimulationBackend.AnalyticGPU, null]);

        const device = director.root!.device;
        const caps = new DeviceCaps().copy(device.capabilities);
        caps.maxVertexTextureUnits = 0;
        jest.spyOn(device, 'capabilities', 'get').mockReturnValue(caps);
        jest.spyOn(device, 'getFormatFeatures').mockReturnValue(FormatFeatureBit.RENDER_TARGET | FormatFeatureBit.SAMPLED_TEXTURE);
        const warns = captureWarns();
        const scene = new Scene('legacy-fallback');
        director.runSceneImmediate(scene);
        const node = new Node('emitter');
        createdNodes.push(node);
        const ps = node.addComponent(ParticleSystem);
        ps.renderer = deserialize({ __type__: 'cc.ParticleSystemRenderer', _useGPU: true }) as ParticleSystemRenderer;
        scene.addChild(node);
        expect(ps.renderer.activeSimulationBackend).toBe(ParticleSimulationBackend.CPU);
        expect(warns.captured).toEqual([[expect.stringContaining('restrictions on vertex textures or does not support float textures')]]);
        warns.clear();
        warns.stop();
    });

    test('silently falls back on WebGL2, logs missing feature on WebGPU and guards onFocusInEditor', () => {
        const errors = captureErrors();
        jest.spyOn(director.root!.device, 'gfxAPI', 'get').mockReturnValue(API.WEBGL2);
        const webglPs = createParticle();
        webglPs.play();
        webglPs.emit(2, 0);
        const cpu = webglPs.processor;
        webglPs.renderer.simulationBackend = ParticleSimulationBackend.ComputeGPU;
        expect(errors.captured).toHaveLength(0);
        expect([webglPs.renderer.simulationBackend, webglPs.renderer.activeSimulationBackend])
            .toEqual([ParticleSimulationBackend.ComputeGPU, ParticleSimulationBackend.CPU]);
        expect([webglPs.processor, webglPs.getParticleCount()]).toEqual([cpu, 2]);

        const scene = new Scene('missing-feature');
        director.runSceneImmediate(scene);
        const node = new Node('saved-compute');
        createdNodes.push(node);
        node.active = false;
        scene.addChild(node);
        const missing = node.addComponent(ParticleSystem);
        missing.onFocusInEditor();
        missing.renderer.simulationBackend = ParticleSimulationBackend.CPU;
        expect(missing.processor).toBeNull();
        missing.renderer = deserialize({ __type__: 'cc.ParticleSystemRenderer', _simulationBackend: 2 }) as ParticleSystemRenderer;
        mockWebGPUDevice(director.root!.device);
        node.active = true;
        expect(errors.captured).toEqual([[expect.stringContaining('particle-compute engine feature')]]);
        expect(missing.processor).toBeInstanceOf(ParticleSystemRendererCPU);
        expect(missing.renderer.simulationBackend).toBe(ParticleSimulationBackend.ComputeGPU);
        errors.clear();
        errors.stop();
    });
});

describe('Compute backend lifecycle, counts, bounds, gravity, trails and tiles', () => {
    test('falls back to usable CPU simulation when init throws, destroys partial model and retries', () => {
        const particle = createParticle();
        let partialCompute: ParticleSystemRendererCompute | undefined;
        registerParticleComputeRendererFactory((info) => {
            partialCompute = new ParticleSystemRendererCompute(info);
            return partialCompute;
        });
        mockWebGPUDevice(director.root!.device);
        SimMock.mockImplementationOnce(() => {
            throw new Error('transient buffer allocation failure');
        });

        const errors = captureErrors();
        particle.renderer.simulationBackend = ParticleSimulationBackend.ComputeGPU;
        expect(errors.captured).toEqual([[expect.stringContaining('transient buffer allocation failure')]]);
        errors.clear();
        errors.stop();
        expect(partialCompute!.getModel()).toBeNull();
        expect(particle.processor).toBeInstanceOf(ParticleSystemRendererCPU);
        expect(particle.processor.getModel()!.scene).toBe(particle.node.scene.renderScene);
        expect(particle.renderer.simulationBackend).toBe(ParticleSimulationBackend.ComputeGPU);
        particle.play();
        particle.emit(2, 0);
        expect(particle.getParticleCount()).toBe(2);

        particle.renderer.simulationBackend = ParticleSimulationBackend.ComputeGPU;
        expect(particle.processor).toBeInstanceOf(ParticleSystemRendererCompute);
    });

    test('switches disabled emitters without a CPU pool and allocates only the emitted batch', () => {
        const particle = createParticle();
        const oldDestroy = jest.spyOn(particle.processor, 'onDestroy');
        const addPool = jest.spyOn(scalableContainerManager, 'addContainer');
        particle.capacity = 4096;
        particle.trailModule = Object.assign(new TrailModule(), { enable: true });
        particle.enabled = false;
        enableCompute(particle);
        expect(oldDestroy).toHaveBeenCalledTimes(1);
        expect(addPool).not.toHaveBeenCalledWith(expect.any(RecyclePool));
        expect(particle.processor.getModel()!.scene).toBeNull();
        particle.enabled = true;
        expect(particle.processor.getModel()!.scene).not.toBeNull();

        const proc = particle.processor as ParticleSystemRendererCompute;
        const allocate = jest.spyOn(proc, 'getFreeParticle');
        particle.play();
        particle.emit(512, 0);
        expect(allocate).not.toHaveBeenCalled();
        expect(proc.updateParticles(0)).toBe(-1);
        const grown = latestSim();
        expect(grown.capacity).toBe(512);
        expect(grown.lastBatches![0].count).toBe(512);
    });

    function createEmitter (count: number): { particle: ParticleSystem; proc: ParticleSystemRendererCompute; sim: MockSim } {
        const particle = createParticle();
        particle.capacity = 4096;
        enableCompute(particle);
        const proc = particle.processor as ParticleSystemRendererCompute;
        particle.play();
        particle.emit(count, 0);
        proc.updateParticles(0);

        return { particle, proc, sim: latestSim() };
    }

    test('ignores stale zero counts, older ticks and reads completed after clear', async () => {
        // Stay in the initial pool so clear() invalidates the read by epoch, without replacing the simulation.
        const { particle, proc, sim } = createEmitter(32);
        const staleZero = deferred<number>();
        sim.readCount.mockReturnValueOnce(staleZero.promise);
        const staleReq = proc.getParticleCountAsync();
        particle.emit(1, 0.1);
        staleZero.resolve(0);
        await staleReq;
        expect(proc.hasAliveParticles()).toBe(true);
        expect(proc.getParticleCountInfo().valid).toBe(false);

        const [oldRead, newRead] = [deferred<number>(), deferred<number>()];
        sim.readCount.mockReturnValueOnce(oldRead.promise).mockReturnValueOnce(newRead.promise);
        sim.tickId = 1;
        const pOld = proc.getParticleCountAsync();
        sim.tickId = 2;
        const pNew = proc.getParticleCountAsync();
        newRead.resolve(0);
        await pNew;
        oldRead.resolve(20);
        await pOld;
        expect(proc.getParticleCountInfo()).toMatchObject({ value: 0, valid: true, tickId: 2 });

        const beforeClear = deferred<number>();
        sim.readCount.mockReturnValueOnce(beforeClear.promise);
        const clearedReq = proc.getParticleCountAsync();
        proc.clear();
        expect(latestSim()).toBe(sim);
        beforeClear.resolve(8);
        await clearedReq;
        expect(proc.hasAliveParticles()).toBe(false);
        expect(proc.getParticleCountInfo().value).toBe(0);
    });

    test('cancels scheduled pool release on re-emission and shrinks only after draining at END_FRAME', async () => {
        const { particle, proc, sim: grown } = createEmitter(512);
        particle.emit(1, 0.1);
        proc.updateParticles(0);
        particle.stopEmitting();
        const once = jest.spyOn(director, 'once');
        await proc.getParticleCountAsync();
        expect(once).toHaveBeenCalledWith(DirectorEvent.END_FRAME, expect.any(Function), proc);

        particle.emit(1, 0);
        director.emit(DirectorEvent.END_FRAME);
        expect(grown.destroy).not.toHaveBeenCalled();
        expect(grown.createEmptyPool).not.toHaveBeenCalled();

        proc.updateParticles(0);
        await proc.getParticleCountAsync();
        expect(grown.destroy).not.toHaveBeenCalled();
        director.emit(DirectorEvent.END_FRAME);
        expect(grown.destroy).toHaveBeenCalledTimes(1);
        expect(latestSim().capacity).toBe(64);
    });

    test('computes drag, ballistic apex, rotated local force and a bounded 60s sampling cost', () => {
        const particle = createParticle();
        Object.assign(particle, {
            capacity: 1, startSize3D: true,
            limitVelocityOvertimeModule: new LimitVelocityOvertimeModule(),
            forceOvertimeModule: new ForceOvertimeModule(),
            velocityOvertimeModule: new VelocityOvertimeModule(),
            sizeOvertimeModule: new SizeOvertimeModule(),
        });
        particle.startLifetime.constant = 5;
        particle.startSpeed.constant = 20;
        particle.startSizeX.constant = 0;
        particle.startSizeY.constant = 0;
        particle.startSizeZ.constant = 0;
        particle.gravityModifier.constant = 0;
        enableCompute(particle);

        particle.limitVelocityOvertimeModule!.limit.constant = 100;
        particle.limitVelocityOvertimeModule!.drag.constant = 2;
        particle.limitVelocityOvertimeModule!.enable = true;
        const culler = new ParticleCuller(particle);
        culler.calculatePositions();
        // At five seconds, displacement should be close to the drag-limited distance v / k, well below the free flight of 100.
        const dragDistance = -culler.minPos.z;
        const terminalDistance = particle.startSpeed.constant / particle.limitVelocityOvertimeModule!.drag.constant;
        expect(dragDistance).toBeGreaterThan(terminalDistance * 0.5);
        expect(dragDistance).toBeLessThan(terminalDistance * 2);
        particle.limitVelocityOvertimeModule!.enable = false;

        particle.simulationSpace = ParticleSpace.World;
        particle.node.setRotationFromEuler(90, 0, 0);
        particle.gravityModifier.constant = 1;
        culler.calculatePositions();
        expect(culler.maxPos.y).toBeGreaterThan(20);

        particle.node.setRotationFromEuler(0, 0, 90);
        particle.startSpeed.constant = 0;
        particle.startLifetime.constant = 1;
        particle.gravityModifier.constant = 0;
        const force = particle.forceOvertimeModule!;
        force.space = ParticleSpace.Local;
        force.x.mode = CurveRange.Mode.Curve;
        force.x.spline.assignSorted([[0, { value: 6 }], [1, { value: 0 }]]);
        force.enable = true;
        culler.calculatePositions();
        expect(culler.maxPos.y).toBeGreaterThan(1.4);
        expect(culler.maxPos.x).toBeCloseTo(0, 4);

        force.enable = false;
        particle.capacity = 100_000;
        particle.startLifetime.constant = 60;
        particle.startSpeed.constant = 20;
        particle.gravityModifier.constant = 1;
        const updateSpy = jest.spyOn(culler as unknown as { _updateParticles: (dt: number, ps: unknown[]) => void }, '_updateParticles');
        culler.calculatePositions();
        expect(updateSpy.mock.calls.filter(([dt]) => dt > 0).reduce((n, [, list]) => n + list.length, 0)).toBeLessThanOrEqual(16000);
    });

    test('follows globalTimeScale, rotates world gravity into local space and syncs SingleRow scaled tiles', () => {
        const scene = new Scene('scale-gravity');
        director.runSceneImmediate(scene);
        const parent = new Node('parent');
        createdNodes.push(parent);
        parent.setRotationFromEuler(0, 0, 15);
        scene.addChild(parent);
        const node = new Node('child');
        node.setRotationFromEuler(0, 0, 30);
        parent.addChild(node);
        const particle = node.addComponent(ParticleSystem);
        particle.stop();
        particle.simulationSpace = ParticleSpace.Local;
        const texture = new TextureAnimationModule();
        texture.animation = 1;
        particle.textureAnimationModule = texture;
        enableCompute(particle);
        texture.numTilesX = 4;
        texture.numTilesY = 3;
        texture.enable = true;

        const sim = latestSim();
        const tickSpy = jest.spyOn(particle.processor, 'updateParticles');
        const originalScale = ParticleSystem.globalTimeScale;
        try {
            particle.play();
            ParticleSystem.globalTimeScale = 0.5;
            (particle as unknown as { update: (dt: number) => void }).update(0.25);
            expect(tickSpy).toHaveBeenCalledWith(0.125);
            const gravity = sim.tick.mock.calls[0][4] as readonly [number, number, number];
            // Inverse of the combined 15° parent and 30° emitter rotations applied to world gravity (0, -9.8, 0).
            const component = -9.8 * Math.SQRT1_2;
            expect(gravity[0]).toBeCloseTo(component, 5);
            expect(gravity[1]).toBeCloseTo(component, 5);
            expect(gravity[2]).toBeCloseTo(0, 5);
            ParticleSystem.globalTimeScale = 0;
            (particle as unknown as { update: (dt: number) => void }).update(0.25);
            expect(tickSpy).toHaveBeenCalledTimes(1);
        } finally {
            ParticleSystem.globalTimeScale = originalScale;
        }

        const renderer = particle.processor as ParticleSystemRendererCompute;
        const material = particle.getMaterialInstance(0)!;
        const getProperty = material.getProperty.bind(material);
        let isAlphaAtlas = true;
        jest.spyOn(material, 'getProperty').mockImplementation((key, pass) => (
            key === 'mainTexture' ? { isAlphaAtlas } as unknown as ReturnType<typeof getProperty> : getProperty(key, pass)
        ));
        for (const [atlas, expected] of [[true, [8, 6]], [false, [4, 3]]] as const) {
            isAlphaAtlas = atlas;
            renderer.updateMaterialParams();
            const pass = material.passes[0];
            const uniform = pass.getUniform(pass.getHandle('frameTile_velLenScale'), new Vec4());
            renderer.updateParticles(0.016);
            const data = latestSim().tick.mock.calls.slice(-1)[0][2] as Uint32Array;
            expect([uniform.x, uniform.y]).toEqual(expected);
            expect([data[ComputeModuleOffset.TILES_X], data[ComputeModuleOffset.TILES_Y]]).toEqual(expected);
            expect([texture.numTilesX, texture.numTilesY]).toEqual([4, 3]);
        }
    });

    test.each([ParticleSimulationBackend.ComputeGPU, ParticleSimulationBackend.AnalyticGPU])(
        'GPU backend %i skips trails and returning to CPU rebuilds the pool once', (backend) => {
            const particle = createParticle();
            const device = director.root!.device;
            registerParticleComputeRendererFactory((info) => new ParticleSystemRendererCompute(info));
            mockWebGPUDevice(device);
            const caps = new DeviceCaps().copy(device.capabilities);
            caps.maxVertexTextureUnits = 8;
            jest.spyOn(device, 'capabilities', 'get').mockReturnValue(caps);
            jest.spyOn(device, 'getFormatFeatures').mockReturnValue(FormatFeatureBit.RENDER_TARGET | FormatFeatureBit.SAMPLED_TEXTURE);
            const trail = Object.assign(new TrailModule(), { enable: true });
            trail.lifeTime.constant = 1;
            particle.trailModule = trail;
            const initSpy = jest.spyOn(trail, 'onInit');

            particle.renderer.simulationBackend = backend;
            particle.play();
            particle.emit(1, 0);
            game.step();
            expect(initSpy).not.toHaveBeenCalled();
            expect(trail.inited).toBe(false);

            particle.renderer.simulationBackend = ParticleSimulationBackend.CPU;
            const model = trail.getModel()!;
            expect(model.scene).toBe(particle.node.scene.renderScene);
            particle.startSpeed.constant = 10;
            particle.emit(1, 0);
            for (let i = 0; i < 6; ++i) {
                (particle as unknown as { update: (dt: number) => void }).update(1 / 60);
            }
            trail.beforeRender();
            expect(initSpy).toHaveBeenCalledTimes(1);
            expect(model.subModels[0].inputAssembler.indexCount).toBeGreaterThan(0);
        },
    );
});
