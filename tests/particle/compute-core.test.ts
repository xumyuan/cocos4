import { cclegacy, Color, Mat4, Quat, toRadian, Vec3 } from '../../cocos/core';
import { RealInterpolationMode } from '../../cocos/core/curves/curve';
import { DirectorEvent } from '../../cocos/game/director';
import { Node } from '../../cocos/scene-graph';
import { Material, RenderingSubMesh } from '../../cocos/asset/assets';
import { Mesh } from '../../cocos/3d/assets/mesh';
import {
    API, Attribute, AttributeName, Buffer, BufferFlagBit, BufferInfo, BufferUsageBit, Device, DeviceCaps, Feature, Format,
    PipelineLayout, PipelineStateInfo, Shader, ShaderInfo, ShaderStage, ShaderStageFlagBit, Size, UniformBlock, UniformStorageBuffer,
} from '../../cocos/gfx';
import { getWebComputeProgram } from '../../cocos/rendering/custom/compute-program';
import type { MacroRecord } from '../../cocos/render-scene/core/pass-utils';
import CurveRange from '../../cocos/particle/animator/curve-range';
import GradientRange from '../../cocos/particle/animator/gradient-range';
import ForceOvertimeModule from '../../cocos/particle/animator/force-overtime';
import VelocityOvertimeModule from '../../cocos/particle/animator/velocity-overtime';
import LimitVelocityOvertimeModule from '../../cocos/particle/animator/limit-velocity-overtime';
import ShapeModule from '../../cocos/particle/emitter/shape-module';
import { Particle } from '../../cocos/particle/particle';
import { ParticleSystem } from '../../cocos/particle/particle-system';
import { ParticleArcMode, ParticleShapeType, ParticleSpace } from '../../cocos/particle/enum';
import { ParticleNoise } from '../../cocos/particle/noise';
import {
    compileParticleComputeBirth, ComputeBirthOffset, PARTICLE_COMPUTE_BIRTH_FLOATS, type ParticleComputeBirthBatch,
} from '../../cocos/particle/compute/particle-compute-birth';
import {
    ColorRangeOffset, floatWord, GradientChannel, GradientOffset, Piecewise, RandomGradient,
    ScalarHeader, ScalarLut, ScalarPair, ScalarTier,
} from '../../cocos/particle/compute/particle-compute-curve-layout';
import { afterParticleComputeSubmit, createParticleComputeDispatch } from '../../cocos/particle/compute/particle-compute-effect';
import { ParticleLifetimeWindow } from '../../cocos/particle/compute/particle-compute-lifetime';
import {
    compileParticleComputeModules, ComputeModuleFlag, ComputeModuleOffset, ParticleComputeCurvePacker, type ParticleComputeModuleSource,
} from '../../cocos/particle/compute/particle-compute-modules';
import { ParticleComputeSimulation } from '../../cocos/particle/compute/particle-compute-simulation';
import ParticleComputeModel from '../../cocos/particle/models/particle-compute-model';

describe('module packing, curves, birth and lifetime window', () => {
    afterEach(() => jest.restoreAllMocks());

    test('packs Constant, TwoConstants, Piecewise/LUT, Gradient, RandomColor and validates floatWord', () => {
        const constant = Object.assign(new CurveRange(), { constant: 3, multiplier: 99 });
        const two = Object.assign(new CurveRange(), { mode: CurveRange.Mode.TwoConstants, constantMin: -2, constantMax: 6, multiplier: 100 });
        const curve = Object.assign(new CurveRange(), { mode: CurveRange.Mode.Curve, multiplier: 2 });
        curve.spline.assignSorted([0, 1], [1, 5]);
        const gradient = new GradientRange();
        gradient.mode = GradientRange.Mode.Gradient;
        gradient.gradient.colorKeys = [{ color: new Color(255, 0, 0), time: 0.25 }, { color: new Color(0, 0, 255), time: 0.75 }];
        gradient.gradient.alphaKeys = [{ alpha: 64, time: 0.25 }, { alpha: 255, time: 0.75 }];
        const random = new GradientRange();
        random.mode = GradientRange.Mode.RandomColor;
        random.gradient.colorKeys = [{ color: new Color(255, 0, 0), time: 0 }, { color: new Color(0, 0, 255), time: 0.5 }];
        random.gradient.alphaKeys = [{ alpha: 0, time: 0 }, { alpha: 64, time: 0.5 }, { alpha: 255, time: 1 }];

        const packer = new ParticleComputeCurvePacker(128, { samples: 9, optimizeLut: true });
        const [cPair, tPair, sPair, gDesc, rDesc] = [
            packer.scalar(constant), packer.scalar(two), packer.scalar(curve), packer.color(gradient), packer.color(random),
        ];
        const data = packer.finish();
        const f32 = new Float32Array(data.buffer, data.byteOffset, data.length);
        expect([data[data[cPair + ScalarPair.LOW]] & 3, f32[data[cPair + ScalarPair.LOW] + 1]]).toEqual([ScalarTier.CONST, 3]);
        expect([f32[data[tPair + ScalarPair.LOW] + 1], f32[data[tPair + ScalarPair.HIGH] + 1]]).toEqual([-2, 6]);
        const pw = data[sPair + ScalarPair.LOW];
        expect([data[pw] & 3, f32[pw + 1 + Piecewise.MIN], f32[pw + 1 + Piecewise.MAX], f32[pw + 1 + Piecewise.END]])
            .toEqual([ScalarTier.PIECEWISE, 0, 1, 10]);

        const evaluate = jest.fn((t: number): number => t * t * 3);
        const lutPacker = new ParticleComputeCurvePacker(128, { samples: 9, optimizeLut: true, trimCurveDomain: false });
        const lutPair = lutPacker.scalar({ mode: CurveRange.Mode.Curve, evaluate });
        const lutData = lutPacker.finish();
        const lutF32 = new Float32Array(lutData.buffer, lutData.byteOffset, lutData.length);
        const lutDesc = lutData[lutPair + ScalarPair.LOW];
        expect([lutData[lutDesc] & 3, (lutData[lutDesc] >>> ScalarHeader.COUNT_SHIFT) & ScalarHeader.COUNT_MASK]).toEqual([ScalarTier.LUT, 9]);
        expect([lutF32[lutDesc + 1 + ScalarLut.SAMPLES], lutF32[lutDesc + 1 + ScalarLut.SAMPLES + 8]]).toEqual([0, 3]);
        expect(evaluate).toHaveBeenCalledTimes(9);

        const gBase = data[gDesc + ColorRangeOffset.FIRST];
        const alphaCh = data[gBase + GradientOffset.ALPHA];
        expect([data[gBase + GradientOffset.FLAGS], f32[alphaCh + GradientChannel.INV_FIRST], f32[alphaCh + GradientChannel.INV_TAIL]])
            .toEqual([0, 4, 4]);
        const rBase = data[rDesc + ColorRangeOffset.FIRST];
        expect([data[rBase + RandomGradient.COLOR_COUNT], data[rBase + RandomGradient.ALPHA_COUNT]]).toEqual([2, 3]);
        expect(Array.from(data.subarray(data[rBase + RandomGradient.COLORS], data[rBase + RandomGradient.ALPHAS]))).toEqual([255, 0xff0000]);
        expect(new Float32Array(new Uint32Array([floatWord(1.5)]).buffer)[0]).toBe(1.5);
    });

    test('encodes eight modules, falls back 0x0 tiles to 1x1, snapshots births and expires lifetime cohorts', () => {
        const compiled = compileParticleComputeModules({
            sizeOvertimeModule: { enable: true, separateAxes: true }, colorOverLifetimeModule: { enable: true },
            forceOvertimeModule: { enable: true }, velocityOvertimeModule: { enable: true },
            limitVelocityOvertimeModule: { enable: true, separateAxes: true, dampen: 0.4 },
            rotationOvertimeModule: { enable: true, separateAxes: true },
            textureAnimationModule: { enable: true, numTilesX: 0, numTilesY: 0, randomRow: true, cycleCount: 2 },
            noiseModule: { enable: true, strengthX: 3, octaves: 4 }, startSize3D: true,
        } as unknown as ParticleComputeModuleSource, { renderMode: 4 });
        expect(compiled.flags).toBe(255);
        expect(new Float32Array(compiled.data.buffer)[ComputeModuleOffset.DAMPEN]).toBeCloseTo(0.4, 6);
        expect([compiled.data[ComputeModuleOffset.TILES_X], compiled.data[ComputeModuleOffset.TILES_Y]]).toEqual([1, 1]);
        const permStart = compiled.data[ComputeModuleOffset.NOISE_PERM];
        const perm: number[] = [];
        for (const pair of compiled.data.subarray(permStart, permStart + 128)) {
            perm.push(pair & 0xff, pair >>> 8);
        }
        expect(perm).toEqual(ParticleNoise.DEFAULT_PERMUTATION);
        expect(compileParticleComputeModules().flags & ComputeModuleFlag.NOISE).toBe(0);

        const ps = new ParticleSystem();
        ps.node = new Node();
        ps.shapeModule = Object.assign(new ShapeModule(), {
            enable: true, angle: 20.123456, arc: 117.54321, shapeType: ParticleShapeType.Cone, arcMode: ParticleArcMode.Random,
        });
        const evalSpy = jest.spyOn(ps.shapeModule.arcSpeed, 'evaluate');
        const { data: first } = compileParticleComputeBirth(ps, 1, 0);
        expect([first[ComputeBirthOffset.ANGLE], first[ComputeBirthOffset.ARC]])
            .toEqual([Math.fround(toRadian(20.123456)), Math.fround(toRadian(117.54321))]);
        expect(evalSpy).not.toHaveBeenCalled();
        expect(Reflect.get(ShapeModule, '__values__')).not.toContain('angleRadians');

        const parent = new Node();
        parent.setScale(2, 3, 4);
        parent.addChild(ps.node);
        ps.scaleSpace = ParticleSpace.Local;
        ps.simulationSpace = ParticleSpace.World;
        ps.node.setPosition(3, -2, 1);
        const expectedWorld = Mat4.fromRTS(new Mat4(), ps.node.worldRotation, ps.node.worldPosition, ps.node.scale);
        const inheritedWorld = ps.node.getWorldMatrix(new Mat4());
        const { data: world } = compileParticleComputeBirth(ps, 1, 0);
        ps.simulationSpace = ParticleSpace.Local;
        ps.node.setPosition(0, 0, 0);
        const { data: local } = compileParticleComputeBirth(ps, 1, 0);
        expect(local.buffer).not.toBe(world.buffer);
        const snapshot = world.slice(ComputeBirthOffset.WORLD_MATRIX, ComputeBirthOffset.WORLD_MATRIX + 16);
        expect(snapshot).toEqual(Mat4.toArray(new Float32Array(16), expectedWorld));
        expect(snapshot).not.toEqual(Mat4.toArray(new Float32Array(16), inheritedWorld));
        expect([world[ComputeBirthOffset.WORLD_SPACE], local[ComputeBirthOffset.WORLD_SPACE]]).toEqual([1, 0]);
        for (const [duration, expected] of [[0, 0], [2, 0.125]] as const) {
            ps.duration = duration;
            (ps as unknown as { _time: number })._time = 0.25;
            expect(compileParticleComputeBirth(ps, 1, 0).data[ComputeBirthOffset.NORMALIZED_TIME]).toBe(expected);
        }

        const makeBirth = (count: number, time = 0, emitDt = 0): ParticleComputeBirthBatch => {
            const data = new Float32Array(PARTICLE_COMPUTE_BIRTH_FLOATS);
            data[ComputeBirthOffset.NORMALIZED_TIME] = time;
            data[ComputeBirthOffset.EMIT_DT] = emitDt;
            return { count, data };
        };
        const window = new ParticleLifetimeWindow();
        const life = Object.assign(new CurveRange(), { constant: 4 });
        window.advance([makeBirth(2)], compileParticleComputeModules({ startLifetime: life }).data, 0);
        life.constant = 0.25;
        const shortMods = compileParticleComputeModules({ startLifetime: life }).data;
        window.advance([makeBirth(3, 0, 0.25), makeBirth(5)], shortMods, 0.25);
        expect(window.count).toBe(10);
        window.advance([], shortMods, 0.125);
        expect(window.count).toBe(5);
        window.advance([], shortMods, 4.25);
        expect(window.count).toBe(0);

        const cubic = Object.assign(new CurveRange(), { mode: CurveRange.Mode.Curve });
        cubic.spline.assignSorted([0.75, 0.875], [
            { value: 1, interpolationMode: RealInterpolationMode.CUBIC, rightTangent: 96 }, { value: 1, leftTangent: -96 },
        ]);
        const cubicMods = compileParticleComputeModules({ startLifetime: cubic }).data;
        window.advance([makeBirth(64, 0.8125)], cubicMods, 3);
        expect(window.count).toBe(64);
        window.advance([], cubicMods, 3);
        expect(window.count).toBe(0);
    });
});

describe('ParticleComputeModel ABI', () => {
    afterEach(() => jest.restoreAllMocks());

    function buildModel (mesh: Mesh | null = null) {
        const attrs = [
            new Attribute(AttributeName.ATTR_TEX_COORD4, Format.RGBA32F, false, 0, true),
            new Attribute(AttributeName.ATTR_TEX_COORD1, Format.RGB32F, false, 0, true),
            new Attribute(AttributeName.ATTR_TEX_COORD2, Format.RGB32F, false, 0, true),
            new Attribute(AttributeName.ATTR_COLOR, Format.RGBA8, true, 0, true),
            new Attribute(AttributeName.ATTR_TEX_COORD, Format.RGB32F, false, 1),
        ];
        if (mesh) {
            attrs.push(
                new Attribute(AttributeName.ATTR_TEX_COORD3, Format.RGB32F, false, 1),
                new Attribute(AttributeName.ATTR_NORMAL, Format.RGB32F, false, 1),
                new Attribute(AttributeName.ATTR_COLOR1, Format.RGBA8, true, 1),
            );
        }
        const buffers: Array<Buffer & { updates: ArrayBuffer[]; destroy: jest.Mock }> = [];
        const device = {
            createBuffer (info: BufferInfo): Buffer {
                const updates: ArrayBuffer[] = [];
                const buf = {
                    usage: info.usage, size: info.size, stride: info.stride, flags: info.flags, updates, destroy: jest.fn(),
                    update (data: ArrayBuffer | ArrayBufferView): void {
                        const v = ArrayBuffer.isView(data)
                            ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
                            : new Uint8Array(data);
                        updates.push(v.slice().buffer);
                    },
                } as unknown as Buffer & { updates: ArrayBuffer[]; destroy: jest.Mock };
                buffers.push(buf);
                return buf;
            },
        } as unknown as Device;
        const model = new ParticleComputeModel();
        (model as unknown as { _device: Device })._device = device;
        const initSpy = jest.spyOn(model, 'initSubModel').mockImplementation(() => {});
        model.setCapacity(10);
        model.updateMaterial({} as Material);
        model.setVertexAttributes(mesh, attrs);
        return { model, buffers, submesh: initSpy.mock.calls[0][1] as RenderingSubMesh };
    }

    test('uses 20B indirect args, static mesh copy and idempotent destroy', () => {
        const normal = buildModel();
        expect(normal.buffers[0].updates).toHaveLength(0);
        expect(normal.submesh.indirectBuffer!.usage).toBe(BufferUsageBit.STORAGE | BufferUsageBit.INDIRECT | BufferUsageBit.TRANSFER_DST);
        expect([normal.submesh.indirectBuffer!.flags, normal.submesh.indirectBuffer!.size]).toEqual([BufferFlagBit.NONE, 20]);
        normal.model.clear();
        expect(Array.from(new Uint32Array(normal.buffers[3].updates[1]))).toEqual([0, 0, 0, 0, 0]);
        normal.model.doDestroy();
        normal.model.doDestroy();
        for (const buffer of normal.buffers) {
            expect(buffer.destroy).toHaveBeenCalledTimes(1);
        }

        const mesh = {
            struct: { vertexBundles: [{ view: { count: 3 } }], primitives: [{ vertexBundelIndices: [0], indexView: { count: 3, stride: 4 } }] },
            copyAttribute (_p: number, src: AttributeName, target: ArrayBuffer, stride: number, offset: number): boolean {
                if (src === AttributeName.ATTR_COLOR) return false;
                const view = new DataView(target);
                for (let i = 0; i < 3; ++i) {
                    view.setFloat32(i * stride + offset, i + 1, true);
                }
                return true;
            },
            copyIndices (_p: number, target: Uint32Array): boolean {
                target.set([0, 2, 1]);
                return true;
            },
        } as unknown as Mesh;
        const meshModel = buildModel(mesh);
        expect(Array.from(new Uint32Array(meshModel.buffers[2].updates[0]))).toEqual([0, 2, 1]);
        expect(new DataView(meshModel.buffers[1].updates[0]).getUint32(36, true)).toBe(0xFFFFFFFF);
        meshModel.model.doDestroy();
    });
});

describe('ParticleComputeSimulation budget, rotation parity and migration', () => {
    let previousRendering: unknown;
    const sims: ParticleComputeSimulation[] = [];
    const nodes: Node[] = [];

    beforeEach(() => {
        previousRendering = cclegacy.rendering;
    });

    afterEach(() => {
        cclegacy.director.emit(DirectorEvent.END_FRAME);
        while (sims.length > 0) {
            sims.pop()!.destroy();
        }
        while (nodes.length > 0) {
            nodes.pop()!.destroy();
        }
        cclegacy.rendering = previousRendering;
        jest.restoreAllMocks();
    });

    function capsDevice (storageBytes = 256 * 1024 * 1024): Device {
        const caps = Object.assign(new DeviceCaps(), {
            maxShaderStorageBlockSize: storageBytes,
            maxComputeWorkGroupCount: new Size(65535, 65535, 65535),
        });
        return { capabilities: caps } as Device;
    }

    function simFixture () {
        const resources = [
            ['FrameParams', 'StateBuffer', 'Control', 'BirthWords', 'ModuleWords', 'InstanceVertices', 'IndirectArguments'],
            ['RenderParams', 'SimulationState', 'SimulationCounters', 'InstanceVertices', 'IndirectArguments'],
            ['ResizeParams', 'OldData', 'OldControl', 'NewData', 'NewControl'],
        ];
        const layouts = resources.map(() => ({ setLayouts: [{}, {}] } as PipelineLayout));
        const shaders = new Map<string, Shader>();
        const library = {
            getProgramVariant: (_d: Device, _p: number, name: string, defines: object) => {
                const key = `${name}:${JSON.stringify(defines)}`;
                if (!shaders.has(key)) {
                    shaders.set(key, { name, stages: [new ShaderStage(ShaderStageFlagBit.COMPUTE)] } as Shader);
                }
                return { name, shader: shaders.get(key)! };
            },
            getShaderInfo: (phaseID: number, name: string): ShaderInfo => {
                const [block, ...bufs] = resources[phaseID - 10];
                return Object.assign(new ShaderInfo(name), {
                    blocks: [new UniformBlock(1, 10, block)],
                    buffers: bufs.map((b, i) => new UniformStorageBuffer(1, 9 - i, b)),
                });
            },
            getPipelineLayout: (_d: Device, phaseID: number): PipelineLayout => layouts[phaseID - 10],
        };
        let id = 1;
        const cmd = {
            begin: jest.fn(), destroy: jest.fn(), bindPipelineState: jest.fn(),
            bindDescriptorSet: jest.fn(), dispatch: jest.fn(), submitComputePass: jest.fn(), end: jest.fn(),
        };
        const gpu = {
            gfxAPI: API.WEBGPU, commandBuffer: cmd, capabilities: { ...capsDevice().capabilities, uboOffsetAlignment: 256 },
            hasFeature: (f: Feature): boolean => f === Feature.COMPUTE_SHADER || f === Feature.DRAW_INDEXED_INDIRECT,
            queue: { submit: jest.fn() }, createCommandBuffer: jest.fn(() => cmd),
            readBuffer: jest.fn().mockResolvedValue(new Uint32Array([0]).buffer),
            createBuffer: jest.fn((info: BufferInfo) => ({
                objectID: id++, size: info.size, stride: info.stride, usage: info.usage,
                update: jest.fn(), resize: jest.fn(), destroy: jest.fn(),
            })),
            createDescriptorSet: jest.fn(() => ({ bindBuffer: jest.fn(), update: jest.fn(), destroy: jest.fn() })),
            createPipelineState: jest.fn((info: PipelineStateInfo) => ({
                objectID: id++, shader: info.shader, pipelineLayout: info.pipelineLayout, destroy: jest.fn(),
            })),
        } as unknown as Device;
        cclegacy.rendering = {
            enableEffectImport: true, INVALID_ID: -1,
            getPassID: (pass: string): number => ['particle-compute-simulation', 'particle-compute-render', 'particle-compute-resize'].indexOf(pass),
            getPhaseID: (passID: number): number => (passID < 0 ? -1 : passID + 10),
            getComputeProgram: (dev: Device, phase: number, name: string, defines: MacroRecord) => (
                getWebComputeProgram(library, dev, phase, name, defines)
            ),
        };
        return { gpu, cmd };
    }

    test('validates million-particle budgets, storage limits, and 2D dispatch spill', () => {
        expect(ParticleComputeSimulation.validateBudget(capsDevice(), 1_000_000).stateBytes).toBe(144_000_000);
        expect(() => ParticleComputeSimulation.validateBudget(capsDevice(128 * 1024 * 1024), 1_000_000)).toThrow('maxShaderStorageBlockSize');
        const lowBindings = capsDevice();
        lowBindings.capabilities.maxShaderStorageBufferBindings = 4;
        expect(() => ParticleComputeSimulation.validateBudget(lowBindings, 64)).toThrow('maxShaderStorageBufferBindings');
        const dispatch = createParticleComputeDispatch(capsDevice(), 65536);
        expect([dispatch.groupCountX, dispatch.groupCountY, dispatch.groupCountZ]).toEqual([65535, 2, 1]);
    });

    // Mirror the std140 FrameParams block in particle-compute.effect (four words per vector).
    const SIMULATION_SPACE = 4 * 4 + 2; // outputInfo.z
    const SPACE_ROTATION = 5 * 4; // spaceRotation.xyzw

    test.each([ParticleSpace.World, ParticleSpace.Local])('frame rotation matches CPU motion in module space %i', (moduleSpace) => {
        const { gpu } = simFixture();
        const parent = new Node('rotated');
        nodes.push(parent);
        const node = new Node('emitter');
        parent.addChild(node);
        parent.setRotationFromEuler(0, 0, 90);
        const ps = node.addComponent(ParticleSystem);
        const force = new ForceOvertimeModule();
        const velocity = new VelocityOvertimeModule();
        const limit = new LimitVelocityOvertimeModule();
        const modules = [force, velocity, limit];
        for (const mod of modules) {
            mod.space = moduleSpace;
            mod.enable = true;
        }
        force.x.constant = 4;
        velocity.x.constant = 1;
        velocity.y.constant = 4;
        velocity.speedModifier.constant = 1;
        limit.separateAxes = true;
        limit.limitX.constant = 1;
        limit.limitY.constant = 8;
        limit.limitZ.constant = 8;
        limit.dampen = 1;

        const { data } = compileParticleComputeModules({
            forceOvertimeModule: force, velocityOvertimeModule: velocity, limitVelocityOvertimeModule: limit,
        });
        const sim = new ParticleComputeSimulation(gpu, 1);
        sims.push(sim);
        const other = moduleSpace === ParticleSpace.Local ? ParticleSpace.World : ParticleSpace.Local;
        const birth = { count: 1, data: new Float32Array(PARTICLE_COMPUTE_BIRTH_FLOATS) };
        for (const space of [other, moduleSpace]) {
            ps.simulationSpace = space;
            sim.tick(0.5, [birth], data, 0.5, undefined, undefined, undefined, ps);
            const uploads = (sim as unknown as { _parameters: { update: jest.Mock } })._parameters.update.mock.calls;
            const words = uploads[uploads.length - 1][0] as Uint32Array;
            expect(words[SIMULATION_SPACE]).toBe(space);
            const rotation = Quat.fromArray(new Quat(), new Float32Array(words.buffer, words.byteOffset, words.length), SPACE_ROTATION);
            const p = Object.assign(new Particle(ps), { startLifetime: 1, remainingLifetime: 1 });
            const matrix = ps.getParticleWorldMatrix(new Mat4());
            for (const mod of modules) {
                mod.update(space, matrix);
                mod.animate(p, 0.5);
            }
            const vec = Vec3.transformQuat(new Vec3(), new Vec3(1, 4, 0), rotation);
            expect(vec.x).toBeCloseTo(p.ultimateVelocity.x, 5);
            expect(vec.y).toBeCloseTo(p.ultimateVelocity.y, 5);
            expect(vec.z).toBeCloseTo(p.ultimateVelocity.z, 5);
        }
    });

    test('submits grown destination before source destruction and batches follow-up steps', () => {
        const { gpu, cmd } = simFixture();
        const modules = compileParticleComputeModules().data;
        const tick = (sim: ParticleComputeSimulation, count: number): void => {
            sim.tick(0, [{ count, data: new Float32Array(PARTICLE_COMPUTE_BIRTH_FLOATS) }], modules, 0);
        };
        const old = new ParticleComputeSimulation(gpu, 64);
        const other = new ParticleComputeSimulation(gpu, 512);
        sims.push(old, other);
        tick(old, 4);

        const batches: string[][] = [];
        let kernel = '';
        let commands: string[] = [];
        cmd.bindPipelineState.mockImplementation((pso: { shader: { name: string } }) => {
            kernel = pso.shader.name.split('|')[1];
        });
        cmd.dispatch.mockImplementation((info: { groupCountX: number }) => {
            commands.push(`${kernel}:${info.groupCountX}`);
        });
        cmd.submitComputePass.mockClear();
        cmd.submitComputePass.mockImplementation(() => {
            batches.push(commands);
            commands = [];
        });

        const inputs = [old.stateBuffer, old.counterBuffer];
        cclegacy.director.emit(DirectorEvent.BEGIN_FRAME);
        tick(other, 1);
        const next = old.grow(256);
        sims.push(next);
        const retire = jest.fn(() => old.destroy());
        afterParticleComputeSubmit(gpu, next.stateBuffer, retire);
        old.destroy();
        expect(batches).toEqual([['simulation-initialize:4', 'resize-simulation:4']]);
        expect(retire).toHaveBeenCalledTimes(1);
        for (const input of inputs) {
            expect((input.destroy as jest.Mock).mock.invocationCallOrder[0])
                .toBeGreaterThan(cmd.submitComputePass.mock.invocationCallOrder[0]);
        }
        tick(next, 130);
        cclegacy.director.emit(DirectorEvent.BEFORE_RENDER);
        expect(next.activeBound).toBe(134);
        expect(batches).toEqual([['simulation-initialize:4', 'resize-simulation:4'], ['simulation-step:8', 'simulation-step:4']]);
    });
});
