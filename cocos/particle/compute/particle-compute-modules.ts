/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import { floatWord } from './particle-compute-curve-layout';
import { ParticleRenderMode } from '../enum';
import type { ParticleSystem } from '../particle-system';
import {
    ComputeScalar, ParticleComputeCurvePackOptions,
    PARTICLE_COMPUTE_MODULE_HEADER_WORDS, ParticleComputeCurvePacker,
} from './particle-compute-curves';

export { ParticleComputeCurvePacker } from './particle-compute-curves';

/** Word offsets in the module header. Curve slots contain word offsets into this buffer. */
export const ComputeModuleOffset = {
    FLAGS: 0,
    RENDER_MODE: 1,
    SIZE_AXES: 2,
    LIMIT_AXES: 3,
    ROTATION_AXES: 4,
    DAMPEN: 5,
    TILES_X: 6,
    TILES_Y: 7,
    ANIMATION: 8,
    RANDOM_ROW: 9,
    ROW: 10,
    CYCLES: 11,
    START_SIZE_3D: 12,
    START_ROTATION_3D: 13,
    GRAVITY: 14,
    START_COLOR: 15,
    SIZE: 16,
    SIZE_X: 17,
    SIZE_Y: 18,
    SIZE_Z: 19,
    COLOR: 20,
    FORCE_X: 21,
    FORCE_Y: 22,
    FORCE_Z: 23,
    VELOCITY_X: 24,
    VELOCITY_Y: 25,
    VELOCITY_Z: 26,
    SPEED: 27,
    LIMIT: 28,
    LIMIT_X: 29,
    LIMIT_Y: 30,
    LIMIT_Z: 31,
    ROTATION_X: 32,
    ROTATION_Y: 33,
    ROTATION_Z: 34,
    START_FRAME: 35,
    FRAME: 36,
    START_SIZE_X: 37,
    START_SIZE_Y: 38,
    START_SIZE_Z: 39,
    START_ROTATION_X: 40,
    START_ROTATION_Y: 41,
    START_ROTATION_Z: 42,
    START_SPEED: 43,
    START_LIFE: 44,
    NOISE_STRENGTH: 45,
    NOISE_SPEED: 48,
    NOISE_FREQUENCY: 51,
    NOISE_OCTAVES: 52,
    NOISE_MULTIPLIER: 53,
    NOISE_SCALE: 54,
    NOISE_PERM: 56,
} as const;

export const ComputeModuleFlag = {
    SIZE: 1 << 0,
    COLOR: 1 << 1,
    FORCE: 1 << 2,
    VELOCITY: 1 << 3,
    LIMIT: 1 << 4,
    ROTATION: 1 << 5,
    TEXTURE: 1 << 6,
    NOISE: 1 << 7,
} as const;

const NOISE_PERMUTATION = [
    151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225, 140, 36, 103, 30, 69, 142, 8, 99, 37, 240,
    21, 10, 23, 190, 6, 148, 247, 120, 234, 75, 0, 26, 197, 62, 94, 252, 219, 203, 117, 35, 11, 32, 57, 177, 33, 88,
    237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175, 74, 165, 71, 134, 139, 48, 27, 166, 77, 146, 158, 231, 83,
    111, 229, 122, 60, 211, 133, 230, 220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54, 65, 25, 63, 161, 1, 216, 80,
    73, 209, 76, 132, 187, 208, 89, 18, 169, 200, 196, 135, 130, 116, 188, 159, 86, 164, 100, 109, 198, 173, 186, 3, 64,
    52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212, 207, 206, 59, 227, 47, 16, 58, 17, 182,
    189, 28, 42, 223, 183, 170, 213, 119, 248, 152, 2, 44, 154, 163, 70, 221, 153, 101, 155, 167, 43, 172, 9, 129, 22,
    39, 253, 19, 98, 108, 110, 79, 113, 224, 232, 178, 185, 112, 104, 218, 246, 97, 228, 251, 34, 242, 193, 238, 210,
    144, 12, 191, 179, 162, 241, 81, 51, 145, 235, 249, 14, 239, 107, 49, 192, 214, 31, 181, 199, 106, 157, 184, 84,
    204, 176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93, 222, 114, 67, 29, 24, 72, 243, 141, 128, 195, 78,
    66, 215, 61, 156, 180,
];

const NOISE_PERMUTATION_PAIRS = Array.from(
    { length: NOISE_PERMUTATION.length / 2 },
    (_, i) => NOISE_PERMUTATION[i * 2] | (NOISE_PERMUTATION[i * 2 + 1] << 8),
);

export type ParticleComputeModuleSource = Partial<Pick<ParticleSystem,
'gravityModifier' | 'startColor' | 'startSize3D' | 'startSizeX' | 'startSizeY' | 'startSizeZ'
| 'startRotation3D' | 'startRotationX' | 'startRotationY' | 'startRotationZ' | 'startSpeed' | 'startLifetime'
| 'sizeOvertimeModule' | 'colorOverLifetimeModule' | 'forceOvertimeModule' | 'velocityOvertimeModule'
| 'limitVelocityOvertimeModule' | 'rotationOvertimeModule' | 'textureAnimationModule' | 'noiseModule'>>;

export interface ParticleComputeModuleOptions extends ParticleComputeCurvePackOptions {
    readonly renderMode?: number;
}

export interface CompiledParticleComputeModules {
    readonly data: Uint32Array;
    readonly flags: number;
    readonly samples: number;
}

function enabledModule<T extends { enable: boolean }> (module: T | null | undefined): T | undefined {
    return module?.enable ? module : undefined;
}

/**
 * @engineInternal
 * Compile module parameters/curves when assets change; no particle state is simulated on CPU.
 */
export function compileParticleComputeModules (
    source: ParticleComputeModuleSource = {},
    options: ParticleComputeModuleOptions = {},
): CompiledParticleComputeModules {
    const packer = new ParticleComputeCurvePacker(PARTICLE_COMPUTE_MODULE_HEADER_WORDS, options);
    const moduleData = packer.values;
    const offsets = ComputeModuleOffset;

    const scalar = (offset: number, curve: ComputeScalar | null | undefined, fallback = 0): void => {
        moduleData[offset] = packer.scalar(curve, fallback);
    };

    const size = enabledModule(source.sizeOvertimeModule);
    const color = enabledModule(source.colorOverLifetimeModule);
    const force = enabledModule(source.forceOvertimeModule);
    const velocity = enabledModule(source.velocityOvertimeModule);
    const limit = enabledModule(source.limitVelocityOvertimeModule);
    const rotation = enabledModule(source.rotationOvertimeModule);
    const texture = enabledModule(source.textureAnimationModule);
    const noise = enabledModule(source.noiseModule);

    let flags = 0;
    if (size) {
        flags |= ComputeModuleFlag.SIZE;
    }
    if (color) {
        flags |= ComputeModuleFlag.COLOR;
    }
    if (force) {
        flags |= ComputeModuleFlag.FORCE;
    }
    if (velocity) {
        flags |= ComputeModuleFlag.VELOCITY;
    }
    if (limit) {
        flags |= ComputeModuleFlag.LIMIT;
    }
    if (rotation) {
        flags |= ComputeModuleFlag.ROTATION;
    }
    if (texture) {
        flags |= ComputeModuleFlag.TEXTURE;
    }
    if (noise) {
        flags |= ComputeModuleFlag.NOISE;
    }

    if (texture && (!Number.isInteger(texture.numTilesX) || texture.numTilesX < 0
        || !Number.isInteger(texture.numTilesY) || texture.numTilesY < 0)) {
        throw new RangeError('Enabled texture animation requires non-negative integer tile counts');
    }

    moduleData[offsets.FLAGS] = flags;
    moduleData[offsets.RENDER_MODE] = options.renderMode ?? ParticleRenderMode.Billboard;
    moduleData[offsets.SIZE_AXES] = size?.separateAxes ? 1 : 0;
    moduleData[offsets.LIMIT_AXES] = limit?.separateAxes ? 1 : 0;
    moduleData[offsets.ROTATION_AXES] = rotation?.separateAxes ? 1 : 0;
    moduleData[offsets.DAMPEN] = floatWord(limit?.dampen ?? 0);
    moduleData[offsets.TILES_X] = Math.max(1, texture?.numTilesX ?? 1);
    moduleData[offsets.TILES_Y] = Math.max(1, texture?.numTilesY ?? 1);
    moduleData[offsets.ANIMATION] = texture?.animation ?? 0;
    moduleData[offsets.RANDOM_ROW] = texture?.randomRow ? 1 : 0;
    moduleData[offsets.ROW] = floatWord(texture?.rowIndex ?? 0);
    moduleData[offsets.CYCLES] = floatWord(texture?.cycleCount ?? 1);
    moduleData[offsets.START_SIZE_3D] = source.startSize3D ? 1 : 0;
    moduleData[offsets.START_ROTATION_3D] = source.startRotation3D ? 1 : 0;

    scalar(offsets.GRAVITY, source.gravityModifier, 1);
    moduleData[offsets.START_COLOR] = packer.color(source.startColor);
    scalar(offsets.SIZE, size?.separateAxes ? undefined : size?.size, 1);
    scalar(offsets.SIZE_X, size?.separateAxes ? size.x : undefined, 1);
    scalar(offsets.SIZE_Y, size?.separateAxes ? size.y : undefined, 1);
    scalar(offsets.SIZE_Z, size?.separateAxes ? size.z : undefined, 1);
    moduleData[offsets.COLOR] = packer.color(color?.color);
    scalar(offsets.FORCE_X, force?.x);
    scalar(offsets.FORCE_Y, force?.y);
    scalar(offsets.FORCE_Z, force?.z);
    scalar(offsets.VELOCITY_X, velocity?.x);
    scalar(offsets.VELOCITY_Y, velocity?.y);
    scalar(offsets.VELOCITY_Z, velocity?.z);
    scalar(offsets.SPEED, velocity?.speedModifier, 1);
    scalar(offsets.LIMIT, limit?.separateAxes ? undefined : limit?.limit);
    scalar(offsets.LIMIT_X, limit?.separateAxes ? limit.limitX : undefined);
    scalar(offsets.LIMIT_Y, limit?.separateAxes ? limit.limitY : undefined);
    scalar(offsets.LIMIT_Z, limit?.separateAxes ? limit.limitZ : undefined);
    scalar(offsets.ROTATION_X, rotation?.separateAxes ? rotation.x : undefined);
    scalar(offsets.ROTATION_Y, rotation?.separateAxes ? rotation.y : undefined);
    scalar(offsets.ROTATION_Z, rotation?.z);
    scalar(offsets.START_FRAME, texture?.startFrame);
    scalar(offsets.FRAME, texture?.frameOverTime);
    scalar(offsets.START_SIZE_X, source.startSizeX, 1);
    scalar(offsets.START_SIZE_Y, source.startSize3D ? source.startSizeY : undefined, 1);
    scalar(offsets.START_SIZE_Z, source.startSize3D ? source.startSizeZ : undefined, 1);
    scalar(offsets.START_ROTATION_X, source.startRotation3D ? source.startRotationX : undefined);
    scalar(offsets.START_ROTATION_Y, source.startRotation3D ? source.startRotationY : undefined);
    scalar(offsets.START_ROTATION_Z, source.startRotationZ);
    scalar(offsets.START_SPEED, source.startSpeed, 1);
    scalar(offsets.START_LIFE, source.startLifetime, 1);

    moduleData[offsets.NOISE_STRENGTH] = floatWord(noise?.strengthX ?? 0);
    moduleData[offsets.NOISE_STRENGTH + 1] = floatWord(noise?.strengthY ?? 0);
    moduleData[offsets.NOISE_STRENGTH + 2] = floatWord(noise?.strengthZ ?? 0);
    moduleData[offsets.NOISE_SPEED] = floatWord(noise?.noiseSpeedX ?? 0);
    moduleData[offsets.NOISE_SPEED + 1] = floatWord(noise?.noiseSpeedY ?? 0);
    moduleData[offsets.NOISE_SPEED + 2] = floatWord(noise?.noiseSpeedZ ?? 0);
    moduleData[offsets.NOISE_FREQUENCY] = floatWord(noise?.noiseFrequency ?? 1);
    moduleData[offsets.NOISE_OCTAVES] = 1;
    moduleData[offsets.NOISE_MULTIPLIER] = floatWord(noise?.octaveMultiplier ?? 0.5);
    moduleData[offsets.NOISE_SCALE] = floatWord(noise?.octaveScale ?? 2);

    if (noise) {
        const octaves = noise.octaves ?? 1;
        if (!Number.isInteger(octaves) || octaves < 1 || octaves > 4) {
            throw new RangeError('Noise octaves must be in [1, 4]');
        }

        moduleData[offsets.NOISE_OCTAVES] = octaves;
        moduleData[offsets.NOISE_PERM] = packer.append(NOISE_PERMUTATION_PAIRS);
    }

    if (moduleData.some((value) => !Number.isInteger(value) || value < 0 || value > 0xffffffff)) {
        throw new RangeError('Particle module parameters must be finite');
    }

    return { data: packer.finish(), flags, samples: packer.samples };
}
