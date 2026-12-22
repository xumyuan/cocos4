/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import { Mat4, Quat, Vec3 } from '../../core';
import { ParticleArcMode, ParticleShapeType, ParticleSpace } from '../enum';
import type { ParticleSystem } from '../particle-system';

const _worldMatrix = new Mat4();
const _rotation = new Quat();

export const PARTICLE_COMPUTE_BIRTH_FLOATS = 64;
export const MAX_BIRTH_BATCHES = 1024;

export const ComputeBirthOffset = {
    EMIT_DT: 0,
    NORMALIZED_TIME: 1,
    SHAPE_ENABLED: 2,
    SHAPE_TYPE: 3,
    EMIT_FROM: 4,
    RADIUS: 5,
    RADIUS_THICKNESS: 6,
    ANGLE: 7,
    LENGTH: 8,
    ARC: 9,
    ARC_MODE: 10,
    RANDOM_POSITION_AMOUNT: 11,
    SPHERICAL_DIRECTION_AMOUNT: 12,
    ALIGN_TO_DIRECTION: 13,
    WORLD_SPACE: 14,
    SCALE: 16,
    TIME: 19,
    POSITION: 20,
    SHAPE_ROTATION: 24,
    WORLD_MATRIX: 28,
    WORLD_MATRIX_Y: 32,
    WORLD_MATRIX_Z: 36,
    WORLD_MATRIX_W: 40,
    WORLD_ROTATION: 44,
    BOX_THICKNESS: 48,
    ARC_SPREAD: 51,
    ARC_SPEED: 52,
} as const;

export const ComputeBirthBatchOffset = {
    BEGIN: 0,
    END: 1,
    SNAPSHOT: 2,
    HEADER_WORDS: 4,
} as const;

export interface ParticleComputeBirthBatch {
    readonly count: number;
    readonly data: Float32Array;
}

/**
 * @engineInternal
 * Snapshot one emit call, rather than constructing or uploading individual particles.
 */
export function compileParticleComputeBirth (ps: ParticleSystem, count: number, emitDt: number): ParticleComputeBirthBatch {
    const data = new Float32Array(PARTICLE_COMPUTE_BIRTH_FLOATS);
    const shape = ps._shapeModule;
    const world = ps.simulationSpace === ParticleSpace.World;
    const offsets = ComputeBirthOffset;
    data[offsets.EMIT_DT] = emitDt;
    data[offsets.NORMALIZED_TIME] = ps.duration > 0 ? (ps.time % ps.duration) / ps.duration : 0;
    data[offsets.SHAPE_ENABLED] = shape?.enable ? 1 : 0;
    data[offsets.WORLD_SPACE] = world ? 1 : 0;
    data[offsets.TIME] = ps.time;

    if (shape?.enable) {
        const { shapeType, arcMode, rotation } = shape;
        data[offsets.SHAPE_TYPE] = shapeType;
        data[offsets.EMIT_FROM] = shape.emitFrom;
        data[offsets.RADIUS] = shape.radius;
        data[offsets.RADIUS_THICKNESS] = shape.radiusThickness;
        data[offsets.ANGLE] = shape.angleRadians;
        data[offsets.LENGTH] = shape.length;
        data[offsets.ARC] = shape.arcRadians;
        data[offsets.ARC_MODE] = arcMode;
        data[offsets.RANDOM_POSITION_AMOUNT] = shape.randomPositionAmount;
        data[offsets.SPHERICAL_DIRECTION_AMOUNT] = shape.sphericalDirectionAmount;
        data[offsets.ALIGN_TO_DIRECTION] = shape.alignToDirection ? 1 : 0;
        Vec3.toArray(data, shape.scale, offsets.SCALE);
        Vec3.toArray(data, shape.position, offsets.POSITION);
        Quat.toArray(data, Quat.fromEuler(_rotation, rotation.x, rotation.y, rotation.z), offsets.SHAPE_ROTATION);
        Vec3.toArray(data, shape.boxThickness, offsets.BOX_THICKNESS);

        data[offsets.ARC_SPREAD] = shape.arcSpread;
        if ((shapeType === ParticleShapeType.Circle || shapeType === ParticleShapeType.Cone) && arcMode !== ParticleArcMode.Random) {
            data[offsets.ARC_SPEED] = shape.arcSpeed.evaluate(ps.time, 1);
        }
    } else {
        Vec3.toArray(data, Vec3.ONE, offsets.SCALE);
        Quat.toArray(data, Quat.IDENTITY, offsets.SHAPE_ROTATION);
    }

    Mat4.toArray(data, world ? ps.getParticleWorldMatrix(_worldMatrix) : Mat4.IDENTITY, offsets.WORLD_MATRIX);
    Quat.toArray(data, world ? ps.node.getWorldRotation(_rotation) : Quat.IDENTITY, offsets.WORLD_ROTATION);

    return { count, data };
}
