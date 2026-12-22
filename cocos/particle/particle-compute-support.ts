/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

import type { Device } from '../gfx';
import { supportsComputeIndirectCounter } from '../gfx/compute-utils';

export const PARTICLE_COMPUTE_WORKGROUP_SIZE = 64;
export const PARTICLE_COMPUTE_STORAGE_BINDINGS = 6;

export function supportsParticleCompute (device: Device | null | undefined): boolean {
    return !!device && supportsComputeIndirectCounter(device, PARTICLE_COMPUTE_STORAGE_BINDINGS, PARTICLE_COMPUTE_WORKGROUP_SIZE);
}
