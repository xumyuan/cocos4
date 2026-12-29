// Locks shared TS offset/flag/enum tables and ParticleState struct against GLSL particle-compute shaders.
// Prevents silent CPU/GPU ABI drift when editing packers or shader layouts.

import fs from 'fs';
import path from 'path';
import GradientRange from '../../cocos/particle/animator/gradient-range';
import { ParticleArcMode, ParticleEmitLocation, ParticleModuleRandSeed, ParticleRenderMode, ParticleShapeType } from '../../cocos/particle/enum';
import { ComputeBirthBatchOffset, ComputeBirthOffset, PARTICLE_COMPUTE_BIRTH_FLOATS } from '../../cocos/particle/compute/particle-compute-birth';
import {
    ColorRangeOffset, GradientChannel, GradientOffset, Piecewise, RandomGradient,
    ScalarHeader, ScalarLut, ScalarPair, ScalarTier, ScalarWrap,
} from '../../cocos/particle/compute/particle-compute-curve-layout';
import { PARTICLE_COMPUTE_MODULE_HEADER_WORDS } from '../../cocos/particle/compute/particle-compute-curves';
import { ComputeDrawOffset, ComputeStateFlag, ComputeStateOffset } from '../../cocos/particle/compute/particle-compute-effect';
import { ComputeModuleFlag, ComputeModuleOffset } from '../../cocos/particle/compute/particle-compute-modules';
import { ComputeRenderVertexOffset } from '../../cocos/particle/models/particle-compute-model';
import { ComputeSimControlOffset } from '../../cocos/particle/compute/particle-compute-simulation';

const chunksDir = path.resolve(__dirname, '../../editor/assets/chunks/particle-compute');

function stripGlslComments (source: string): string {
    return source.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\r\n]*/g, '').replace(/\r\n/g, '\n');
}

function evaluateUintTerm (token: string, constants: ReadonlyMap<string, number>, name: string): number {
    const trimmed = token.trim();
    if (/^(?:\d+|0x[\da-f]+)u?$/i.test(trimmed)) return Number(trimmed.replace(/u$/i, ''));
    const existing = constants.get(trimmed);
    if (existing !== undefined) return existing;
    throw new Error(`Unable to resolve term "${trimmed}" in GLSL constant ${name}`);
}

function parseGlslUintConstants (source: string): Map<string, number> {
    const cleaned = stripGlslComments(source);
    const constants = new Map<string, number>();
    const pattern = /^\s*const\s+uint\s+([A-Za-z_]\w*)\s*=\s*([^;]+);/gm;
    let match = pattern.exec(cleaned);
    while (match !== null) {
        const [, name, rawExpr] = match;
        const expr = rawExpr.trim();
        const binary = /^([A-Za-z0-9_]+)\s*(<<|\+|-)\s*([A-Za-z0-9_]+)$/.exec(expr);
        let value: number;
        if (binary !== null) {
            const left = evaluateUintTerm(binary[1], constants, name);
            const right = evaluateUintTerm(binary[3], constants, name);
            value = binary[2] === '<<' ? left << right : binary[2] === '+' ? left + right : left - right;
        } else {
            value = evaluateUintTerm(expr, constants, name);
        }
        if (constants.has(name)) {
            throw new Error(`Duplicate GLSL constant ${name}`);
        }
        constants.set(name, value >>> 0);
        match = pattern.exec(cleaned);
    }
    return constants;
}

test('every shared GLSL word, flag, enum and ParticleState field count matches CPU definitions', () => {
    const expected: Record<string, number> = {
        PARTICLE_MODULE_HEADER_WORDS: PARTICLE_COMPUTE_MODULE_HEADER_WORDS,
        PARTICLE_BIRTH_WORDS: PARTICLE_COMPUTE_BIRTH_FLOATS,
    };
    const tables = [
        ['MODULE', ComputeModuleOffset], ['MODULE_FLAG', ComputeModuleFlag], ['BIRTH', ComputeBirthOffset],
        ['BIRTH_BATCH', ComputeBirthBatchOffset], ['SIM_CTRL', ComputeSimControlOffset], ['SCALAR', ScalarPair],
        ['SCALAR_WRAP', ScalarWrap], ['SCALAR_HEADER', ScalarHeader], ['SCALAR_TIER', ScalarTier],
        ['SCALAR_LUT', ScalarLut], ['PIECEWISE', Piecewise], ['COLOR', ColorRangeOffset],
        ['GRADIENT', GradientOffset], ['GRADIENT_CHANNEL', GradientChannel], ['RANDOM_GRADIENT', RandomGradient],
        ['DRAW', ComputeDrawOffset], ['STATE', ComputeStateOffset], ['STATE_FLAG', ComputeStateFlag],
        ['RENDER_VERTEX', ComputeRenderVertexOffset], ['RENDER_MODE', ParticleRenderMode], ['SHAPE', ParticleShapeType],
        ['EMIT_FROM', ParticleEmitLocation], ['ARC_MODE', ParticleArcMode], ['COLOR_MODE', GradientRange.Mode],
    ] as const;

    for (const [prefix, table] of tables) {
        for (const [key, value] of Object.entries(table)) {
            if (typeof value !== 'number') {
                continue;
            }
            const name = key.replace('Strecthed', 'Stretched').replace(/([a-z])([A-Z])/g, '$1_$2').toUpperCase();
            expected[`PARTICLE_${prefix}_${name}`] = value;
        }
    }

    const cleaned = stripGlslComments(fs.readFileSync(path.join(chunksDir, 'layout.chunk'), 'utf8'));
    const structMatch = /struct\s+ParticleState\s*\{([\s\S]*?)\};/m.exec(cleaned);
    expect(structMatch).not.toBeNull();
    const stateFields = structMatch![1].match(/\b(?:vec4|uvec4)\s+\w+\s*;/g) ?? [];
    expect(stateFields).toHaveLength(ComputeStateOffset.WORDS / 4);

    const stripped = cleaned
        .replace(/struct\s+ParticleState\s*\{[\s\S]*?\};/m, '')
        .replace(/^\s*const\s+uint\s+\w+\s*=\s*[^;]+;\s*$/gm, '')
        .trim();
    expect(stripped).toBe('');
    expect(Object.fromEntries(parseGlslUintConstants(cleaned))).toEqual(expected);
});

test('module random seed offsets match their CPU definitions', () => {
    const expected: Record<string, number> = {};
    for (const [key, value] of Object.entries(ParticleModuleRandSeed)) {
        if (key.startsWith('FORCE_FIELD') || typeof value !== 'number') {
            continue;
        }
        expected[`PARTICLE_${key}_RANDOM_SEED_OFFSET`] = value;
    }
    const source = fs.readFileSync(path.join(chunksDir, 'modules.chunk'), 'utf8');
    const seeds = Array.from(parseGlslUintConstants(source)).filter(([name]) => name.endsWith('_RANDOM_SEED_OFFSET'));
    expect(Object.fromEntries(seeds)).toEqual(expected);
});

test('ccCurveAxes can address each Y and Z slot relative to X', () => {
    for (const group of ['START_SIZE', 'START_ROTATION', 'SIZE', 'FORCE', 'VELOCITY', 'LIMIT', 'ROTATION'] as const) {
        const x = ComputeModuleOffset[`${group}_X`];
        expect([ComputeModuleOffset[`${group}_Y`], ComputeModuleOffset[`${group}_Z`]]).toEqual([x + 1, x + 2]);
    }
});
