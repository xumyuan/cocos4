/* Copyright (c) 2026 Xiamen Yaji Software Co., Ltd. */

// Offsets are in 32-bit words. Keep these tables in sync with particle-compute/layout.chunk.
export const ScalarPair = { LOW: 0, HIGH: 1, WORDS: 2 } as const;
export const ScalarTier = { CONST: 0, PIECEWISE: 1, LUT: 2 } as const;
export const ScalarWrap = { NONE: 0, LOOP: 1, PING_PONG: 2 } as const;
export const ScalarHeader = { PRE_SHIFT: 2, POST_SHIFT: 4, COUNT_SHIFT: 6, COUNT_MASK: 8191 } as const;
export const Piecewise = { MIN: 0, MAX: 1, END: 2, KNOTS: 3 } as const;
export const ScalarLut = { MIN: 0, INV_RANGE: 1, SAMPLES: 2 } as const;
export const ColorRangeOffset = { MODE: 0, FIRST: 1, SECOND: 2, WORDS: 4 } as const;
export const RandomGradient = { COLORS: 0, COLOR_COUNT: 1, ALPHAS: 2, ALPHA_COUNT: 3 } as const;
export const GradientOffset = { FLAGS: 0, RGB: 1, ALPHA: 2, LUT_COUNT: 1, LUT_DATA: 2 } as const;
export const GradientChannel = { META: 0, FIRST: 1, LAST: 2, FIRST_VALUE: 3, LAST_VALUE: 4, INV_FIRST: 5, INV_TAIL: 6, KNOTS: 7 } as const;

const floatBits = new Float32Array(1);
const uintBits = new Uint32Array(floatBits.buffer);

export function floatWord (value: number): number {
    floatBits[0] = value;
    if (!Number.isFinite(floatBits[0])) {
        throw new RangeError('Particle module data must be finite f32');
    }
    return uintBits[0];
}
