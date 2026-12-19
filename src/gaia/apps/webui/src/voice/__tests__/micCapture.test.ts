// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

import { afterEach, expect, it, vi } from 'vitest';
import { MicCapture } from '../audio';

afterEach(() => vi.unstubAllGlobals());

it.each(['close', 'worklet failure'])('releases the microphone after a late grant on %s', async (reason) => {
    const stop = vi.fn();
    let grant!: (stream: unknown) => void;
    const permission = new Promise((resolve) => { grant = resolve; });
    vi.stubGlobal('navigator', { mediaDevices: { getUserMedia: () => permission } });
    const ctx = {
        createAnalyser: () => ({}),
        audioWorklet: { addModule: async () => {
            if (reason === 'worklet failure') throw new Error('worklet unavailable');
        } },
        createMediaStreamSource: vi.fn(),
    };
    const mic = new MicCapture(ctx as unknown as AudioContext, vi.fn());
    const starting = mic.start('');
    if (reason === 'close') mic.stop();
    else await expect(starting).rejects.toThrow('worklet unavailable');
    grant({ getTracks: () => [{ stop }] });
    if (reason === 'close') await starting;
    await Promise.resolve();
    expect(stop).toHaveBeenCalledOnce();
    expect(ctx.createMediaStreamSource).not.toHaveBeenCalled();
});
