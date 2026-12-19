// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

import { act, renderHook } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { useTweened } from '../setup/motion';

afterEach(() => vi.restoreAllMocks());

it('keeps the download total within range when the frame timestamp predates the update', () => {
    const clock = vi.spyOn(performance, 'now').mockReturnValue(5000);
    let frame!: FrameRequestCallback;
    const request = vi.spyOn(window, 'requestAnimationFrame').mockImplementation((callback) => {
        frame = callback;
        return 1;
    });
    const { result, rerender } = renderHook((size) => useTweened(size, 150), { initialProps: 300 });
    rerender(307);
    clock.mockReturnValue(5050);
    act(() => frame(2000));
    expect(result.current).toBeGreaterThanOrEqual(300);
    expect(result.current).toBeLessThanOrEqual(307);
    clock.mockReturnValue(5200);
    request.mockClear();
    act(() => frame(2150));
    expect(result.current).toBe(307);
    expect(request).not.toHaveBeenCalled();
});
