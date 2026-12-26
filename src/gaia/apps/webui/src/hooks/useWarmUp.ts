// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

import { useEffect, useState } from 'react';
import * as api from '../services/api';
import type { WarmUpStatus } from '../types';
import { log } from '../utils/logger';

const POLL_MS = 1_000;

export interface WarmUpProgress {
    seconds: number;
    /** What is being loaded, once the backend has resolved it. */
    model: string | null;
    device: WarmUpStatus['device'];
}

/**
 * Get the model ready for the chat being opened, and report a load under way.
 *
 * The backend loads nothing where other apps would run short of memory. Returns
 * what is loading and for how long, or null when nothing is. Never blocks sending.
 */
export function useWarmUp(): WarmUpProgress | null {
    const [progress, setProgress] = useState<WarmUpProgress | null>(null);

    useEffect(() => {
        let stopped = false;
        let timer: ReturnType<typeof setTimeout> | undefined;
        const show = (status: WarmUpStatus) => {
            if (stopped) return;
            if (status.state !== 'warming') {
                setProgress(null);
                return;
            }
            setProgress({
                seconds: Math.floor(status.elapsed_seconds ?? 0),
                model: status.model ?? null,
                device: status.device ?? null,
            });
            timer = setTimeout(() => {
                api.getWarmUp().then(show, fail);
            }, POLL_MS);
        };
        const fail = (err: unknown) => {
            if (stopped) return;
            log.system.warn('Warm-up status unavailable', err);
            setProgress(null);
        };
        api.requestWarmUp().then(show, fail);
        return () => {
            stopped = true;
            if (timer) clearTimeout(timer);
        };
    }, []);

    return progress;
}
