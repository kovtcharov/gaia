// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
import type { AgentStep } from '../types';
import { isWorkbookValueRead } from './agentActivity.core';

// The native comparison uses signed decimals with at most eight places.
// Verify its labels and difference without rounding through a JS Number.
function units(text: string): bigint {
    const [whole, part = ''] = text.split('.');
    return BigInt(whole + part.padEnd(8, '0'));
}

function grouped(text: string): string {
    const [whole, part] = text.split('.');
    return whole.replace(/\B(?=(\d{3})+(?!\d))/g, ',') + (part ? '.' + part : '');
}

function reading(text: string) {
    const match = /^([a-z0-9][a-z0-9 _-]{0,55}\.(?:xlsx?|ods)) ([A-Z]{1,3}[1-9]\d{0,6}) = (-?\d{1,15}(?:\.\d{1,8})?)$/i.exec(text);
    if (!match) return null;
    const [, file, address, value] = match;
    return { file, name: file.slice(0, file.lastIndexOf('.')), address, amount: grouped(value), units: units(value) };
}

/** Only shorten a whole verified reply. Any extra explanation stays intact. */
export function workbookPreview(content: string, steps: AgentStep[] = []) {
    if (!content || content.length > 360 || /[\r\n]/.test(content)) return null;
    const calls = steps.filter(step => step.type === 'tool');
    if (calls.length !== 1 || !isWorkbookValueRead(calls[0])) return null;
    const [claim, evidence, ...rest] = content.split('. ');
    if (!evidence || rest.length) return null;
    const cells = evidence.split(' · ');
    if (cells.length !== 2) return null;
    const a = reading(cells[0]);
    const b = reading(cells[1]);
    if (!a || !b || a.file.toLowerCase() === b.file.toLowerCase()) return null;
    if (a.name.toLowerCase() === b.name.toLowerCase()) {
        a.name = a.file;
        b.name = b.file;
    }
    if (a.units === b.units) {
        return claim === 'Both values are equal'
            ? { rows: [a, b], difference: '0', higher: null } : null;
    }
    const higher = a.units > b.units ? a : b;
    const lower = higher === a ? b : a;
    const match = /^(.+) is higher by (\d{1,16}(?:\.\d{1,8})?)$/.exec(claim);
    if (!match || match[1] !== higher.file || units(match[2]) !== higher.units - lower.units) return null;
    return { rows: [a, b], difference: grouped(match[2]), higher };
}
