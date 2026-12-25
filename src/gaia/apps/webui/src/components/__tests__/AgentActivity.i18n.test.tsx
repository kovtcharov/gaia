// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// The timeline in Arabic: each line written once in Arabic and bracketed once
// with the English, and English byte-identical to what it was before.

import { act, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AgentActivity, stepsSummary, thoughtLabel, toolRowText, type ActivityRow } from '../AgentActivity';
import { stripIsolates } from '../../i18n/registry';
import { readsAs } from '../../test/readsAs';
import { translator } from '../../i18n/useT';
import { useChatStore } from '../../stores/chatStore';
import type { AgentStep } from '../../types';

vi.mock('../../services/api');

const ar = translator('ar');
const plain = (text: string) => stripIsolates(text);

function tool(id: number, name: string, opts: Partial<AgentStep> = {}): ActivityRow {
    return { id, type: 'tool', label: 'Using tool', tool: name, active: false, success: true, result: 'ok', timestamp: id, ...opts };
}

afterEach(() => act(() => useChatStore.getState().setLocale('en')));

describe('Browser activity', () => {
    const page = tool(1, 'browser_snapshot', { narration: 'Reading page' });
    const region = tool(2, 'browser_type', { narration: 'Editing field: Region' });
    const queue = tool(3, 'browser_type', { narration: 'Editing field: Queue' });
    const apply = tool(4, 'browser_click', { narration: 'Clicking on page: Apply filters' });

    it('summarizes a short completed form in the order it was edited', () => {
        expect(stepsSummary([page, region, queue, apply])).toBe('Edited 2 fields · Clicked Apply filters');
        expect(stepsSummary([page, apply])).toBe('Clicked Apply filters');
        expect(toolRowText({ ...region, active: true })).toBe('Editing field: Region');
        expect(toolRowText(region)).toBe('Edited field: Region');
    });

    it('shows the observed fields in a completed group and keeps partial edits out', () => {
        const batch = tool(5, 'browser_batch', { narration: 'Editing fields: Subject, Region, Queue' });
        expect(toolRowText({ ...batch, active: true })).toBe('Editing Subject, Region, Queue');
        expect(toolRowText(batch)).toBe('Edited Subject, Region, Queue');
        // A delivered click can leave a validation error. Never infer
        // how many filters were applied from the number of edits.
        expect(stepsSummary([page, batch, apply])).toBe('Edited 3 fields · Clicked Apply filters');
        expect(stepsSummary([page, batch, { ...apply, result: 'Select a valid date.' }]))
            .toBe('Edited 3 fields · Clicked Apply filters');
        expect(stepsSummary([page, batch, { ...apply, narration: 'Clicking on page: Save draft' }]))
            .toBe('Edited 3 fields · Clicked Save draft');
        expect(stepsSummary([page, region, apply])).toBe('Edited Region · Clicked Apply filters');
        expect(stepsSummary([page, batch, { ...apply, narration: 'Clicking on page: Apply filters and publish' }]))
            .toBe('Edited 3 fields · Clicked Apply filters and publish');
        for (const change of [{ success: false }, { modelTitle: true }, { mcpServer: 'external' }, { active: true }])
            expect(stepsSummary([page, batch, { ...apply, ...change }])).not.toContain('Edited 3 fields · Clicked Apply filters');
        expect(stepsSummary([page, batch, region, apply])).not.toContain('Clicked Apply filters');
        expect(stepsSummary([page, { ...batch, success: false }, apply])).not.toContain('Clicked Apply filters');
        expect(toolRowText({ ...batch, success: false })).not.toContain('Edited');
        expect(toolRowText({ ...batch, narration: 'Running actions in the browser: private' })).not.toContain('private');
        expect(toolRowText({ ...batch, narration: 'Editing fields: Region, Region' })).not.toContain('Edited');
        expect(toolRowText({ ...batch, narration: 'Editing fields: A, B, C, D' })).not.toContain('Edited');
    });

    it('names both clicks after a short form only when their targets are known and distinct', () => {
        const batch = tool(5, 'browser_batch', { narration: 'Editing fields: Product, Country, Entry type' });
        const detail = tool(6, 'browser_click', { narration: 'Clicking on page: 536922' });
        expect(stepsSummary([page, batch, apply, page, detail])).toBe('Edited 3 fields · Clicked Apply filters, then 536922');
        for (const change of [
            { success: false }, { active: true }, { count: 2 }, { narration: apply.narration }, { mcpServer: 'external' },
            { narration: 'Clicking on page: <input>' }, { narration: 'Clicking on page: An extremely long second button label' },
        ]) expect(stepsSummary([batch, apply, { ...detail, ...change }])).not.toContain('Clicked Apply filters, then');
        expect(stepsSummary([batch, apply, detail, apply])).not.toContain('Clicked Apply filters, then');
        expect(stepsSummary([batch, apply, region, detail])).not.toContain('Clicked Apply filters, then');
    });

    it('keeps retries, repeated actions and unfinished forms out of the completed summary', () => {
        const retry = { ...region, success: false, result: 'The page changed before the action ran.' };
        expect(toolRowText(retry)).toBe(retry.result);
        const summary = stepsSummary([page, retry, region, apply]);
        expect(summary).toMatch(/fail/i);
        expect(summary).not.toContain('2 times');
        expect(stepsSummary([retry, region, queue, apply], undefined, true)).toContain('Edited field 2 times');
        for (const extra of [
            { ...region, active: true }, { ...region, skipped: true }, { ...region, count: 2 },
            { ...region, modelTitle: true }, { ...region, narration: 'Editing field' },
        ]) expect(stepsSummary([extra, apply])).not.toContain('Clicked Apply filters');
        expect(stepsSummary([apply, apply])).not.toBe('Clicked Apply filters');
    });

    it('keeps legacy references, old typed values and approval paths off the activity line', () => {
        for (const step of [
            { ...region, narration: 'Typing in the browser: private' },
            { ...page, narration: 'Reading the page in the browser: /.gaia/documents' },
            { ...apply, narration: 'Clicking in the browser: g17e3' },
        ]) expect(toolRowText(step)).not.toMatch(/private|documents|g17e3/);
    });
});

describe("GAIA's own steps", () => {
    it('names the attach step in the UI language, not by its English narration', () => {
        const step = tool(1, 'index_documents', { narration: 'Indexing documents', active: true, success: undefined, result: undefined });
        expect(toolRowText(step)).toBe('Adding documents');
        expect(plain(toolRowText(step, ar))).toBe('إضافة المستندات (Adding documents)');
    });
});

describe('folded-run summary', () => {
    const rows = [tool(1, 'index_documents'), tool(2, 'query_specific_file'), tool(3, 'query_specific_file')];

    it('stays byte-identical in English', () => {
        expect(stepsSummary(rows)).toBe('Added documents, searched 2 documents');
    });

    it('reads in Arabic with the whole English line in brackets once', () => {
        expect(plain(stepsSummary(rows, ar))).toBe('أضاف المستندات، بحث في مستندات (2) (Added documents, searched 2 documents)');
    });

    it('says how many more kinds there were', () => {
        const many = [
            tool(1, 'index_documents'), tool(2, 'query_documents'), tool(3, 'read_file'),
            tool(4, 'web_search'), { id: 5, type: 'error', label: 'x', timestamp: 5 } as ActivityRow,
        ];
        expect(stepsSummary(many)).toBe('Added documents, searched your documents, read 1 file and 2 more');
        expect(plain(stepsSummary(many, ar)))
            .toBe('أضاف المستندات، بحث في مستنداتك، قرأ ملفًا و2 أخرى (Added documents, searched your documents, read 1 file and 2 more)');
    });

    it('names plans, errors, policy blocks and pure reasoning', () => {
        expect(plain(stepsSummary([{ id: 1, type: 'plan', label: 'p', timestamp: 1 } as ActivityRow], ar)))
            .toBe('وضع خطة (Made a plan)');
        expect(plain(stepsSummary([{ id: 1, type: 'policy_alert', label: 'p', timestamp: 1 } as ActivityRow], ar)))
            .toBe('محظور بموجب السياسة (Blocked by policy)');
        expect(plain(stepsSummary([], ar))).toBe('فكّر في الأمر (Thought it through)');
    });

    it('names a skill the agent picked up', () => {
        const skill = tool(1, 'load_skill', { narration: 'Loading skill: meeting-notes' });
        expect(stepsSummary([skill])).toBe('Used meeting-notes skill');
        expect(plain(stepsSummary([skill], ar))).toBe('استخدم مهارة meeting-notes (Used meeting-notes skill)');
    });

    it('names a skill GAIA picked up for the model the same way', () => {
        const skill = tool(1, 'use_skill', { detail: 'analyze-recording', narration: 'Using skill: analyze-recording' });
        expect(stepsSummary([skill])).toBe('Used analyze-recording skill');
        expect(plain(stepsSummary([skill], ar))).toBe('استخدم مهارة analyze-recording (Used analyze-recording skill)');
    });

    it('names a skill that could not be loaded', () => {
        const failed = tool(1, 'load_skill', { narration: 'Loading skill: meeting-notes', success: false });
        expect(stepsSummary([failed])).toBe('Could not use meeting-notes skill');
        expect(plain(stepsSummary([failed], ar))).toBe('تعذّر استخدام مهارة meeting-notes (Could not use meeting-notes skill)');
    });
});

describe('skill in use row', () => {
    const skill = tool(1, 'use_skill', { detail: 'analyze-recording', narration: 'Using skill: analyze-recording' });

    it('says which skill in English', () => {
        expect(toolRowText(skill)).toBe('Using skill: analyze-recording');
    });

    it('says it in Arabic, not in the English narration', () => {
        expect(plain(toolRowText(skill, ar))).toBe('يستخدم مهارة: analyze-recording (Using skill: analyze-recording)');
    });
});

describe('thought label', () => {
    it.each([
        [true, undefined, 'جارٍ التفكير (Thinking)'],
        [false, 8_400, 'فكّر لمدة 8s (Thought for 8s)'],
        [false, 400, 'فكّر (Thought)'],
    ])('live %s, %s ms', (live, ms, label) => {
        expect(plain(thoughtLabel(live, ms, ar))).toBe(label);
    });
});

it('renders a failed skill reload in Arabic in the timeline', () => {
    act(() => useChatStore.getState().setLocale('ar'));
    const label = "Skill 'meeting-notes' was not restored after settings changed: its files could not be found. Reload it if needed.";
    const warning: AgentStep = { id: 1, type: 'status', label, success: false, timestamp: 1 };
    render(<AgentActivity steps={[warning]} isActive={false} />);
    expect(screen.getByRole('status')).toHaveTextContent('تعذّر العثور على ملفاتها');
    expect(screen.getByRole('status')).toHaveTextContent('meeting-notes');
});

describe('tool rows', () => {
    it('says a failed call failed, in one bracket', () => {
        const failed = tool(1, 'query_documents', { success: false, result: 'timeout' });
        expect(toolRowText(failed)).toBe('Querying documents failed');
        expect(plain(toolRowText(failed, ar))).toBe('تعذّر: الاستعلام في المستندات (Querying documents failed)');
    });

    it('labels a tool it has no entry for by its name', () => {
        expect(plain(toolRowText(tool(1, 'make_chart', { active: true, success: undefined, result: undefined }), ar)))
            .toBe('استخدام make chart (Using make chart)');
    });

    it('renders the folded summary in Arabic in the timeline', () => {
        act(() => useChatStore.getState().setLocale('ar'));
        render(<AgentActivity steps={[tool(1, 'index_documents'), tool(2, 'query_specific_file')]} isActive={false} />);
        expect(screen.getByText(readsAs('أضاف المستندات، بحث في مستند (Added documents, searched 1 document)'))).toBeInTheDocument();
    });
});
