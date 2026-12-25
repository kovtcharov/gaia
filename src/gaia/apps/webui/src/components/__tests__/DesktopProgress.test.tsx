// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { DesktopProgress } from '../DesktopProgress';
import { AgentActivity, stepsSummary as transcriptSummary, type ActivityRow } from '../AgentActivity';
import { consolidateSteps, desktopMenuReceipt, desktopProgress, isDocumentRead, stepsSummary, toolRowText as desktopToolText } from '../../utils/agentActivity.core';
import { toolResultUpdates } from '../../utils/toolEvents';
import type { StreamEvent } from '../../types/stream';

const reads: ActivityRow[] = Array.from({ length: 7 }, (_, id) => ({
    id, timestamp: id, type: 'tool', label: 'Tool', tool: 'pc_app', active: false,
    success: true, result: 'ok', detail: JSON.stringify({ operation: 'controls', app: 'app:chrome', offset: id * 10 }),
}));

afterEach(() => { cleanup(); vi.useRealTimers(); });

it('keeps a completed menu check free of the original running narration', () => {
    const row = {
        ...reads[0], narration: 'Running pc app: Private Insert',
        detail: 'app: Private Sales.xlsx\noperation: click\nquery: Insert',
    };
    render(<AgentActivity steps={[row]} isActive={false} />);
    const button = screen.getByText('Checked the menu').closest('button');
    expect(button).toBeTruthy();
    expect(button?.getAttribute('title')).toBeNull();
    expect(screen.queryByText(/Private Insert/)).toBeNull();
});

it('uses a public menu title beside the answer and keeps the outcome when read alone', () => {
    const row = {
        ...reads[0], autoApproved: 'full_access' as const, desktopObservation: 'expanded' as const,
        detail: 'app: Private Sales.xlsx\noperation: click\nquery: format',
        narration: 'Opening Private Sales.xlsx', modelTitle: true,
        result: 'Result with keys: action, address, confirmed, detail, menu_click, now',
    };
    const thought: ActivityRow = { id: 24, type: 'thinking', timestamp: 0, label: 'Thinking', active: false };
    const view = render(<AgentActivity steps={[thought, row]} isActive={false} answer="The menu is open." />);
    const button = screen.getByText('Spreadsheet · Format').closest('button');
    expect(button?.getAttribute('aria-expanded')).toBe('false');
    expect(button?.getAttribute('title')).toBeNull();
    expect(button?.textContent).not.toMatch(/Private|Opened the menu/);
    expect(screen.queryByText('Opened the menu')).toBeNull();
    fireEvent.click(button!);
    expect(button?.getAttribute('aria-expanded')).toBe('true');
    expect(screen.getByText('Private Sales.xlsx')).toBeTruthy();
    expect(view.container.textContent).toContain('Opened the menu');
    expect(view.container.textContent).not.toMatch(/operation: click|Result with keys/);
    fireEvent.click(screen.getByText('Details'));
    expect(screen.getByText(row.result)).toBeTruthy();
    expect(view.container.textContent).toContain('click');
    fireEvent.click(button!);
    view.rerender(<AgentActivity steps={[row]} isActive={false} answer="  " />);
    expect(screen.getByText('Opened the menu')).toBeTruthy();
    expect(desktopProgress([row], false)?.label).toBe('Opened the menu');
});

it('does not reveal a model-titled desktop request on hover while the menu is checked', () => {
    const step = {
        ...reads[0], active: true, success: undefined, modelTitle: true,
        narration: 'Opening Private Sales.xlsx',
        detail: 'app: Private Sales.xlsx\noperation: click\nquery: Insert',
    };
    const view = render(<AgentActivity steps={[step]} isActive running />);
    const button = screen.getByText('Checking the menu · Insert').closest('button');
    expect(button).toBeTruthy();
    expect(button?.getAttribute('title')).toBeNull();
    expect(view.container.textContent).not.toContain('Private');
    view.rerender(<AgentActivity steps={[step]} isActive running awaitingUser />);
    expect(view.container.textContent).not.toContain('Private');
    expect(view.container.querySelector('[title*="Private"]')).toBeNull();
});

it('keeps unknown labels private and preserves failures, permission and incomplete outcomes', () => {
    const item = (app: string, query: string) => ({
        ...reads[0], detail: JSON.stringify({ operation: 'click', app, query }),
    });
    const row = item('Private.pptx', 'Slide Show');
    expect(desktopMenuReceipt(row)).toMatchObject({ kind: 'Presentation', menu: 'Slide Show' });
    expect(desktopMenuReceipt(item('Private.odt', 'Table'))).toMatchObject({ kind: 'Document', menu: 'Table' });
    expect(desktopMenuReceipt(item('Private.xyz', 'File'))).toBeUndefined();
    expect(desktopMenuReceipt(item('Private.xlsx', 'Secret'))).toBeUndefined();
    expect(desktopMenuReceipt({ ...row, count: 2 })).toBeUndefined();
    const pending = { ...row, active: true, success: undefined };
    expect(desktopProgress([pending], true)?.urgent).toBe(true);
    expect(desktopProgress([pending], true)?.label).not.toMatch(/Private|Slide Show/);
    for (const step of [
        { ...row, success: false, result: 'Cannot verify the named menu.' },
        { ...row, desktopObservation: 'unconfirmed' as const },
        { ...row, desktopObservation: 'pending' as const },
        { ...row, skipped: true }, { ...row, timedOut: true }, { ...row, refused: true },
        { ...row, declined: true }, { ...row, autoDeclined: true },
    ]) {
        expect(desktopMenuReceipt(step)).toBeUndefined();
        expect(desktopToolText(step)).not.toContain('Private');
    }
});

it('keeps a no-op honest and moves only successful desktop metadata to Details', () => {
    const row = {
        ...reads[0], result: 'Found 1 result(s)',
        detail: 'app: Private Sales.xlsx\noperation: click\nquery: Format',
    };
    const view = render(<AgentActivity steps={[row]} isActive={false} answer="The menu is already closed." />);
    fireEvent.click(screen.getByText('Spreadsheet · Format'));
    expect(view.container.textContent).toContain('Checked the menu');
    expect(view.container.textContent).not.toMatch(/Opened the menu|Closed the menu|Found 1 result/);
    const result = 'Result with keys: action, confirmed';
    view.rerender(<AgentActivity steps={[{ ...reads[0], result }]} isActive={false} />);
    expect(screen.queryByText(result)).toBeNull();
    fireEvent.click(screen.getByText('Details'));
    expect(screen.getByText(result)).toBeTruthy();
    fireEvent.click(screen.getByText('Details'));
    view.rerender(<AgentActivity steps={[{ ...reads[0], success: false, result }]} isActive={false} />);
    expect(screen.getByText(result)).toBeTruthy();
    view.rerender(<AgentActivity steps={[{ ...reads[0], result: 'Visible data' }]} isActive={false} />);
    expect(screen.getByText('Visible data')).toBeTruthy();
});

it('only claims a document menu changed when the worker verified its state', () => {
    for (const [detail, menu] of [
        ['app: Private Sales.xlsx\noperation: click\nquery: Insert', 'Insert'],
        [JSON.stringify({ operation: 'click', app: 'Notes.txt', query: 'View' }), 'View'],
    ]) {
        const row = { ...reads[0], detail };
        expect(desktopProgress([{ ...row, active: true, success: undefined }], false)?.label)
            .toBe('Checking the menu · ' + menu);
        expect(transcriptSummary([row])).toBe('Checked the menu');
        expect(desktopProgress([row], false)?.label).toBe('Checked the menu');
        expect(transcriptSummary([{ ...row, desktopObservation: 'expanded' }])).toBe('Opened the menu');
        expect(transcriptSummary([{ ...row, desktopObservation: 'collapsed' }])).toBe('Closed the menu');
        expect(transcriptSummary([{ ...row, success: false, result: 'Cannot verify the named menu.' }]))
            .toBe('Couldn’t identify the menu');
        expect(transcriptSummary([{ ...row, desktopObservation: 'unconfirmed' }])).not.toBe('Checked the menu');
    }
    const regular = { ...reads[0], detail: 'app: app:editor\noperation: click\ncontrol: Insert [abcdef123456]' };
    expect(transcriptSummary([regular])).not.toBe('Checked the menu');
});

it('names both steps of a selection and menu request while keeping private labels out of progress', () => {
    for (const detail of [
        'app: Private Sales.xlsx\noperation: click\nquery: Data\ndisplay_read: selection',
        JSON.stringify({ operation: 'click', app: 'Private Sales.xlsx', query: 'Data', display_read: 'selection' }),
    ]) {
        const row = { ...reads[0], detail, timestamp: 123 };
        const live = { ...row, active: true, success: undefined };
        const label = 'Reading selection, then opening Data';
        expect(desktopProgress([live], false)).toEqual({ label, urgent: false, readingSince: 123 });
        expect(desktopToolText(live)).toBe(label);
        expect(desktopProgress([live], true)?.label).toBe('Waiting for your permission');
        expect(desktopProgress([{ ...live, detail: detail.replace('Data', 'Private') }], false)?.label)
            .not.toContain('Private');
        expect(transcriptSummary([row])).toBe('Checked the menu');
        expect(transcriptSummary([{ ...row, desktopObservation: 'expanded' }])).toBe('Opened the menu');
        expect(desktopProgress([{ ...row, success: false }], false)?.urgent).toBe(true);
    }
});

it('keeps setup text expandable while permission, running and completed rows describe the real action', () => {
    const text = "I'll open the file first, then apply the filter.";
    const note: ActivityRow = { type: 'commentary', timestamp: 0, id: 20, label: 'Commentary', detail: text, active: false };
    const call = { ...reads[0], detail: 'operation: filter_rows', active: true, success: undefined };
    const view = render(<AgentActivity steps={[note, call]} isActive running awaitingUser />);
    expect(screen.queryByText(text)).toBeNull();
    fireEvent.click(screen.getByText('Waiting for permission to filter rows in Calc'));
    expect(screen.getByText(text)).toBeTruthy();
    fireEvent.click(screen.getByText('Waiting for permission to filter rows in Calc'));
    view.rerender(<AgentActivity steps={[note, call]} isActive running />);
    expect(screen.getByText('Filtering rows in Calc')).toBeTruthy();
    view.rerender(<AgentActivity steps={[note, { ...call, active: false, success: true }]} isActive={false} />);
    expect(screen.getByText('Verified filtered rows in Calc')).toBeTruthy();
    expect(screen.queryByText(text)).toBeNull();
});

it('keeps meaningful notes visible and scopes setup to desktop actions', () => {
    const call = { ...reads[0], active: true, success: undefined };
    const show = (detail: string, tool = 'pc_app') => <AgentActivity steps={[
        { id: 20, type: 'commentary', label: 'Note', active: false, timestamp: 0, detail }, { ...call, tool },
    ]} isActive running awaitingUser />;
    const view = render(show('Let me inspect the window.'));
    expect(screen.queryByText('Let me inspect the window.')).toBeNull();
    for (const text of ['I found 4 rows.', 'Should I open the file?', "I'll open the Sales workbook.",
        "I'll open the file and save.", "I'll apply the filter.", "I'll check the app. It may be offline."]) {
        view.rerender(show(text));
        expect(screen.getByText(text)).toBeTruthy();
    }
    view.rerender(show('Let me inspect the window.', 'file_search'));
    expect(screen.getByText('Let me inspect the window.')).toBeTruthy();
    for (const [operation, label] of [['go_to_row', 'check rows in Calc'], ['compose_slide', 'add a slide in Impress']]) {
        const row = { ...call, detail: JSON.stringify({ operation, query: 'private.xlsx' }) };
        expect(desktopProgress([row], true)?.label).toBe('Waiting for permission to ' + label);
    }
});

it('explains why a visual lookup stopped before a drag', () => {
    const lookup = { ...reads[0], detail: 'app: LibreOffice Impress\noperation: controls\nquery: visual object red circle',
        success: false, result: 'error: Multiple matching canvas objects.' };
    expect(transcriptSummary([lookup])).toBe('Multiple matches · Nothing moved');
    expect(transcriptSummary([{ ...lookup, result: 'error: Window unavailable' }])).not.toMatch(/Multiple matches/);
});

it('summarizes confirmed font choices without echoing an option or hiding unrelated work', () => {
    const read = { ...reads[0], detail: 'app: LibreOffice Writer\noperation: controls\nquery: Font' };
    const select = { ...reads[1], detail: JSON.stringify({
        app: 'app:swriter', control: 'Font Name [abcdef123456]', operation: 'select', value: 'Private',
    }) };
    const done = 'Set the font in LibreOffice Writer';
    expect(transcriptSummary([read, select])).toBe(done);
    const single = { ...select, detail: JSON.stringify({
        app: 'LibreOffice Writer', query: 'font', operation: 'select', value: 'Private',
    }) };
    expect(transcriptSummary([single])).toBe(done);
    expect(desktopToolText(single)).toBe(done);
    expect(desktopToolText({ ...single, success: false })).not.toBe(done);
    expect(desktopToolText({ ...single, active: true })).toBe('Selecting a font in LibreOffice Writer');
    expect(transcriptSummary([{ ...single, success: false }])).not.toBe(done);
    expect(transcriptSummary([{ ...single, detail: single.detail.replace('font', 'unknown') }])).not.toBe(done);
    expect(transcriptSummary([{ ...read, detail: read.detail.replace('LibreOffice Writer', 'LibreOffice') }, select])).toBe(done);
    expect(stepsSummary([{ ...read, detail: read.detail.replace('Font', 'File') }, select])).not.toBe(done);
    expect(desktopProgress([read, { ...select, active: true }], false)?.label)
        .toBe('Selecting a font in LibreOffice Writer');
    expect(stepsSummary([read, { ...select, success: false }])).not.toBe(done);
    expect(stepsSummary([read, { ...select, count: 2 }])).not.toBe(done);
    expect(stepsSummary([reads[0], select])).not.toBe(done);
    expect(stepsSummary([read, { ...select, detail: select.detail.replace('Font Name', 'Private') }]))
        .not.toMatch(/Private|Set the font/);
});

it('summarizes a verified object drag without exposing control text', () => {
    const read = { ...reads[0], detail: 'app: LibreOffice Draw\noperation: controls\nquery: visual object green' };
    const drag = { ...reads[1], detail: 'app: app:sdraw\ncontrol: Move green ellipse [abcdef123456]\noperation: drag\nvalue: right' };
    expect(stepsSummary([read, drag])).toBe('Moved the object right');
    expect(stepsSummary([read, { ...drag, detail: drag.detail.replace('green ellipse', 'leftmost red circle') }]))
        .toBe('Moved the object right');
    expect(desktopProgress([read, { ...drag, active: true }], false)?.label).toBe('Moving the object right');
    expect(stepsSummary([read, { ...drag, success: false }])).not.toBe('Moved the object right');
    expect(stepsSummary([read, { ...drag, detail: drag.detail.replace('green ellipse', 'private notes') }]))
        .not.toMatch(/private|Moved the object/);
});

it('describes tab order without leaking filenames or assuming a move', () => {
    const inspect = { ...reads[0], detail: 'operation: controls, app: Notepad, query: tabs' };
    const move = { ...reads[1], detail: 'operation: reorder, app: app:notepad, control: private.txt' };
    expect(desktopProgress([{ ...move, active: true }], false)?.label).toBe('Arranging tabs');
    expect(stepsSummary([inspect, move])).toBe('Verified tab order');
    const result = (confirmed: boolean) => ({ ...move, ...toolResultUpdates({
        type: 'tool_result', tool: 'pc_app', success: true,
        data: { action: 'reorder', transferred: true, confirmed },
    } as StreamEvent) });
    expect(stepsSummary([inspect, result(true)])).toBe('Moved tab between windows');
    expect(desktopProgress([result(true)], false)?.label).toBe('Moved tab between windows');
    expect(result(false).desktopObservation).toBeUndefined();
    const blocked = { ...move, success: false, result: 'A tab is covered or the pointer would hit another control.' };
    expect(stepsSummary([inspect, blocked])).toBe('Tab covered · nothing moved');
    expect(stepsSummary([inspect, { ...blocked, result: 'error: Choose two tabs in the same window.' }]))
        .toBe('Tabs in different windows');
    expect(stepsSummary([inspect, { ...move, success: false }])).not.toBe('Verified tab order');
});

it('shows the drawing once and preserves a failed attempt', () => {
    const inspect = { ...reads[0], detail: 'operation: controls, app: Paint, query: canvas' };
    const drag = { ...reads[1], detail: 'operation: drag, app: app:mspaint, control: private' };
    expect(desktopProgress([{ ...drag, active: true }], false)?.label).toBe('Drawing in Paint');
    expect(desktopProgress([{ ...drag, active: true, detail: 'operation: drag, app: Notepad' }], false)?.label)
        .toBe('Dragging');
    expect(stepsSummary([inspect, drag])).toBe('Drew a shape in Paint');
    const rejected = { ...drag, success: false, latencyMs: 0,
        result: 'Argument validation failed: Use the app: address from controls and the full control reference.' };
    const click = { ...reads[3], detail: 'operation: click, app: Paint, control: private' };
    expect(stepsSummary([inspect, click, rejected, inspect, drag])).toBe('Drew a shape in Paint');
    expect(stepsSummary([inspect, click, rejected, drag])).not.toBe('Drew a shape in Paint');
    expect(stepsSummary([inspect, click, { ...rejected, latencyMs: 30 }, inspect, drag]))
        .not.toBe('Drew a shape in Paint');
    expect(stepsSummary([inspect, { ...drag, success: false }])).not.toBe('Drew a shape in Paint');
});

it('keeps app context after a click without disclosing the control text', () => {
    const click = { ...reads[0], detail: JSON.stringify({
        operation: 'click', app: 'app:claude', control: 'Private notification [af1c2ed62dca]',
    }) };
    expect(desktopProgress([click], false)?.label).toBe('Clicked in Claude');
    expect(desktopProgress([{ ...click, success: false }], false)?.label).not.toBe('Clicked in Claude');
});

it('folds Paint selection and verification into one private summary', () => {
    const find = { ...reads[0], detail: 'operation: find, query: Paint' };
    const controls = { ...reads[1], detail: 'operation: controls, app: Microsoft Paint, query: private' };
    const click = { ...reads[2], detail: 'operation: click, app: app:mspaint, control: private' };
    expect(stepsSummary([find, controls, click, controls])).toBe('Clicked in Paint and checked the window');
    expect(desktopProgress([{ ...click, active: true }], false)?.label).toBe('Clicking in Paint');
});

it('describes a visual read in an unfamiliar app without exposing the question', () => {
    const row = { ...reads[0], detail: 'operation: controls, app: UnknownEditor, query: visual question private' };
    expect(stepsSummary([row])).toBe('Read the window image');
    expect(transcriptSummary([row])).toBe('Read the window image');
    expect(stepsSummary([{ ...row, success: false }])).not.toBe('Read the window image');
});

it('summarizes a single read by app without repeating the private query', () => {
    const row = { ...reads[0], detail: 'app: app:time, operation: controls, query: sensitive text' };
    expect(stepsSummary([row])).toBe('Checked Clock');
    render(<AgentActivity isActive={false} steps={[row]} />);
    expect(screen.getByText('Checked Clock')).toBeTruthy();
    expect(screen.queryByText(/sensitive text/)).toBeNull();
    expect(stepsSummary([{ ...row, success: false }])).not.toBe('Checked Clock');
    expect(stepsSummary([{ ...row, detail: row.detail.replace('app:time', 'unknown') }]))
        .toBe('Inspected controls');
});

it('distinguishes a stopped pointer from an unverified click', () => {
    const row = { ...reads[0], success: false, detail: 'app: Studio, operation: click, query: visual label Preview' };
    const moved = { ...row, result: 'error: The visual label changed or moved. Find it again.' };
    const covered = { ...row, result: 'error: Did not click: another window is in front of the control or has taken the focus.' };
    expect(transcriptSummary([moved])).toBe('Target changed or moved · No click');
    const shifted = { ...moved, detail: 'app: Blender, operation: click, query: visual icon tool palette measure',
        result: 'error: The window moved. Inspect it again.' };
    expect(transcriptSummary([shifted])).toBe('Target changed or moved · No click');
    expect(desktopProgress([shifted], false)?.label).toBe('Target changed or moved · No click');
    expect(transcriptSummary([{ ...row, result: 'error: No unique enabled tab.' }])).toBe('No clear match · No click');
    expect(transcriptSummary([{ ...row, result: 'error: Something covers that control, so a click would land elsewhere.' }]))
        .toBe('Target covered or out of focus · No click');
    expect(desktopProgress([covered], false)?.label).toBe('Target covered or out of focus · No click');
    expect(transcriptSummary([{ ...moved, desktopObservation: 'unconfirmed' }])).toBe('Click not verified');
});

it('names the color swatch and distinguishes a verified no-op from a click', () => {
    const row = { ...reads[0], windowRegion: 2,
        detail: 'app: Paint, operation: click, query: visual icon red swatch' };
    expect(transcriptSummary([row])).toBe('Clicked Red swatch in Paint · Top right');
    expect(stepsSummary([row])).toBe('Clicked Red swatch in Paint · Top right');
    const data = { action: 'controls', confirmed: true, already_selected: true, address: 'red swatch [0123456789ab]' };
    const updates = toolResultUpdates({ type: 'tool_result', tool: 'pc_app', data } as StreamEvent);
    expect(transcriptSummary([{ ...row, ...updates }])).toBe('Already set · No click needed');
    expect(transcriptSummary([{ ...row, detail: row.detail + ' private' }])).not.toContain('private');
});

it('shows the Settings search without copying private search terms into activity', () => {
    const row = { ...reads[0], detail: JSON.stringify({ operation: 'settings_search', query: 'private' }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Reading Windows Settings · Search');
    expect(transcriptSummary([row])).toBe('Checked Windows Settings · Search');
    expect(transcriptSummary([{ ...row, success: false }])).not.toContain('Checked');
});

it('reports verified number changes without echoing the field or value', () => {
    const row = { ...reads[0], detail: 'operation: set_number, query: Editor Private = 4' };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Adjusting the number');
    expect(transcriptSummary([row])).toBe('Verified the requested number');
    expect(transcriptSummary([{ ...row, success: false }])).toBe('Couldn’t verify the desktop steps');
});

it('describes a menu sequence without displaying raw user or model captions', () => {
    const row = { ...reads[0], detail: JSON.stringify({ operation: 'navigate', query: 'Blender Add > Private > Torus' }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Navigating menus in Blender');
    expect(transcriptSummary([row])).toBe('Verified the menu selection in Blender');
    const multi = { ...row, detail: 'operation: navigate, query: Blender Add Modifier > Generate > Mirror' };
    expect(transcriptSummary([multi])).toBe('Verified the menu selection in Blender');
    expect(desktopProgress([{ ...multi, active: true }], false)?.label).toBe('Navigating menus in Blender');
    expect(transcriptSummary([{ ...row, success: false }])).toBe('Couldn’t verify the desktop steps');
    expect(transcriptSummary([{ ...row, detail: row.detail.replace('Blender', 'Secret') }])).not.toContain('Secret');
});

it('shows only recognized navigation steps and keeps unverified routes out of the success label', () => {
    const row = { ...reads[0], detail: JSON.stringify({ operation: 'navigate', query: 'Slack Files > Claude Chats' }) };
    const route = 'Slack · Files → Claude · Chats';
    expect(transcriptSummary([row])).toBe('Checked ' + route);
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Reading ' + route);
    expect(transcriptSummary([{ ...row, success: false }])).toBe('Couldn’t verify the desktop steps');
    expect(transcriptSummary([{ ...row, detail: row.detail.replace('Chats', 'private') }])).not.toContain('private');
});

it('folds failed navigation and inspection retries without hiding other actions', () => {
    const route = { ...reads[0], detail: '{"operation":"navigate","query":"Claude Chats > Slack Home"}', success: false };
    const find = { ...reads[1], detail: '{"operation":"find","query":"Claude"}' };
    const inspect = { ...reads[2], detail: '{"operation":"controls","query":"Chats"}', success: false };
    const rows = [route, { ...route, id: reads[3].id }, find, inspect];
    const summary = 'Couldn’t verify the desktop steps · Claude · Chats → Slack · Home';
    expect(transcriptSummary(rows)).toBe(summary);
    expect(transcriptSummary([...rows, { ...route, success: true }])).not.toBe(summary);
    expect(transcriptSummary([...rows, { ...find, detail: '{"operation":"click"}' }])).not.toBe(summary);
    expect(transcriptSummary([...rows, { ...route, detail: route.detail.replace('Home', 'Files') }])).not.toBe(summary);
});

it('counts only successful clicks in a mixed desktop transcript', () => {
    const click = { ...reads[0], detail: 'operation: click, app: Slack, control: private' };
    const other = { ...click, detail: 'operation: click, app: Claude, control: private' };
    expect(transcriptSummary([{ ...click, success: false }, { ...other, success: false }, click, other]))
        .toContain('Clicked control ×2 (2 failed)');
});

it('shows the requested Claude mode without claiming an unnecessary click', () => {
    const row = { ...reads[0], detail: JSON.stringify({ operation: 'click', app: 'Claude', query: 'Chats' }) };
    expect(transcriptSummary([row])).toBe('Checked Chats in Claude');
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Checking Chats in Claude');
    expect(transcriptSummary([{ ...row, success: false }])).not.toBe('Checked Chats in Claude');
});

it('summarizes rejected window queries without exposing the question or repeating failures', () => {
    const attempts = ['controls', 'visual question'].map((operation, index) => ({
        ...reads[index], success: false,
        result: 'error: Argument validation failed: Use the requested window and image query once.',
        detail: JSON.stringify({ operation, app: 'Clock', query: 'private question' }),
    }));
    expect(transcriptSummary(attempts)).toBe('Screen read failed · Clock');
    expect(transcriptSummary([{ ...attempts[0], detail: 'app: private name' }])).not.toContain('private');
});

it('reveals clipped desktop details on expansion while keeping the heading visible', () => {
    vi.useFakeTimers();
    const row = { ...reads[0], latencyMs: 100, windowRegion: 3,
        detail: JSON.stringify({ operation: 'click', app: 'Clock', query: 'Timer' }) };
    render(<div className="messages-scroll"><AgentActivity isActive={false} steps={[row]} /></div>);
    const header = screen.getByText('Clicked Timer in Clock').closest('button')!;
    const pane = header.closest('.messages-scroll')!;
    pane.scrollBy = vi.fn();
    pane.getBoundingClientRect = () => new DOMRect(0, 0, 400, 300);
    header.parentElement!.getBoundingClientRect = () => new DOMRect(0, 120, 400, 500);
    vi.stubGlobal('matchMedia', () => ({ matches: true }));
    try {
        fireEvent.click(header);
        act(() => vi.advanceTimersByTime(32));
        expect(screen.getByText('Middle left')).toBeTruthy();
        expect(pane.scrollBy).toHaveBeenCalledWith({ top: 112, behavior: 'instant' });
        fireEvent.click(header);
        act(() => vi.advanceTimersByTime(32));
        expect(pane.scrollBy).toHaveBeenCalledTimes(1);
    } finally {
        vi.unstubAllGlobals();
    }
});

it('shows the requested Clock section without inventing clicks', () => {
    const row = { ...reads[0], detail: JSON.stringify({ operation: 'click', app: 'Clock', query: 'World clock' }) };
    expect(transcriptSummary([row])).toBe('Checked World clock');
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Checking World clock');
    expect(transcriptSummary([{ ...row, success: false }])).not.toBe('Checked World clock');
    expect(transcriptSummary([{ ...row, windowRegion: 3 }])).toBe('Clicked World clock');
    expect(transcriptSummary([{ ...row, windowRegion: 3, desktopObservation: 'unconfirmed' }]))
        .not.toContain('Clicked');
});

it('distinguishes a verified active tool from a new click after resume', () => {
    for (const now of ['selected', undefined]) {
        const detail = 'operation: click, app: Blender, query: visual icon tool palette scale';
        const data = { action: 'controls', confirmed: true, already_selected: true, palette_tool: 'scale', now };
        const updates = toolResultUpdates({ type: 'tool_result', tool: 'pc_app', data } as StreamEvent);
        const row = { ...reads[0], detail, ...updates };
        expect(transcriptSummary([row])).toBe('Already set · No click needed');
        expect(desktopProgress([row], false)?.label).toBe('Already set · No click needed');
    }
});

it('shows that a matching checkbox needed no click in live and saved activity', () => {
    const detail = 'operation: click, app: Editor, query: visual label Grid';
    for (const now of ['on', 'off']) {
        const data = { action: 'controls', confirmed: true, already_selected: true, now };
        const updates = toolResultUpdates({ type: 'tool_result', tool: 'pc_app', data } as StreamEvent);
        const row = { ...reads[0], detail, ...updates };
        expect(transcriptSummary([row])).toBe('Already set · No click needed');
        expect(desktopProgress([row], false)?.label).toBe('Already set · No click needed');
        expect(stepsSummary([{ ...row, success: false }])).not.toMatch(/Already set/);
    }
});

it('describes a Slack tab check without assuming it needed a click', () => {
    const row = { ...reads[0], detail: JSON.stringify({ operation: 'click', app: 'Slack', query: 'Files' }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Checking Files in Slack');
    expect(transcriptSummary([row])).toBe('Checked Files in Slack');
    const receipt = { action: 'click', confirmed: true, now: 'selected' };
    const finish = (data: object) => ({ ...row, ...toolResultUpdates({ type: 'tool_result', tool: 'pc_app', data } as StreamEvent) });
    expect(transcriptSummary([finish(receipt)])).toBe('Clicked Files in Slack');
    expect(desktopProgress([finish(receipt)], false)?.label).toBe('Clicked Files in Slack');
    expect(transcriptSummary([finish({ ...receipt, action: 'controls' })])).toBe('Checked Files in Slack');
    expect(transcriptSummary([finish({ ...receipt, already_selected: true })])).toBe('Checked Files in Slack');
    expect(transcriptSummary([finish({ ...receipt, confirmed: false })])).toBe('Checked Files in Slack');
    expect(desktopProgress([row], false)?.label).toBe('Checked Files in Slack');
    expect(transcriptSummary([{ ...row, success: false }])).not.toBe('Checked Files in Slack');
    expect(transcriptSummary([{ ...row, refused: true }])).not.toBe('Checked Files in Slack');
});

it('identifies a desktop layout read without listing windows in progress', () => {
    const row = { ...reads[0], detail: 'operation: find, query: desktop layout', result: 'private' };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Checking open windows');
    expect(transcriptSummary([row])).toBe('Checked open windows');
    expect(transcriptSummary([{ ...row, success: false }])).not.toBe('Checked open windows');
});

it.each(['visual question', 'Describe everything visible in detail.'])('shows a local screen check for %s', query => {
    const row = { ...reads[0], detail: 'operation: controls, app: Primary display, query: ' + query, result: 'private' };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Reading the primary screen locally');
    expect(transcriptSummary([row])).toBe('Checked the primary screen locally');
    expect(transcriptSummary([{ ...row, success: false }])).not.toBe('Checked the primary screen locally');
});

it.each(['visual overview', 'visual question', 'visual question Private', 'window Private | visual overview', 'window Private|Visual question Private'])('shows %s without exposing screen content or claiming a click', query => {
    const row = { ...reads[0], result: 'Private', detail: JSON.stringify({
        operation: 'controls', app: 'Paint', query,
    }) };
    expect(transcriptSummary([row])).toBe('Checked Paint');
    const { container } = render(<AgentActivity isActive={false} steps={[row]} />);
    expect(container.querySelector('.lucide-eye')).toBeTruthy();
    expect(container.textContent).not.toContain('Private');
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Reading the screen · Paint');
    expect(transcriptSummary([{ ...row, success: false }])).not.toBe('Checked Paint');
});

it.each([
    ['workbook_values', 'selected values'],
    ['workbook_formulas', 'formulas'],
])('describes a verified paired read without naming either file (%s)', (marker, measure) => {
    const args = { operation: 'controls', app: 'LibreOffice Calc', query: 'visual question', display_read: marker };
    for (const detail of [JSON.stringify(args), Object.entries(args).map(([k, v]) => k + ': ' + v).join('\n')]) {
        const row = { ...reads[0], result: 'Private expenses.xlsx', detail };
        const active = { ...row, active: true };
        expect(desktopToolText(active)).toBe('Comparing ' + measure + ' in Calc');
        expect(desktopProgress([active], false)?.label).toBe('Comparing ' + measure + ' in Calc');
        expect(desktopProgress([active], true)?.label).not.toContain('Comparing');
        expect(isDocumentRead(active)).toBe(true);
        expect(transcriptSummary([row])).toBe('Compared ' + measure + ' in Calc');
        expect(transcriptSummary([{ ...row, success: false }])).not.toContain('Compared');
        const { container, unmount } = render(<AgentActivity isActive={false} steps={[row]} />);
        expect(container.textContent).not.toContain('Private expenses');
        unmount();
    }
    for (const change of [{ app: 'Paint' }, { control: 'extra' }, { operation: 'click' }, { query: 'visual overview' }, { display_read: '' }]) {
        const row = { ...reads[0], detail: JSON.stringify({ ...args, ...change }) };
        expect(isDocumentRead(row)).toBe(false);
        expect(transcriptSummary([row])).not.toContain('Compared');
    }
});

it.each(['workbook_values', 'workbook_formulas'])('shows a request for filenames without a failure badge (%s)', (marker) => {
    const args = { operation: 'controls', app: 'LibreOffice Calc', query: 'visual question', display_read: marker };
    const result = 'error: No unique open Calc workbook matches that name.';
    for (const detail of [JSON.stringify(args), Object.entries(args).map(([k, v]) => k + ': ' + v).join('\n')]) {
        const row = { ...reads[0], success: false, detail, result };
        const { container, unmount } = render(<AgentActivity isActive={false} steps={[row]} />);
        expect(screen.getByText('Needs both filenames')).toBeInTheDocument();
        expect(container.querySelector('.flow-tool.error, .is-error')).toBeNull();
        expect(container.querySelector('.flow-tool-icon, .flow-steps-pending')).toBeTruthy();
        expect(container.textContent).not.toContain('No unique');
        expect(transcriptSummary([row])).toBe('Needs both filenames');
        expect(desktopProgress([row], false)).toMatchObject({ urgent: true, label: 'Needs both filenames' });
        expect(row.success).toBe(false);
        unmount();
        for (const change of [{ result: result + ' Other failure' }, { detail: '{}' }, { timedOut: true },
            { active: true }, { declined: true }, { refused: true }, { success: true }])
            expect(desktopToolText({ ...row, ...change })).not.toBe('Needs both filenames');
        expect(transcriptSummary([{ ...row, id: 1, result: 'Read failed' }, row])).not.toBe('Needs both filenames');
    }
});

it('keeps an unrelated failed comparison visible', () => {
    const row = { ...reads[0], success: false, result: 'error: Unreadable cell', detail: JSON.stringify({
        operation: 'controls', app: 'LibreOffice Calc', query: 'visual question', display_read: 'workbook_values',
    }) };
    const { container } = render(<AgentActivity isActive={false} steps={[row]} />);
    expect(container.querySelector('.flow-tool.error, .is-error')).toBeTruthy();
    expect(container.textContent).toContain('failed');
});

it('distinguishes a named document read from a full desktop capture', () => {
    const row = { ...reads[0], result: 'Private', detail: JSON.stringify({
        operation: 'controls', app: 'Document window', query: 'visual question',
    }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Reading the document window');
    expect(transcriptSummary([row])).toBe('Read the document window');
    expect(transcriptSummary([{ ...row, success: false }])).not.toBe('Read the document window');
    const { container } = render(<AgentActivity isActive={false} steps={[row]} />);
    expect(container.querySelector('.lucide-eye')).toBeTruthy();
    expect(container.textContent).not.toContain('Private');
});

it('uses the eye for a literal dialog question and hides its contents', () => {
    const row = { ...reads[0], detail: JSON.stringify({
        operation: 'controls', app: 'LibreOffice Impress', query: 'What dialog is open in private?',
    }) };
    const { container } = render(<AgentActivity isActive={false} steps={[row]} />);
    expect(container.querySelector('.lucide-eye')).toBeTruthy();
    expect(container.textContent).not.toContain('private');
});

it('distinguishes an unverified dialog from a failed screen read', () => {
    const row = { ...reads[0], success: false, result: "error: I couldn't verify an active dialog in this window.",
        detail: 'operation: controls, app: LibreOffice Impress, query: visual question' };
    render(<AgentActivity isActive={false} steps={[row]} />);
    expect(screen.getByText('Couldn’t verify the active dialog in LibreOffice Impress')).toBeTruthy();
    expect(screen.queryByText('Reading the screen failed')).toBeNull();
});

it('describes a failed read once and keeps the error available for inspection', () => {
    const row = { ...reads[0], success: false, result: 'Argument validation failed: private',
        detail: 'operation: controls, app: Paint, query: private' };
    const { container } = render(<AgentActivity isActive={false} steps={[row]} />);
    expect(screen.getByText('Reading Paint failed')).toBeTruthy();
    expect(container.querySelector('.flow-tool-failure')).toBeNull();
    expect(container.querySelector('.flow-tool.error')).toBeTruthy();
    expect(container.textContent).not.toContain('private');
});

it('times long visual reads without repeating status announcements or timing permission prompts', () => {
    vi.useFakeTimers();
    const row = { ...reads[0], active: true, timestamp: Date.now(), detail: 'operation: controls, app: Paint, query: visual question' };
    const progress = (waiting = false) => <DesktopProgress {...desktopProgress([row], waiting)!} open={false} toggle={vi.fn()} />;
    const { rerender } = render(progress());
    const button = screen.getByRole('button');
    expect(button.hasAttribute('data-reading')).toBe(true);
    act(() => vi.advanceTimersByTime(2999));
    expect(screen.queryByText('2s')).toBeNull();
    act(() => vi.advanceTimersByTime(1001));
    expect(screen.getByText('4s').getAttribute('aria-hidden')).toBe('true');
    expect(screen.getByRole('status').textContent).toBe('Reading the screen · Paint');
    row.timestamp = Date.now();
    rerender(progress());
    expect(screen.queryByText('4s')).toBeNull();
    act(() => vi.advanceTimersByTime(60000));
    expect(screen.getByText('1m 00s')).toBeTruthy();
    rerender(progress(true));
    expect(button.hasAttribute('data-reading')).toBe(false);
    expect(screen.queryByText('1m 00s')).toBeNull();
    expect(vi.getTimerCount()).toBe(0);
});

it('shows measured click locations without leaking unfamiliar app names or labels', () => {
    const row = { ...reads[0], windowRegion: 4, detail: JSON.stringify({
        operation: 'click', app: 'PrivateEditor', query: 'visual label Confidential',
    }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Finding the label on screen');
    expect(transcriptSummary([row])).toBe('Clicked the label · Center');
    expect(transcriptSummary([{ ...row, success: false }])).not.toContain('Clicked the label');
    expect(transcriptSummary([{ ...row, desktopObservation: 'unconfirmed' }])).not.toContain('Clicked the label');
});

it('shows where a verified icon click landed without echoing its description', () => {
    const row = { ...reads[0], windowRegion: 0, detail: JSON.stringify({
        operation: 'click', app: 'Clock', query: 'visual icon private',
    }) };
    expect(transcriptSummary([row])).toBe('Clicked in Clock · Top left');
    expect(desktopProgress([{ ...row, active: true, timestamp: 123 }], false)).toEqual({
        label: 'Checking Clock', urgent: false, readingSince: 123,
    });
    const live = { ...row, active: true, detail: 'operation: click, app: Clock, query: visual icon three line navigation menu' };
    expect(desktopProgress([live], false)?.label).toBe('Checking Clock · Navigation menu');
    const regional = { ...live, detail: JSON.stringify({
        operation: 'click', app: 'Paint', query: 'visual icon top toolbar private label',
    }) };
    expect(desktopProgress([regional], false)?.label).toBe('Checking Paint · Top toolbar');
    expect(desktopProgress([live], true)?.readingSince).toBeUndefined();
    expect(transcriptSummary([{ ...row, windowRegion: undefined }])).toBe('Checked Clock');
    expect(transcriptSummary([{ ...row, desktopObservation: 'unconfirmed' }])).not.toContain('Clicked in Clock');
});

it('names familiar palette targets while preserving click evidence and private labels', () => {
    const row = { ...reads[0], windowRegion: 3,
        detail: 'app: Blender, operation: click, query: visual icon tool palette measure' };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Checking Blender · Measure');
    expect(transcriptSummary([row])).toBe('Clicked Measure in Blender · Middle left');
    expect(stepsSummary([row])).toBe('Clicked Measure in Blender · Middle left');
    expect(transcriptSummary([{ ...row, desktopObservation: 'unconfirmed' }])).not.toContain('Clicked Measure');
    expect(transcriptSummary([{ ...row, windowRegion: undefined }])).not.toContain('Clicked Measure');
    const privateRow = { ...row, detail: row.detail + ' private' };
    expect(transcriptSummary([privateRow])).toBe('Clicked in Blender · Middle left');
    expect(desktopProgress([{ ...privateRow, active: true }], false)?.label).not.toContain('private');
});

it('keeps the measured region for screenshot clicks outside Settings', () => {
    const row = { ...reads[0], windowRegion: 3, detail: JSON.stringify({
        operation: 'click', app: 'Slack', query: 'visual label Files',
    }) };
    expect(transcriptSummary([{ ...row, windowRegion: undefined }])).toBe('Checked Slack');
    const label = 'Clicked in Slack · Middle left';
    expect(transcriptSummary([row])).toBe(label);
    expect(desktopProgress([row], false)?.label).toBe(label);
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Clicking in Slack');
    expect(transcriptSummary([{ ...row, success: false }])).not.toBe(label);
    expect(transcriptSummary([{ ...row, desktopObservation: 'unconfirmed' }])).not.toBe(label);
});

it('shows the verified region for a combined Settings lookup and click', () => {
    const row = { ...reads[0], windowRegion: 3, detail: JSON.stringify({
        operation: 'click', app: 'Settings', query: 'visual label Accessibility',
    }) };
    const label = 'Clicked in Settings · Middle left';
    expect(transcriptSummary([row])).toBe(label);
    expect(desktopProgress([row], false)?.label).toBe(label);
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Clicking in Settings');
    expect(transcriptSummary([{ ...row, windowRegion: undefined }])).toBe('Checked Settings');
    expect(transcriptSummary([{ ...row, success: false }])).not.toBe(label);
    expect(transcriptSummary([{ ...row, desktopObservation: 'unconfirmed' }])).not.toBe(label);
    expect(transcriptSummary([{ ...row, refused: true }])).not.toBe(label);
});

it('keeps the measured region after one Settings screenshot click', () => {
    const read = { ...reads[0], detail: 'operation: controls, app: Settings, query: visual label Private', windowRegion: 3 };
    const click = { ...reads[1], detail: 'operation: click, app: app:systemsettings, control: [abcdef123456]' };
    const expected = 'Clicked in Settings · Middle left';
    expect(stepsSummary([read, click])).toBe(expected);
    expect(stepsSummary([read, { ...click, success: false }])).not.toBe(expected);
    expect(stepsSummary([read, { ...click, desktopObservation: 'unconfirmed' }])).not.toBe(expected);
    expect(stepsSummary([{ ...read, windowRegion: undefined }, click])).not.toBe(expected);
});

it('names known app searches without claiming a match or echoing arbitrary queries', () => {
    const lookup = { ...reads[0], detail: 'operation: find, query: Notepad' };
    expect(desktopProgress([{ ...lookup, active: true }], false)?.label).toBe('Looking for Notepad');
    expect(transcriptSummary([lookup])).toBe('Looked for Notepad');
    const excel = { ...lookup, detail: JSON.stringify({ operation: 'find', query: 'excel' }) };
    expect(desktopProgress([{ ...excel, active: true }], false)?.label).toBe('Looking for Excel');
    expect(transcriptSummary([excel])).toBe('Looked for Excel');
    const other = { ...lookup, detail: JSON.stringify({ operation: 'find', query: 'personal project' }) };
    expect(desktopProgress([other], false)?.label).toBe('Checking installed apps');
    expect(transcriptSummary([other])).toBe('Checked apps');
});

it.each([
    ['pc_wait', 'Condition not met', 'Condition not met'],
    ['pc_batch', 'Condition not met', 'Condition not met'],
    ['pc_batch', 'Stopped after 1 of 3 steps', 'Stopped on step 2 of 3'],
    ['pc_batch', 'Steps not confirmed', 'Couldn’t verify the desktop steps'],
    ['pc_restore', 'Change not confirmed', 'Couldn’t verify the change'],
])('shows the verified connector outcome for %s once', (verb, summary, label) => {
    const tool = 'mcp_gaia-computer_' + verb;
    const updates = toolResultUpdates({ type: 'tool_result', tool, success: false, summary } as StreamEvent);
    const step: ActivityRow = { ...reads[0], ...updates, tool, narration: 'private', mcpServerLabel: 'Computer' };
    expect(stepsSummary([step])).toBe(label);
    expect(transcriptSummary([step])).toBe(label);
    expect(transcriptSummary([{ ...step, declined: true }])).not.toBe(label);
    expect(transcriptSummary([{ ...step, tool: 'mcp_other_' + verb }])).not.toBe(label);
    render(<AgentActivity isActive={false} steps={[step]} />);
    expect(screen.queryByText('failed')).toBeNull();
    expect(screen.getAllByText(label)).toHaveLength(1);
    expect(screen.queryByText(/private/)).toBeNull();
});

it('shows an unverified action once without claiming success or exposing the target', () => {
    const result = toolResultUpdates({
        type: 'tool_result', tool: 'pc_app', summary: 'private', data: { unconfirmed_change: true },
    } as StreamEvent);
    const click: ActivityRow = { ...reads[0], ...result, id: 9, detail: '{"operation":"click","control":"private"}' };
    expect(click.success).toBe(false);
    const rows = [...reads, click];
    const label = 'Click not verified';
    expect(stepsSummary([{ ...click, detail: '{"operation":"toggle"}' }])).toBe('Couldn’t verify the change');
    expect(desktopProgress(rows, false)).toEqual({ label, urgent: true });
    expect(stepsSummary(rows)).toBe(label);
    expect(transcriptSummary(rows)).toBe(label);
    const skill = { ...reads[0], tool: 'load_skill', detail: '{"name":"computer-use"}' };
    expect(transcriptSummary([skill, ...rows])).toBe(label);
    expect(desktopProgress([skill, ...rows], false)?.label).toBe(label);
    expect(desktopProgress([{ ...skill, success: false }, ...rows], false)).toBeNull();
    expect(desktopProgress([{ ...skill, detail: '{"name":"coding"}' }, ...rows], false)).toBeNull();
    expect(stepsSummary([{ ...click, desktopObservation: undefined,
        result: 'Desktop change not confirmed. Check the app before continuing.' }])).toBe(label);
    expect(stepsSummary([...rows, reads[0]])).not.toBe(label);
    expect(stepsSummary([{ ...click, declined: true }])).not.toBe(label);
    render(<AgentActivity isActive={false} steps={rows} />);
    expect(screen.getAllByText(label)).toHaveLength(1);
    expect(screen.queryByText(/private/)).toBeNull();
});

it('folds a keypad sequence without claiming that the arithmetic was verified', () => {
    const open = { ...reads[0], detail: 'operation: open, query: Calculator' };
    const read = { ...reads[1], detail: 'app: Calculator, operation: controls, query: private' };
    const click = { ...reads[2], detail: 'app: app:calculatorapp, operation: click' };
    const rows = [open, read, click, read, click];
    const summary = 'Used Calculator · 2 clicks';
    expect(stepsSummary(rows)).toBe(summary);
    expect(stepsSummary([...rows, { ...read, success: false }])).not.toBe(summary);
    expect(stepsSummary([...rows, { ...read, detail: 'app: Clock, operation: controls' }])).not.toBe(summary);
    expect(stepsSummary([...rows, { ...click, active: true }])).not.toBe(summary);
});

it('names the menu while clicking or after failure without exposing arbitrary labels', () => {
    const row = { ...reads[2], detail: 'app: Notepad, operation: click, control: View [123456abcdef]' };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Clicking the View menu in Notepad');
    const failed = { ...row, success: false };
    expect(desktopProgress([failed], false)?.label).toBe('Couldn’t click the View menu in Notepad');
    expect(desktopProgress([{ ...failed, detail: row.detail.replace('View', 'private') }], false)?.label)
        .not.toContain('private');
});

it('names only recognized Notepad menus after a confirmed action', () => {
    const open = { ...reads[0], detail: 'operation: open, query: Notepad', reusedWindow: true };
    const check = { ...reads[1], detail: 'app: Notepad, operation: controls, query: private' };
    for (const expand of [true, false]) {
        const action = { ...reads[2], detail: JSON.stringify({ app: 'app:notepad',
            operation: expand ? 'expand' : 'collapse', control: 'View [123456abcdef]' }),
            desktopObservation: expand ? 'expanded' as const : 'collapsed' as const };
        const label = (expand ? 'Opened' : 'Closed') + ' the View menu in Notepad';
        expect(stepsSummary([open, check, action])).toBe(label);
        const click = { ...action, detail: action.detail.replace(expand ? 'expand' : 'collapse', 'click') };
        expect(stepsSummary([check, click])).toBe(label);
        const running = { ...check, detail: 'operation: find, query: running' };
        expect(stepsSummary([running, check, click, check])).toBe(label);
        expect(stepsSummary([check, click, running])).not.toBe(label);
        const stale = { ...click, desktopObservation: undefined, success: false,
            result: 'The visual label changed or moved. Find it again.' };
        expect(stepsSummary([check, stale, check, click, check])).toBe(label);
        expect(stepsSummary([stale, check, click, stale])).not.toBe(label);
        expect(stepsSummary([{ ...stale, detail: stale.detail.replace('View', 'Edit') }, click])).not.toBe(label);
        expect(stepsSummary([{ ...stale, result: 'Unknown error' }, click])).not.toBe(label);
        expect(stepsSummary([check, { ...click, desktopObservation: undefined }])).not.toBe(label);
        expect(stepsSummary([check, { ...action, success: false }])).not.toBe(label);
        expect(stepsSummary([check, { ...action, desktopObservation: undefined }])).not.toBe(label);
        expect(stepsSummary([check, { ...action, detail: action.detail.replace('View', 'private') }])).not.toContain('private');
    }
});

it('reports a checked scroll position without assuming movement at a boundary', () => {
    const check = { ...reads[1], detail: 'app: Notepad, operation: controls' };
    const action = { ...reads[2], detail: JSON.stringify({ app: 'app:notepad', operation: 'scroll', value: 'down' }) };
    expect(stepsSummary([check, action])).toBe('Checked scroll position');
    expect(stepsSummary([check, { ...action, success: false }])).not.toBe('Checked scroll position');
    expect(stepsSummary([check, { ...action, desktopObservation: 'unconfirmed' }])).not.toBe('Checked scroll position');
});

it('explains a missing or ambiguous menu once', () => {
    const row = { ...reads[0], detail: 'app: Notepad, operation: controls', success: false,
        result: 'error: No unique visible menu matches that label.' };
    const { container } = render(<AgentActivity isActive={false} steps={[row]} />);
    expect(screen.getByText('Couldn’t identify the menu')).toBeInTheDocument();
    expect(container.querySelector('.flow-tool-failure')).toBeNull();
});

it.each([
    'No distinct icon at the predicted location.',
    'No unique clickable icon in the window image.',
    'The closer view did not confirm the icon. Did not click.',
    'The sidebar changed during preview. Did not click.',
])('explains when inspection ended before a click for %s', (reason) => {
    const row = { ...reads[0], success: false,
        detail: 'app: Blender, operation: click, query: visual icon left sidebar private',
        result: 'error: ' + reason };
    const { container } = render(<AgentActivity isActive={false} steps={[row]} />);
    expect(screen.getByText('Icon unverified · No click')).toBeInTheDocument();
    expect(container.textContent).not.toContain('private');
    expect(transcriptSummary([{ ...row, result: 'Click sent but effect uncertain' }]))
        .not.toContain('No click');
});

it.each([
    ['More than one window matches. Choose a single window.', 'Found multiple windows'],
    ["I found the row, but couldn't read the cell reliably. Zoom in on the table.", 'Found the row · Cell unclear'],
    ['The two cell readings disagree. Zoom in on the table.', 'Found the row · Cell unclear'],
])('summarizes a window read once for %s', (reason, label) => {
    const row = { ...reads[0], detail: 'app: Paint, operation: controls, query: visual question', success: false,
        result: 'error: ' + reason };
    const { container } = render(<AgentActivity isActive={false} steps={[row]} />);
    expect(screen.getByText(label)).toBeInTheDocument();
    expect(container.querySelector('.flow-tool-failure')).toBeNull();
    if (label === 'Found multiple windows') expect(container.querySelector('.flow-tool.error, .is-error')).toBeNull();
});

it('shows one explanation when an overview cannot identify the app', () => {
    const row = { ...reads[0], detail: 'app: Blender, operation: controls, query: visual overview', success: false,
        result: 'error: No unique exact app match. Use find and ask which app to open.' };
    const { container } = render(<AgentActivity isActive={false} steps={[row]} />);
    expect(screen.getByText('Couldn’t identify the window')).toBeInTheDocument();
    expect(container.querySelector('.flow-tool-failure')).toBeNull();
});

it('explains an ambiguous scroll target once', () => {
    const row = { ...reads[0], detail: 'app: Settings, operation: scroll', success: false,
        result: 'error: More than one visible area can scroll in that window.' };
    const { container } = render(<AgentActivity isActive={false} steps={[row]} />);
    expect(screen.getByText('Couldn’t identify one scroll area')).toBeInTheDocument();
    expect(container.querySelector('.flow-tool-failure')).toBeNull();
});

it('explains window ambiguity once without a duplicate failure badge', () => {
    const row = { ...reads[0], detail: 'app: Notepad, operation: controls, query: View', success: false,
        result: 'error: No unique visible window matches that title. Check the title or bring the document into view.' };
    const { container } = render(<AgentActivity isActive={false} steps={[row]} />);
    expect(screen.getByText('Couldn’t identify the window')).toBeInTheDocument();
    expect(container.querySelector('.flow-tool-failure')).toBeNull();
});

it('describes Calculator clicks without exposing the expression', () => {
    const row = { ...reads[0], detail: '{"operation":"calculate","value":"58*16"}' };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Clicking Calculator buttons');
    expect(desktopProgress([row], false)?.label).toBe('Checked the Calculator display');
});

it('keeps the verified fare headline after tool discovery and exposes failures', () => {
    const lookup = { ...reads[0], tool: 'search_tools' };
    const comparison = { ...reads[1],
        detail: 'app: app:managedchrome\ncontrol: Return next day arrow [6612ae8571bb]\noperation: click',
        result: 'Result with keys: action, address, compared_listings, confirmed, flight_search, note' };
    const headline = 'Compared round-trip fares';
    expect(transcriptSummary([lookup, comparison])).toBe(headline);
    expect(transcriptSummary([{ ...lookup, success: false }, comparison])).not.toBe(headline);
    expect(transcriptSummary([{ ...lookup, tool: 'write_file' }, comparison])).not.toBe(headline);
});

it('names a single completed calendar read in the transcript', () => {
    const read = { ...reads[0], detail: 'app: app:managedchrome\noperation: controls\nquery: Scroll',
        result: 'Found 5 result(s)' };
    const { rerender } = render(<AgentActivity isActive={false} steps={[read]} />);
    expect(screen.getByText('Checked the date grid')).toBeTruthy();
    expect(screen.queryByText('Inspected controls')).toBeNull();
    rerender(<AgentActivity isActive={false} steps={[{ ...read, desktopObservation: 'pending' }]} />);
    expect(screen.getByText('Prices were still loading at last check')).toBeTruthy();
    const opened = { ...read, id: 10, detail: 'operation: open\nquery: Google Flights', desktopObservation: 'search' as const };
    rerender(<AgentActivity isActive={false} steps={[opened, { ...read, desktopObservation: 'pending' }]} />);
    const pending = screen.getByText('Prices were still loading at last check').closest('button');
    expect(pending?.querySelector('.flow-steps-pending')).toBeTruthy();
    expect(pending?.querySelector('.flow-steps-done')).toBeNull();
    rerender(<AgentActivity isActive={false} steps={[
        opened, { ...read, desktopObservation: 'pending' }, { ...read, id: 8, desktopObservation: 'prices' },
    ]} />);
    expect(screen.getByText('Checked the date grid').closest('button')?.querySelector('.flow-steps-pending')).toBeNull();
    rerender(<AgentActivity isActive={false} steps={[{ ...read, success: false }]} />);
    expect(screen.queryByText('Checked the date grid')).toBeNull();
});

it('keeps short fare lookups, previews and dismissal readable across separate turns', () => {
    const lookup = (query: string) => ({ ...reads[0], result: 'Found 4 result(s)',
        detail: 'app: app:managedchrome\noperation: controls\nquery: ' + query });
    const click = (control: string) => ({ ...reads[1], result: 'Found 1 result(s)',
        detail: 'app: app:managedchrome\ncontrol: ' + control + ' [0123456789ab]\noperation: click' });
    const preview = click('$58, cheapest price, Jan 24 to Jan 28');
    expect(stepsSummary([lookup('Scroll')])).toBe('Checked the date grid');
    for (const label of ['Cheapest (loading)', 'Cheapest from 100 US dollars Learn more about ranking']) {
        const select = { ...click(label), detail: click(label).detail.replace('operation: click', 'operation: select') };
        expect(desktopProgress([{ ...select, active: true }], false)?.label).toBe('Checking flights');
        expect(stepsSummary([lookup('Cheapest'), select, lookup('Cheapest')])).toBe('Checked flights');
        expect(stepsSummary([lookup('Cheapest'), { ...select, success: false }])).not.toBe('Checked flights');
    }
    expect(stepsSummary([{ ...lookup('Scroll'), detail: 'operation: controls\nquery: Scroll',
        desktopObservation: 'pending' }])).toBe('Prices were still loading at last check');
    for (const direction of ['right', 'left', 'up', 'down']) {
        const label = 'Scroll ' + direction;
        expect(stepsSummary(consolidateSteps([lookup(label), click(label)], false))).toBe('Checked the date grid');
        expect(stepsSummary([{ ...lookup(label), desktopObservation: 'pending' }, click(label)])).toBe('Checked the date grid');
    }
    expect(desktopProgress([{ ...lookup('Jan 24'), active: true }], false)?.label).toBe('Reading the date grid');
    expect(desktopProgress([lookup('Jan 24'), { ...preview, active: true }], false)?.label).toBe('Previewing dates');
    expect(stepsSummary(consolidateSteps([lookup('Jan 24'), preview], false))).toBe('Previewed dates');
    expect(stepsSummary(consolidateSteps([lookup('$58'), preview], false))).toBe('Previewed dates');
    expect(stepsSummary([lookup('$58 unrelated')])).toBe('Inspected controls');
    expect(stepsSummary(consolidateSteps([lookup('Cancel'), click('Cancel')], false))).toBe('Closed the date grid');
    const bare = { ...click('Cancel'), active: true,
        detail: 'app: app:managedchrome\ncontrol: Cancel\noperation: click' };
    expect(desktopProgress([bare], false)?.label).toBe('Closing the date grid');
    expect(desktopProgress([{ ...click('Cancel'), active: true }], false)?.label).toBe('Clicking control');
    expect(desktopProgress([{ ...bare, detail: bare.detail.replace('managedchrome', 'notepad') }], false)?.label)
        .toBe('Clicking in Notepad');
    const reopen = [lookup('Cancel'), click('Cancel'), lookup('Date grid'), click('Close dialog'),
        lookup('Date grid'), click('Date grid')];
    expect(stepsSummary(consolidateSteps(reopen, false))).toBe('Checked the date grid');
    expect(stepsSummary([click('Close dialog')])).toBe('Clicked control');
    const dismiss = { ...click('Close dialog'), active: true };
    expect(desktopProgress([lookup('Scroll'), click('Cancel'), dismiss], false)?.label).toBe('Checking flights');
    expect(desktopProgress([lookup('Date grid'), dismiss], false)?.label).toBe('Checking flights');
    expect(desktopProgress([dismiss], false)?.label).toBe('Clicking control');
    const compared = { ...click('Departure previous day arrow'),
        result: 'Result with keys: action, address, compared_listings, confirmed, flight_search, note' };
    const afterNarration = consolidateSteps([lookup('Cancel'), click('Cancel'), compared], false).slice(1);
    expect(stepsSummary(afterNarration)).toBe('Compared round-trip fares');
    const recovered = [
        { ...click('Date grid'), success: false }, lookup('Date grid'),
        { ...click('Date grid'), desktopObservation: 'pending' as const }, click('Cancel'), compared,
        { ...click('Return next day arrow'), success: false },
        { ...lookup('flight_search'), desktopObservation: 'search' as const },
    ];
    expect(stepsSummary(recovered)).toBe('Checked flights (2 failed)');
    expect(stepsSummary(recovered.slice(0, -1))).not.toContain('Checked flights');
    expect(stepsSummary([...recovered, click('Save')])).not.toContain('Checked flights (2 failed)');
    expect(stepsSummary([...recovered.slice(0, -1), lookup('flight_search')])).not.toContain('Checked flights');
    const restore = click('Departure next day arrow');
    const comparison = [lookup('Scroll'), click('Cancel'), compared, lookup('arrow')];
    // Each comparison covers a pair, but the session can cover many trips.
    expect(stepsSummary(consolidateSteps([...comparison, compared, restore, compared], false)))
        .toBe('Compared round-trip fares');
    expect(stepsSummary(consolidateSteps([...comparison, restore], false))).toBe('Compared round-trip fares');
    expect(stepsSummary([...comparison, { ...restore, success: false }])).not.toBe('Compared round-trip fares');
    expect(stepsSummary(consolidateSteps([
        { ...lookup('arrow'), desktopObservation: 'pending' }, click('Cancel'),
        { ...click('Close dialog'), desktopObservation: 'search' }, compared,
    ], false))).toBe('Compared round-trip fares');
    expect(stepsSummary([click('Departure previous day arrow')])).toBe('Changed departure date');
    expect(stepsSummary([{ ...compared, success: false }])).not.toBe('Compared round-trip fares');
    expect(stepsSummary([...reopen.slice(0, -1), { ...click('Date grid'), desktopObservation: 'pending' }]))
        .toBe('Prices were still loading at last check');
    expect(stepsSummary(consolidateSteps([lookup('Close'), lookup('Cancel'), click('Cancel')], false)))
        .toBe('Closed the date grid');
    expect(stepsSummary([lookup('Jan 42')])).toBe('Inspected controls');
    expect(stepsSummary([{ ...lookup('Scroll'), detail: lookup('Scroll').detail.replace('managedchrome', 'chrome') }]))
        .toBe('Inspected controls');
});

it('describes active managed grid scrolling even when narration split the group', () => {
    for (const [direction, label] of Object.entries({
        right: 'Checking later departures', left: 'Checking earlier departures',
        down: 'Checking later returns', up: 'Checking earlier returns',
    })) {
        const row = { ...reads[0], active: true, success: undefined,
            detail: `app: app:managedchrome\ncontrol: Scroll ${direction} [0123456789ab]\noperation: click` };
        expect(desktopProgress([row], false)?.label).toBe(label);
        expect(desktopProgress([row], true)?.urgent).toBe(true);
        expect(desktopProgress([{ ...row, detail: row.detail.replace('managedchrome', 'chrome') }], false)?.label)
            .not.toBe(label);
    }
});

it('reconstructs a completed grid selection after reload without guessing across failures', () => {
    const inspect = { ...reads[0], detail: 'app: Managed Chrome, operation: controls, query: Jan 24 to Jan 28' };
    const preview = { ...reads[1], detail: 'app: Managed Chrome, control: $58, cheapest price, Jan 24 to Jan 28 [0123456789ab], operation: click' };
    const confirm = { ...reads[2], detail: 'app: Managed Chrome, control: OK [0987654321ab], operation: click' };
    const rows = consolidateSteps([inspect, preview, confirm], false);
    expect(stepsSummary(rows.slice(0, 2))).toBe('Previewed dates');
    expect(stepsSummary(rows.slice(-1))).toBe('Applied dates');
    const failed = consolidateSteps([{ ...preview, success: false }, confirm], false);
    expect(stepsSummary(failed.slice(-1))).toBe('Clicked control');
    expect(confirm).not.toHaveProperty('desktopObservation');
});

it('distinguishes an observed flight search from simply opening Chrome', () => {
    const open = { ...reads[0], detail: 'operation: open, query: Google Flights' };
    const sampled = { ...open, result: 'Result with keys: app, confirmed, flight_search, listing_sample' };
    expect(stepsSummary([open])).toBe('Opened Google Flights');
    expect(stepsSummary([{ ...open, desktopObservation: 'search' }])).toBe('Checked flights');
    expect(stepsSummary([sampled])).toBe('Checked flights');
    expect(stepsSummary([{ ...sampled, success: false }])).not.toBe('Checked flights');
});

it('uses the latest flight observation for a successful group and preserves failed rows', () => {
    const open = { ...reads[0], detail: 'operation: open, query: Google Flights' };
    const inspect = { ...reads[1], detail: 'operation: controls, app: Managed Chrome, query: Date grid' };
    const click = { ...reads[2], detail: JSON.stringify({ operation: 'click', app: 'app:managedchrome',
        control: 'Scroll right [0123456789ab]' }), result: JSON.stringify({ calendar: {
        lowest_first: ['$58, Jan 24 to Jan 28'] } }) };
    expect(stepsSummary([open, inspect])).toBe('Checked flights');
    expect(stepsSummary([open, inspect, click])).toBe('Checked the date grid');
    const openedGrid = { ...click, result: 'Done', detail: 'operation: click, app: Managed Chrome, control: Date grid' };
    const loading = { ...inspect, detail: 'operation: controls, app: Managed Chrome, query: calendar' };
    const recovered = [open, inspect, openedGrid, loading, inspect, click]
        .map((row, id) => ({ ...row, id }));
    expect(stepsSummary(consolidateSteps(recovered, false))).toBe('Checked the date grid');
    expect(stepsSummary(consolidateSteps([loading], false))).toBe('Inspected controls');
    const updates = toolResultUpdates({ type: 'tool_result', tool: 'pc_app', summary: 'Done',
        success: true, data: { calendar: { lowest_first: ['private'] } } } as StreamEvent);
    expect(JSON.stringify(updates)).not.toContain('private');
    expect(stepsSummary([{ ...click, ...updates }])).toBe('Checked the date grid');
    expect(desktopProgress([{ ...click, ...updates }], false)?.label).toBe('Comparing calendar prices');
    expect(stepsSummary([{ ...click, ...updates, desktopObservation: 'search',
        detail: 'app: app:managedchrome, control: OK [0123456789ab], operation: click' }])).toBe('Applied dates');
    expect(desktopProgress([click], false)?.label).toBe('Comparing calendar prices · Jan 24 – Jan 28 · $58');
    expect(stepsSummary([open, { ...click, success: false }])).toContain('failed');
    expect(stepsSummary([{ ...click, detail: 'operation: click, app: Slack, control: Date grid' }]))
        .toBe('Clicked control');
});

it('groups recovered calendar attempts without a success mark or losing the failure count', () => {
    const read = { ...reads[0], desktopObservation: 'prices' as const,
        detail: 'app: app:managedchrome\noperation: controls\nquery: Scroll' };
    const missed = { ...reads[1], success: false, result: 'error: Find the controls again',
        detail: 'app: app:managedchrome\ncontrol: Scroll right [6419601939cb]\noperation: click' };
    const group = [read, missed, { ...read, id: 2 }, { ...missed, id: 3 }, { ...read, id: 4 }];
    render(<AgentActivity isActive={false} steps={group} />);
    const summary = screen.getByText('Checked the date grid (2 failed)').closest('button');
    expect(summary?.querySelector('.flow-steps-partial')).toBeTruthy();
    expect(summary?.querySelector('.flow-steps-done')).toBeNull();
    expect(transcriptSummary([read, missed])).toContain('failed');
    expect(transcriptSummary([read, missed])).not.toBe('Checked the date grid (1 failed)');
    expect(transcriptSummary([read, { ...missed, declined: true }, read])).not.toContain('Checked the date grid');
});

it('distinguishes a real flight refresh from opening or reading a window', () => {
    const row = { ...reads[0], detail: 'operation: refresh\napp: app:managedchrome' };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Refreshing Google Flights');
    expect(stepsSummary([row])).toBe('Refreshed Google Flights');
    expect(stepsSummary([{ ...row, success: false }])).toContain('failed');
});

it('folds a live batch into one readable status and keeps details on demand', () => {
    render(<AgentActivity isActive steps={reads} />);
    expect(screen.getByRole('status').textContent).toContain('Chrome');
    expect(screen.queryByText('Inspected controls')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: /Chrome/ }));
    expect(screen.getAllByText('Inspected controls')).toHaveLength(7);
});

it('summarizes a takeover as a pause and names repeated reads without exposing controls', () => {
    const inspect = { ...reads[0], detail: 'operation: controls\napp: settings\nquery: private text' };
    const second = { ...reads[1], detail: JSON.stringify({ operation: 'controls', app: 'app:settings' }) };
    const pause = { ...reads[2], detail: 'operation: toggle', success: false,
        result: 'error: The user resumed control. Recheck the target when idle.' };
    const { rerender } = render(<AgentActivity isActive={false} steps={[inspect, pause]} />);
    const summary = screen.getByText('Desktop control paused for your input').closest('button');
    expect(summary?.querySelector('.flow-steps-paused')).toBeTruthy();
    expect(summary?.querySelector('.flow-steps-partial')).toBeNull();
    expect(transcriptSummary([{ ...pause, result: 'error: Cannot verify the paused Calculator state. No buttons clicked.' }])).toBe('Desktop control paused for your input');
    expect(transcriptSummary([{ ...inspect, success: false }, pause])).toContain('failed');
    expect(transcriptSummary([inspect, reads[1]])).not.toBe('Checked Settings');
    rerender(<AgentActivity isActive={false} steps={[inspect, second]} />);
    expect(screen.getByText('Checked Settings')).toBeTruthy();
    expect(screen.queryByText(/private text/)).toBeNull();
    fireEvent.click(screen.getByText('Checked Settings'));
    expect(screen.getAllByText('Inspected controls')).toHaveLength(2);
});

it.each([['Night light', 'Checked Night Light'], ['private text', 'Checked Settings']])(
    'names the known control or app when repeated %s reads fold into one call', (query, expected) => {
    const inspect = { ...reads[0], detail: 'app: settings\noperation: controls\nquery: ' + query };
    const thinking = { ...reads[1], tool: undefined, type: 'thinking' as const, detail: 'Checking' };
    const steps = [thinking, inspect, { ...thinking, id: 12 }, { ...inspect, id: 13 }];
    expect(consolidateSteps(steps, false).find(row => row.tool === 'pc_app')?.count).toBe(2);
    render(<AgentActivity isActive={false} steps={steps} />);
    expect(screen.getByText(expected)).toBeTruthy();
});

it('holds updates for reading but immediately surfaces a user interruption', () => {
    vi.useFakeTimers();
    const { rerender } = render(<AgentActivity isActive steps={reads} />);
    const priced = [...reads, { ...reads[0], id: 10, result: '$58, cheapest price, Jan 22 to Jan 28' }];
    rerender(<AgentActivity isActive steps={priced} />);
    act(() => vi.advanceTimersByTime(2200));
    expect(screen.getByRole('status').textContent).toContain('Chrome');
    act(() => vi.advanceTimersByTime(201));
    expect(screen.getByRole('status').textContent).toContain('Comparing calendar prices');
    rerender(<AgentActivity isActive steps={[...priced, { ...reads[0], id: 11, success: false,
        result: 'error: The user is active. Pause until they ask to resume.' }]} />);
    expect(screen.getByRole('status').textContent).toContain('paused');
});

it('distinguishes live flight work and waiting from completed price comparisons', () => {
    const live = { ...reads[0], active: true, success: undefined };
    expect(desktopProgress([{ ...live, detail: 'operation: open, query: Google Flights' }], false)?.label)
        .toBe('Opening Google Flights');
    const detail = 'operation: controls, app: Managed Chrome, query: Date grid';
    expect(stepsSummary([{ ...reads[0], detail, result: 'Result with keys: app, calendar, note' }]))
        .toBe('Checked the date grid');
    expect(desktopProgress([{ ...live, detail }], false)?.label).toBe('Checking flights');
    for (const data of [{ calendar_status: 'loading' }, { status: 'loading', app: 'app:managedchrome' }]) {
        const updates = toolResultUpdates({ type: 'tool_result', tool: 'pc_app', success: true, data } as StreamEvent);
        const row = { ...live, detail, ...updates };
        expect(desktopProgress([row], false)?.label).toBe('Waiting for prices');
        expect(stepsSummary([row])).toBe('Prices were still loading at last check');
        expect(desktopProgress([row], true)?.label).toBe('Waiting for your permission');
    }
});

it('times the whole listing comparison without claiming a result from a single click', () => {
    const row = { ...reads[0], timestamp: 3000, detail: JSON.stringify({
        operation: 'click', app: 'app:managedchrome', query: 'compare listings', control: 'Departure next day arrow [abcdef123456]',
    }) };
    expect(desktopProgress([{ ...row, active: true }], false)).toMatchObject({
        label: 'Comparing round-trip fares', comparingSince: 3000,
    });
    expect(desktopProgress([{ ...row, active: true }], true)?.urgent).toBe(true);
    expect(transcriptSummary([row])).not.toBe('Compared round-trip fares');
    const failed = { ...row, success: false };
    const refresh = { ...failed, detail: JSON.stringify({ operation: 'refresh', app: 'app:managedchrome' }) };
    expect(stepsSummary([failed, refresh])).toBe('Trouble comparing round-trip fares (2 failed)');
    const save = { ...failed, detail: JSON.stringify({ operation: 'click', app: 'app:paint', control: 'Save' }) };
    expect(stepsSummary([failed, save])).not.toContain('Trouble comparing round-trip fares');
});

it('folds a rejected day change followed by a verified pending grid into one outcome', () => {
    const flight = (id: number, detail: string): ActivityRow => ({
        ...reads[0], id, detail: 'app: app:managedchrome\n' + detail,
    });
    const rejected = { ...flight(1, 'operation: click\ncontrol: Departure previous day arrow [655b9301d00e]'),
        success: false, result: 'error: Argument validation failed: Day arrows change the search dates.' };
    const opened = { ...flight(2, 'operation: click\ncontrol: Date grid [aed8e0004275]'),
        desktopObservation: 'pending' as const };
    const pending = { ...flight(3, 'operation: controls\nquery: Scroll'), desktopObservation: 'pending' as const };
    expect(transcriptSummary([rejected, opened, pending])).toBe('Prices were still loading at last check (1 failed)');
    expect(transcriptSummary([rejected, opened, { ...pending, success: false }]))
        .not.toContain('Prices were still loading at last check');
    expect(transcriptSummary([rejected, opened, { ...pending, declined: true }]))
        .not.toBe('Prices were still loading at last check (1 failed)');
});

it('keeps the calendar outcome when a native call names Google Flights via app', () => {
    const open = { ...reads[0], detail: 'app: Google Flights\noperation: open\nvalue: SEA to LAS 2027-02-06 2027-02-11' };
    const grid = { ...reads[1], desktopObservation: 'pending' as const,
        detail: 'app: app:managedchrome\ncontrol: Date grid [123456789abc]\noperation: click' };
    expect(desktopProgress([{ ...open, active: true }], false)?.label).toBe('Opening Google Flights');
    expect(transcriptSummary([open, grid])).toBe('Prices were still loading at last check');
    expect(transcriptSummary([{ ...open, detail: open.detail + '\nquery: Calendar' }, grid]))
        .not.toBe('Prices were still loading at last check');
});

it('summarizes the fallback date change from saved steps without implying a verified price', () => {
    const rows = [
        'operation: open\nquery: Google Flights\nvalue: SEA to LAS 2027-02-12 2027-02-17',
        'app: app:managedchrome\noperation: controls\nquery: flight_search',
        'app: app:managedchrome\noperation: controls\nquery: Date grid',
        'app: app:managedchrome\ncontrol: Date grid [123456789abc]\noperation: click',
        'app: app:managedchrome\ncontrol: Cancel [23456789abcd]\noperation: click',
        'app: app:managedchrome\noperation: controls\nquery: arrow',
        'app: app:managedchrome\ncontrol: Departure next day arrow [3456789abcde]\noperation: click',
    ].map((detail, i) => ({ ...reads[i], detail }));
    expect(stepsSummary(rows)).toBe('Changed departure date');
    expect(stepsSummary(consolidateSteps(rows, false))).toBe('Changed departure date');
    expect(stepsSummary(rows.slice(0, 5))).toBe('Closed the date grid');
    expect(stepsSummary([rows[4]])).toBe('Clicked control');
    const afterNarration = { ...rows[4], result: 'Result with keys: action, address, confirmed, flight_search, note' };
    expect(stepsSummary([afterNarration, ...rows.slice(5)])).toBe('Changed departure date');
    expect(desktopProgress([rows[3], { ...rows[4], active: true }], false)?.label).toBe('Closing the date grid');
    expect(desktopProgress([{ ...rows[5], active: true }], false)?.label).toBe('Finding date arrows');
    expect(stepsSummary([...rows, { ...rows[6], success: false }])).toContain('failed');
    expect(stepsSummary([...reads.slice(0, 1), rows[6]])).toContain('Inspected controls');
});

it.each([
    ['Departure', 'previous', 'Moving departure earlier'],
    ['Departure', 'next', 'Moving departure later'],
    ['Return', 'previous', 'Moving return earlier'],
    ['Return', 'next', 'Moving return later'],
])('names the direction of a %s %s click in the dock', (field, direction, label) => {
    const args = { operation: 'click', app: 'app:managedchrome', control: field + ' ' + direction + ' day arrow [3456789abcde]' };
    const step = { ...reads[0], detail: JSON.stringify(args) };
    expect(desktopProgress([{ ...step, active: true }], false)?.label).toBe(label);
    expect(stepsSummary([step])).toBe('Changed ' + field.toLowerCase() + ' date');
    expect(stepsSummary([{ ...step, detail: JSON.stringify({ ...args, app: 'app:slack' }) }])).toBe('Clicked control');
});

it('distinguishes teaching from running without exposing control data', () => {
    const row = { ...reads[0], detail: '{"operation":"workflow","value":"click","control":"Private [123456789abc]"}' };
    expect(desktopProgress([row], false)?.label).toBe('Added step to draft');
    const run = { ...row, detail: 'operation: workflow\nvalue: run\nquery: Private' };
    expect(desktopProgress([{ ...run, active: true }], false)?.label).toBe('Running saved steps');
    expect(desktopProgress([run], false)?.label).toBe('Verified saved steps');
    expect(desktopProgress([{ ...run, success: false }], false)?.label).not.toContain('Verified');
});

it('summarizes a verified teaching turn without hiding a failed or executed step', () => {
    const draft = { ...reads[0], detail: 'operation: workflow\nvalue: click' };
    const find = { ...reads[0], detail: '{"operation":"find"}' };
    const group = [find, ...reads.slice(1, 4), { ...draft, count: 3 }];
    const headline = 'Prepared workflow for review';
    expect(transcriptSummary(group)).toBe(headline);
    expect(transcriptSummary([...group, { ...draft, success: false }])).not.toBe(headline);
    expect(transcriptSummary([...group, { ...draft, detail: 'operation: click' }])).not.toBe(headline);
});

it.each([
    ['Volume', 'type', 'Adjusting volume', 'Adjusted volume'],
    ['Night Light', 'toggle', 'Changing Night Light', 'Changed Night Light'],
])('summarizes the verified %s action once across live and saved desktop steps', (name, operation, active, done) => {
    const open = { ...reads[0], detail: '{"operation":"open","query":"Settings"}' };
    const read = { ...reads[1], detail: JSON.stringify({ operation: 'controls', app: 'Settings', query: name }) };
    const control = name + ' [123456abcdef]';
    const args = { operation, app: 'app:settings', control, value: 'private' };
    const change = { ...reads[2], detail: JSON.stringify(args) };
    const saved = { ...change, detail: `operation: ${operation}\napp: app:systemsettings\ncontrol: ${control}\nvalue: private` };
    const verify = { ...read, id: 3 };
    for (const row of [change, saved]) {
        const rows = [open, read, row, verify];
        expect(desktopProgress(rows, false)?.label).toBe(name === 'Volume' ? 'Checking volume' : 'Checking Night Light');
        expect(desktopProgress([read, { ...row, active: true }], false)?.label).toBe(active);
        expect(stepsSummary(rows)).toBe(done);
        expect(transcriptSummary(consolidateSteps(rows, false))).toBe(done);
        expect(stepsSummary([read, { ...row, declined: true }, verify])).not.toBe(done);
        expect(stepsSummary([read, { ...row, success: false }, verify])).not.toContain(done);
        expect(stepsSummary([read, row, reads[5]])).not.toBe(done);
        expect(stepsSummary([read, row, { ...row, id: 4 }, verify])).not.toBe(done);
    }
    for (const other of [{ app: 'Slack' }, { control: 'Private ' + control }, { control: 'Volume [private]' }]) {
        const row = { ...change, detail: JSON.stringify({ ...args, ...other }) };
        expect(stepsSummary([row])).not.toBe(done);
    }
    render(<AgentActivity isActive={false} steps={[open, read, saved, verify]} />);
    expect(screen.getAllByText(done)).toHaveLength(1);
    expect(screen.queryByText(/private|123456abcdef/i)).toBeNull();
});

it('replaces the early tool placeholder as soon as the Settings arguments arrive', () => {
    vi.useFakeTimers();
    const start = { ...reads[0], active: true, success: undefined, detail: 'pc_app' };
    const { rerender } = render(<AgentActivity isActive steps={[start]} />);
    expect(screen.getByRole('status').textContent).toBe('Using desktop apps');
    const detail = 'operation: controls, app: Settings, query: volume';
    rerender(<AgentActivity isActive steps={[{ ...start, detail }]} />);
    expect(screen.getByRole('status').textContent).toBe('Checking volume');
    const saved = { ...reads[0], detail };
    expect(stepsSummary([saved])).toBe('Checked volume');
    expect(transcriptSummary([saved, { ...saved, id: 7 }])).toBe('Checked volume');
    rerender(<AgentActivity isActive={false} steps={[saved]} />);
    expect(screen.getAllByText('Checked volume')).toHaveLength(1);
});

it('keeps the actual volume change visible after the voice agent looks up Settings', () => {
    const steps = [
        'operation: find, query: Settings',
        'operation: open, query: settings',
        'app: settings\noperation: controls\nquery: volume',
        'app: app:settings\ncontrol: Volume [d9646258a6d1]\noperation: type\nvalue: 30',
        'app: settings\noperation: controls\nquery: volume',
    ].map((detail, i) => ({ ...reads[i], detail }));
    const summary = (rows: ActivityRow[]) => transcriptSummary(consolidateSteps(rows, false));
    expect(summary(steps)).toBe('Adjusted volume');
    expect(summary([steps[0], { ...steps[1], detail: 'operation: launch, app: app:settings' }, ...steps.slice(2)]))
        .toBe('Adjusted volume');
    for (const query of ['running', 'Slack', 'Settings backup']) {
        expect(summary([{ ...steps[0], detail: 'operation: find, query: ' + query }, ...steps.slice(1)]))
            .not.toBe('Adjusted volume');
    }
    expect(summary([{ ...steps[0], success: false }, ...steps.slice(1)])).toContain('failed');
    expect(summary([steps[1], ...steps])).not.toBe('Adjusted volume');
});

it('keeps desktop progress through short model pauses and yields during a long wait', () => {
    vi.useFakeTimers();
    const volume = { ...reads[0], detail: 'app: Settings, operation: controls, query: volume' };
    const run = (steps: ActivityRow[]) => <AgentActivity steps={steps} isActive running modelWorking
        liveLine={<span>Thinking...</span>} />;
    const { rerender } = render(run([volume]));
    act(() => vi.advanceTimersByTime(1150));
    expect(screen.getByRole('status').textContent).toBe('Checking volume');
    expect(screen.queryByText('Thinking...')).toBeNull();
    rerender(run([volume, { ...reads[1], active: true, success: undefined,
        detail: 'app: Settings, control: Volume [123456abcdef], operation: type' }]));
    expect(screen.getByRole('status').textContent).toBe('Checking volume');
    act(() => vi.advanceTimersByTime(1300));
    expect(screen.getByRole('status').textContent).toBe('Adjusting volume');
    rerender(run([volume]));
    act(() => vi.advanceTimersByTime(2500));
    expect(screen.getByText('Thinking...')).toBeTruthy();
    rerender(run([volume, { ...reads[2], success: false, result: 'The user resumed control.' }]));
    expect(screen.getByRole('status').textContent).toContain('paused');
});

it('names both Settings changes when Qwen checks both controls before acting', () => {
    const steps = [
        'app: Settings, operation: controls, query: volume',
        'app: Settings, operation: controls, query: Night Light',
        'app: Settings, control: Volume [5acd25ebbffb], operation: type, value: 45',
        'app: Settings, control: Night Light [e27ca9058351], operation: toggle',
    ].map((detail, i) => ({ ...reads[i], detail }));
    expect(transcriptSummary(steps)).toBe('Adjusted volume, changed Night Light');
    expect(transcriptSummary([steps[0], steps[1], steps[3], steps[2], steps[1]]))
        .toBe('Changed Night Light, adjusted volume');
    expect(transcriptSummary(steps.slice(0, 3))).toContain('Checked Night Light');
    expect(transcriptSummary([...steps, steps[3]])).not.toBe('Adjusted volume, changed Night Light');
});

it('shows only an observed window region for a single visual match', () => {
    const row = (region: unknown, source = 'window image', more = false) => ({
        ...reads[0], detail: 'app: Clock, operation: controls, query: visual label private',
        ...toolResultUpdates({ type: 'tool_result', tool: 'pc_app', success: true,
            data: { results: [{ properties: { source, window_region: region } }], more } } as StreamEvent),
    });
    const match = row('top left');
    expect(match.windowRegion).toBe(0);
    const bound = { ...match, detail: JSON.stringify({ app: 'Clock', operation: 'controls' }) };
    expect(stepsSummary([bound])).toBe('Found a match in Clock · Top left');
    const find = { ...reads[0], detail: 'operation: find, query: Clock' };
    expect(stepsSummary([find, match])).toBe('Found a match in Clock · Top left');
    expect(stepsSummary([find, { ...match, count: 2 }])).not.toContain('Top left');
    expect(stepsSummary([{ ...find, detail: 'operation: find, query: Slack' }, match])).not.toContain('Top left');
    expect(stepsSummary([{ ...find, success: false }, match])).not.toContain('Top left');
    render(<AgentActivity isActive={false} steps={[JSON.parse(JSON.stringify(match))]} />);
    expect(screen.getByText('Found a match in Clock · Top left')).toBeTruthy();
    expect(screen.queryByText(/private/)).toBeNull();
    expect(row('private').windowRegion).toBeUndefined();
    expect(row('center', 'other').windowRegion).toBeUndefined();
    expect(row('center', 'window image', true).windowRegion).toBeUndefined();
});

it('identifies a window image check without echoing the captured label', () => {
    const detail = JSON.stringify({ operation: 'controls', app: 'Slack', query: 'visual label private' });
    const row = { ...reads[0], detail };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Reading the screen · Slack');
    expect(stepsSummary([row])).toBe('Checked Slack');
    expect(transcriptSummary([row])).not.toContain('private');
});

it('keeps a click and an earlier failed launch visible in long desktop turns', () => {
    const action = (operation: string, query = '') => ({
        ...reads[0], detail: JSON.stringify({ app: 'Clock', operation, query }),
    });
    const rows = [
        { ...action('open'), success: false }, action('find'),
        action('controls', 'visual icon navigation menu'), action('click'), action('controls'),
    ];
    expect(stepsSummary(rows)).toMatch(/opening app failed.*clicked control/i);
    expect(stepsSummary(rows)).not.toContain('navigation menu');
});

it('names distinct successful app launches without leaking arbitrary titles or hiding failures', () => {
    const launched = (id: number, query: string) => ({
        ...reads[id], detail: JSON.stringify({ operation: 'open', query }),
    });
    const editor = launched(0, 'Notepad');
    const settings = launched(1, 'Settings');
    const pair = [editor, settings];
    expect(transcriptSummary(pair)).toBe('Opened Notepad and Settings');
    expect(stepsSummary(consolidateSteps(pair, false))).toBe('Opened Notepad and Settings');
    expect(transcriptSummary([...pair, launched(2, 'app:slack')])).toBe('Opened Notepad, Settings, and Slack');
    expect(stepsSummary([editor, launched(1, 'Client planning notes')])).not.toContain('Client planning notes');
    expect(stepsSummary([editor, { ...settings, success: false }])).toMatch(/failed/i);
    expect(stepsSummary([editor, { ...settings, reusedWindow: true }])).not.toBe('Opened Notepad and Settings');
    expect(stepsSummary([editor, { ...settings, count: 2 }])).not.toBe('Opened Notepad and Settings');
});

it('distinguishes confirmed window reuse from launch without displaying arbitrary window names', () => {
    const open = (query: string, reused: unknown) => ({
        ...reads[0], detail: 'operation: open, query: ' + query,
        ...toolResultUpdates({ type: 'tool_result', tool: 'pc_app', success: true,
            data: { reused, running: true, confirmed: true } } as StreamEvent),
    });
    const row = open('Clock', true);
    expect(desktopProgress([row], false)?.label).toBe('Used the existing Clock window');
    expect(transcriptSummary([JSON.parse(JSON.stringify(row))])).toContain('Used the existing Clock window');
    expect(stepsSummary([open('private project', true)])).toBe('Used an existing window');
    expect(stepsSummary([open('Clock', 'false')])).toBe('Opened Clock');
    expect(stepsSummary([open('LibreOffice Calc', false)])).toBe('Opened LibreOffice Calc');
    expect(stepsSummary([open('LibreOffice Impress', true)])).toBe('Used the existing LibreOffice Impress window');
    expect(stepsSummary([open('LibreOffice Impress - Private', true)])).toBe('Used an existing window');
    expect(stepsSummary([open('private project', false)])).toBe('Opened app');
});

it('summarizes a single visual click with follow-up checks but preserves failed attempts', () => {
    const find = { ...reads[0], detail: 'operation: find, query: Clock' };
    const icon = { ...reads[1], detail: 'app: Clock\noperation: controls\nquery: visual icon private' };
    const click = { ...reads[2], detail: 'app: app:time\noperation: click' };
    const check = { ...reads[3], detail: 'app: Clock\noperation: controls' };
    const label = 'Clicked in Clock and checked the window';
    expect(stepsSummary([find, icon, click])).toBe('Clicked in Clock');
    expect(desktopProgress([{ ...click, active: true }], false)?.label).toBe('Clicking in Clock');
    expect(stepsSummary([find, icon, { ...click, desktopObservation: 'unconfirmed' }])).not.toBe('Clicked in Clock');
    expect(stepsSummary([find, icon, { ...click, success: false }])).not.toBe('Clicked in Clock');
    const reused = { ...find, detail: 'operation: open, query: Clock', reusedWindow: true };
    expect(stepsSummary([reused, icon, click, check])).toBe(label);
    expect(stepsSummary([{ ...reused, reusedWindow: false }, icon, click, check])).not.toBe(label);
    expect(stepsSummary([{ ...icon, success: false }, check, icon, check]))
        .toBe('Screen read failed · Checked Clock');
    expect(stepsSummary([find, icon, click, check, check])).toBe(label);
    const running = { ...find, detail: 'operation: find, query: running' };
    expect(stepsSummary([running, icon, click, check])).toBe(label);
    expect(stepsSummary([find, running, icon, click, check, check])).toBe(label);
    const incomplete = { ...icon, success: false, detail: 'app: Clock, operation: controls, query: visual icon' };
    expect(stepsSummary([check, incomplete, check, click, check])).toBe('Screen read failed · ' + label);
    expect(stepsSummary([{ ...icon, success: false }, check, running, click, check]))
        .toBe('Screen read failed · ' + label);
    expect(stepsSummary([find, { ...running, success: false }, icon, click, check])).not.toBe(label);
    expect(stepsSummary([icon, click, running, check])).not.toContain(label);
    const controls = { ...check, detail: 'app: app:time, operation: controls' };
    expect(stepsSummary([find, controls, controls, click, controls])).toBe(label);
    expect(transcriptSummary([{ ...icon, success: false }, icon, click, check])).toContain('Screen read failed');
    expect(stepsSummary([icon, click])).not.toContain(label);
    expect(stepsSummary([icon, click, reads[4]])).not.toContain(label);
    expect(stepsSummary([icon, click, click, check])).not.toContain(label);
    expect(stepsSummary([icon, { ...click, success: false }, check])).not.toContain(label);
});

it('describes slide title editing without echoing dictated text', () => {
    const lookup = { ...reads[0], detail: 'app: LibreOffice Impress, operation: controls, query: slide title' };
    const row = { ...reads[1], detail: JSON.stringify({
        operation: 'type', app: 'app:simpress', control: 'Click to add Title [abcdef123456]', value: 'private',
    }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Setting the slide title in Impress');
    expect(stepsSummary([lookup, row])).toBe('Set the slide title in Impress');
    expect(stepsSummary([{ ...row, success: false, desktopObservation: 'unconfirmed' }])).toBe('Couldn’t verify the change');
});

it('describes slide body editing without echoing dictated text', () => {
    const lookup = { ...reads[0], detail: 'app: LibreOffice Impress, operation: controls, query: slide body' };
    const row = { ...reads[1], detail: JSON.stringify({
        operation: 'type', app: 'app:simpress', control: 'Click to add Text [abcdef123456]', value: 'private',
    }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Adding body text in Impress');
    expect(stepsSummary([lookup, row])).toBe('Added body text in Impress');
    expect(stepsSummary([{ ...row, success: false, desktopObservation: 'unconfirmed' }])).toBe('Couldn’t verify the change');
});

it('names Qwen slide edits from an exact query only when no control was supplied', () => {
    const lookup = { ...reads[0], detail: 'app: LibreOffice Impress, operation: controls, query: slide body' };
    const args = { operation: 'type', app: 'app:simpress', query: 'slide body', value: 'private' };
    const row = { ...reads[1], detail: JSON.stringify(args) };
    expect(stepsSummary([lookup, row])).toBe('Added body text in Impress');
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Adding body text in Impress');
    expect(stepsSummary([lookup, { ...row, detail: JSON.stringify({ ...args, control: 'Other' }) }]))
        .not.toBe('Added body text in Impress');
    expect(stepsSummary([lookup, { ...row, success: false, desktopObservation: 'unconfirmed' }]))
        .toBe('Couldn’t verify the change');
});

it('shows one weekend comparison and distinguishes a failed check', () => {
    const row = { ...reads[0], detail: JSON.stringify({ operation: 'weekend_fares', value: 'SEA to LAS' }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Checking three-night weekends on Google Flights');
    expect(stepsSummary([row])).toBe('Checked weekend fares on Google Flights');
    expect(stepsSummary([{ ...row, success: false }])).toBe('Weekend fare comparison incomplete');
});

it('shows one monthly comparison and distinguishes a failed check', () => {
    const row = { ...reads[0], detail: JSON.stringify({ operation: 'month_fares', value: 'SEA to LAS' }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Comparing round-trip fares');
    expect(stepsSummary([row])).toBe('Compared round-trip fares');
    expect(stepsSummary([{ ...row, success: false }])).toBe('Trouble comparing round-trip fares');
});

it('keeps slide creation to one task and distinguishes an incomplete slide', () => {
    const row = { ...reads[0], detail: JSON.stringify({ operation: 'compose_slide' }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Creating and checking the slide in Impress');
    expect(stepsSummary([row])).toBe('Created and verified the slide in Impress');
    expect(stepsSummary([{ ...row, success: false }])).toBe('Couldn’t verify the desktop steps');
    expect(stepsSummary([{ ...row, success: false, desktopObservation: 'unconfirmed' }])).toBe('Couldn’t verify the change');
});

it('describes both tabs without exposing filenames or claiming two clicks', () => {
    const row = { ...reads[0], detail: JSON.stringify({
        operation: 'click', query: 'document tabs Private.txt and Notes.txt', app: 'Notepad',
    }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Reading both tabs · Notepad');
    expect(stepsSummary([row])).toBe('Read both tabs');
    expect(stepsSummary([{ ...row, success: false }])).toBe('Couldn’t verify the desktop steps');
});

it('describes a document read without leaking the filename or claiming a click', () => {
    const row = { ...reads[0], detail: JSON.stringify({
        operation: 'click', query: 'document tab Private.txt', app: 'Notepad',
    }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Reading the selected tab · Notepad');
    expect(stepsSummary([row])).toBe('Read the selected tab');
    expect(stepsSummary([{ ...row, success: false }])).toBe('Couldn’t verify the desktop steps');
});

it('distinguishes verified menu clicks from expanding a section without printing control data', () => {
    const row = { ...reads[0], detail: JSON.stringify({
        operation: 'click', app: 'app:scalc', control: 'Private [abcdef123456]',
    }), desktopObservation: 'expanded' as const };
    expect(stepsSummary([row])).toBe('Opened a menu in LibreOffice Calc');
    const lookup = { ...reads[1], detail: 'operation: controls, app: Excel', windowRegion: 0 };
    expect(stepsSummary([lookup, row])).toBe('Opened a menu in LibreOffice Calc');
    const guess = { ...row, detail: 'operation: click, app: Excel' };
    expect(stepsSummary([lookup, guess])).toBe('Opened the menu');
    expect(stepsSummary([{ ...lookup, success: false }, guess])).not.toBe('Opened the menu');
    expect(stepsSummary([{ ...row, desktopObservation: 'collapsed' }])).toBe('Closed a menu in LibreOffice Calc');
    expect(stepsSummary([{ ...row, desktopObservation: undefined }])).not.toContain('Opened a menu');
});

it('separates live filter progress from verified and failed results', () => {
    const row = { ...reads[0], detail: JSON.stringify({ operation: 'filter_rows' }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Filtering rows in Calc');
    expect(stepsSummary([row])).toBe('Verified filtered rows in Calc');
    expect(stepsSummary([{ ...row, success: false }])).toBe('Couldn’t verify the filter in Calc');
});

it('summarizes Calc lookups without exposing the workbook or claiming an unverified match', () => {
    const row = { ...reads[0], detail: JSON.stringify({ operation: 'go_to_row', query: 'private.xlsx' }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Checking spreadsheet rows in Calc');
    expect(stepsSummary([row])).toBe('Checked spreadsheet rows in Calc');
    expect(stepsSummary([{ ...row, success: false }])).toBe('Couldn’t verify the spreadsheet row');
    const missing = { ...row, success: false, result: 'error: Cannot identify a unique column heading.' };
    expect(stepsSummary([missing])).toBe('Couldn’t match the column heading');
    const group = { ...missing, result: 'Cannot identify a unique grouping column heading.' };
    expect(desktopProgress([group], false)?.label).toBe('Couldn’t match the grouping column');
    expect(stepsSummary([{ ...group, success: true }])).toBe('Checked spreadsheet rows in Calc');
});

it('folds the Slide menu into one verified edit and preserves uncertainty', () => {
    const lookup = { ...reads[0], detail: 'app: app:simpress, operation: controls' };
    const menu = { ...reads[1], detail: JSON.stringify({
        operation: 'expand', app: 'app:simpress', control: 'Slide [0123456789ab]',
    }), desktopObservation: 'expanded' as const };
    const row = { ...reads[1], detail: JSON.stringify({
        operation: 'press', app: 'app:simpress', control: 'New Slide Ctrl+M [0123456789ab]',
    }) };
    const done = 'Added a slide in Impress';
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Adding a slide in Impress');
    expect(stepsSummary([lookup, menu, lookup, row])).toBe(done);
    expect(stepsSummary([lookup, row, row])).not.toBe(done);
    expect(stepsSummary([lookup, { ...row, desktopObservation: 'unconfirmed' }])).not.toBe(done);
});

it('distinguishes closing the Impress template picker from a dropdown', () => {
    const lookup = { ...reads[0], detail: 'app: app:simpress, operation: controls' };
    const row = { ...reads[1], detail: JSON.stringify({
        operation: 'dismiss', app: 'app:simpress', control: 'Select a Template [0123456789ab]',
    }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Closing the Impress template picker');
    expect(stepsSummary([lookup, row])).toBe('Closed the Impress template picker');
    expect(stepsSummary([lookup, row, lookup])).toBe('Closed the Impress template picker');
    expect(stepsSummary([{ ...row, success: false, desktopObservation: 'unconfirmed' }])).toBe('Couldn’t verify the change');
});

it('identifies welcome windows without showing their title or promising an unverified dismissal', () => {
    const row = { ...reads[0], detail: JSON.stringify({ operation: 'dismiss', app: 'Studio', control: 'Welcome to Studio! [abcd12345678]' }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Closing the welcome window');
    expect(stepsSummary([row])).toBe('Closed the welcome window');
    expect(stepsSummary([{ ...row, success: false, desktopObservation: 'unconfirmed' }])).toBe('Couldn’t verify the change');
});

it('labels dropdown dismissal without showing the query or claiming an uncertain result', () => {
    const row = { ...reads[0], detail: JSON.stringify({ operation: 'dismiss', app: 'Slack', control: 'private' }) };
    expect(desktopProgress([{ ...row, active: true }], false)?.label).toBe('Dismissing dropdown');
    expect(stepsSummary([row])).toBe('Dismissed dropdown');
    expect(stepsSummary([{ ...row, success: false, desktopObservation: 'unconfirmed' }])).toBe('Couldn’t verify the change');
});

it('counts one real dismissal after rejecting an old reference before dispatch', () => {
    const check = { ...reads[0], detail: 'app: app:slack, operation: controls' };
    const close = { ...reads[1], detail: 'app: app:slack, operation: dismiss' };
    const rejected = { ...close, success: false, latencyMs: 0,
        result: 'error: Argument validation failed: Inspect this app with controls first. Use a control from this turn.' };
    expect(stepsSummary([rejected, check, close, check])).toBe('Dismissed the dropdown in Slack');
    expect(stepsSummary([{ ...rejected, latencyMs: 500 }, check, close, check])).toContain('failed');
    expect(stepsSummary([rejected, check])).toMatch(/failed/i);
});

it('shows permission wait separately from desktop work only in expanded details', () => {
    const updates = toolResultUpdates({ type: 'tool_result', tool: 'pc_app', success: true,
        latency_ms: 75, permission_wait_ms: 3800 } as StreamEvent);
    const row = { ...reads[0], ...updates };
    render(<AgentActivity isActive={false} steps={[row, reads[1]]} />);
    expect(screen.queryByText('Desktop action · 75ms')).toBeNull();
    fireEvent.click(screen.getByText('Checked Chrome'));
    fireEvent.click(screen.getAllByText('Inspected controls')[0]);
    expect(screen.getByText('Desktop action · 75ms')).toBeTruthy();
    expect(screen.getByText('Waiting for permission · 3.8s')).toBeTruthy();
});

it('groups verified clicks in one app only when each is followed by a read', () => {
    const find = { ...reads[0], detail: 'operation: find, query: Claude' };
    const check = { ...reads[1], detail: 'app: Claude, operation: controls' };
    const click = { ...reads[2], detail: 'app: app:claude, operation: click' };
    const pair = [find, check, click, check, click, check];
    const summary = 'Checked Claude after 2 clicks';
    expect(transcriptSummary(pair)).toBe(summary);
    expect(transcriptSummary(pair.slice(0, -1))).not.toBe(summary);
    expect(transcriptSummary([check, click, click, check])).not.toBe(summary);
    expect(transcriptSummary([...pair, { ...click, success: false }])).toMatch(/failed/i);
    expect(transcriptSummary([...pair, reads[3]])).not.toBe(summary);
});

it.each(['expand', 'collapse'])('summarizes a verified %s without revealing section names', operation => {
    const expand = operation === 'expand';
    const now = expand ? 'expanded' : 'collapsed';
    const found = { ...reads[0], detail: 'operation: find, query: Slack' };
    const check = { ...reads[0], id: 2, detail: 'app: Slack, operation: controls, query: private' };
    const action = (confirmed: unknown, state = now) => ({
        ...reads[0], id: 3, detail: JSON.stringify({ operation, app: 'app:slack', control: 'private' }),
        ...toolResultUpdates({ type: 'tool_result', tool: 'pc_app', success: true,
            data: { action: operation, now: state, confirmed } } as StreamEvent),
    });
    const headline = expand ? 'Expanded a section in Slack' : 'Collapsed a section in Slack';
    const rows = [found, check, action(true), { ...check, id: 4 }];
    expect(stepsSummary(rows)).toBe(headline);
    expect(transcriptSummary(JSON.parse(JSON.stringify(rows)))).toBe(headline);
    expect(desktopProgress([{ ...action(false), active: true }], false)?.label)
        .toBe(expand ? 'Expanding section' : 'Collapsing section');
    expect(stepsSummary([check, action('true')])).not.toContain(headline);
    expect(stepsSummary([check, action(true, 'selected')])).not.toContain(headline);
    expect(stepsSummary([...rows, { ...check, success: false }])).not.toBe(headline);
    expect(stepsSummary([...rows, action(true)])).not.toBe(headline);
    expect(stepsSummary([...rows, { ...check, detail: 'app: Clock, operation: controls' }])).not.toBe(headline);
    expect(stepsSummary(rows)).not.toContain('private');
});

it('counts a recovered image click once and retains the pre-input refusal in details', () => {
    const find = { ...reads[0], detail: 'operation: find, query: Slack' };
    const read = { ...reads[1], detail: 'app: Slack, operation: controls, query: Files' };
    const click = { ...reads[2], detail: 'app: app:slack, operation: click' };
    const refused = { ...click, success: false, latencyMs: 15,
        result: 'error: This target came from app controls. The user requested the window image. Use controls…' };
    const visual = { ...reads[3], detail: 'app: Slack, operation: controls, query: visual icon Files' };
    const rows = [find, read, refused, visual, { ...click, id: 4 }];
    expect(stepsSummary(rows)).toBe('Clicked in Slack');
    const details = consolidateSteps(rows, false);
    expect(details.some(row => row.success === false)).toBe(true);
    expect(transcriptSummary(details)).toBe('Clicked in Slack');
    expect(stepsSummary([find, read, refused, read, click])).not.toBe('Clicked in Slack');
    expect(stepsSummary([find, read, refused, visual])).not.toBe('Clicked in Slack');
    expect(stepsSummary([find, read, { ...refused, result: 'Click sent' }, visual, click])).not.toBe('Clicked in Slack');
});

it('summarizes a verified control click and follow-up read in an unfamiliar app', () => {
    const read = { ...reads[1], detail: 'app: app:privateeditor, operation: controls, query: private' };
    const click = { ...reads[2], detail: 'app: app:privateeditor, operation: click, control: private' };
    const after = { ...reads[3], detail: 'app: app:privateeditor, operation: controls, query: field' };
    const summary = 'Clicked and checked the screen';
    expect(stepsSummary([read, click, after])).toBe(summary);
    expect(stepsSummary([read, click])).not.toBe(summary);
    expect(stepsSummary([read, click, { ...after, success: false }])).not.toBe(summary);
    expect(stepsSummary([read, click, { ...after, detail: after.detail.replace('privateeditor', 'other') }])).not.toBe(summary);
});

it('names a submitted search across the display name and Windows app ID', () => {
    const launch = { ...reads[1], detail: 'operation: open, query: Character Map' };
    const check = { ...reads[1], detail: 'app: Character Map, operation: controls, query: Search' };
    const type = { ...reads[1], detail: 'app: app:charmap, operation: type, value: secret' };
    const click = { ...reads[2], detail: 'app: app:charmap, operation: click, control: Search [0123456789ab]' };
    const rows = [launch, check, type, check, click, check];
    expect(stepsSummary(rows)).toBe('Searched in Character Map');
    const press = { ...check, success: false, detail: 'app: app:charmap, operation: press',
        result: "error: Find the app's controls again and choose an available action." };
    const start = [launch, check, type, check, press];
    const recovered = 'Searched in Character Map after one failed attempt';
    expect(stepsSummary([...start, check, click])).toBe(recovered);
    expect(stepsSummary([...start, click])).not.toBe(recovered);
    expect(stepsSummary([...start, check, { ...click, success: false }])).not.toBe(recovered);
    expect(stepsSummary([...start, check, { ...click, detail: click.detail.replace('Search', 'Send') }])).not.toBe(recovered);
    expect(stepsSummary([...start, press, check, click])).not.toBe(recovered);
    expect(stepsSummary([...start.slice(0, -1), { ...press, result: 'Uncertain click' }, check, click])).not.toBe(recovered);
    expect(stepsSummary([...rows, { ...check, success: false }])).not.toBe('Searched in Character Map');
});

it('groups typing and a single click without exposing text or hiding failures', () => {
    const step = (operation: string, app = 'Private Editor') => ({
        ...reads[1], detail: JSON.stringify({ app, operation, value: 'secret' }),
    });
    const check = step('controls');
    const type = step('type');
    const click = step('click');
    const rows = [check, type, check, click];
    const summary = 'Entered text, clicked and checked the window';
    expect(stepsSummary([type])).toBe('Entered text');
    expect(stepsSummary(rows)).toBe('Entered text and clicked');
    expect(stepsSummary([...rows, check, check])).toBe(summary);
    expect(stepsSummary([...rows, step('controls', 'other')])).not.toBe(summary);
    expect(stepsSummary([...rows, { ...check, success: false }])).not.toBe(summary);
    expect(stepsSummary([...rows, check, click, check])).not.toBe(summary);
});

it('summarizes a visual click and screen check in an unfamiliar app without exposing its name', () => {
    const find = { ...reads[0], detail: 'operation: find, query: PrivateEditor' };
    const icon = { ...reads[1], detail: 'app: privateeditor, operation: controls, query: visual icon play' };
    const click = { ...reads[2], detail: 'app: app:privateeditor, operation: click' };
    const check = { ...reads[3], detail: JSON.stringify({
        app: 'privateeditor', operation: 'controls', query: 'visual label secret',
    }) };
    const summary = 'Clicked and checked the screen';
    expect(transcriptSummary(consolidateSteps([find, icon, click, check], false))).toBe(summary);
    expect(stepsSummary([icon, click])).not.toBe(summary);
    expect(stepsSummary([icon, click, { ...check, success: false }])).not.toBe(summary);
    expect(stepsSummary([icon, click, { ...check, detail: check.detail.replace('privateeditor', 'another') }])).not.toBe(summary);
    expect(stepsSummary([icon, { ...click, success: false, desktopObservation: 'unconfirmed' }, check])).not.toBe(summary);
    expect(stepsSummary([icon, click, check, click, check])).not.toBe(summary);
});
