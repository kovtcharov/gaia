// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { DesktopDock } from '../DesktopDock';
import type { Message } from '../../types';

const dock = vi.fn(async (active: boolean) => active);
const stop = vi.fn();
const step = { id: 1, timestamp: 1, type: 'tool' as const, tool: 'pc_app', label: 'Tool', active: true,
    detail: JSON.stringify({ operation: 'controls', app: 'app:chrome' }) };
const props = { running: true, waiting: false, steps: [step], stopping: false, stop };
beforeEach(() => {
    vi.stubGlobal('gaiaAPI', { computerUse: { dock } });
    HTMLDialogElement.prototype.showModal = function () { this.open = true; };
    HTMLDialogElement.prototype.close = function () { this.open = false; };
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.clearAllMocks(); });

it('keeps the grid context when a second dialog covers the listings', async () => {
    const app = 'app:managedchrome';
    const steps = [
        { ...step, active: false, success: true, detail: JSON.stringify({ app, operation: 'controls', query: 'Scroll' }) },
        { ...step, id: 2, active: false, success: true, detail: JSON.stringify({ app, operation: 'click', control: 'Cancel' }) },
        { ...step, id: 3, detail: JSON.stringify({ app, operation: 'click', control: 'Close dialog' }) },
    ];
    render(<DesktopDock {...props} steps={steps} />);
    expect((await screen.findByRole('status')).textContent).toContain('Checking flights');
});

it('restores the chat for approval and never hides discovery or browser pane tasks', async () => {
    const { rerender } = render(<DesktopDock {...props} />);
    expect((await screen.findByRole('status')).textContent).toContain('Chrome');
    await waitFor(() => expect(dock).toHaveBeenCalledWith(true));
    rerender(<DesktopDock {...props} waiting />);
    expect(dock).toHaveBeenLastCalledWith(false);
    rerender(<DesktopDock {...props} steps={[{ ...step, tool: 'browser_click' }]} />);
    rerender(<DesktopDock {...props} steps={[{ ...step, detail: '{"operation":"find"}' }]} />);
    expect(dock).toHaveBeenCalledTimes(2);
});

it('respects manual expansion for the remainder of a turn and restores on completion', async () => {
    const { rerender } = render(<DesktopDock {...props} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Open chat' }));
    expect(dock).toHaveBeenLastCalledWith(false);
    rerender(<DesktopDock {...props} steps={[{ ...step, id: 2 }]} />);
    expect(screen.queryByRole('dialog')).toBeNull();
    rerender(<DesktopDock {...props} running={false} />);
    rerender(<DesktopDock {...props} />);
    await screen.findByRole('dialog');
    rerender(<DesktopDock {...props} running={false} />);
    await waitFor(() => expect(dock).toHaveBeenLastCalledWith(false));
});

it('uses the chat cancellation handler for Stop and Escape', async () => {
    render(<DesktopDock {...props} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Stop' }));
    expect(stop).toHaveBeenCalledTimes(1);
    fireEvent(screen.getByRole('dialog'), new Event('cancel', { cancelable: true }));
    expect(stop).toHaveBeenCalledTimes(2);
});

it('keeps the verified flight window visible after the stream clears its steps', async () => {
    const { rerender } = render(<DesktopDock {...props} />);
    await screen.findByRole('dialog');
    rerender(<DesktopDock {...props} steps={[{ ...step, active: false, success: true, desktopObservation: 'pending' }]} />);
    rerender(<DesktopDock {...props} running={false} steps={[]} />);
    expect(dock).toHaveBeenLastCalledWith(false, true);
});

it('keeps the original position on a manual return to chat after a grid read', async () => {
    render(<DesktopDock {...props} steps={[{ ...step, active: false, success: true, desktopObservation: 'prices' }]} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Open chat' }));
    expect(dock).toHaveBeenLastCalledWith(false);
});

it('keeps workflow review in chat and moves aside for replay', async () => {
    const workflow = (value: string) => [{ ...step, detail: JSON.stringify({ operation: 'workflow', value }) }];
    const { rerender } = render(<DesktopDock {...props} steps={workflow('review')} />);
    for (const action of ['click', 'save', 'discard', 'forget']) {
        rerender(<DesktopDock {...props} steps={workflow(action)} />);
    }
    expect(dock).not.toHaveBeenCalled();
    rerender(<DesktopDock {...props} steps={workflow('run')} />);
    expect((await screen.findByRole('status')).textContent).toContain('Running saved steps');
    await waitFor(() => expect(dock).toHaveBeenLastCalledWith(true));
});

it('names the Settings action without displaying the entered value in the dock', async () => {
    const detail = JSON.stringify({ operation: 'type', app: 'Settings', control: 'Volume [123456abcdef]', value: 'private' });
    render(<DesktopDock {...props} steps={[{ ...step, detail }]} />);
    const status = await screen.findByRole('status');
    expect(status.textContent).toContain('Adjusting volume');
    expect(status.textContent).not.toMatch(/private|123456abcdef/);
});

it('mounts the controller before shrinking so the first compact frame has a Stop button', async () => {
    let firstFrame = false;
    dock.mockImplementationOnce(async () => {
        firstFrame = !!screen.queryByRole('button', { name: 'Stop' });
        return true;
    });
    render(<DesktopDock {...props} />);
    await waitFor(() => expect(dock).toHaveBeenCalledWith(true));
    expect(firstFrame).toBe(true);
});

it('keeps the chat usable when the window cannot compact', async () => {
    dock.mockResolvedValueOnce(false);
    render(<DesktopDock {...props} />);
    await waitFor(() => expect(dock).toHaveBeenCalledWith(true));
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull());
    expect(dock).toHaveBeenCalledTimes(1);
});

it('cannot reopen a completed controller when a late resize resolves', async () => {
    let done!: (ok: boolean) => void;
    dock.mockReturnValueOnce(new Promise<boolean>(resolve => { done = resolve; }));
    const { rerender } = render(<DesktopDock {...props} />);
    await waitFor(() => expect(dock).toHaveBeenCalledWith(true));
    rerender(<DesktopDock {...props} running={false} steps={[]} />);
    expect(dock).toHaveBeenLastCalledWith(false);
    done(true);
    await Promise.resolve();
    expect(screen.queryByRole('dialog')).toBeNull();
});

it('still moves aside if the covered renderer does not get animation frames', async () => {
    vi.stubGlobal('requestAnimationFrame', vi.fn(() => 9));
    vi.stubGlobal('cancelAnimationFrame', vi.fn());
    render(<DesktopDock {...props} />);
    await waitFor(() => expect(dock).toHaveBeenCalledWith(true));
    expect(dock).toHaveBeenCalledTimes(1);
    expect(window.cancelAnimationFrame).toHaveBeenCalledWith(9);
});

it('cancels a pending shrink if the user returns to chat before the resize', async () => {
    vi.useFakeTimers();
    try {
        render(<DesktopDock {...props} />);
        fireEvent.click(screen.getByRole('button', { name: 'Open chat' }));
        await vi.advanceTimersByTimeAsync(200);
        expect(dock).not.toHaveBeenCalledWith(true);
        expect(screen.queryByRole('dialog')).toBeNull();
    } finally {
        vi.useRealTimers();
    }
});

const documentStep = { ...step, detail: JSON.stringify({
    operation: 'controls', app: 'Document window', query: 'visual question',
}) };
const readProps = { ...props, previewSession: 'here', steps: [documentStep] };
const message: Message = {
    id: 12, session_id: 'here', role: 'assistant', created_at: '', rag_sources: null,
    agentSteps: [{ ...documentStep, active: false, success: true }],
    content: 'H6 · Formula =F6+G6 · Value 42',
};
const finished = { ...readProps, running: false, steps: [], lastMessage: message };

it.each([
    ['selection', true, true],
    ['', true, false],
    ['selection', false, false],
] as const)('previews a read followed by a menu only on success (%s, %s)', async (marker, success, visible) => {
    const detail = JSON.stringify({ operation: 'click', app: 'Test.xlsx', query: 'Data', display_read: marker || undefined });
    const call = { ...step, detail };
    const answer = {
        ...message, content: message.content + '\nThe Data menu is open.',
        agentSteps: [{ ...call, active: false, success }],
    };
    const { rerender } = render(<DesktopDock {...readProps} steps={[call]} />);
    await waitFor(() => expect(dock).toHaveBeenCalledWith(true));
    vi.useFakeTimers();
    try {
        rerender(<DesktopDock {...finished} lastMessage={answer} />);
        if (visible) {
            act(() => { vi.advanceTimersByTime(7600); });
            expect(screen.getByRole('status').textContent).toBe(answer.content);
            expect(dock).toHaveBeenCalledExactlyOnceWith(true);
            act(() => { vi.advanceTimersByTime(9500); });
        }
        expect(screen.queryByRole('dialog')).toBeNull();
        expect(dock.mock.calls).toEqual([[true], [false]]);
    } finally {
        vi.useRealTimers();
    }
});

it('aligns the two values in the dock and keeps the full result for screen readers', async () => {
    const detail = JSON.stringify({
        operation: 'controls', app: 'LibreOffice Calc', query: 'visual question', display_read: 'workbook_values',
    });
    const call = { ...step, detail };
    const text = 'Dispatch East.xlsx is higher by 13635. Dispatch West.xlsx D6 = 115 · Dispatch East.xlsx C4 = 13750';
    const reply = { ...message, content: text, agentSteps: [{ ...call, active: false, success: true }] };
    const { rerender } = render(<DesktopDock {...readProps} steps={[call]} />);
    await waitFor(() => expect(dock).toHaveBeenCalledWith(true));
    rerender(<DesktopDock {...finished} lastMessage={reply} />);
    const status = screen.getByRole('status', { name: text });
    expect([...status.querySelectorAll('bdi')].map(v => v.textContent)).toEqual(['13,635', '115', '13,750']);
    expect(screen.getByTitle('Dispatch West.xlsx · D6').textContent).toBe('Dispatch West');
    expect(status.querySelector('.is-higher span')?.textContent).toBe('Dispatch East');
    const long = text.replace(/Dispatch/g, 'Quarterly Inventory Reconciliation');
    rerender(<DesktopDock {...finished} lastMessage={{ ...reply, content: long }} />);
    const labels = [...screen.getByRole('status').querySelectorAll('.dock-distinct')];
    expect(labels.map(label => label.textContent)).toEqual(['West', 'East']);
    const updated = { ...reply, content: text + ' Warning.' };
    rerender(<DesktopDock {...finished} lastMessage={updated} />);
    expect(screen.getByRole('status').textContent).toBe(updated.content);
    expect(dock).toHaveBeenCalledTimes(1);
});

it('keeps the result beside the document without a second native resize, then restores', async () => {
    const { rerender } = render(<DesktopDock {...readProps} />);
    await waitFor(() => expect(dock).toHaveBeenCalledWith(true));
    vi.useFakeTimers();
    try {
        rerender(<DesktopDock {...finished} />);
        expect(screen.getByRole('status').textContent).toBe(message.content);
        expect(screen.queryByRole('button', { name: 'Stop' })).toBeNull();
        act(() => { vi.advanceTimersByTime(300); });
        const saved = { ...message, agentSteps: [{ ...documentStep, id: 902, timestamp: 54877, active: false, success: true }] };
        rerender(<DesktopDock {...finished} lastMessage={saved} />);
        expect(screen.getByRole('status').textContent).toBe(message.content);
        rerender(<DesktopDock {...finished} lastMessage={{ ...saved, id: 202 }} messageKey={message.id} />);
        act(() => { vi.advanceTimersByTime(7600); });
        expect(screen.getByRole('status').textContent).toBe(message.content);
        expect(dock).toHaveBeenCalledExactlyOnceWith(true);
        act(() => { vi.advanceTimersByTime(9000); });
        expect(screen.queryByRole('dialog')).toBeNull();
        expect(dock.mock.calls).toEqual([[true], [false]]);
        rerender(<DesktopDock {...finished} />);
        expect(screen.queryByRole('dialog')).toBeNull();
    } finally {
        vi.useRealTimers();
    }
});

it.each(['Escape', 'Dismiss', 'Open chat'])('returns to chat on %s after finishing without cancelling', async action => {
    const { rerender } = render(<DesktopDock {...readProps} />);
    await waitFor(() => expect(dock).toHaveBeenCalledWith(true));
    rerender(<DesktopDock {...finished} />);
    if (action === 'Escape') fireEvent(screen.getByRole('dialog'), new Event('cancel', { cancelable: true }));
    else fireEvent.click(screen.getByRole('button', { name: action }));
    expect(stop).not.toHaveBeenCalled();
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(dock).toHaveBeenLastCalledWith(false);
    rerender(<DesktopDock {...readProps} />);
    expect(screen.getByRole('button', { name: 'Stop' })).toBeTruthy();
});

it.each<Partial<Message>>([
    { role: 'user' }, { stopState: 'stopped' }, { failed: true }, { stalled: true },
    { session_id: 'elsewhere' }, { agentSteps: [] },
    { agentSteps: [{ ...documentStep, success: false, active: false }] },
    { agentSteps: [{ ...documentStep, success: true, active: false, timestamp: 2 }] },
    { agentSteps: [{ ...step, success: true, active: false }] },
])('never presents an unrelated or failed reply in the dock (%#)', async change => {
    const { rerender } = render(<DesktopDock {...readProps} />);
    await waitFor(() => expect(dock).toHaveBeenCalledWith(true));
    rerender(<DesktopDock {...finished} lastMessage={{ ...message, ...change }} />);
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(dock).toHaveBeenLastCalledWith(false);
});

it('cannot reopen for chat history, private replies or after switching sessions', async () => {
    const { rerender } = render(<DesktopDock {...finished} />);
    expect(screen.queryByRole('dialog')).toBeNull();
    rerender(<DesktopDock {...readProps} previewSession={undefined} />);
    await waitFor(() => expect(dock).toHaveBeenCalledWith(true));
    rerender(<DesktopDock {...finished} previewSession={undefined} />);
    expect(screen.queryByRole('dialog')).toBeNull();
    rerender(<DesktopDock {...readProps} />);
    await waitFor(() => expect(dock).toHaveBeenCalledTimes(3));
    rerender(<DesktopDock {...finished} />);
    expect(screen.getByRole('status').textContent).toBe(message.content);
    rerender(<DesktopDock {...finished} previewSession="other" />);
    rerender(<DesktopDock {...finished} />);
    expect(screen.queryByRole('dialog')).toBeNull();
});

it('shows only visible chat text and expires on another reply', async () => {
    const { rerender } = render(<DesktopDock {...readProps} />);
    await waitFor(() => expect(dock).toHaveBeenCalledWith(true));
    const reply = { ...message, content: '<think>internal</think>Visible answer' };
    rerender(<DesktopDock {...finished} lastMessage={reply} />);
    expect(screen.getByRole('status').textContent).toBe('Visible answer');
    rerender(<DesktopDock {...finished} lastMessage={{ ...reply, id: 67 }} />);
    expect(screen.queryByRole('dialog')).toBeNull();
});

it('does not shrink after a read that finished before the first compact frame', () => {
    const { rerender } = render(<DesktopDock {...readProps} />);
    rerender(<DesktopDock {...finished} />);
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(dock).not.toHaveBeenCalledWith(true);
});

it('gives the controller a paint before moving without scheduling a second resize', () => {
    const frames: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => frames.push(cb));
    render(<DesktopDock {...props} />);
    expect(screen.getByRole('button', { name: 'Stop' })).toBeTruthy();
    frames[0](0);
    expect(dock).not.toHaveBeenCalled();
    frames[1](16);
    expect(dock).toHaveBeenCalledExactlyOnceWith(true);
});
