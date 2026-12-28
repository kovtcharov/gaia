// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { DictationButton, dictationDraft, toPcm } from '../DictationButton';
import { dictate, prepareDictation } from '../../services/speechApi';

vi.mock('../../services/speechApi', () => ({ dictate: vi.fn(), prepareDictation: vi.fn() }));
vi.mock('../../stores/readAloudStore', () => ({ useReadAloudStore: { getState: () => ({ stop: vi.fn() }) } }));

afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

function setup() {
    const stop = vi.fn();
    const track = Object.assign(new EventTarget(), { stop });
    const stream = { getTracks: () => [track], getAudioTracks: () => [track] };
    const getUserMedia = vi.fn().mockResolvedValue(stream);
    vi.stubGlobal('navigator', { mediaDevices: { getUserMedia } });
    vi.stubGlobal('MediaRecorder', class {
        state = 'inactive';
        onstop?: () => void;
        start() { this.state = 'recording'; }
        stop() { this.state = 'inactive'; queueMicrotask(() => this.onstop?.()); }
    });
    return { stream, stop, getUserMedia };
}

it('repairs the spoken Flights date grid in a travel draft without altering dates or restrictions', () => {
    const trip = "Compare five night trips from Seattle to Las Vegas leaving February 6-8, 2027. Check the ";
    expect(dictationDraft(trip + "Google Flight State Grid. Don't book anything."))
        .toBe(trip + "Google Flights date grid. Don't book anything.");
    for (const other of ['Write Google Flight State Grid.', 'Show me the Google Flight State Grid.',
        trip + 'State Grid.', trip + 'Google Flights date grid.', 'Quote ' + trip + 'Google Flight State Grid.'])
        expect(dictationDraft(other)).toBe(other);
});

it('limits input and clips loud audio', () => {
    expect([...toPcm(new Float32Array([-2, 0, 2]))]).toEqual([-32767, 0, 32767]);
    expect(toPcm(new Float32Array(400000))).toHaveLength(400000);
    expect(toPcm(new Float32Array(960001))).toHaveLength(960000);
});

it('keeps recording past 20 seconds and flags the draft at the one-minute limit', async () => {
    vi.useFakeTimers();
    const { stop } = setup();
    vi.stubGlobal('OfflineAudioContext', class {
        async decodeAudioData() { return { getChannelData: () => new Float32Array(960000) }; }
    });
    vi.stubGlobal('Blob', class { async arrayBuffer() { return new ArrayBuffer(2); } });
    vi.mocked(dictate).mockResolvedValueOnce("Don't book anything.");
    const onText = vi.fn();
    render(<DictationButton onText={onText} />);
    await act(async () => { fireEvent.click(screen.getByRole('button')); });
    await act(async () => { await vi.advanceTimersByTimeAsync(23000); });
    expect(screen.getByText('0:37')).toBeTruthy();
    expect(stop).not.toHaveBeenCalled();
    await act(async () => { await vi.advanceTimersByTimeAsync(37000); });
    expect(stop).toHaveBeenCalled();
    expect(onText).toHaveBeenCalledWith("Don't book anything.");
    expect(screen.getByRole('alert').textContent).toContain('Check');
});

it('releases a microphone that opens after leaving the chat', async () => {
    const { stop } = setup();
    const onText = vi.fn();
    const view = render(<DictationButton onText={onText} />);
    fireEvent.click(screen.getByRole('button'));
    view.unmount();
    await waitFor(() => expect(stop).toHaveBeenCalled());
    expect(onText).not.toHaveBeenCalled();
});

it.each([
    'Open Calculator.',
    'First line\n second line\n\nSecond paragraph.',
])('keeps the editable transcript intact after a successful recording (%s)', async text => {
    const { stop } = setup();
    vi.stubGlobal('OfflineAudioContext', class {
        async decodeAudioData() { return { getChannelData: () => new Float32Array(16000) }; }
    });
    vi.stubGlobal('Blob', class { async arrayBuffer() { return new ArrayBuffer(2); } });
    vi.mocked(dictate).mockResolvedValueOnce(text);
    const onText = vi.fn();
    render(<DictationButton onText={onText} />);
    await act(async () => { fireEvent.click(screen.getByRole('button')); });
    await act(async () => { fireEvent.click(screen.getByRole('button')); });
    expect(stop).toHaveBeenCalled();
    expect(onText).toHaveBeenCalledWith(text);
});


function voiceSetup() {
    vi.useFakeTimers();
    const { stop, stream } = setup();
    const close = vi.fn();
    let level = 0;
    vi.stubGlobal('AudioContext', class {
        close = close;
        createMediaStreamSource() { return { connect: vi.fn() }; }
        createAnalyser() { return { getFloatTimeDomainData: (buf: Float32Array) => buf.fill(level) }; }
    });
    vi.stubGlobal('OfflineAudioContext', class {
        async decodeAudioData() { return { getChannelData: () => new Float32Array(16000) }; }
    });
    vi.stubGlobal('Blob', class { async arrayBuffer() { return new ArrayBuffer(2); } });
    vi.mocked(dictate).mockClear().mockResolvedValue('Open Calculator.');
    const onCommand = vi.fn();
    const onText = vi.fn();
    const view = render(<DictationButton onText={onText} onCommand={onCommand} />);
    const tick = async (ms: number, volume = 0) => {
        level = volume;
        await act(async () => { await vi.advanceTimersByTimeAsync(ms); });
    };
    const begin = () => act(async () => { fireEvent.click(screen.getByRole('button', { name: /Voice command/ })); });
    return { begin, stop, track: stream.getAudioTracks()[0], close, onCommand, onText, view, tick };
}

it.each([
    ['Compare the selected cells in East\n and West?', 'Compare the selected cells in East and West?'],
    ['In Calc, compare the selected cells in East and\r\n West.\n Which one is higher?',
        'In Calc, compare the selected cells in East and West. Which one is higher?'],
    ['In Slack,\nopen Files.', 'In Slack, open Files.'],
    ['Read A  B.\n\nNext paragraph.', 'Read A  B.\n\nNext paragraph.'],
    ['A\nB\nC', 'A B C'],
])('joins soft wraps in one automatic voice command (%s)', async (text, expected) => {
    const { begin, tick, onCommand, onText } = voiceSetup();
    vi.mocked(dictate).mockResolvedValue(text);
    await begin();
    await tick(400, 0.1);
    await tick(1600);
    expect(onCommand).toHaveBeenCalledExactlyOnceWith(expected);
    expect(onText).not.toHaveBeenCalled();
});

it('sends one voice command after speech and a pause, then releases the mic', async () => {
    const { begin, tick, onCommand, onText, stop, close } = voiceSetup();
    await begin();
    await tick(2200);
    await tick(500, 0.15);
    await tick(1200);
    expect(onCommand).not.toHaveBeenCalled();
    await tick(500, 0.1);
    await tick(1600);
    await tick(2000);
    expect(onCommand).toHaveBeenCalledExactlyOnceWith('Open Calculator.');
    expect(onText).not.toHaveBeenCalled();
    expect(stop).toHaveBeenCalled();
    expect(close).toHaveBeenCalledTimes(1);
});

it.each(['accept', 'edit', 'escape', 'draft'])('reviews an ambiguous spoken app name before acting (%s)', async mode => {
    const { begin, tick, onCommand, onText, view } = voiceSetup();
    const text = 'In Slack, open Files. Then switch claw to Code.';
    vi.mocked(dictate).mockResolvedValue(text);
    await begin();
    await tick(400, 0.1);
    await tick(1600);
    expect(onCommand).not.toHaveBeenCalled();
    if (mode === 'draft') {
        view.rerender(<DictationButton onText={onText} />);
        expect(screen.queryByText('Use Claude')).toBeNull();
    }
    if (mode === 'escape') fireEvent.keyDown(screen.getByText('Edit transcript'), { key: 'Escape' });
    else fireEvent.click(screen.getByText(mode === 'accept' ? 'Use Claude' : 'Edit transcript'));
    if (mode === 'accept') expect(onCommand).toHaveBeenCalledExactlyOnceWith(text.replace('claw', 'Claude'));
    else {
        expect(onText).toHaveBeenCalledExactlyOnceWith(text);
        expect(onCommand).not.toHaveBeenCalled();
    }
});

it.each([
    ['In Cloud, open chats. Then open home in Slack and check for threads. Use the mouse.', 'Cloud'],
    ['Please switch cloud to Code.', 'cloud'],
    ['Open Chats in Claw.', 'Claw'],
    ['Switch to activity in Slack, then switch to code in clod.', 'clod'],
    ['In Clod, switch to Code.', 'Clod'],
    ['Go to the Chats tab in Cloud.', 'Cloud'],
])('offers a correction only for the spoken app name in %s', async (text, heard) => {
    const { begin, tick, onCommand } = voiceSetup();
    vi.mocked(dictate).mockResolvedValue(text);
    await begin();
    await tick(400, 0.1);
    await tick(1600);
    expect(onCommand).not.toHaveBeenCalled();
    expect(screen.getByText(heard, { selector: 'del' })).toBeVisible();
    fireEvent.click(screen.getByText('Use Claude'));
    expect(onCommand).toHaveBeenCalledExactlyOnceWith(text.replace(heard, 'Claude'));
});

it.each(['Open cloud storage.', 'In Cloud, open files.', 'Switch Claude to Code.', 'Open Notepad. Type switch claw to code.', 'Switch Claw to settings.',
    'Switch to code in cloud storage.', 'In Slack, type switch to Code in clod.', 'Switch to Files in clod.'])(
    'leaves other commands unchanged (%s)', async text => {
        const { begin, tick, onCommand } = voiceSetup();
        vi.mocked(dictate).mockResolvedValue(text);
        await begin();
        await tick(400, 0.1);
        await tick(1600);
        expect(onCommand).toHaveBeenCalledExactlyOnceWith(text);
    }
);

it('prepares recognition once after speech without waiting for it to finish', async () => {
    vi.mocked(prepareDictation).mockClear().mockReturnValueOnce(new Promise<void>(() => {}));
    const { begin, tick, onCommand } = voiceSetup();
    await begin();
    await tick(1000);
    expect(prepareDictation).not.toHaveBeenCalled();
    await tick(600, 0.1);
    expect(prepareDictation).toHaveBeenCalledExactlyOnceWith();
    await tick(1800);
    expect(onCommand).toHaveBeenCalledExactlyOnceWith('Open Calculator.');
});

it('explains a long local transcription and drops a late command after cancellation', async () => {
    const { begin, tick, onCommand, onText } = voiceSetup();
    let finish!: (text: string) => void;
    vi.mocked(dictate).mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    await begin();
    await tick(400, 0.1);
    await tick(1700);
    expect(screen.getByRole('status')).toHaveTextContent('Transcribing locally');
    await tick(4200);
    expect(screen.getByRole('status')).toHaveTextContent('Waiting for local speech');
    expect(dictate).toHaveBeenCalledTimes(1);
    const signal = vi.mocked(dictate).mock.calls[0][1];
    fireEvent.click(screen.getByRole('button', { name: 'Cancel dictation' }));
    expect(signal.aborted).toBe(true);
    await act(async () => { finish('Open Calculator.'); });
    expect(screen.queryByRole('status')).not.toBeInTheDocument();
    expect(onCommand).not.toHaveBeenCalled();
    expect(onText).not.toHaveBeenCalled();
});

it('allows an early send only after hearing speech and sends only once', async () => {
    const { begin, tick, onCommand } = voiceSetup();
    await begin();
    await tick(1500);
    expect(screen.getByText('Send now')).toBeDisabled();
    await tick(300, 0.1);
    fireEvent.click(screen.getByText('Send now'));
    await tick(50);
    expect(onCommand).toHaveBeenCalledExactlyOnceWith('Open Calculator.');
    await tick(2000);
    expect(dictate).toHaveBeenCalledTimes(1);
    expect(vi.mocked(dictate).mock.calls[0][2]).toBe(true);
});

it.each(['mute', 'ended'])('never interprets microphone %s as end of speech', async event => {
    const { begin, tick, track, onCommand, onText, stop } = voiceSetup();
    await begin();
    await tick(500, 0.1);
    await tick(1400);
    act(() => { track.dispatchEvent(new Event(event)); });
    await tick(2000);
    expect(stop).toHaveBeenCalled();
    expect(screen.getByRole('alert')).toBeTruthy();
    expect(dictate).not.toHaveBeenCalled();
    expect(onCommand).not.toHaveBeenCalled();
    expect(onText).not.toHaveBeenCalled();
});

it('keeps the transcript editable if a draft appears while speaking', async () => {
    const { begin, tick, onCommand, onText, view } = voiceSetup();
    await begin();
    await tick(500, 0.1);
    view.rerender(<DictationButton onText={onText} />);
    await tick(1600);
    expect(onCommand).not.toHaveBeenCalled();
    expect(onText).toHaveBeenCalledWith('Open Calculator.');
    expect(vi.mocked(dictate).mock.calls[0][2]).toBe(false);
});

it.each(['cancel', 'quiet', 'leave'])('does not send or transcribe on %s', async (mode) => {
    const { begin, tick, onCommand, onText, view, stop } = voiceSetup();
    await begin();
    if (mode === 'cancel') fireEvent.click(screen.getByRole('button', { name: /Cancel/ }));
    if (mode === 'leave') view.unmount();
    await tick(11000);
    expect(stop).toHaveBeenCalled();
    expect(dictate).not.toHaveBeenCalled();
    expect(onCommand).not.toHaveBeenCalled();
    expect(onText).not.toHaveBeenCalled();
});
