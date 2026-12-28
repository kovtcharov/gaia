// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Maximize2, Square, X } from 'lucide-react';
import { useT } from '../i18n/useT';
import { useEscapeLayer } from '../hooks/useEscapeToClose';
import type { AgentStep, Message } from '../types';
import { desktopOperation, desktopProgress, isDocumentRead } from '../utils/agentActivity.core';
import { log } from '../utils/logger';
import { cleanToolCallContent } from '../utils/toolCallContent';
import { workbookPreview } from '../utils/workbookPreview.core';
import { DesktopProgress } from './DesktopProgress';
import { GaiaEyes } from './GaiaEyes';
import './DesktopDock.css';

function readKey(session: string, step: AgentStep): string {
    return JSON.stringify([session, step.id, step.timestamp]);
}

// Match the step that actually caused this window to compact. Chat history,
// a new session or a late result from another tool cannot open a preview.
function finishedRead(session: string | undefined, message: Message | undefined, key: string, saved: string): string {
    if (!key || !session || message?.session_id !== session || message.role !== 'assistant' ||
        message.stopState || message.failed || message.stalled || message.cards?.length) return '';
    if (key !== saved) {
        const tools = message.agentSteps?.filter(s => s.type === 'tool') ?? [];
        const last = tools[tools.length - 1];
        if (!last || !last.success || last.active || !isDocumentRead(last) || readKey(session, last) !== key) return '';
    }
    return cleanToolCallContent(message.content).trim();
}

// Give the distinct part of the two names first claim on the available
// width. Only the common prefix should shrink on a narrow display.
function WorkbookName({ name, other }: { name: string; other: string }) {
    let shared = 0;
    while (shared < Math.min(name.length, other.length) &&
        name[shared].toLowerCase() === other[shared].toLowerCase()) shared++;
    const boundary = name.slice(0, shared).lastIndexOf(' ') + 1;
    const cut = Math.max(0, boundary, shared - 5);
    return <>{cut > 0 && <span className="dock-common">{name.slice(0, cut)}</span>}
        <span className="dock-distinct">{name.slice(cut)}</span></>;
}

export function DesktopDock({ running, waiting, steps, stop, stopping, previewSession, lastMessage, messageKey }: {
    running: boolean; waiting: boolean; steps: AgentStep[]; stop: () => void; stopping: boolean;
    previewSession?: string; lastMessage?: Message; messageKey?: number;
}) {
    const t = useT();
    const [expanded, setExpanded] = useState(false);
    const [declined, setDeclined] = useState(false);
    const [compacted, setCompacted] = useState(false);
    const dialog = useRef<HTMLDialogElement>(null);
    const dock = window.gaiaAPI?.computerUse?.dock;
    const recent = running && dock ? steps.filter(s => s.type === 'tool').slice(-3) : [];
    const latest = recent[recent.length - 1];
    const step = latest?.tool === 'pc_app' ? latest : undefined;
    let start = recent.length - 1;
    while (start > 0 && recent[start - 1].tool === 'pc_app') start--;
    const status = step && desktopProgress(recent.slice(start), waiting, t);
    const operation = desktopOperation(step?.detail);
    const usesDesktop = operation !== '_find' && (!operation.startsWith('_workflow_') || operation === '_workflow_run');
    const working = !!step && !expanded && !waiting && !stopping && usesDesktop &&
        (step.active || step.success === true);
    const [reading, setReading] = useState('');
    const read = working && previewSession && isDocumentRead(step) ? readKey(previewSession, step) : '';
    // After live validation, follow the same chat row through the server
    // refresh. The saved steps have different IDs and a different clock.
    const saved = lastMessage ? JSON.stringify([previewSession, messageKey ?? lastMessage.id]) : '';
    const answer = running || waiting || stopping || expanded || declined || !compacted || !dock
        ? '' : finishedRead(previewSession, lastMessage, reading, saved);
    const active = !!(working || answer);
    const visible = !!(active && (status || answer) && !declined);
    useLayoutEffect(() => {
        setReading(answer ? saved : visible ? read : '');
    }, [visible, read, answer, saved]);
    useEffect(() => {
        if (!answer) return;
        const timer = window.setTimeout(() => setReading(''), Math.min(16000, 8000 + answer.length * 40));
        return () => window.clearTimeout(timer);
    }, [answer]);
    useEscapeLayer(visible);

    // The final stream update can clear steps before the dock effect cleans
    // up. Remember the last confirmed flight observation across that update.
    const beside = useRef(false);
    useLayoutEffect(() => {
        if (waiting || stopping || expanded) beside.current = false;
        else if (running && latest) beside.current = !!step?.desktopObservation && step.success === true;
    }, [running, latest, step, waiting, stopping, expanded]);
    useEffect(() => { if (!running) setExpanded(false); }, [running]);
    useEffect(() => {
        if (!active || !dock) return;
        let disposed = false;
        // Paint the controller before the window shrinks. A covered page
        // can have its animation frames suspended, so bound the wait.
        const compact = () => {
            window.clearTimeout(timer);
            window.cancelAnimationFrame(frame);
            void dock(true).then(ok => {
                if (disposed) return;
                if (ok) setCompacted(true);
                else setDeclined(true);
            })
                .catch(err => {
                    if (!disposed) setDeclined(true);
                    log.stream.error('Unable to compact the desktop window', err);
                });
        };
        const timer = window.setTimeout(compact, 96);
        let frame = window.requestAnimationFrame(() => {
            // The first callback runs before Chromium submits its frame.
            frame = window.requestAnimationFrame(compact);
        });
        return () => {
            disposed = true;
            window.cancelAnimationFrame(frame);
            window.clearTimeout(timer);
            setDeclined(false);
            setCompacted(false);
            const restore = beside.current ? dock(false, true) : dock(false);
            beside.current = false;
            void restore.catch(err => log.stream.error('Unable to restore the desktop window', err));
        };
    }, [active, dock]);
    useLayoutEffect(() => {
        const el = dialog.current;
        if (!visible || !el) return;
        el.showModal();
        return () => el.close();
    }, [visible]);

    if (!visible) return null;
    const pair = answer && workbookPreview(answer, lastMessage?.agentSteps);
    const dismiss = () => setReading('');
    const expand = () => answer ? dismiss() : setExpanded(true);
    return createPortal(
        <dialog ref={dialog} className="desktop-dock" aria-label="GAIA" onCancel={e => { e.preventDefault(); if (answer) dismiss(); else stop(); }}>
            <header><GaiaEyes phase={answer ? 'check' : 'brain'} /> GAIA</header>
            <section>
                {pair ? <div className="dock-answer dock-comparison" role="status" aria-label={answer}>
                    <div aria-hidden="true"><span>{t('activity.valueDifference')}</span><bdi>{pair.difference}</bdi></div>
                    {pair.rows.map((cell, index) => <div key={cell.file} aria-hidden="true"
                        className={cell === pair.higher ? 'is-higher' : undefined}>
                        <span className="dock-file" dir="auto" title={cell.file + ' · ' + cell.address}>
                            <WorkbookName name={cell.name} other={pair.rows[1 - index].name} />
                        </span>
                        <bdi dir="ltr">{cell.amount}</bdi>
                    </div>)}
                </div> : answer ? <span className="dock-answer" role="status" dir="auto">{answer}</span>
                    : status && <DesktopProgress {...status} open={false} toggle={expand} />}
                <button type="button" onClick={expand} aria-label={t('mem.conv.openChat')} title={t('mem.conv.openChat')}>
                    <Maximize2 size={16} />
                </button>
                {answer ?
                    <button type="button" onClick={dismiss} aria-label={t('banner.dismiss')} title={t('banner.dismiss')}>
                        <X size={16} />
                    </button> :
                    <button type="button" className="dock-stop" onClick={stop} aria-label={t('composer.stop')} title={t('composer.stop')}>
                        <Square size={12} fill="currentColor" />
                    </button>
                }
            </section>
        </dialog>, document.body,
    );
}
