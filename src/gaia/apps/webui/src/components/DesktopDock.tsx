// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Maximize2, Square } from 'lucide-react';
import { useT } from '../i18n/useT';
import { useEscapeLayer } from '../hooks/useEscapeToClose';
import type { AgentStep } from '../types';
import { desktopOperation, desktopProgress } from '../utils/agentActivity.core';
import { log } from '../utils/logger';
import { DesktopProgress } from './DesktopProgress';
import { GaiaEyes } from './GaiaEyes';
import './DesktopDock.css';

export function DesktopDock({ running, waiting, steps, stop, stopping }: {
    running: boolean; waiting: boolean; steps: AgentStep[]; stop: () => void; stopping: boolean;
}) {
    const t = useT();
    const [expanded, setExpanded] = useState(false);
    const [declined, setDeclined] = useState(false);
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
    const active = !!step && !expanded && !waiting && !stopping && usesDesktop &&
        (step.active || step.success === true);
    const visible = !!(active && status && !declined);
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
            void dock(true).then(ok => { if (!disposed && !ok) setDeclined(true); })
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

    if (!visible || !status) return null;
    const expand = () => setExpanded(true);
    return createPortal(
        <dialog ref={dialog} className="desktop-dock" aria-label="GAIA" onCancel={e => { e.preventDefault(); stop(); }}>
            <header><GaiaEyes phase="brain" /> GAIA</header>
            <section>
                <DesktopProgress {...status} open={false} toggle={expand} />
                <button type="button" onClick={expand} aria-label={t('mem.conv.openChat')} title={t('mem.conv.openChat')}>
                    <Maximize2 size={16} />
                </button>
                <button type="button" className="dock-stop" onClick={stop} aria-label={t('composer.stop')} title={t('composer.stop')}>
                    <Square size={12} fill="currentColor" />
                </button>
            </section>
        </dialog>, document.body,
    );
}
