// Copyright(C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

import type { AgentStep } from '../types';
import { desktopOperation, isRowFilter, isWeekendComparison } from './agentActivity.core';
import { workbookPreview } from './workbookPreview.core';

export { readsAloudWhenDone } from './autoReadAloud.core';

// A voice can blend consecutive initials across the word "to". Keep
// the exact airport for cities served by multiple airports.
const spokenAirports: Record<string, string> = {
    SEA: 'Seattle Tacoma', LAS: 'Las Vegas Harry Reid', LAX: 'Los Angeles International',
    SFO: 'San Francisco International', JFK: 'New York Kennedy', LGA: 'New York LaGuardia',
    ORD: "Chicago O'Hare", MDW: 'Chicago Midway', EWR: 'Newark Liberty',
    DFW: 'Dallas Fort Worth', DAL: 'Dallas Love Field', DEN: 'Denver International',
};

function spokenRoute(from: string, to: string): string {
    const airport = (code: string) => spokenAirports[code] ?? code.split('').join(', ');
    return airport(from) + ' to ' + airport(to);
}

// Only shorten a complete, machine-formatted comparison. Preserve extra
// notes, partial results and ambiguous rows by reading the original instead.
function spokenWeekend(content: string): string {
    const [header, verified, table, note, ...extra] = content.split('\n\n');
    const trip = /^Google Flights · ([A-Z]{3} to [A-Z]{3}) round trip · ([A-Z][a-z]{2} \d{4}) departures$/.exec(header);
    const count = /^Verified ([6-9]|10) of \1 three-night trips \(Thu–Sun or Fri–Mon\)\.$/.exec(verified);
    const caveat = 'Listing prices are the lowest I saw when the grid was unavailable. Fares may change.';
    if (!trip || !count || !table || extra.length || (note !== undefined && note !== caveat)) return content;
    const fares = new Map<string, number>();
    let listing = false;
    for (const line of table.split('\n')) {
        const row = /^- ([A-Z][a-z]{2} \d{1,2} to [A-Z][a-z]{2} \d{1,2}) — USD ([1-9]\d{0,4})( \(listing\))?$/.exec(line);
        if (!row || fares.has(row[1])) return content;
        fares.set(row[1], Number(row[2]));
        listing ||= !!row[3];
    }
    if (fares.size !== Number(count[1]) || listing !== !!note) return content;
    const low = Math.min(...fares.values());
    const best = [...fares.keys()].filter(dates => fares.get(dates) === low);
    const tie = best.length > 1 ? ' and ' + (best.length - 1) + ' other ' + (best.length === 2 ? 'weekend' : 'weekends') : '';
    return header.replace(trip[1], spokenRoute(trip[1].slice(0, 3), trip[1].slice(-3))) + '\nOf ' + fares.size + ' three-night trips, the lowest was '
        + low + ' dollars for ' + best[0] + tie + '. ' + (note || 'Fares may change.') + ' The comparison is in chat.';
}

// Automatic playback only. Leave the written reply and manual Read Aloud
// intact, including for people who want every label read back to them.
export function automaticSpeech(content: string, steps: AgentStep[], request: string): string {
    if (!request || /\b(all|each|every|everything|entire|full|verbatim|exactly|complete|enumerate|list|individually|one by one|read aloud)\b/i.test(request)
        || content.includes('~~~') || content.includes('```')) return content;
    const pair = workbookPreview(content, steps);
    if (pair && !/\b(read|recite|details?|breakdown|address(?:es)?|references?|values?|numbers?|lower|smaller|less)\b/i.test(request)) {
        return pair.higher ? pair.higher.name + ' is higher by ' + pair.difference + '.'
            : 'Both values are equal at ' + pair.rows[0].amount + '.';
    }
    const desktop = steps.filter(step => step.type === 'tool' && step.tool === 'pc_app');
    if (desktop.length === 1 && desktop[0].success && !desktop[0].active && !desktop[0].skipped
        && isRowFilter(desktop[0].detail) && !/\b(read|total|save|saving|details|breakdown)\b/i.test(request)) {
        // Only shorten the exact native success receipt. Keep any extra warning intact.
        const receipt = /^([a-zA-Z][a-zA-Z0-9_]* filtered to [a-zA-Z0-9_ -]+)\. ([1-9][\d,]*) of [1-9][\d,]* rows are visible\. I left the workbook open without saving\.$/.exec(content);
        if (receipt) return receipt[1] + '. ' + receipt[2] + (receipt[2] === '1' ? ' row visible.' : ' rows visible.');
    }
    if (desktop.length === 1 && desktop[0].success && desktopOperation(desktop[0].detail) === '_open'
        && !/\b(read|recite|details|detailed|breakdown|times|airlines|table)\b/i.test(request)) {
        // The native listing answer already names the low fare and nonstop
        // in prose. Keep every caveat and leave the full table on screen.
        const [heading, summary, table, ...extra] = content.split('\n\n');
        const route = /^\*\*([A-Z]{3}) to ([A-Z]{3}) · ([A-Z][a-z]{2} \d\d? to [A-Z][a-z]{2} \d\d?, \d{4})\*\*$/.exec(heading);
        const fare = /^Lowest listed round trip was \*\*(\$[1-9]\d{0,5})\*\* on /.exec(summary);
        const rows = table?.split('\n') ?? [];
        // A price-only reply has no table. Pronounce the same airports
        // and prices without dropping any of its text.
        const validTable = rows.length >= 3 && rows.length <= 7
            && rows[0] === '| Airline | Depart | Arrive | Stops | Round trip |' && rows[1] === '|---|---|---|---|---:|'
            && !!fare && rows[2].endsWith(' | ' + fare[1] + ' |')
            && rows.slice(2).every(row => /^\| [a-zA-Z0-9 &'.-]+ \| \d\d?:\d\d [AP]M \| \d\d?:\d\d [AP]M(?: \([+-]\dd\))? \| (?:Nonstop|\d stops?) \| \$\d+ \|$/.test(row));
        if (route && fare && !extra.length && (table === undefined || validTable)) {
            return spokenRoute(route[1], route[2]) + ', ' + route[3]
                + '. ' + summary.replace(/\*\*\$(\d+)\*\*/g, '$1 dollars');
        }
    }
    if (desktop.length === 1 && desktop[0].success && isWeekendComparison(desktop[0].detail)
        && !/\b(read|recite|details|detailed|breakdown)\b/i.test(request)) return spokenWeekend(content);
    if (!desktop.some(step => desktopOperation(step.detail) === '_controls')
        || desktop.some(step => step.success === false || !['_controls', '_find'].includes(desktopOperation(step.detail)))) return content;

    // Only compact a whole group of plain English labels. Keep surrounding
    // prose (including caveats and selected controls) exactly as written.
    const lines = content.split('\n');
    for (let i = 0; i < lines.length; i++) {
        const heading = lines[i].replace(/[*#]/g, '').trim().replace(/\s+/g, ' ');
        const group = /^(?:drawing )?(tools|shapes|icons|buttons)(?: group)?(?: \((\d+) \1\)| (\([^()]+\)))?:?$/i.exec(heading);
        if (!group) continue;
        let end = i + 1;
        if (lines[end]?.trim() === '') end++;
        const labels: string[] = [];
        while (end < lines.length && /^[-*+] /.test(lines[end])) {
            for (const label of lines[end++].slice(2).split(',')) labels.push(label.trim());
        }
        if (labels.length < 10 || new Set(labels).size !== labels.length || (group[2] && Number(group[2]) !== labels.length)
            || (end < lines.length && lines[end].trim() !== '')
            || labels.some(label => !/^[A-Z][a-z-]*(?: [A-Za-z-]+){0,3}$/.test(label)
                || /\b(selected|active|disabled|enabled|missing|unavailable|not|failed|warning)\b/i.test(label))) continue;
        const note = group[3] ? group[3].slice(1, -1) + '. ' : '';
        lines[i] = note + 'The chat lists ' + labels.length + ' ' + group[1].toLowerCase() + ', including '
            + labels[0] + ', ' + labels[1] + ' and ' + labels[2] + '.';
        lines.fill('', i + 1, end);
        i = end - 1;
    }
    return lines.join('\n');
}
