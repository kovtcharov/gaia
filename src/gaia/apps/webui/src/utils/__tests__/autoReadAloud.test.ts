// Copyright(C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

import { describe, expect, it } from 'vitest';
import type { AgentStep, Message } from '../../types';
import { automaticSpeech, readsAloudWhenDone } from '../autoReadAloud';

const reply = (over: Partial<Message> = {}): Message => ({
    id: 7,
    session_id: 's',
    role: 'assistant',
    content: 'Here is a short answer. It has two sentences.',
    created_at: '2026-11-05T00:00:00Z',
    rag_sources: null,
    ...over,
});

const errorStep = (detail: string): AgentStep => ({
    id: 1, type: 'error', label: 'Error', detail, active: false, timestamp: 0,
} as AgentStep);

describe('automaticSpeech', () => {
    const controls: AgentStep = {
        id: 1, type: 'tool', label: 'Tool', active: false, timestamp: 0, tool: 'pc_app',
        success: true, detail: JSON.stringify({ operation: 'controls', app: 'Paint' }),
    };
    const pair = { ...controls, detail: JSON.stringify({
        operation: 'controls', app: 'LibreOffice Calc', query: 'visual question', display_read: 'workbook_values',
    }) };
    const compare = 'Compare the selected cells in East.xlsx and West.xlsx.';
    const result = 'East.xlsx is higher by 13635. East.xlsx C4 = 13750 · West.xlsx D6 = 115';

    it('speaks the verified comparison once, including the right winner and decimal precision', () => {
        expect(automaticSpeech(result, [pair], compare)).toBe('East is higher by 13,635.');
        const reversed = 'West.xlsx is higher by 0.03. East.xlsx C4 = -1.12 · West.xlsx D6 = -1.09';
        expect(automaticSpeech(reversed, [pair], compare)).toBe('West is higher by 0.03.');
        const same = 'Both values are equal. East.xlsx C4 = 1234.00 · West.xlsx D6 = 1234';
        expect(automaticSpeech(same, [pair], compare)).toBe('Both values are equal at 1,234.00.');
        const precise = 'East.xlsx is higher by 0.00000001. East.xlsx C4 = 999999999999999.00000001 · West.xlsx A1 = 999999999999999';
        expect(automaticSpeech(precise, [pair], compare)).toBe('East is higher by 0.00000001.');
        const similar = 'Cost.ods is higher by 2. Cost.ods C4 = 5 · Cost.xlsx D6 = 3';
        expect(automaticSpeech(similar, [pair], compare)).toBe('Cost.ods is higher by 2.');
    });

    it('keeps estimates, warnings, mismatches and requests for full detail intact', () => {
        for (const text of [
            result + ' Check these numbers.', result + '\nWarning', result + ' · Other.xlsx D1 = 7',
            result.replace('13635', '13636'), result.replace('higher by 13635', 'higher by about 13635'),
            result.replace('East.xlsx is', 'West.xlsx is'), result.replace('West.xlsx', 'east.xlsx'),
            result.replace('C4', 'C0'), result.replace('115', '1e5'), result.replace('D6', 'D6:D10'),
            'Both values are equal. East.xlsx C4 = 0 · West.xlsx D6 = 1',
        ]) expect(automaticSpeech(text, [pair], compare)).toBe(text);
        for (const extra of [' Give both values.', ' Include the address.', ' Include each address.', ' Read aloud.', ' Which is lower?']) {
            expect(automaticSpeech(result, [pair], compare + extra)).toBe(result);
        }
        for (const steps of [
            [controls], [pair, controls], [{ ...pair, skipped: true }], [{ ...pair, success: false }],
            [{ ...pair, active: true }], [{ ...pair, declined: true }], [{ ...pair, refused: true }],
            [{ ...pair, detail: pair.detail.replace('workbook_values', 'workbook_formulas') }],
        ]) expect(automaticSpeech(result, steps, compare)).toBe(result);
    });

    it('speaks the selected filter and count while preserving warnings and requests for detail', () => {
        const step = { ...controls, detail: 'operation: filter_rows' };
        const request = 'Now switch to Saudi Arabia.';
        const text = 'Country filtered to Saudi Arabia. 10 of 541,909 rows are visible. I left the workbook open without saving.';
        expect(automaticSpeech(text, [step], request)).toBe('Country filtered to Saudi Arabia. 10 rows visible.');
        expect(automaticSpeech(text.replace('10 of', '1 of'), [{ ...step, detail: '{"operation":"filter_rows"}' }], request))
            .toBe('Country filtered to Saudi Arabia. 1 row visible.');
        for (const other of [controls, { ...step, success: false }, { ...step, skipped: true }])
            expect(automaticSpeech(text, [other], request)).toBe(text);
        expect(automaticSpeech(text, [step], 'Read the total')).toBe(text);
        expect(automaticSpeech(text + ' Check the sheet.', [step], request)).toBe(text + ' Check the sheet.');
    });
    it('speaks verified listing prose without reciting the table unless requested', () => {
        const step = { ...controls, detail: '{"operation":"open","query":"Google Flights"}' };
        const text = '**SEA to LAS · Feb 25 to Feb 28, 2027**\n\n'
            + 'Lowest listed round trip was **$112** on Frontier at 9:31 PM, nonstop. The Cheapest tab was still loading.\n\n'
            + '| Airline | Depart | Arrive | Stops | Round trip |\n|---|---|---|---|---:|\n'
            + '| Frontier | 9:31 PM | 12:21 AM (+1d) | Nonstop | $112 |';
        const speak = (s: string) => automaticSpeech(s, [step], 'Show me flight listings');
        expect(speak(text)).toBe('Seattle Tacoma to Las Vegas Harry Reid, Feb 25 to Feb 28, 2027. Lowest listed round trip was 112 dollars on Frontier at 9:31 PM, nonstop. The Cheapest tab was still loading.');
        const brief = text.split('\n\n|')[0].replace(', nonstop.', ', 1 stop. Lowest nonstop I saw was **$158** on West at 5:00 AM.');
        expect(speak(brief)).toBe('Seattle Tacoma to Las Vegas Harry Reid, Feb 25 to Feb 28, 2027. Lowest listed round trip was 112 dollars on Frontier at 9:31 PM, 1 stop. Lowest nonstop I saw was 158 dollars on West at 5:00 AM. The Cheapest tab was still loading.');
        expect(speak(brief + '\n\nCheck the dates.')).toBe(brief + '\n\nCheck the dates.');
        expect(speak(text.replace('SEA to LAS', 'LGA to XYZ'))).toContain('New York LaGuardia to X, Y, Z, Feb');
        for (const s of [text + '\nMore.', text.replace('$112', '$100'), text + '\n\nCaution.'])
            expect(speak(s)).toBe(s);
        expect(automaticSpeech(text, [step], 'Read all flights')).toBe(text);
        expect(automaticSpeech(text, [{ ...step, success: false }], 'Show me flights')).toBe(text);
    });
    it('speaks the minimum and ties only for complete weekend comparisons', () => {
        const step = { ...controls, detail: '{"operation":"weekend_fares"}' };
        const content = 'Google Flights · SEA to LAS round trip · Feb 2027 departures\n\n'
            + 'Verified 8 of 8 three-night trips (Thu–Sun or Fri–Mon).\n\n'
            + [4, 5, 11, 12, 18, 19, 25, 26].map(day => '- Feb ' + day + ' to '
                + (day === 26 ? 'Mar 1' : 'Feb ' + (day + 3)) + ' — USD ' + (day % 5 ? 112 : 93) + ' (listing)').join('\n')
            + '\n\nListing prices are the lowest I saw when the grid was unavailable. Fares may change.';
        const speak = (text: string) => automaticSpeech(text, [step], 'Compare prices');
        expect(speak(content)).toContain('93 dollars for Feb 5 to Feb 8 and 1 other weekend.');
        expect(speak(content)).toContain('Seattle Tacoma to Las Vegas Harry Reid round trip');
        expect(speak(content)).toContain('Listing prices');
        for (const text of [content.replace('8 of', '7 of'), content + ' More.', content.replace('Feb 4 to Feb 7', 'Feb 5 to Feb 8'),
            content.replace('112', 'unknown'), content.replace('8 of 8', '9 of 9')]) expect(speak(text)).toBe(text);
        expect(automaticSpeech(content, [step], 'Read every price')).toBe(content);
        expect(automaticSpeech(content, [{ ...step, success: false }], 'Compare')).toBe(content);
    });

    const request = 'Which shapes are visible in Paint?';
    const labels = '- Line, Curve\n- Oval, Rectangle, Rounded rectangle, Polygon\n- Right arrow, Up arrow, Heart, Lightning';
    const content = '**Shapes group** (10 shapes)\n' + labels + '\n\nSelected: Rectangle.';
    const speak = (text: string) => automaticSpeech(text, [controls], request);

    it('keeps the selection and tells the listener where to find the full inventory', () => {
        expect(speak(content).trimEnd()).toMatch(/^The chat lists 10 shapes, including Line, Curve and Oval\.\s+Selected: Rectangle\.$/);
        expect(speak(content.replace('group** (10 shapes)', '** (read without clicking)\n')))
            .toContain('read without clicking. The chat lists 10 shapes');
    });

    it('preserves short, ambiguous, annotated or mismatched groups', () => {
        for (const raw of [content.replace('10 shapes', '12 shapes'), content.replace('Lightning', 'Lightning selected'),
            content.replace('Heart', 'Heart (disabled)'), content.replace('Shapes', 'Prices'),
            content.replace('10 shapes', '9 shapes').replace(', Lightning', ''), '~~~\n' + content + '\n~~~']) {
            expect(speak(raw)).toBe(raw);
        }
    });

    it('keeps full readings for explicit requests, reattachments and non-inspection turns', () => {
        for (const text of ['', 'Tell me every shape', 'Read the full list', 'Name them all']) {
            expect(automaticSpeech(content, [controls], text)).toBe(content);
        }
        for (const steps of [[], [controls, { ...controls, detail: 'operation: click' }],
            [{ ...controls, success: false }], [{ ...controls, tool: 'read_file' }]]) {
            expect(automaticSpeech(content, steps, request)).toBe(content);
        }
    });
});

describe('readsAloudWhenDone', () => {
    it('reads a finished answer', () => {
        expect(readsAloudWhenDone(reply())).toBe(true);
    });

    it('skips an empty or stopped answer', () => {
        expect(readsAloudWhenDone(reply({ content: '  ' }))).toBe(false);
        expect(readsAloudWhenDone(reply({ stopState: 'stopped' }))).toBe(false);
    });

    it('skips an answer that is only code', () => {
        expect(readsAloudWhenDone(reply({ content: '```python\nprint("hello")\n```' }))).toBe(false);
    });

    it('skips a turn that failed', () => {
        expect(readsAloudWhenDone(reply({ failure: 'model_server_down' }))).toBe(false);
        expect(readsAloudWhenDone(reply({ failed: true }))).toBe(false);
    });

    it('skips an answer that is only the agent error', () => {
        const text = "Agent error: Requested device 'gpu' is not available on this host (detected: []).";
        expect(readsAloudWhenDone(reply({ content: text, agentSteps: [errorStep(text)] }))).toBe(false);
    });

    it('skips an answer that reads as an error', () => {
        expect(readsAloudWhenDone(reply({ content: 'Error: connection refused' }))).toBe(false);
    });

    it('reads an answer that only quotes a tool error', () => {
        const steps = [errorStep('File not found: notes.txt')];
        expect(readsAloudWhenDone(reply({ content: 'I could not find notes.txt, so I searched instead.', agentSteps: steps }))).toBe(true);
    });
});
