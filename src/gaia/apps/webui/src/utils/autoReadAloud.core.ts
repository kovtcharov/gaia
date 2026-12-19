// Copyright(C) 2025-2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

import type { Message } from '../types';
import { dropErrorsEchoedInAnswer, isErrorContent } from './answerErrors.core';
import { MAX_SPEECH_CHARS, speechPieces } from './speechText';

/** Whether "Read each reply aloud" should speak *reply* as its turn ends.
 *  A failed turn's text is its error, which the person reads, not hears. */
export function readsAloudWhenDone(reply: Message, voiceTurn = false): boolean {
    // The voice tap already streams the spoken summary, even if its screen
    // closes before the detailed answer finishes.
    if (voiceTurn) return false;
    const content = reply.content.trim();
    if (!content || reply.stopState || reply.failed || reply.failure) return false;
    if (isErrorContent(content)) return false;
    if (speechPieces(content, MAX_SPEECH_CHARS).length === 0) return false;
    return !dropErrorsEchoedInAnswer(reply.agentSteps ?? [], content).echoed;
}
