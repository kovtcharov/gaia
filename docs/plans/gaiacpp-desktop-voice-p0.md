# Local voice for the Fast and light desktop agent

Implementation proposal for [#702](https://github.com/amd/gaia/issues/702), based on checkout `97cc9122ca` and [PR #10623 at 43fcde83](https://github.com/amd/gaia/pull/10623). Recheck the PR head and dependencies before assigning work. This is a desktop addendum to [Dictation and voice mode](voice.mdx), especially its revised turn loop. It covers Windows and Linux first, where GAIA offers local playback.

**Harness direction for #702.** Treat `gaiacpp` as primary. Keep `gaiapy` compatibility only during its sunset. New features must run without the Python agent installed. Adopt the shared voice session in #10623 and extend the C++ sidecar to accept its existing voice turns. Keep the current agent, chat, model, tools, history and approvals. A user should be able to dictate, edit, talk hands-free, interrupt a reply and type a follow-up without switching agents or losing context.

## Review and implementation checkpoint

The local changes are based directly on #10623 at `43fcde83`. The inventory below describes the upstream PR before this patch. The review covered the desktop path from microphone capture through the chat relay to the native sidecar and back to playback. The TUI now uses the same native turn instruction through its stdio transport. File transcription remains separate.

**Required checks for every voice change.** Build the current checkout and set `GAIA_TEST_GAIACPP` to the absolute path of the resulting executable. Run the following checks against that binary. A Python-agent result cannot substitute for either native surface.

1. From the checkout, run `python -m pytest tests/integration/harness_contract/voice_ui.py -s`. The rendered ChatView sends the recognized question through the Agent UI backend. Verify the spoken summary, the detailed answer and the process selected by the daemon.
2. Run `python -m pytest tests/integration/test_harness_surface_contract.py -m integration -k desktop_voice` with `GAIA_TEST_HARNESSES=gaiacpp`. The typed follow-up must not receive a voice instruction.
3. From `tui`, run `go test -tags gaiacpp ./internal/ui/chat -run TestNativeVoiceConversation -count=1 -v`. Open `/talk`, receive a simulated utterance, verify summary-only speech, exit and ask a typed follow-up on the same agent.
4. Run the affected microphone, permission, playback, relay and stdio regression tests. Run hardware checks for physical audio and latency claims. Record anything unverified separately.

| Priority | Finding in the PR | Local change and evidence |
|---|---|---|
| P0 | The relay required contract 2.36 and refused every native conversation. | The sidecar advertises `capabilities.reply_style` on 2.27. The relay requires a literal boolean for native agents and keeps the Python version gate. The same chat passes a voice turn and a typed follow-up in `tests/integration/test_harness_surface_contract.py`. |
| P0 | Loopback speech synthesis and recognition did not establish that the selected chat model runs locally. | The relay checks the sidecar endpoint and selected or default chat model before forwarding a spoken turn. Tests cover remote endpoints, a cloud override and an unconfirmed default. This check happens at send time. Checking readiness before opening the microphone remains outstanding. |
| P0 | “Please wait” and “not sure” matched affirmative words. A response targeted whichever prompt was visible. | The desktop parser now requires a complete affirmative phrase. The tap passes the confirmation ID to the host, which compares it with the visible prompt. Unidentified prompts remain on screen. Test ambiguous replies and missing IDs in the voice suites. |
| P0 | A late microphone grant could leave tracks running after close or a failed worklet load. A queued socket event could reach the next chat. | Capture releases late tracks and ignores stopped frames. Closed and failed sockets ignore incoming frames. See `micCapture.test.ts` and `socket.test.ts`. |
| P0 | Pointer cancellation committed a turn. Losing focus during a keyboard hold could leave capture active. | Canceling a hold closes the voice session and discards buffered speech. Normal release commits. See `VoiceScreen.test.tsx` and `controller.test.ts`. |
| P0 | Dictation stopped before the first partial could lose the final transcript. The recording limit could commit twice. | Stop pauses input, waits for pending audio and respects the server's limit commit. See `MicButton.test.tsx`. |
| P1 | Automatic Read aloud could play the complete answer over the spoken summary. | Voice turns bypass auto-read. Opening voice mode stops an existing reading. See `autoReadAloud.test.ts`. |

**Validation boundary.** The Windows build exercised the real Agent UI backend, daemon and native executable against the repository's scripted Lemonade server. It verifies the protocol and turn isolation. It cannot measure recognizer quality, echo, actual model compliance with the spoken format or end-to-end latency. Run the packaged hardware matrix in E before marking #702 complete. Include a spoken permission prompt answered on screen just as another prompt opens, and verify a delayed transcript cannot approve the second action.

**Integration risks.** The PR branch diverges from the original checkout. Repeat the relay and harness tests after upstream reconciliation. The current npm lockfile rejected a clean install on the test machine. Web tests used a local dependency install with no manifest or lockfile edits. Four broader ChatView failures also reproduced on the unmodified PR, one in photo drag-and-drop and three in the session panel. Resolve dependency reproducibility and rerun those suites before release.

## Work already underway

| Work at review time | How it affects delivery |
|---|---|
| [#6491](https://github.com/amd/gaia/pull/6491) and [#6489](https://github.com/amd/gaia/pull/6489), merged | Use the reviewed interaction design, saved voice and speed, preview and existing Read aloud controls. Preserve typed-chat behavior. |
| [#10623](https://github.com/amd/gaia/pull/10623), open, stacked on [#10612](https://github.com/amd/gaia/pull/10612) | Proposed integration base. Already owns mic capture, dictation, voice screen, local recognition, session protocol, noise handling, speech playback, interruption, wake behavior, Python agent prompt and evals. Its latest review response explicitly gates hands-free mode on the Full-featured agent. Verify dictation independently. Follow the stack or wait for merge before editing shared files. |
| [#6789](https://github.com/amd/gaia/pull/6789), open draft | Overlapping earlier implementation. Ask maintainers to confirm the successor on #10623. Compare unresolved review cases, especially leaking voice style into background runs, before retiring anything. Do not merge both implementations. |
| [#372](https://github.com/amd/gaia/issues/372), open | Owns realtime ASR. Match #10623's Lemonade client against discovery, partials, final flush, VAD and recovery requirements. File only uncovered gaps there. Keep CLI migration separate. |
| [#373](https://github.com/amd/gaia/issues/373), [#386](https://github.com/amd/gaia/issues/386), [#389](https://github.com/amd/gaia/issues/389), closed | Original TTS, TalkSDK and demo references. Reuse current Lemonade clients and fixtures. No new Talk process or SDK dependency. |
| [#8383](https://github.com/amd/gaia/issues/8383), [#9727](https://github.com/amd/gaia/issues/9727), [#10694](https://github.com/amd/gaia/issues/10694), open | Track native parity and check which tools are already supplied by the harness or skills before registering recording support. |
| [#10132](https://github.com/amd/gaia/issues/10132) and [PR #10131](https://github.com/amd/gaia/pull/10131), open | Leave speech-file creation and document narration there. Coordinate edits to agent tool registration. Live conversation needs neither tool. |
| [PR #10341](https://github.com/amd/gaia/pull/10341) and [#890](https://github.com/amd/gaia/issues/890) | Regression-test local-only routing with added providers configured. Keep cloud media opt-in separate from this device-only experience. |
| [#10531](https://github.com/amd/gaia/issues/10531), [#6105](https://github.com/amd/gaia/issues/6105), [#896](https://github.com/amd/gaia/issues/896), [#889](https://github.com/amd/gaia/issues/889) | Alternative models, Talk migration, mobile and messaging have separate owners. Keep the shared session reusable. Desktop voice stays PC-only per #10623. |

## Traceability to #702

The issue has the consumer and spec-ready labels. Its body calls voice P0 and its tracker has a p2 label. Use P0 here for the requested desktop scope. Keep #702 open for outstanding cross-surface work.

| #702 requirement | Delivery and evidence |
|---|---|
| Mic and push-to-talk | A and C below. Prove click-to-dictate and hold-to-talk separately. A toggle alone fails this criterion. |
| Streaming transcript | C and E. Show a changing partial before release, then exactly one final per utterance. |
| Toggleable, interruptible TTS | B and D. Hear the first spoken sentence before the detailed answer completes. Muting stops audio and preserves text. |
| Text and voice parity | B and E. Compare matched typed and spoken turns for tool arguments, confirmations, side effects and session state. Wording may differ. |
| Fully offline Whisper and Kokoro | A and E. Run a Whisper fixture offline even if Moonshine is the preferred English recognizer in #10623. Report each supported model separately. |
| Under 500 ms from end of speech to start of agent processing | E. Include endpoint detection and ASR finalization. Measure agent entry, not the chime or socket send. |
| Multi-command parsing and spoken tool results | D and E. Use a simulated two-tool request through the normal planner. No dedicated command parser. Real home integration follows [#705](https://github.com/amd/gaia/issues/705), following closed [#646](https://github.com/amd/gaia/issues/646). |
| Shared primitive, codecs, confidence and skill policy in the issue comments | Retain #10623's shared session and desktop audio format. Cover clarification in C. Record any missing cross-surface codec negotiation and per-skill response policy on #702. Preserve existing wake behavior without adding an always-on background listener. |

**Resolve two differences with the original spec before merge.** The #702 comment describes in-process audio. Current Lemonade runs in another process on the same PC. Document and obtain agreement on that boundary, including a local socket test, before claiming compliance. The design discusses phones while #10623 explicitly excludes them. Keep that exclusion for desktop. Pin changes to the existing design before assigning cross-cutting UI work.

## Delivery sequence

Letters are proposed changesets, not new issues. Record owners and uncovered cases on #702 before opening follow-ups. Run A first. B and C can proceed on separate file trees once the contract is agreed. D integrates them. F is a separate recording track that can ship independently after coordinating native files with B and #10131. E validates the combined desktop build.

### A. Establish the baseline on the voice stack

1. Recheck open PRs, frozen paths and #10623 review status. Compare its current branch to main, including #10612. If the stack changes, rerun this inventory before writing new code.
2. Start the packaged desktop app with Fast and light selected. Record results for dictation, partials, hold-to-talk, voice-mode entry, playback and update guidance. Use Full-featured only as a compatibility control while it ships. Capture build, model IDs, OS and missing capabilities.
3. Inspect `src/gaia/voice/{session,listener,turns,protocol,lemonade}.py`, `src/gaia/ui/routers/voice.py` and `src/gaia/apps/webui/src/voice/` on #10623. Reuse its start purposes, events, errors, download consent and cancellation. Add a failing regression fixture for each confirmed gap.
4. Check the selected ASR, TTS and chat routes before capture and again on model or provider change. Refuse remote or unverified routes and paired clients. Preserve socket authentication, origin checks and local model validation. Offer explicit model installation before the offline test. Never route around failure with browser speech or a cloud provider.

**Exit** — A matrix of passing, failing and untested cases linked to the PR head. Remove already-passing items from the implementation queue while retaining regression coverage.

### B. Enable the existing voice contract on gaiacpp

**Native changes.** In `cpp/agents/gaiacpp/sidecar.cpp`, extend the existing capabilities object with a proposed `"reply_style": true`. The checkout advertises 2.27 and implements selected newer features. Keep that version until every intervening contract is supported. Accept optional `reply_style` on the normal query, defaulting to `text`. Reject unknown values or invalid types before creating a turn. Keep the value request-scoped.

**Relay changes.** Extend #10623's `src/gaia/ui/sidecar/profiles.py` support predicate and its callers in the relay and daemon client. Carry the live sidecar's capability through discovery and invalidate it on restart or agent switch. Keep existing version checks for Python. Test the following matrix against the actual query payload.

| Running agent | Dictate into composer | Voice conversation |
|---|---|---|
| Native with explicit support | Yes when local ASR is ready | Send `reply_style: "voice"` |
| Older native without support | Same dictation path | Ask users to update GAIA, send no unsupported field |
| Python with contract 2.36 or newer | Same | Existing #10623 path |
| Older Python or unknown agent | Independent of reply style if capture is supported | Keep existing unsupported-state guidance |

**Turn behavior.** Thread a typed per-request option into `gaia_agent.h` and `gaia_agent.cpp`. Mirror `src/gaia/voice/prompt.py` using a shared fixture. Request a short, truthful opening `<spoken>…</spoken>` and readable detail, including accurate failure and uncertainty language. Preserve tool selection, approvals, context budget and cached base prompt. Do not put the voice instruction in saved history, learned memory, child agents or background tasks. Leave `gaia_voice.cpp` alone. It embeds writing guidance.

**Exit** — Native query tests cover absent, text, voice, invalid and canceled requests. Relay integration covers all four rows, restart, concurrent sessions and a voice → typed → background sequence. A native voice turn streams through the existing chat endpoint without the switch-agent message. No global capability bypass.

### C. Finish dictation, push-to-talk and hands-free input

Extend #10623's `hooks/useDictation`, `components/voice/MicButton.tsx`, `VoiceScreen.tsx` and `voice/controller.ts` only where A finds gaps. Keep the same microphone owner and recognition session.

| Event | Required behavior |
|---|---|
| Click mic, then stop | Show provisional text separately. Insert the final at the selection once, preserve draft and attachments, allow editing and never auto-send. |
| Hold a button or a conflict-free configurable shortcut in conversation | Begin on first press, ignore repeats, flush on release, send one confirmed utterance. Avoid intercepting normal typing. Provide an accessible toggle alternative. |
| Hands-free speech ends | Use existing voice activity and turn detection. Wait through short pauses, discard noise and send one final through the normal chat path. |
| Empty, uncertain or ambiguous utterance | Silence sends nothing. When recognition flags uncertainty, request clarification or let the user edit. Never fabricate a confidence score. |
| Escape, lost focus during hold, pointer cancellation, session change or disconnect | Cancel the pending hold, invalidate stale events, release capture as appropriate and never submit a late transcript to another chat. |
| Permission denied, model evicted or device lost | Show the cause and recovery action. Keep the typed draft intact. Resume only under the existing session's explicit capture consent. |

Use the existing session and utterance identifiers where available. Otherwise allocate a local generation counter on start and cancel. Accept a final only for the active generation and mark it consumed before dispatch. Test release before device initialization, duplicate finals, partial replacement, stale callbacks and IME composition.

### D. Integrate speech, interruption and tools

Reuse #10623's `voice/turnTap.ts`, `voice/spoken.ts`, worklets and server session. Transport audio over its existing voice socket. Send the transcript through `/api/chat/send` in the active session. Keep ordinary Read aloud available outside conversation mode.

1. Stream only the intended spoken summary and supported status events. Handle a marker split across tokens. Display full detail and tool cards without speech markup. Never speak hidden reasoning, raw tool JSON or untrusted tool output as instructions. Follow the existing missing-summary behavior and surface the diagnostic.
2. Let one playback owner handle the turn. Suppress automatic Read aloud for that turn even if enabled globally. Honor mute, saved speed and voice. On synthesis failure retain text, report the failure and allow another turn.
3. On confirmed interruption, invalidate queued speech, stop current playback and reject late audio for that reply. Use actual playback completion to control listening. Noise and the speaker's own output must not trigger new turns. Reuse the existing distinction between cutting speech and canceling work.
4. Preserve normal tool permissions. Bind any supported spoken answer to the current pending prompt, reject stale or ambiguous answers and keep the visual confirmation available. Never interpret ambient speech as lasting authorization. Require explicit cancellation to stop active work and report what actually completed.

**Exit** — Replay a slow answer, muted answer, split marker, missing marker, denied tool, interrupted tool and two-command request. One visible turn and at most one playback stream per response. Continue typing in the same chat afterward. Recheck closed [#3494](https://github.com/amd/gaia/issues/3494) and [#2985](https://github.com/amd/gaia/issues/2985) regression cases.

### F. Enable recording transcription separately

Recording attachments are a desktop parity extension to #702. Live microphone input must work even when the file tool is absent.

1. Trace the selected local transcription model from setup through the daemon launch and `cpp/agents/gaiacpp/{main.cpp,sidecar.h,sidecar.cpp}` into `GaiaAgent::Options::transcribeModel`. Validate the endpoint and actual model before sending file bytes. Reuse the existing local policy and expose availability from the running agent.
2. Reuse `cpp/src/media_tools.cpp` and the `transcribe_audio` mapping in `src/gaia/ui/sidecar/native_tools.py`. Verify uploaded paths pass normal file authorization. Never widen the workspace to make a temporary upload readable. Test supported audio formats, size bounds, missing model and server errors.
3. Update `RunModeSettings.tsx`, `Composer.tsx`, `useAttachments.ts`, setup copy and agent comparison to describe actual availability. Show “Ready to transcribe” only for a usable tool and file. Distinguish simple audio-to-text from video decoding, diarization, transcript export and document narration.

**Exit** — A known WAV attached in native desktop chat yields expected text offline. Unsupported media, denied paths and missing models show actionable errors. No duplicate tool registration. Plain dictation still works with file transcription disabled.

## E. Verification and rollout

Run tests on the integrated branch. Paths introduced by #10623 are absent from the baseline checkout.

- Extend the native sidecar query and media suites under `cpp/tests/`. Run the configured CTest build with `--output-on-failure` and confirm the new tests were discovered.
- Run `pytest tests/unit/voice tests/unit/chat/ui tests/unit/test_app_help_catalog.py` plus the new daemon and relay integration cases. Exercise real request validation with deterministic fake ASR, synthesis and chat streams.
- From `src/gaia/apps/webui`, run `npx tsc --noEmit -p .` and `npx vitest run src/voice src/components/voice src/hooks src/stores src/components/__tests__`. Include the existing auto-read and session-leave suites.
- Run #10623's `gaia_voice_mode` scenarios against the native agent, including spoken blocks, tool status and failure. Add matched text and voice fixtures. Compare tool names, normalized arguments, approval count, resulting files and history. Use fake devices for “set kitchen lights to 50% and play jazz” and verify partial failure is reported.
- Exercise the packaged app on Windows and Linux with a headset and speakers. Include cold start, warm start, model eviction, interrupted download, ten consecutive turns, app close and session switch. Verify the mic indicator clears and no late speech plays. Record macOS playback as unavailable until independently verified.
- After explicit model preparation, disconnect external networking. Confirm ASR, LLM and TTS work together. Repeat with a remote provider selected and verify refusal before capture. Inspect destinations and logs with synthetic audio. No raw microphone files, audio payloads or transcript copies in diagnostic logs. Normal submitted chat history remains visible.

### Latency evidence

Use a timestamped audio fixture with known last voiced sample. Correlate events by turn ID on one monotonic test clock. Do not subtract unrelated process clocks. Log speech end, final ASR, chat dispatch, native processing entry, first spoken text, first audible sample and playback stop. Include endpointing delay. Report cold runs separately and warm median, p95 and maximum over at least 30 repetitions per device and model combination. Publish missed targets with the run configuration.

| Measure | Acceptance |
|---|---|
| Last voiced sample to native turn processing | #702 requires under 500 ms. Report each miss. Measure hands-free separately from deliberate hold time or editing. |
| End of speech to feedback and first audible answer | Existing design aims for feedback within 100 ms and about 1.5 s to first speech on warm no-tool turns. A chime does not count as an answer. |
| Confirmed barge-in to audible stop | Proposed p95 under 150 ms. Also measure speech onset to confirmation so slow detection stays visible. |

**Rollout** — Enable via negotiated support after the shared stack and native tests pass. Roll back by withdrawing the native capability while retaining typed chat, dictation where available and manual Read aloud. Update the agent comparison, chat guide and C++ sidecar limitations with verified behavior. Attach the matrix, latency results and remaining gaps to #702 when authorized. Complete the repository review chain and independent release journey before shipping.

## Native first-turn cache benchmark

Windows, local Qwen3.5-4B-GGUF through Lemonade and Vulkan llama.cpp, Moonshine streaming recognition, and Kokoro. Compare the Release binary at `517006b6cf` with the same build after prefix priming. Use a fresh chat and unload the chat model between trials to clear the prompt cache. Both binaries get the same startup warm-up opportunity before voice input. Each pair uses the same audio, model, tool configuration, and permissions.

- Run the built Agent UI in headless Edge against the native sidecar. Use the existing new-chat warm-up, then open Voice mode and supply “What is twelve plus seven?” via a Chromium file microphone. The isolated profile marks setup complete and the test supplies the setup-ready response because an unrelated embedding model is missing.
- Run the Bubble Tea startup warm-up and `/talk` loop with the native stdio client and daemon voice socket. Feed “What color is the sky on a clear day?” as timed PCM frames. Interrupt with Space after playback begins.
- Record the voice session's `timing.total_ms` from detected speech end to first generated reply audio. Exclude the chime. Read first-token time and prompt reuse separately from the server log. Neither metric includes acoustic output delay. Warm-up durations come from each host and can include different parts of model loading.

| Surface | Baseline first audio (s) | Primed first audio (s) | Mean reduction | Baseline warm-up (s) | Primed warm-up (s) |
|---|---|---|---:|---|---|
| Agent UI | 8.297, 8.984 | 3.047, 2.844 | 66% | 2.5, 2.8 | 8.9, 9.5 |
| TUI | 8.359, 7.094 | 1.734, 1.781 | 77% | 3.73, 4.61 | 10.71, 9.85 |

The server reported 91.7% prefix similarity for Agent UI and 94.0% for TUI. First-token times fell from 6.33–6.65 s to 1.06–1.07 s for Agent UI and from 6.34–6.44 s to 0.51–0.53 s for TUI. Priming shifts roughly six seconds of work into startup. These gains apply when that work finishes ahead of the question. The results do not establish faster cold launches.

All four primed responses answered correctly, and both TUI interruptions stopped playback. One baseline TUI run used the generic spoken line instead of answering aloud. Both primed desktop replies included unnecessary filler and an emoji after the correct answer. The model sampled freely. These small samples check the path and cache behavior but cannot establish quality equivalence or p95 latency. Repeat with a wider task set, packaged desktop, real microphone, external connectors, and competing model loads before release.
