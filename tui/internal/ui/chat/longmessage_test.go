// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

package chat

import (
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/x/ansi"

	"github.com/amd/gaia/tui/internal/event"
)

func numberedWords(n int) string {
	var b strings.Builder
	for i := 1; i <= n; i++ {
		fmt.Fprintf(&b, "w%d ", i)
	}
	return strings.TrimSpace(b.String())
}

// A paste advances the cursor before the composer has grown. Its old
// scroll offset must not hide the opening instruction above a blank row.
func TestDraftShowsOpeningAndEndBeforeEnter(t *testing.T) {
	for _, text := range []string{
		"I’m checking Dispatch Audit West.xlsx. Read the cell address, formula, and value for the current selection. Leave it as is.",
		"I’m checking Dispatch Audit West.xlsx. Read the cell address, formula, and value for the current selection.\nLeave it as is.",
	} {
		for _, paste := range []bool{false, true} {
			m := newTestChat(t)
			m.streaming = false
			m.width = 112
			m.resize()
			_ = m.View()
			updated, _ := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(text), Paste: paste})
			after := updated.(ChatModel)
			got := ansi.Strip(after.input.View())
			if !strings.Contains(got, "I’m checking Dispatch") || !strings.Contains(got, "as is.") || after.input.Value() != text || len(after.messages) != 0 {
				t.Errorf("draft before send (paste=%v): %q", paste, got)
			}
		}
	}
}

func TestDraftFitsBesideMidTurnHint(t *testing.T) {
	m := newTestChat(t)
	m.width = 100
	m.streaming = true
	m.resize()
	_ = m.View()
	// Just fits without the hint. The hint should cause a second row.
	text := "Start " + strings.Repeat("line ", (m.input.Width()-10)/5) + "end"
	updated, _ := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(text)})
	after := updated.(ChatModel)
	got := ansi.Strip(after.View())
	if after.input.Height() != 2 || !strings.Contains(got, "Start line") || !strings.Contains(got, "end") || !strings.Contains(got, after.midTurnEnterHint()) {
		t.Errorf("draft beside the mid-turn hint (%d rows):\n%s", after.input.Height(), got)
	}
}

func TestDraftClampsAfterWidening(t *testing.T) {
	text := "First " + strings.Repeat("a short line ", 21) + "last"
	m := newTestChat(t)
	m.streaming = false
	m.width = 30
	m.resize()
	updated, _ := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(text)})
	m = updated.(ChatModel)
	small := ansi.Strip(m.input.View())
	if m.input.Height() != composerMaxRows || strings.Contains(small, "First") || !strings.Contains(small, "last") {
		t.Fatalf("narrow draft did not scroll to the cursor: %q", small)
	}
	m.width = 112
	m.resize()
	wide := ansi.Strip(m.input.View())
	if !strings.Contains(wide, "First") || !strings.Contains(wide, "last") || m.input.Value() != text {
		t.Fatalf("draft after widening: %q", wide)
	}
}

// A message was cut at 4,096 characters, and at 10,000 lines, without a word.
func TestLongMessageIsSentWhole(t *testing.T) {
	texts := map[string]string{
		"one long line": numberedWords(20000),
		"many lines":    strings.TrimSpace(strings.Repeat("a line of a log\n", 12000)),
	}
	ways := map[string]func(string) tea.Msg{
		"bracketed paste": func(s string) tea.Msg {
			return tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(s), Paste: true}
		},
		"ctrl+v":     func(s string) tea.Msg { return pasteClipboardMsg{text: s} },
		"typed runs": func(s string) tea.Msg { return tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(s)} },
	}
	for what, text := range texts {
		for how, msg := range ways {
			t.Run(what+"/"+how, func(t *testing.T) {
				m := newTestChat(t)
				m.streaming = false
				updated, _ := m.Update(msg(text))
				m = updated.(ChatModel)
				updated, _ = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
				m = updated.(ChatModel)
				if len(m.messages) == 0 || m.messages[0].Role != RoleUser {
					t.Fatalf("the message was not sent: %d messages", len(m.messages))
				}
				if got := m.messages[0].Content; got != text {
					t.Fatalf("sent %d of %d characters, ending %q", len(got), len(text), got[max(0, len(got)-20):])
				}
			})
		}
	}
}

// Every keystroke re-measures and redraws the composer, so its cost must not
// blow up after a long paste. The bound is loose: it was 64 ms on a fast PC.
func TestTypingStaysQuickAfterALongPaste(t *testing.T) {
	m := newTestChat(t)
	m.streaming = false
	updated, _ := m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune(numberedWords(20000)), Paste: true})
	m = updated.(ChatModel)
	best := time.Hour
	for i := 0; i < 20; i++ {
		start := time.Now()
		updated, _ = m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("x")})
		m = updated.(ChatModel)
		_ = m.View()
		best = min(best, time.Since(start))
	}
	if best > 30*time.Millisecond*raceSlowdown {
		t.Errorf("one keystroke took %s with a long message in the composer", best)
	}
}

func TestPartialAnswerSurvivesADeadAgent(t *testing.T) {
	for name, end := range map[string]func(ChatModel) tea.Msg{
		"agent error": func(m ChatModel) tea.Msg {
			return eventMsg{ch: m.events, event: event.AgentErrorEvent{Content: "The agent process was stopped."}}
		},
		"error": func(m ChatModel) tea.Msg {
			return eventMsg{ch: m.events, event: event.ErrorEvent{Content: "The agent process was stopped."}}
		},
		"failed read": func(m ChatModel) tea.Msg {
			return errMsg{err: errors.New("the agent process was stopped"), turnSeq: m.turnSeq}
		},
	} {
		t.Run(name, func(t *testing.T) {
			m := newTestChat(t)
			m.turnSeq = 1
			m.buffer = "<think>a plan</think>The keeper lit the lamp"
			updated, _ := m.Update(end(m))
			m = updated.(ChatModel)

			n := len(m.messages)
			if n != 2 || m.messages[0].Role != RoleAssistant || m.messages[1].Role != RoleError {
				t.Fatalf("want the partial answer, then the error, got %+v", m.messages)
			}
			if got := m.messages[0].Content; got != "The keeper lit the lamp" {
				t.Errorf("partial answer = %q", got)
			}
			if screen := ansi.Strip(m.View()); !strings.Contains(screen, "The keeper lit the lamp") || !strings.Contains(screen, "was stopped") {
				t.Errorf("not both on screen:\n%s", screen)
			}
		})
	}
}
