//go:build windows

// GAIA patch. Exercise the input records observed on Windows ConPTY.
package tea

import (
	"testing"
	"unicode/utf16"

	"github.com/erikgeiser/coninput"
)

func TestAltTextOnRelease(t *testing.T) {
	const want = "Don’t change €50 in “Q4” 🦉"
	var keys consoleKeys
	var text []rune
	for _, unit := range utf16.Encode([]rune(want)) {
		var msgs []Msg
		for _, e := range []coninput.KeyEventRecord{
			{KeyDown: true, VirtualKeyCode: coninput.VK_MENU, ControlKeyState: coninput.LEFT_ALT_PRESSED},
			{KeyDown: true, VirtualKeyCode: coninput.VK_NUMPAD3, ControlKeyState: coninput.LEFT_ALT_PRESSED},
			{VirtualKeyCode: coninput.VK_NUMPAD3, ControlKeyState: coninput.LEFT_ALT_PRESSED},
			{VirtualKeyCode: coninput.VK_MENU, Char: rune(unit)},
		} {
			e.RepeatCount = 1
			msgs = keys.appendEvent(msgs, e)
		}
		// Flush every code unit, even between halves of a surrogate pair.
		for _, m := range JoinTypedRuns(msgs) {
			key := m.(KeyMsg)
			if key.Type != KeyRunes || key.Alt {
				t.Fatalf("unexpected key %#v", key)
			}
			text = append(text, key.Runes...)
		}
	}
	if string(text) != want {
		t.Fatalf("got %q, want %q", string(text), want)
	}
}

func TestAltTextWithCtrlStillDownIsNotAShortcut(t *testing.T) {
	var keys consoleKeys
	got := keys.appendEvent(nil, coninput.KeyEventRecord{
		RepeatCount: 1, VirtualKeyCode: coninput.VK_MENU, Char: '@',
		ControlKeyState: coninput.LEFT_CTRL_PRESSED,
	})
	if len(got) != 1 || got[0].(KeyMsg).Type != KeyRunes || got[0].(KeyMsg).String() != "@" {
		t.Fatalf("expected literal @, got %#v", got)
	}
}

func TestAltTextDoesNotReplayOrdinaryReleases(t *testing.T) {
	var keys consoleKeys
	var msgs []Msg
	for _, e := range []coninput.KeyEventRecord{
		{VirtualKeyCode: coninput.VK_MENU},
		{VirtualKeyCode: coninput.VK_MENU, Char: '\r'},
		{VirtualKeyCode: coninput.VK_MENU, Char: '\x1b'},
		{KeyDown: true, Char: 'a', RepeatCount: 2},
		{Char: 'a'},
		{KeyDown: true, Char: 'w', ControlKeyState: coninput.LEFT_ALT_PRESSED},
		{Char: 'w'},
		{KeyDown: true, VirtualKeyCode: coninput.VK_BACK, ControlKeyState: coninput.LEFT_CTRL_PRESSED},
		{VirtualKeyCode: coninput.VK_BACK, Char: '\b'},
	} {
		if e.RepeatCount == 0 {
			e.RepeatCount = 1
		}
		msgs = keys.appendEvent(msgs, e)
	}
	if len(msgs) != 4 || msgs[0].(KeyMsg).String() != "a" || msgs[1].(KeyMsg).String() != "a" ||
		msgs[2].(KeyMsg).String() != "alt+w" || msgs[3].(KeyMsg).Type != KeyCtrlH {
		t.Fatalf("keys: %#v", msgs)
	}
}
