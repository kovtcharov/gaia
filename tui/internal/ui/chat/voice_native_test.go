//go:build gaiacpp

// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

package chat

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/amd/gaia/tui/internal/client"
	"github.com/amd/gaia/tui/internal/voice"
)

// Real TUI and native child, scripted microphone, speaker and local model.
// GAIA_TEST_GAIACPP must name the executable built from this checkout.
func TestNativeVoiceConversation(t *testing.T) {
	bin := os.Getenv("GAIA_TEST_GAIACPP")
	if bin == "" {
		t.Fatal("set GAIA_TEST_GAIACPP to the built gaiacpp")
	}
	home := t.TempDir()
	for _, k := range []string{"HOME", "USERPROFILE", "GAIA_HOME"} {
		t.Setenv(k, home)
	}
	model := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch req.URL.Path {
		case "/api/v1/models":
			fmt.Fprint(w, `{"data":[{"id":"mock-model","recipe":"llamacpp","downloaded":true,"labels":["chat"]}]}`)
		case "/api/v1/chat/completions":
			body, err := io.ReadAll(req.Body)
			if err != nil {
				t.Error(err)
				http.Error(w, "could not read request", 400)
				return
			}
			answer := "Typed answer."
			if strings.Contains(string(body), "[Voice turn:") {
				answer = "<spoken>Blue sky.</spoken> Additional detail."
			}
			var payload struct{ Stream bool }
			if err := json.Unmarshal(body, &payload); err != nil {
				t.Error(err)
				return
			}
			if payload.Stream {
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"content\":%q},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n", answer)
			} else {
				fmt.Fprintf(w, `{"choices":[{"message":{"role":"assistant","content":%q},"finish_reason":"stop"}]}`, answer)
			}
		default:
			fmt.Fprint(w, "{}")
		}
	}))
	t.Cleanup(model.Close)
	t.Setenv("LEMONADE_BASE_URL", model.URL+"/api/v1")
	srv := useVoiceServer(t)
	useStatus(t, readyStatus())
	c := client.NewNativeSubprocessClient(bin, []string{"--stdio", "--base-url", model.URL + "/api/v1", "--model", "mock-model", "--native-tools", "always", "--no-memory", "--no-skills", "--no-web"}, false)
	t.Cleanup(func() {
		if err := c.Close(); err != nil {
			t.Error(err)
		}
	})
	m := NewChatModelForCatalogAgent(c, setupAgentID, "GAIA")
	m.width, m.height = 100, 30
	r := newRuntime(t, m)
	next, cmd := r.m.submit("/talk")
	r.m = next.(ChatModel)
	r.run(cmd)
	r.until("native listening", listening)
	srv.Push(voice.Event{Type: "final", Text: "what color is the sky"})
	r.until("native reply", func(m ChatModel) bool {
		return len(m.messages) >= 2 && !m.streaming && !m.voice.turn
	})
	waitFor(t, "speech", func() bool { return srv.Saw("speak_end") })
	if got := srv.Spoken(voice.KindSpoken); got != "Blue sky." {
		t.Fatalf("spoken = %q, chat = %+v", got, r.m.messages)
	}
	r.send(vkey("esc"))
	next, cmd = r.m.submit("Now type your reply")
	r.m = next.(ChatModel)
	r.run(cmd)
	r.until("typed reply", func(m ChatModel) bool { return !m.streaming })
	if got := r.m.messages[len(r.m.messages)-1].Content; got != "Typed answer." {
		t.Fatalf("typed follow-up = %q", got)
	}
}
