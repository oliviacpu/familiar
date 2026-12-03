package ai

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

// sentinel stands for text that must never leave a store: a prompt, a reply,
// a title, an API key.
const sentinel = "SENTINEL-TEXT"

func noSentinel(t *testing.T, what string, v any) {
	t.Helper()
	out, _ := json.Marshal(v)
	if strings.Contains(string(out), "SENTINEL") {
		t.Errorf("%s carries text: %s", what, out)
	}
}

func sqliteJSON(t *testing.T, rows ...map[string]any) []byte {
	t.Helper()
	out, err := json.Marshal(rows)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func TestParseHermes(t *testing.T) {
	now := time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)
	at := func(ago time.Duration) float64 { return float64(now.Add(-ago).UnixMicro()) / 1e6 }
	out := sqliteJSON(t,
		map[string]any{"id": "20261130_115900_ab12cd", "parent": nil, "subagent": 0, "model": "Qwen3.6-35B-A3B-4bit",
			"base_url": "http://127.0.0.1:11430/v1", "project": "record-crate", "started": at(10 * time.Minute), "updated": at(time.Minute),
			"ended": nil, "calls": 16, "tok_in": 36357, "tok_out": 2633, "cache_read": 498328, "cache_write": 0, "reasoning": 0,
			"last_prompt": 38315, "last_output": 513, "turns": 1, "compactions": 2, "compacted_at": at(5 * time.Minute),
			"last_start": at(70 * time.Second), "last_end": at(time.Minute), "last_finish": "stop"},
		map[string]any{"id": "delegate-1", "parent": "20261130_115900_ab12cd", "subagent": 1, "model": "qwen3.8:27b",
			"base_url": "http://olivia:pw@rgb.example.ts.net:11435/v1", "project": nil, "started": at(3 * time.Minute), "updated": at(2 * time.Minute),
			"ended": at(2 * time.Minute), "calls": 3, "tok_in": 100, "tok_out": 20, "cache_read": 0, "cache_write": 0, "reasoning": nil,
			"last_prompt": nil, "last_output": nil, "turns": 0, "compactions": 0, "compacted_at": nil,
			"last_start": nil, "last_end": at(2 * time.Minute), "last_finish": "Sorry, I can't " + sentinel},
		map[string]any{"id": "", "updated": at(0)},      // no id
		map[string]any{"id": "no-time", "updated": nil}, // no time
	)
	w := hermesWindows{cfg: parseHermesConfig([]byte("providers:\n  mac-mlx:\n    api: http://127.0.0.1:11430/v1\n    models:\n      Qwen3.6-35B-A3B-4bit:\n        context_length: 65536\n"))}
	ss, pending, err := parseHermes(out, w, now)
	if err != nil || len(ss) != 2 || len(pending) != 0 {
		t.Fatalf("%v %+v %+v", err, ss, pending)
	}
	s := ss[0]
	want := Session{Harness: HarnessHermes, ID: "20261130_115900_ab12cd", Model: "Qwen3.6-35B-A3B-4bit", Origin: "127.0.0.1:11430",
		Project: "record-crate", Started: ptr(now.Add(-10 * time.Minute)), Updated: now.Add(-time.Minute), Turns: 1, Calls: 16,
		Tokens:      SessionTokens{In: 36357, Out: 2633, CacheRead: 498328, Reasoning: ptr(int64(0))},
		Context:     &Context{Window: ptr(65536), Used: ptr(38315), Fill: ptr(58.5)},
		Compactions: 2, Compacted: &Compaction{At: ptr(now.Add(-5 * time.Minute))},
		Last:   &Call{Start: ptr(now.Add(-70 * time.Second)), End: ptr(now.Add(-time.Minute)), Prompt: ptr(38315), Output: ptr(513), Finish: "stop"},
		Status: StatusIdle, Since: ptr(now.Add(-time.Minute))}
	if !reflect.DeepEqual(s, want) {
		got, _ := json.Marshal(s)
		exp, _ := json.Marshal(want)
		t.Errorf("hermes:\n got %s\nwant %s", got, exp)
	}
	d := ss[1]
	if !d.Subagent || d.Parent != s.ID || d.Ended == nil || d.Origin != "rgb.example.ts.net:11435" || d.Context != nil ||
		d.Last == nil || d.Last.Finish != "" || d.Tokens.Reasoning != nil {
		t.Errorf("delegate: %+v %+v", d, d.Last)
	}
	noSentinel(t, "a finish reason that isn't one", ss)
	if strings.Contains(fmt.Sprint(ss), "pw") {
		t.Error("the server's password was kept")
	}
	if ss, _, err := parseHermes(nil, w, now); err != nil || ss != nil {
		t.Errorf("no rows: %v %v", ss, err)
	}
	if _, _, err := parseHermes([]byte("Error: no such table"), w, now); err == nil {
		t.Error("not JSON, and no error")
	}
}

// Hermes's windows: config.yaml first (the provider at the session's
// address, then any provider with the model, then the main model), then its
// cache. Nothing but the windows, addresses and the main model is kept.
func TestHermesWindows(t *testing.T) {
	cfg := parseHermesConfig([]byte(`# Hermes
model:
  default: inkling-2-mini:26b
  provider: rgb
  base_url: http://rgb.example.ts.net:11435/v1
  context_length: 65536
  api_key: ` + sentinel + `
notes: |
  context_length: 999
  providers:
providers:
  ollama-launch:
    api: http://localhost:11434/v1
    api_key: "` + sentinel + `"
    models:
      qwen3.6:35b-mlx:
        context_length: 65536   # set by hand
      "shared:7b":
        context_length: 8192
    context_length: 32768
  rgb:
    api: 'http://rgb.example.ts.net:11435/v1'
    context_length: 65536
    models:
      qwen3.6:35b:
        context_length: 131072
      shared:7b:
        context_length: 16384
    fallbacks:
      - name: ` + sentinel + `
        context_length: 1
  mac-mlx:
    api: http://127.0.0.1:11430/v1
    models:
      Qwen3.6-35B-A3B-4bit:
        context_length: 65536
`))
	noSentinel(t, "config.yaml", fmt.Sprintf("%+v %+v %+v %+v", *cfg, *cfg.providers["ollama-launch"], *cfg.providers["rgb"], *cfg.providers["mac-mlx"]))
	cache := parseHermesWindows([]byte("context_lengths:\n  gemma4:31b-cloud@http://127.0.0.1:11434/v1: 262144\n  'odd:1b@http://127.0.0.1:1/v1': 4096\n" +
		"  odd:1b@http://127.0.0.1:2/v1: 4096\n  split:1b@http://127.0.0.1:1/v1: 1\n  split:1b@http://127.0.0.1:2/v1: 2\n  # comment: 5\n  bad@x: nope\n"))
	if len(cache) != 5 || cache["gemma4:31b-cloud@http://127.0.0.1:11434/v1"] != 262144 || cache["odd:1b@http://127.0.0.1:1/v1"] != 4096 {
		t.Errorf("cache: %v", cache)
	}
	w := hermesWindows{cfg, cache}
	for _, c := range []struct {
		model, base string
		want        int
	}{
		{"qwen3.6:35b", "http://rgb.example.ts.net:11435/v1", 131072}, // the provider at that address, the model's own
		{"other:1b", "http://rgb.example.ts.net:11435/v1", 65536},     // that provider's
		{"qwen3.6:35b-mlx", "http://127.0.0.1:11430/v1", 65536},       // another provider has the model
		{"Qwen3.6-35B-A3B-4bit", "http://127.0.0.1:11430/v1", 65536},  // the router, as mac-mlx's api
		{"shared:7b", "http://127.0.0.1:9/v1", 0},                     // providers disagree
		{"shared:7b", "http://localhost:11434/v1", 8192},              // but the address settles it
		{"inkling-2-mini:26b", "http://127.0.0.1:9/v1", 65536},        // the main model
		{"gemma4:31b-cloud", "http://127.0.0.1:11434/v1", 262144},     // the cache
		{"odd:1b", "http://127.0.0.1:3/v1", 4096},                     // the cache, agreeing
		{"split:1b", "http://127.0.0.1:3/v1", 0},                      // the cache, disagreeing
		{"", "http://127.0.0.1:11434/v1", 0},
	} {
		got := 0
		if p := w.window(c.model, c.base); p != nil {
			got = *p
		}
		if got != c.want {
			t.Errorf("%s at %s: %d, want %d", c.model, c.base, got, c.want)
		}
	}
	if cfg.providers["rgb"].models["context_length"] != 0 || cfg.window != 65536 || cfg.model != "inkling-2-mini:26b" {
		t.Errorf("config: %+v", cfg)
	}
	if parseHermesConfig(nil) != nil || (hermesWindows{}).window("x", "") != nil {
		t.Error("windows without settings")
	}
}

func TestParseOpenCode(t *testing.T) {
	now := time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)
	ms := func(ago time.Duration) float64 { return float64(now.Add(-ago).UnixMilli()) }
	out := sqliteJSON(t,
		map[string]any{"id": "ses_main", "parent": nil, "model": "qwen3.6:35b", "provider": "rgb", "project": "familiar",
			"started": ms(time.Hour), "updated": ms(time.Minute), "tok_in": 19539, "tok_out": 12405, "reasoning": 7,
			"cache_read": 258016, "cache_write": 10, "calls": 12, "turns": 2, "compactions": 1, "compacted_at": ms(30 * time.Minute),
			"last_model": "Qwen3.6-35B-A3B-4bit", "last_provider": "mac-mlx", "last_in": 724, "last_cache_read": 29635, "last_cache_write": 0,
			"last_out": 426, "last_start": ms(70 * time.Second), "last_end": ms(time.Minute), "last_finish": "tool-calls"},
		map[string]any{"id": "ses_child", "parent": "ses_main", "model": "qwen3.8:27b", "provider": "rgb", "project": "familiar",
			"started": ms(2 * time.Minute), "updated": ms(2 * time.Minute), "calls": 0, "last_in": nil, "last_end": nil},
	)
	cfg := []byte(`{"$schema": "https://opencode.ai/config.json", "model": "rgb/qwen3.6:35b",
		"provider": {"rgb": {"options": {"baseURL": "http://rgb.example.ts.net:11435/v1", "apiKey": "` + sentinel + `"},
			"models": {"qwen3.6:35b": {"name": "` + sentinel + `", "limit": {"context": 131072, "output": 8192}}}}},
		"providers": {"mac-mlx": {"settings": {"baseURL": "http://127.0.0.1:11430/v1", "apiKey": "` + sentinel + `"},
			"models": {"qwen-mac": {"modelID": "Qwen3.6-35B-A3B-4bit", "limit": {"context": 65536}}}}}}`)
	providers := parseOpenCodeConfig(cfg)
	noSentinel(t, "opencode.json", fmt.Sprintf("%+v", providers))
	ss, pending, err := parseOpenCode(out, providers, now)
	if err != nil || len(ss) != 2 || len(pending) != 0 {
		t.Fatalf("%v %+v %+v", err, ss, pending)
	}
	s := ss[0]
	want := Session{Harness: HarnessOpenCode, ID: "ses_main", Model: "Qwen3.6-35B-A3B-4bit", Origin: "127.0.0.1:11430", Project: "familiar",
		Started: ptr(now.Add(-time.Hour)), Updated: now.Add(-time.Minute), Turns: 2, Calls: 12,
		Tokens:      SessionTokens{In: 19539, Out: 12405, CacheRead: 258016, CacheWrite: 10, Reasoning: ptr(int64(7))},
		Context:     &Context{Window: ptr(65536), Used: ptr(30359), Fill: ptr(46.3)},
		Compactions: 1, Compacted: &Compaction{At: ptr(now.Add(-30 * time.Minute))},
		Last:   &Call{Start: ptr(now.Add(-70 * time.Second)), End: ptr(now.Add(-time.Minute)), Prompt: ptr(30359), Cached: ptr(29635), Output: ptr(426), Finish: "tool-calls"},
		Status: StatusIdle, Since: ptr(now.Add(-time.Minute))}
	if !reflect.DeepEqual(s, want) {
		got, _ := json.Marshal(s)
		exp, _ := json.Marshal(want)
		t.Errorf("opencode:\n got %s\nwant %s", got, exp)
	}
	c := ss[1]
	if !c.Subagent || c.Parent != "ses_main" || c.Model != "qwen3.8:27b" || c.Origin != "rgb.example.ts.net:11435" || c.Context != nil || c.Last != nil {
		t.Errorf("child: %+v", c)
	}
	if p := providers["rgb"].window("qwen3.6:35b"); p == nil || *p != 131072 {
		t.Errorf("window by name: %v", p)
	}
	if parseOpenCodeConfig([]byte("// a comment\n{}")) != nil {
		t.Error("JSONC read as JSON")
	}
}

func TestClaudeSettings(t *testing.T) {
	dir := t.TempDir()
	write := func(body string) string {
		p := filepath.Join(dir, "settings.json")
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	w, o := readClaudeSettings(write(`{"env": {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": "65536", "ANTHROPIC_AUTH_TOKEN": "` + sentinel + `",
		"ANTHROPIC_BASE_URL": "http://127.0.0.1:11430"}, "permissions": {"allow": ["` + sentinel + `"]}}`))
	if w == nil || *w != 65536 || o != "127.0.0.1:11430" {
		t.Errorf("string: %v %q", w, o)
	}
	if w, _ := readClaudeSettings(write(`{"env": {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": 131072}}`)); w == nil || *w != 131072 {
		t.Errorf("number: %v", w)
	}
	for _, bad := range []string{`{"env": {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": "lots"}}`, `{"env": {}}`, `not json`} {
		if w, o := readClaudeSettings(write(bad)); w != nil || o != "" {
			t.Errorf("%s: %v %q", bad, w, o)
		}
	}
	if w, _ := readClaudeSettings(filepath.Join(dir, "missing.json")); w != nil {
		t.Error("a window from no file")
	}
}

// claudeLog writes claude-local's lines for a test: a prompt, a reply in
// two blocks (one line each, the same message id), its tool's result, the
// reply after, and the bookkeeping lines claude-local writes between,
// several of them carrying text. The first prompt is the conversation's
// title (firstPrompt); every other text is the sentinel.
type claudeLog struct {
	t       *testing.T
	path    string
	at      time.Time
	cwd     string // the folder claude-local ran in, on each line that has one
	prompts int
}

// firstPrompt is what claudeLog's first prompt says, and the title made of it.
const firstPrompt, firstTitle = "Fix the flaky\n\t test   in record-crate ", "Fix the flaky test in record-crate"

func (l *claudeLog) line(v map[string]any) string {
	l.at = l.at.Add(time.Second)
	if _, ok := v["timestamp"]; !ok {
		v["timestamp"] = l.at.Format(time.RFC3339Nano)
	}
	if _, ok := v["cwd"]; !ok && l.cwd != "" {
		v["cwd"] = l.cwd
	}
	out, err := json.Marshal(v)
	if err != nil {
		l.t.Fatal(err)
	}
	return string(out) + "\n"
}

func (l *claudeLog) user() string {
	text := sentinel
	if l.prompts++; l.prompts == 1 {
		text = firstPrompt
	}
	return l.line(map[string]any{"type": "user", "sessionId": "s1", "isSidechain": false, "promptId": "p1",
		"message": map[string]any{"role": "user", "content": text}})
}

func (l *claudeLog) reply(id, stop string, in, cacheWrite, cacheRead, out int, sidechain bool) string {
	msg := func(stopReason any, block map[string]any) map[string]any {
		return map[string]any{"type": "assistant", "sessionId": "s1", "isSidechain": sidechain, "requestedModel": "qwen3.6:35b-mlx",
			"message": map[string]any{"id": id, "model": "qwen3.6:35b-mlx", "role": "assistant", "stop_reason": stopReason,
				"content": []any{block},
				"usage":   map[string]any{"input_tokens": in, "cache_creation_input_tokens": cacheWrite, "cache_read_input_tokens": cacheRead, "output_tokens": out}}}
	}
	return l.line(msg(nil, map[string]any{"type": "thinking", "thinking": sentinel})) +
		l.line(msg(stop, map[string]any{"type": "text", "text": sentinel}))
}

func (l *claudeLog) tool() string {
	return l.line(map[string]any{"type": "user", "sessionId": "s1", "toolUseResult": map[string]any{"stdout": sentinel},
		"message": map[string]any{"role": "user", "content": []any{map[string]any{"type": "tool_result", "content": sentinel}}}})
}

func (l *claudeLog) noise() string {
	return `{"type":"last-prompt","lastPrompt":"` + sentinel + `","sessionId":"s1"}` + "\n" +
		`{"type":"api-request","id":"r1","params":{"system":"` + sentinel + `"},"sessionId":"s1"}` + "\n" +
		`{"type":"api-request-blob","message":"` + sentinel + `","sessionId":"s1"}` + "\n"
}

func (l *claudeLog) compact(pre, post int) string {
	return l.line(map[string]any{"type": "system", "subtype": "compact_boundary", "sessionId": "s1", "content": sentinel,
		"compactMetadata": map[string]any{"trigger": "auto", "preTokens": pre, "postTokens": post, "runningTurnPrompt": sentinel}})
}

func (l *claudeLog) append(s string) {
	f, err := os.OpenFile(l.path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		l.t.Fatal(err)
	}
	defer f.Close()
	if _, err := f.WriteString(s); err != nil {
		l.t.Fatal(err)
	}
}

func onlySession(t *testing.T, ss []Session, id string) Session {
	t.Helper()
	for _, s := range ss {
		if s.ID == id {
			return s
		}
	}
	t.Fatalf("no session %s in %+v", id, ss)
	return Session{}
}

// claude-local's files are read from where the last read stopped: appends,
// a line still being written, a malformed line, a file cut short or put in
// another's place, a subagent's lines in its conversation's file and in
// its own, a reply's blocks on lines of their own, and a compaction.
func TestClaudeTail(t *testing.T) {
	root := t.TempDir()
	proj := filepath.Join(root, "-Users-olivia-Source-record-crate")
	if err := os.MkdirAll(filepath.Join(proj, "s1", "subagents"), 0o700); err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC().Truncate(time.Second)
	l := &claudeLog{t: t, path: filepath.Join(proj, "s1.jsonl"), at: now.Add(-10 * time.Minute), cwd: "/Users/olivia/Source/record-crate"}
	tail := newClaudeTail(root)
	window := ptr(65536)
	read := func() Session {
		t.Helper()
		ss, err := tail.read(now, sessionEnv{window: window, origin: "127.0.0.1:11430"})
		if err != nil {
			t.Fatal(err)
		}
		return onlySession(t, ss, "s1")
	}

	l.append(l.user() + l.noise() + l.reply("msg_1", "tool_use", 1000, 500, 0, 40, false) + l.tool() + l.user())
	s := read()
	if s.Calls != 1 || s.Turns != 0 || s.Tokens != (SessionTokens{In: 1000, CacheWrite: 500, Out: 40}) || s.Model != "qwen3.6:35b-mlx" || s.Title != firstTitle ||
		s.Project != "record-crate" || s.Origin != "127.0.0.1:11430" || s.Subagent ||
		*s.Context.Used != 1500 || *s.Context.Fill != 2.3 || s.Last.Finish != "tool_use" {
		t.Fatalf("first read: %+v %+v %+v", s, s.Context, s.Last)
	}
	if s.Last.Start == nil || s.Last.End == nil || !s.Last.Start.Before(*s.Last.End) || *s.Last.Prompt != 1500 || *s.Last.Cached != 0 {
		t.Errorf("last call: %+v", s.Last)
	}

	// Appends; a malformed line and a subagent's line in the conversation's own file are skipped.
	l.append("{not json\n" + l.reply("msg_side", "end_turn", 99999, 0, 0, 1, true) +
		l.reply("msg_2", "end_turn", 20, 0, 1500, 300, false))
	s = read()
	if s.Calls != 2 || s.Turns != 1 || s.Tokens.In != 1020 || s.Tokens.CacheRead != 1500 || s.Tokens.Out != 340 || *s.Context.Used != 1520 {
		t.Errorf("after appends: %+v %+v", s, s.Context)
	}

	// A line still being written waits for its end.
	partial := l.reply("msg_3", "end_turn", 30, 0, 1820, 50, false)
	cut := strings.Index(partial, "\n") / 2
	l.append(partial[:cut])
	if s = read(); s.Calls != 2 {
		t.Errorf("a half-written line was read: %+v", s)
	}
	l.append(partial[cut:])
	if s = read(); s.Calls != 3 || s.Turns != 2 || *s.Context.Used != 1850 {
		t.Errorf("the finished line: %+v", s)
	}
	off := tail.files[l.path].offset
	if st, _ := os.Stat(l.path); st.Size() != off {
		t.Errorf("offset %d, file %d", off, st.Size())
	}

	// A compaction leaves the context at its size after, until the next call.
	l.append(l.compact(1900, 400))
	s = read()
	if s.Compactions != 1 || *s.Compacted.Pre != 1900 || *s.Compacted.Post != 400 || *s.Context.Used != 400 || s.Compacted.At == nil {
		t.Errorf("compacted: %+v %+v", s.Compacted, s.Context)
	}
	l.append(l.reply("msg_4", "end_turn", 10, 0, 420, 5, false))
	if s = read(); *s.Context.Used != 430 || s.Compactions != 1 {
		t.Errorf("after the compaction: %+v", s.Context)
	}

	// A subagent's own file is a session of its own, under its conversation.
	sub := &claudeLog{t: t, path: filepath.Join(proj, "s1", "subagents", "agent-a1b2.jsonl"), at: now.Add(-3 * time.Minute)}
	sub.append(sub.reply("msg_s1", "end_turn", 5000, 0, 0, 100, true))
	ss, _ := tail.read(now, sessionEnv{window: window})
	a := onlySession(t, ss, "agent-a1b2")
	if !a.Subagent || a.Parent != "s1" || a.Calls != 1 || *a.Context.Used != 5000 || a.Project != "" {
		t.Errorf("subagent: %+v", a)
	}
	// The folder's name only: never the whole path, which names the home folder.
	if out := fmt.Sprint(ss); strings.Contains(out, "Users-olivia") || strings.Contains(out, "/Users/") {
		t.Errorf("a home path published: %s", out)
	}
	if s := onlySession(t, ss, "s1"); s.Calls != 4 {
		t.Errorf("the subagent counted in its conversation: %+v", s)
	}

	// Cut short: read again from the start.
	if err := os.Truncate(l.path, 0); err != nil {
		t.Fatal(err)
	}
	l.append(l.user() + l.reply("msg_9", "end_turn", 7, 0, 0, 1, false))
	if s = read(); s.Calls != 1 || s.Tokens.In != 7 || s.Compactions != 0 {
		t.Errorf("after truncation: %+v", s)
	}

	// Another file in its place (a rotation): read again from the start.
	l2 := &claudeLog{t: t, path: l.path + ".new", at: l.at}
	l2.append(l2.user() + l2.noise() + l2.reply("msg_a", "end_turn", 1, 0, 0, 1, false) + l2.reply("msg_b", "end_turn", 2, 0, 0, 1, false))
	if err := os.Rename(l2.path, l.path); err != nil {
		t.Fatal(err)
	}
	if s = read(); s.Calls != 2 || s.Tokens.In != 3 {
		t.Errorf("after rotation: %+v", s)
	}

	// Files untouched for 12 hours aren't read; one gone is forgotten.
	old := filepath.Join(proj, "old.jsonl")
	if err := os.WriteFile(old, []byte(l.reply("msg_old", "end_turn", 1, 0, 0, 1, false)), 0o600); err != nil {
		t.Fatal(err)
	}
	stale := now.Add(-13 * time.Hour)
	if err := os.Chtimes(old, stale, stale); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(sub.path); err != nil {
		t.Fatal(err)
	}
	ss, _ = tail.read(now, sessionEnv{window: window})
	if len(ss) != 1 || ss[0].ID != "s1" || tail.files[old] != nil {
		t.Errorf("old and gone files: %+v", ss)
	}
	noSentinel(t, "claude-local's sessions", ss)
	noSentinel(t, "the tail's state", fmt.Sprintf("%+v", tail.files[l.path].conv))
}

// claude-local run from the home folder is published as "~": the home
// folder's name is the account's. A folder in it keeps its own name.
func TestClaudeLocalFromTheHomeFolder(t *testing.T) {
	home := filepath.Join(t.TempDir(), "olivia")
	if err := os.MkdirAll(home, 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home) // Windows's
	root := t.TempDir()
	proj := filepath.Join(root, "-Users-olivia")
	if err := os.MkdirAll(proj, 0o700); err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC().Truncate(time.Second)
	tail := newClaudeTail(root)
	for id, c := range map[string]struct{ cwd, want string }{
		"s1": {home, "~"},
		"s2": {home + string(filepath.Separator), "~"},
		"s3": {filepath.Join(home, "Source", "record-crate"), "record-crate"},
	} {
		l := &claudeLog{t: t, path: filepath.Join(proj, id+".jsonl"), at: now.Add(-time.Minute), cwd: c.cwd}
		l.append(l.user() + l.reply("msg_"+id, "end_turn", 10, 0, 0, 1, false))
		ss, err := tail.read(now, sessionEnv{})
		if err != nil {
			t.Fatal(err)
		}
		if s := onlySession(t, ss, id); s.Project != c.want {
			t.Errorf("%s: project %q, want %q", c.cwd, s.Project, c.want)
		}
		if out := fmt.Sprint(ss); strings.Contains(out, "olivia") {
			t.Errorf("the account's name published: %s", out)
		}
	}
}

func TestReadLine(t *testing.T) {
	long := strings.Repeat("x", 300)
	br := bufio.NewReaderSize(strings.NewReader(long+"\nshort\n"+"partial"), 16)
	line, n, complete, _ := readLine(br, 100)
	if line != nil || n != 301 || !complete {
		t.Errorf("long: %q %d %v", line, n, complete)
	}
	line, n, complete, _ = readLine(br, 100)
	if string(line) != "short\n" || n != 6 || !complete {
		t.Errorf("short: %q %d %v", line, n, complete)
	}
	line, _, complete, err := readLine(br, 100)
	if line != nil || complete || err == nil {
		t.Errorf("partial: %q %v %v", line, complete, err)
	}
}

func TestSQLiteURI(t *testing.T) {
	for in, want := range map[string]string{
		"/Users/olivia/.hermes/state.db": "file:/Users/olivia/.hermes/state.db?mode=ro",
		"/tmp/a b/x?y#z%.db":             "file:/tmp/a%20b/x%3Fy%23z%25.db?mode=ro",
	} {
		if got := sqliteURI(in); got != want {
			t.Errorf("%s: %s", in, got)
		}
	}
}

// fakeStores lays out each harness's store in a temp folder, with answers
// for the SQLite ones.
func fakeStores(t *testing.T) (sessionStores, *sessionReader, *[]string) {
	dir := t.TempDir()
	st := sessionStores{
		sqlite:         "sqlite3",
		hermesDB:       filepath.Join(dir, "state.db"),
		openCodeDB:     filepath.Join(dir, "opencode.db"),
		claudeProjects: filepath.Join(dir, "projects"),
		claudeSettings: filepath.Join(dir, "settings.json"),
		codexHome:      filepath.Join(dir, "codex-local"),
	}
	var mu sync.Mutex
	logs := []string{}
	r := newSessionReader(st, func(f string, a ...any) {
		mu.Lock()
		logs = append(logs, fmt.Sprintf(f, a...))
		mu.Unlock()
	})
	return st, r, &logs
}

// The reader lists only the harnesses whose store is here, keeps a day of
// sessions, newest first and at most 50, counts the active ones apart from
// subagents, and gives each harness its latest active session's context.
func TestSessions(t *testing.T) {
	st, r, logs := fakeStores(t)
	now := time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)
	var hermes []map[string]any
	at := func(ago time.Duration) float64 { return float64(now.Add(-ago).Unix()) }
	hermes = append(hermes,
		map[string]any{"id": "h-active", "updated": at(time.Minute), "started": at(time.Hour), "model": "m1", "last_prompt": 5000},
		map[string]any{"id": "h-older", "updated": at(5 * time.Minute), "model": "m0", "last_prompt": 9000},
		map[string]any{"id": "h-ended", "updated": at(30 * time.Second), "ended": at(30 * time.Second), "model": "m2"},
		map[string]any{"id": "h-sub", "updated": at(10 * time.Second), "subagent": 1, "parent": "h-active"},
		map[string]any{"id": "h-idle", "updated": at(20 * time.Minute)},
		map[string]any{"id": "h-old", "updated": at(25 * time.Hour)})
	for i := range 60 {
		hermes = append(hermes, map[string]any{"id": fmt.Sprintf("h-%02d", i), "updated": at(2*time.Hour + time.Duration(i)*time.Minute)})
	}
	var calls []string
	r.query = func(_ context.Context, db, sql string) ([]byte, error) {
		calls = append(calls, filepath.Base(db))
		if !strings.HasPrefix(sql, "SELECT") && !strings.HasPrefix(sql, "WITH") {
			t.Errorf("not a SELECT: %s", sql)
		}
		switch db {
		case st.hermesDB:
			if !strings.Contains(sql, fmt.Sprint(now.Add(-24*time.Hour).Unix())) {
				t.Errorf("hermes's cutoff: %s", sql)
			}
			return sqliteJSON(t, hermes...), nil
		case st.openCodeDB:
			return nil, errors.New("opencode.db: database is locked")
		}
		t.Errorf("asked %s", db)
		return nil, nil
	}

	// Only Hermes's store is here.
	if err := os.WriteFile(st.hermesDB, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	s := r.read(context.Background(), now)
	if len(s.Harnesses) != 1 || s.V != 1 || !s.At.Equal(now) {
		t.Fatalf("harnesses: %+v", s.Harnesses)
	}
	h := s.Harnesses[0]
	if h.Name != HarnessHermes || h.Active != 2 || h.Subagents != 1 || h.Recent != 50 || h.Session != "h-active" || h.Model != "m1" ||
		h.Context == nil || *h.Context.Used != 5000 || h.Error != "" {
		t.Errorf("hermes: %+v", h)
	}
	if len(s.Sessions) != 50 || s.Sessions[0].ID != "h-sub" || s.Sessions[1].ID != "h-ended" || !s.Sessions[0].Active || s.Sessions[1].Active {
		t.Errorf("sessions: %d, first %+v %+v", len(s.Sessions), s.Sessions[0], s.Sessions[1])
	}
	for i, x := range s.Sessions {
		if x.ID == "h-old" || (i > 0 && x.Updated.After(s.Sessions[i-1].Updated)) {
			t.Errorf("session %d: %+v", i, x)
		}
	}

	// OpenCode's store is here too, and can't be read: it's listed with why, and that's logged once.
	if err := os.WriteFile(st.openCodeDB, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	for range 3 {
		s = r.read(context.Background(), now)
	}
	if len(s.Harnesses) != 2 || s.Harnesses[1].Name != HarnessOpenCode || s.Harnesses[1].Error != "opencode.db: database is locked" {
		t.Errorf("opencode: %+v", s.Harnesses)
	}
	if len(*logs) != 1 || !strings.Contains((*logs)[0], "database is locked") {
		t.Errorf("logged: %q", *logs)
	}

	// claude-local's projects folder appears.
	if err := os.MkdirAll(st.claudeProjects, 0o700); err != nil {
		t.Fatal(err)
	}
	if s = r.read(context.Background(), now); len(s.Harnesses) != 3 || s.Harnesses[2].Name != HarnessClaudeLocal || s.Harnesses[2].Recent != 0 {
		t.Errorf("claude-local: %+v", s.Harnesses)
	}
	// And codex-local's home, with no conversation yet.
	if err := os.MkdirAll(st.codexHome, 0o700); err != nil {
		t.Fatal(err)
	}
	if s = r.read(context.Background(), now); len(s.Harnesses) != 4 || s.Harnesses[3].Name != HarnessCodexLocal || s.Harnesses[3].Recent != 0 || s.Harnesses[3].Error != "" {
		t.Errorf("codex-local: %+v", s.Harnesses)
	}
	// The first read asks Hermes for its sessions and then its turns; each read asks OpenCode, locked, for its sessions only.
	locked := 0
	for _, c := range calls {
		if c == "opencode.db" {
			locked++
		}
	}
	if want := []string{"state.db", "state.db"}; !reflect.DeepEqual(calls[:2], want) || locked != 5 {
		t.Errorf("queries: %v", calls)
	}
}

// Turns that can't be read leave the sessions as read: the harness isn't
// marked unreadable, and why is logged once.
func TestSessionsWithoutTurns(t *testing.T) {
	st, r, logs := fakeStores(t)
	now := time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)
	failing := true
	r.query = func(_ context.Context, db, sql string) ([]byte, error) {
		if strings.Contains(sql, "LIMIT 80") { // the turns
			if failing {
				return nil, &sqliteError{public: filepath.Base(db) + ": database is locked", detail: filepath.Base(db) + ": database is locked (5)"}
			}
			return nil, nil
		}
		if db == st.openCodeDB {
			return sqliteJSON(t, map[string]any{"id": "o1", "updated": float64(now.Add(-time.Minute).UnixMilli())}), nil
		}
		return sqliteJSON(t, map[string]any{"id": "h1", "updated": float64(now.Add(-time.Minute).Unix())}), nil
	}
	for _, db := range []string{st.hermesDB, st.openCodeDB} {
		if err := os.WriteFile(db, nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	for range 3 {
		s := r.read(context.Background(), now)
		if len(s.Harnesses) != 2 || len(s.Sessions) == 0 {
			t.Fatalf("read: %+v", s)
		}
		for _, h := range s.Harnesses {
			if h.Error != "" || h.Recent == 0 {
				t.Errorf("%s: %+v", h.Name, h)
			}
		}
	}
	if len(*logs) != 2 || !strings.Contains((*logs)[0], "hermes's turns: state.db: database is locked (5)") ||
		!strings.Contains((*logs)[1], "opencode's turns: opencode.db: database is locked (5)") {
		t.Errorf("logged: %q", *logs)
	}
	failing = false
	r.read(context.Background(), now)
	failing = true
	r.read(context.Background(), now)
	if len(*logs) != 4 {
		t.Errorf("logged again once read: %q", *logs)
	}
}

// A SQLite store whose database and write-ahead log have the same times and
// sizes as when it was last asked isn't asked again: its answers are kept,
// and what each session is doing is worked out again from them. A change to
// either file, a file still being written when it was asked, a query that
// failed and five minutes passing each ask it again.
func TestSessionsSkipUnchangedStores(t *testing.T) {
	st, r, _ := fakeStores(t)
	now := time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)
	still := now.Add(-time.Hour) // when the store's files last changed
	wall := still.Add(time.Minute)
	r.clock = func() time.Time { return wall }
	var asked []string
	fail := false
	r.query = func(_ context.Context, db, sql string) ([]byte, error) {
		what := "sessions"
		if strings.Contains(sql, "LIMIT 80") {
			what = "turns"
		}
		asked = append(asked, what)
		if fail {
			return nil, errors.New("state.db: database is locked")
		}
		if what == "turns" {
			return nil, nil
		}
		return sqliteJSON(t, map[string]any{"id": "h1", "updated": float64(now.Add(-12 * time.Minute).Unix()), "tail_role": "user",
			"tail_at": float64(now.Add(-12 * time.Minute).Unix())}), nil
	}
	write := func(p string, data string, at time.Time) {
		t.Helper()
		if err := os.WriteFile(p, []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(p, at, at); err != nil {
			t.Fatal(err)
		}
	}
	read := func(at time.Time, want ...string) *Sessions {
		t.Helper()
		asked = nil
		s := r.read(context.Background(), at)
		if !reflect.DeepEqual(asked, want) && !(len(asked) == 0 && len(want) == 0) {
			t.Errorf("at %v: asked %v, want %v", at.Sub(now), asked, want)
		}
		return s
	}
	write(st.hermesDB, "db", still)
	read(now, "sessions", "turns")
	s := read(now.Add(3 * time.Second))
	if len(s.Sessions) != 1 || s.Sessions[0].Status != StatusWaiting || !s.Sessions[0].Active {
		t.Errorf("from the kept answers: %+v", s.Sessions)
	}
	if s := read(now.Add(4 * time.Minute)); s.Sessions[0].Status != StatusStale || s.Sessions[0].Active {
		t.Errorf("worked out again 4 minutes on: %+v", s.Sessions)
	}
	read(now.Add(5*time.Minute), "sessions", "turns") // five minutes after it was asked
	read(now.Add(5*time.Minute + 3*time.Second))

	// Its write-ahead log appears, grows, or changes in place; the database changes.
	write(st.hermesDB+"-wal", "w", still)
	read(now.Add(6*time.Minute), "sessions", "turns")
	read(now.Add(6*time.Minute + 3*time.Second))
	write(st.hermesDB+"-wal", "wal", still)
	read(now.Add(7*time.Minute), "sessions", "turns")
	write(st.hermesDB+"-wal", "WAL", still.Add(time.Second))
	read(now.Add(7*time.Minute+3*time.Second), "sessions", "turns")
	write(st.hermesDB, "db2", still.Add(time.Second))
	read(now.Add(7*time.Minute+6*time.Second), "sessions", "turns")
	read(now.Add(7*time.Minute + 9*time.Second))

	// Written a moment before it was asked: asked again, until it has been still for 2 seconds.
	write(st.hermesDB, "db3", wall.Add(-time.Second))
	read(now.Add(8*time.Minute), "sessions", "turns")
	read(now.Add(8*time.Minute+3*time.Second), "sessions", "turns")
	wall = wall.Add(5 * time.Second)
	read(now.Add(8*time.Minute+6*time.Second), "sessions", "turns")
	read(now.Add(8*time.Minute + 9*time.Second))

	// A query that failed is asked again.
	write(st.hermesDB, "db4", still)
	fail = true
	read(now.Add(9*time.Minute), "sessions")
	read(now.Add(9*time.Minute+3*time.Second), "sessions")
	fail = false
	read(now.Add(9*time.Minute+6*time.Second), "sessions", "turns")
	read(now.Add(9*time.Minute + 9*time.Second))
}

// The Collector reads the conversations in the background with Run, and on
// demand with ReadSessions; Sessions is nil before the first read.
func TestCollectorSessions(t *testing.T) {
	st, r, _ := fakeStores(t)
	if err := os.WriteFile(st.hermesDB, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	clk := newClock()
	var mu sync.Mutex
	n := 0
	r.query = func(context.Context, string, string) ([]byte, error) {
		mu.Lock()
		n++
		mu.Unlock()
		return sqliteJSON(t, map[string]any{"id": "h1", "updated": float64(clk.Now().Unix())}), nil
	}
	c := New(Config{Logf: func(string, ...any) {}})
	if c.SessionsOn() || c.ReadSessions(context.Background()) != nil {
		t.Error("sessions read with them off")
	}
	c.now, c.sess = clk.Now, r
	if c.Sessions() != nil {
		t.Error("sessions before a read")
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		c.Run(ctx, nil)
		close(done)
	}()
	deadline := time.Now().Add(5 * time.Second)
	for c.Sessions() == nil && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	cancel()
	<-done
	s := c.Sessions()
	if s == nil || len(s.Sessions) != 1 || !s.Sessions[0].Active {
		t.Fatalf("after Run: %+v", s)
	}
	if got := c.ReadSessions(context.Background()); got == nil || got == s || c.Sessions() != got {
		t.Error("ReadSessions didn't keep a new read")
	}
}

func TestSessionsOffElsewhere(t *testing.T) {
	_, ok := sessionStorePaths()
	if c := New(Config{Sessions: true, Logf: func(string, ...any) {}}); c.SessionsOn() != ok {
		t.Errorf("sessions on: %v, stores here: %v", c.SessionsOn(), ok)
	}
}

func TestHomeAlias(t *testing.T) {
	home := filepath.Join(t.TempDir(), "olivia")
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home) // Windows's
	for in, want := range map[string]string{"olivia": "~", "record-crate": "record-crate", "": ""} {
		if got := homeAlias(in); got != want {
			t.Errorf("homeAlias(%q) = %q, want %q", in, got, want)
		}
	}
}
