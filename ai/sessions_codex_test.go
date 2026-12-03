package ai

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// codexLog writes a codex-local rollout the way Codex does: one JSON object a
// line, each with its time, type and payload.
type codexLog struct {
	t    *testing.T
	path string
	at   time.Time
}

func (l *codexLog) add(typ string, payload map[string]any) {
	l.t.Helper()
	l.at = l.at.Add(time.Second)
	b, err := json.Marshal(map[string]any{"timestamp": l.at.Format(time.RFC3339Nano), "type": typ, "payload": payload})
	if err != nil {
		l.t.Fatal(err)
	}
	f, err := os.OpenFile(l.path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		l.t.Fatal(err)
	}
	defer f.Close()
	if _, err := f.Write(append(b, '\n')); err != nil {
		l.t.Fatal(err)
	}
}

func usage(in, cached, out, reasoning int) map[string]any {
	return map[string]any{"input_tokens": in, "cached_input_tokens": cached, "cache_write_input_tokens": 0,
		"output_tokens": out, "reasoning_output_tokens": reasoning, "total_tokens": in + out}
}

func tokenCount(total, last map[string]any) map[string]any {
	return map[string]any{"type": "token_count", "info": map[string]any{"total_token_usage": total, "last_token_usage": last,
		"model_context_window": 65536}, "rate_limits": map[string]any{"limit_name": sentinel}}
}

// TestCodexSessions: a codex-local rollout gives its id, model, server,
// folder, turns, calls, token totals, context, compactions and last call,
// read from where the last read stopped; none of its text is kept.
func TestCodexSessions(t *testing.T) {
	home := t.TempDir()
	day := filepath.Join(home, "sessions", "2026", "12", "01")
	if err := os.MkdirAll(day, 0o700); err != nil {
		t.Fatal(err)
	}
	const id = "019adf3e-5a1c-7d42-9b6e-3f2a1c8d4e70"
	now := time.Now().UTC().Truncate(time.Second)
	l := &codexLog{t: t, path: filepath.Join(day, "rollout-2026-12-01T10-00-00-"+id+".jsonl"), at: now.Add(-10 * time.Minute)}
	turn1 := l.at.Add(3 * time.Second).Unix()
	l.add("session_meta", map[string]any{"id": id, "cwd": "/Users/olivia/Source/record-crate", "model_provider": "mac-mlx",
		"base_instructions": map[string]any{"text": sentinel}, "git": map[string]any{"repository_url": sentinel}})
	l.add("turn_context", map[string]any{"cwd": "/Users/olivia/Source/record-crate", "model": "Qwen3.6-35B-A3B-4bit", "effort": "low"})
	l.add("event_msg", map[string]any{"type": "task_started", "started_at": turn1, "model_context_window": 65536})
	l.add("response_item", map[string]any{"type": "message", "role": "user", "content": []any{
		map[string]any{"type": "input_text", "text": "# AGENTS.md instructions for /Users/olivia/Source/record-crate\n\n" + sentinel},
		map[string]any{"type": "input_text", "text": "<environment_context>" + sentinel + "</environment_context>"}}})
	l.add("response_item", map[string]any{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": "Make the\ntests pass"}}})
	l.add("event_msg", map[string]any{"type": "user_message", "message": sentinel, "images": []any{}})
	l.add("response_item", map[string]any{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": sentinel}}})
	l.add("event_msg", map[string]any{"type": "token_count", "info": nil, "rate_limits": map[string]any{}})
	l.add("event_msg", tokenCount(usage(1000, 800, 50, 10), usage(1000, 800, 50, 10)))
	l.add("event_msg", tokenCount(usage(1000, 800, 50, 10), usage(1000, 800, 50, 10))) // the same count again: no new call
	l.add("response_item", map[string]any{"type": "function_call", "name": "shell", "arguments": sentinel})
	l.add("event_msg", tokenCount(usage(3000, 2600, 120, 30), usage(2000, 1800, 70, 20)))
	l.add("event_msg", map[string]any{"type": "task_complete", "last_agent_message": sentinel, "error": nil})
	turn2 := l.at.Add(time.Second)
	l.add("event_msg", map[string]any{"type": "task_started", "started_at": turn2.Unix(), "model_context_window": 65536})
	l.add("event_msg", tokenCount(usage(6000, 5000, 200, 40), usage(3000, 2400, 80, 10)))
	end2 := l.at
	l.add("event_msg", map[string]any{"type": "task_complete", "error": map[string]any{"message": sentinel}})

	tail := newCodexTail(home)
	env := sessionEnv{origins: map[string]string{"mac-mlx": "127.0.0.1:11430"}}
	read := func() Session {
		t.Helper()
		ss, err := tail.read(now, env)
		if err != nil {
			t.Fatal(err)
		}
		return onlySession(t, ss, id)
	}
	s := read()
	tk := s.Tokens
	if s.Harness != HarnessCodexLocal || s.Model != "Qwen3.6-35B-A3B-4bit" || s.Origin != "127.0.0.1:11430" || s.Project != "record-crate" ||
		s.Title != "Make the tests pass" ||
		s.Turns != 2 || s.Calls != 3 || tk.In != 1000 || tk.Out != 200 || tk.CacheRead != 5000 || tk.CacheWrite != 0 ||
		tk.Reasoning == nil || *tk.Reasoning != 40 || s.Compactions != 0 {
		t.Errorf("session: %+v tokens %+v", s, s.Tokens)
	}
	if c := s.Context; c == nil || *c.Window != 65536 || *c.Used != 3000 || *c.Fill != 4.6 {
		t.Errorf("context: %+v", s.Context)
	}
	if c := s.Last; c == nil || *c.Prompt != 3000 || *c.Cached != 2400 || *c.Output != 80 || c.Finish != "error" ||
		!c.Start.Equal(turn2.Truncate(time.Second)) || !c.End.Equal(end2) {
		t.Errorf("last call: %+v (turn began %v, call ended %v)", s.Last, turn2, end2)
	}

	// A compaction: the context is unknown until the next call says it.
	l.add("compacted", map[string]any{"message": sentinel, "replacement_history": []any{map[string]any{"text": sentinel}}})
	if s = read(); s.Compactions != 1 || s.Compacted == nil || s.Compacted.At == nil || s.Context == nil || s.Context.Used != nil || *s.Context.Window != 65536 {
		t.Errorf("after the compaction: %+v %+v", s.Compacted, s.Context)
	}
	l.add("event_msg", map[string]any{"type": "task_started", "started_at": l.at.Unix()})
	l.add("event_msg", tokenCount(usage(7600, 5000, 260, 40), usage(1600, 0, 60, 0)))
	if s = read(); s.Calls != 4 || *s.Context.Used != 1600 || s.Last.Finish != "" {
		t.Errorf("after the next call: calls %d, %+v, %+v", s.Calls, s.Context, s.Last)
	}

	ss, _ := tail.read(now, env)
	noSentinel(t, "codex-local's sessions", ss)
	noSentinel(t, "the tail's state", fmt.Sprintf("%+v", tail.files[l.path].conv))
}

// TestCodexSessionWithoutMeta: a file without session_meta takes its id from
// its name, and is a session from its first line, before any call.
func TestCodexSessionWithoutMeta(t *testing.T) {
	home := t.TempDir()
	day := filepath.Join(home, "sessions", "2026", "12", "01")
	if err := os.MkdirAll(day, 0o700); err != nil {
		t.Fatal(err)
	}
	const id = "019adf3e-0000-7000-8000-000000000001"
	now := time.Now().UTC()
	l := &codexLog{t: t, path: filepath.Join(day, "rollout-2026-12-01T11-00-00-"+id+".jsonl"), at: now.Add(-time.Minute)}
	l.add("turn_context", map[string]any{"model": "/Users/someone/models/x.gguf"})
	tail := newCodexTail(home)
	if ss, _ := tail.read(now, sessionEnv{}); len(ss) != 1 || ss[0].ID != id || ss[0].Calls != 0 || ss[0].Context != nil {
		t.Errorf("no call yet: %+v", ss)
	}
	l.add("event_msg", tokenCount(usage(100, 0, 5, 0), usage(100, 0, 5, 0)))
	ss, _ := tail.read(now, sessionEnv{})
	s := onlySession(t, ss, id)
	if s.Model != "x.gguf" || s.Origin != "" || s.Calls != 1 {
		t.Errorf("%+v", s)
	}
	if ss, _ := newCodexTail("").read(now, sessionEnv{}); ss != nil {
		t.Errorf("no home: %+v", ss)
	}
}

func TestReadCodexConfig(t *testing.T) {
	p := filepath.Join(t.TempDir(), "config.toml")
	os.WriteFile(p, []byte(`model = "Qwen3.6-35B-A3B-4bit"
model_provider = "mac-mlx"
base_url = "http://not-a-provider:1"

[model_providers]
  [model_providers.mac]
    base_url = "http://localhost:11434/v1"
    name = "Mac (Ollama)"
  [model_providers.mac-mlx]
    base_url = "http://127.0.0.1:11430/v1" # the router
    env_key = "`+sentinel+`"
    http_headers = { Authorization = "Bearer `+sentinel+`" }
  [model_providers."rgb"]
    base_url = 'http://rgb.example.ts.net:11435/v1'

[projects]
  [projects."/Users/olivia/Source/LocalAI"]
    trust_level = "trusted"
    base_url = "http://not-a-provider:2"
`), 0o600)
	got := readCodexConfig(p)
	want := map[string]string{"mac": "localhost:11434", "mac-mlx": "127.0.0.1:11430", "rgb": "rgb.example.ts.net:11435"}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("%v, want %v", got, want)
	}
	noSentinel(t, "the origins", got)
	if got := readCodexConfig(filepath.Join(t.TempDir(), "missing.toml")); got != nil {
		t.Errorf("missing: %v", got)
	}
}

// codexFile starts a rollout in a fresh codex-local home and returns its log
// and a tail on that home.
func codexFile(t *testing.T, name string) (*codexLog, *jsonlTail, time.Time) {
	t.Helper()
	home := t.TempDir()
	day := filepath.Join(home, "sessions", "2026", "12", "01")
	if err := os.MkdirAll(day, 0o700); err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC().Truncate(time.Second)
	return &codexLog{t: t, path: filepath.Join(day, name), at: now.Add(-10 * time.Minute)}, newCodexTail(home), now
}

// TestCodexForkAndSubagent: the first session_meta is the conversation's own
// (a fork's copies of its source's come after it); a subagent names its parent.
func TestCodexForkAndSubagent(t *testing.T) {
	const fork, source = "019adf3e-1111-7000-8000-000000000001", "019adf3e-2222-7000-8000-000000000002"
	l, tail, now := codexFile(t, "rollout-2026-12-01T12-00-00-"+fork+".jsonl")
	l.add("session_meta", map[string]any{"id": fork, "cwd": "/Users/olivia/Source/LocalAI", "model_provider": "rgb"})
	l.add("session_meta", map[string]any{"id": source, "cwd": "/Users/olivia/Source/record-crate", "model_provider": "mac-mlx"})
	l.add("event_msg", tokenCount(usage(100, 0, 5, 0), usage(100, 0, 5, 0)))
	ss, _ := tail.read(now, sessionEnv{origins: map[string]string{"rgb": "rgb:11435", "mac-mlx": "127.0.0.1:11430"}})
	if s := onlySession(t, ss, fork); s.Origin != "rgb:11435" || s.Project != "LocalAI" || s.Subagent {
		t.Errorf("fork: %+v", s)
	}

	const child, parent = "019adf3e-3333-7000-8000-000000000003", "019adf3e-4444-7000-8000-000000000004"
	l, tail, now = codexFile(t, "rollout-2026-12-01T12-05-00-"+child+".jsonl")
	l.add("session_meta", map[string]any{"id": child, "parent_thread_id": parent, "source": map[string]any{"subagent": map[string]any{"thread_spawn": map[string]any{"parent_thread_id": parent}}}})
	l.add("event_msg", tokenCount(usage(100, 0, 5, 0), usage(100, 0, 5, 0)))
	ss, _ = tail.read(now, sessionEnv{})
	if s := onlySession(t, ss, child); s.Parent != parent || !s.Subagent {
		t.Errorf("subagent: %+v", s)
	}
}

// TestCodexRevertedConversation: a reverted conversation goes on in a second
// file under the same id; it's one session, the newer.
func TestCodexRevertedConversation(t *testing.T) {
	const id = "019adf3e-5555-7000-8000-000000000005"
	l, tail, now := codexFile(t, "rollout-2026-12-01T13-00-00-"+id+".jsonl")
	l.add("session_meta", map[string]any{"id": id})
	l.add("event_msg", tokenCount(usage(100, 0, 5, 0), usage(100, 0, 5, 0)))
	l2 := &codexLog{t: t, path: filepath.Join(filepath.Dir(l.path), "rollout-2026-12-01T13-10-00-"+id+"_019adf3e-6666-7000-8000-000000000006.jsonl"), at: l.at.Add(time.Minute)}
	l2.add("session_meta", map[string]any{"id": id})
	l2.add("event_msg", tokenCount(usage(300, 0, 9, 0), usage(300, 0, 9, 0)))
	ss, _ := tail.read(now, sessionEnv{})
	if len(ss) != 2 {
		t.Fatalf("files: %+v", ss)
	}
	ss = newestByID(ss)
	if len(ss) != 1 || ss[0].ID != id || *ss[0].Last.Prompt != 300 {
		t.Errorf("one session, the newer: %+v", ss)
	}
	// Without its session_meta, the second file's name still gives the id.
	if c := newCodexConv(l2.path); c.id != id {
		t.Errorf("id from the name: %q", c.id)
	}
}

// TestCodexContextFull: when the server says the context is full, Codex sets
// its total to the window and zeroes the rest. That's no call; the context
// shows full and the conversation's totals stay.
func TestCodexContextFull(t *testing.T) {
	const id = "019adf3e-7777-7000-8000-000000000007"
	l, tail, now := codexFile(t, "rollout-2026-12-01T14-00-00-"+id+".jsonl")
	l.add("session_meta", map[string]any{"id": id})
	l.add("event_msg", tokenCount(usage(60000, 50000, 500, 100), usage(60000, 50000, 500, 100)))
	full := map[string]any{"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "reasoning_output_tokens": 0, "total_tokens": 65536}
	l.add("event_msg", tokenCount(full, map[string]any{"input_tokens": 0, "output_tokens": 0, "total_tokens": 5036}))
	ss, _ := tail.read(now, sessionEnv{})
	s := onlySession(t, ss, id)
	if s.Calls != 1 || s.Tokens.In != 10000 || s.Tokens.CacheRead != 50000 || *s.Context.Used != 65536 || *s.Context.Fill != 100 || *s.Last.Prompt != 60000 {
		t.Errorf("full: calls %d %+v %+v %+v", s.Calls, s.Tokens, s.Context, s.Last)
	}
	// The next call: Codex's total goes on from the window; its own usage is added up.
	l.add("event_msg", tokenCount(usage(20000, 0, 300, 0), usage(20000, 0, 300, 0)))
	ss, _ = tail.read(now, sessionEnv{})
	if s = onlySession(t, ss, id); s.Calls != 2 || s.Tokens.In != 30000 || s.Tokens.Out != 800 || *s.Context.Used != 20000 {
		t.Errorf("after: calls %d %+v %+v", s.Calls, s.Tokens, s.Context)
	}
}

// TestCodexCompactionEstimate: Codex's estimate of the context after a
// compaction (the same total, a new last_token_usage) is its size, whichever
// comes first.
func TestCodexCompactionEstimate(t *testing.T) {
	for _, estimateFirst := range []bool{false, true} {
		const id = "019adf3e-8888-7000-8000-000000000008"
		l, tail, now := codexFile(t, "rollout-2026-12-01T15-00-00-"+id+".jsonl")
		l.add("session_meta", map[string]any{"id": id})
		l.add("event_msg", tokenCount(usage(50000, 40000, 500, 0), usage(50000, 40000, 500, 0)))
		estimate := tokenCount(usage(50000, 40000, 500, 0), map[string]any{"input_tokens": 0, "output_tokens": 0, "total_tokens": 7000})
		if estimateFirst {
			l.add("event_msg", estimate)
		}
		l.add("compacted", map[string]any{"message": sentinel})
		if !estimateFirst {
			l.add("event_msg", estimate)
		}
		ss, _ := tail.read(now, sessionEnv{})
		s := onlySession(t, ss, id)
		if s.Calls != 1 || s.Compactions != 1 || s.Compacted.Post == nil || *s.Compacted.Post != 7000 || *s.Context.Used != 7000 {
			t.Errorf("estimate first %v: calls %d %+v %+v", estimateFirst, s.Calls, s.Compacted, s.Context)
		}
	}
}

// TestCodexFailedTurn: a turn that fails before any call (its server down)
// marks no earlier call; one that fails after a call marks that call.
func TestCodexFailedTurn(t *testing.T) {
	const id = "019adf3e-9999-7000-8000-000000000009"
	l, tail, now := codexFile(t, "rollout-2026-12-01T16-00-00-"+id+".jsonl")
	l.add("session_meta", map[string]any{"id": id})
	l.add("event_msg", map[string]any{"type": "task_started", "started_at": 1796140000.0, "model_context_window": 65536.0})
	l.add("event_msg", tokenCount(usage(100, 0, 5, 0), usage(100, 0, 5, 0)))
	l.add("event_msg", map[string]any{"type": "task_complete", "error": nil})
	l.add("event_msg", map[string]any{"type": "task_started"})
	l.add("event_msg", map[string]any{"type": "task_complete", "error": "connection refused " + sentinel})
	ss, _ := tail.read(now, sessionEnv{})
	s := onlySession(t, ss, id)
	if s.Turns != 2 || s.Last.Finish != "" || *s.Context.Window != 65536 {
		t.Errorf("failed before a call: %+v %+v", s, s.Last)
	}
	l.add("event_msg", map[string]any{"type": "task_started"})
	l.add("event_msg", tokenCount(usage(300, 0, 9, 0), usage(200, 0, 4, 0)))
	l.add("event_msg", map[string]any{"type": "task_complete", "error": map[string]any{"message": sentinel}})
	ss, _ = tail.read(now, sessionEnv{})
	if s = onlySession(t, ss, id); s.Turns != 3 || s.Last.Finish != "error" {
		t.Errorf("failed after a call: %+v", s.Last)
	}
	noSentinel(t, "codex-local's sessions", ss)
}

func TestReadCodexConfigForms(t *testing.T) {
	p := filepath.Join(t.TempDir(), "config.toml")
	os.WriteFile(p, []byte(`[model_providers]
mac = { name = "Mac", base_url = "http://localhost:11434/v1" }
"rgb" = { base_url = 'http://rgb.example.ts.net:11435/v1', env_key = "`+sentinel+`" }

[model_providers.mac-mlx] # the router
base_url = "http://127.0.0.1:11430/v1" # the Mac's
[ model_providers . "spaced" ]
base_url = "http://127.0.0.1:9/v1"
`), 0o600)
	want := map[string]string{"mac": "localhost:11434", "rgb": "rgb.example.ts.net:11435", "mac-mlx": "127.0.0.1:11430", "spaced": "127.0.0.1:9"}
	if got := readCodexConfig(p); fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("%v, want %v", got, want)
	}
}

// TestCodexEstimateLater: an estimate that comes on a later read changes the
// next session read, never one already published; and one that follows a
// full context replaces it.
func TestCodexEstimateLater(t *testing.T) {
	const id = "019adf3e-aaaa-7000-8000-00000000000a"
	l, tail, now := codexFile(t, "rollout-2026-12-01T17-00-00-"+id+".jsonl")
	l.add("session_meta", map[string]any{"id": id})
	l.add("event_msg", tokenCount(usage(60000, 50000, 500, 0), usage(60000, 50000, 500, 0)))
	full := map[string]any{"input_tokens": 0, "output_tokens": 0, "total_tokens": 65536}
	l.add("event_msg", tokenCount(full, map[string]any{"input_tokens": 0, "output_tokens": 0, "total_tokens": 5036}))
	l.add("event_msg", tokenCount(full, map[string]any{"input_tokens": 0, "output_tokens": 0, "total_tokens": 5036})) // again
	l.add("compacted", map[string]any{"message": sentinel})
	ss, _ := tail.read(now, sessionEnv{})
	first := onlySession(t, ss, id)
	if first.Compacted == nil || first.Compacted.Post != nil || *first.Context.Used != 65536 {
		t.Fatalf("before the estimate: %+v %+v", first.Compacted, first.Context)
	}
	l.add("event_msg", tokenCount(full, map[string]any{"input_tokens": 0, "output_tokens": 0, "total_tokens": 8000}))
	ss, _ = tail.read(now, sessionEnv{})
	s := onlySession(t, ss, id)
	if s.Calls != 1 || s.Compacted.Post == nil || *s.Compacted.Post != 8000 || *s.Context.Used != 8000 {
		t.Errorf("after: calls %d %+v %+v", s.Calls, s.Compacted, s.Context)
	}
	if first.Compacted.Post != nil {
		t.Errorf("the session published before changed: %+v", first.Compacted)
	}
}
