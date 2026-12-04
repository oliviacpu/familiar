package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"
)

// What familiar/<id>/ai/calls, familiar/<id>/ai/turns and the additions to
// the snapshot and the sessions carry, and when.

func TestAPIOf(t *testing.T) {
	for path, want := range map[string]string{
		"/v1/chat/completions": "chat", "/chat/completions": "chat", "/v1/messages": "anthropic", "/v1/messages/count_tokens": "anthropic",
		"/v1/responses": "responses", "/api/chat": "ollama", "/api/generate": "ollama", "/v1/completions": "other", "/v1/messagesx": "other",
		"/router/health": "other", "": "",
	} {
		if got := apiOf(path); got != want {
			t.Errorf("%q: %q, want %q", path, got, want)
		}
	}
	for ua, want := range map[string]string{"claude-cli/2.1.3": "claude-cli", "node": "node", "opencode/1.2 (darwin)": "opencode",
		"Hermes-Agent/0.9": "Hermes-Agent", "!!evil": "", "": "", strings.Repeat("a", 50): strings.Repeat("a", 32)} {
		if got := agentOf(ua); got != want {
			t.Errorf("agent %q: %q, want %q", ua, got, want)
		}
	}
}

// The router's calls are published with every field the contract names,
// clipped: the client's product, the path without its query string and the
// API it speaks, model names as
// file names and at most 128 characters, the fallback and the error on one
// line (80 and 120), and the reply's character counts, never its text.
// They go to OnCalls when they change, at most once a second, at least once
// a minute while the router answers, and once more with nothing live when
// it stops.
func TestRouterCalls(t *testing.T) {
	clk := newClock()
	ctx := context.Background()
	r := newFakeRouter(t, clk, map[string]string{"mac": "http://localhost:11434", "rgb": "http://rgb.example.ts.net:11435"})
	long := strings.Repeat("x", 300)
	r.set(func(f *fakeRouter) {
		for i := 1; i <= 35; i++ {
			c := f.call(i, "mac", "qwen3:8b", time.Duration(40-i)*time.Second)
			c["end"], c["status"] = c["start"].(int64)+500, 200
			f.recent = append(f.recent, c)
		}
		full := f.recent[34]
		full["first"], full["end"] = full["start"].(int64)+300, full["start"].(int64)+900
		full["agent"], full["method"], full["path"] = "claude-cli/2.1.3", "post", "/v1/messages?beta=true&q="+sentinel
		full["requested"], full["model"] = "/Users/olivia/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "m"+long
		full["fallback"] = "rgb: connect ECONNREFUSED\n100.64.0.9:11435 " + long
		full["error"], full["status"] = "upstream reset\n"+long, 502
		full["events"], full["bytes"], full["finish"], full["sampled"] = 40, 12000, "end_turn", "temperature,top_p,"+long
		full["out"] = map[string]any{"text": 120, "thinking": 900}
		full["usage"] = map[string]any{"prompt": 12000, "cached": 8000, "output": 300, "promptMs": 1600, "decodeMs": 4000}
	})
	var mu sync.Mutex
	var heard []*Calls
	c, _ := testCollector(t, clk, nil, []EngineConfig{{Name: "router", Kind: KindRouter, URL: r.srv.URL}})
	c.cfg.OnCalls = func(x *Calls) {
		mu.Lock()
		heard = append(heard, x)
		mu.Unlock()
	}
	count := func() int {
		mu.Lock()
		defer mu.Unlock()
		return len(heard)
	}
	c.Once(ctx)
	if len(c.engines) != 1 {
		t.Fatal("no router")
	}
	rt := c.engines[0]
	read := func(d time.Duration) {
		clk.add(d)
		c.refresh(ctx, rt, nil)
	}

	if count() != 1 {
		t.Fatalf("heard %d after the first read", count())
	}
	cs := c.Calls()
	if cs != heard[0] || cs.V != 1 || !cs.At.Equal(clk.Now()) || len(cs.Live) != 0 || len(cs.Recent) != maxCalls || cs.Recent[0].ID != 35 || cs.Recent[29].ID != 6 {
		t.Fatalf("calls: %+v", cs)
	}
	x := cs.Recent[0]
	start := clk.Now().Add(-5 * time.Second).Truncate(time.Millisecond)
	if x.Agent != "claude-cli" || x.Method != "POST" || x.Path != "/v1/messages" || x.API != "anthropic" || x.Host != "mac" ||
		x.Requested != "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf" || utf8.RuneCountInString(x.Model) != 128 || x.Effort != "high" ||
		*x.Status != 502 || *x.Events != 40 || *x.Bytes != 12000 || x.Finish != "end_turn" || utf8.RuneCountInString(x.Sampled) != 64 ||
		!x.Start.Equal(start) || !x.First.Equal(start.Add(300*time.Millisecond)) || !x.End.Equal(start.Add(900*time.Millisecond)) {
		t.Errorf("the full call: %+v", x)
	}
	if !strings.HasPrefix(x.Fallback, "rgb: connect ECONNREFUSED 100.64.0.9:11435 x") || utf8.RuneCountInString(x.Fallback) != 80 ||
		!strings.HasPrefix(x.Error, "upstream reset x") || utf8.RuneCountInString(x.Error) != 120 || strings.ContainsAny(x.Error+x.Fallback, "\n\r") {
		t.Errorf("fallback %q, error %q", x.Fallback, x.Error)
	}
	if *x.Out != (CallOut{Text: 120, Thinking: 900}) || x.Usage == nil || !is(x.Usage.Prompt, 12000) || !is(x.Usage.Cached, 8000) ||
		!is(x.Usage.Output, 300) || *x.Usage.PromptMs != 1600 || *x.Usage.DecodeMs != 4000 {
		t.Errorf("counts: %+v %+v", x.Out, x.Usage)
	}
	if y := cs.Recent[1]; y.API != "chat" || y.Agent != "hermes" || y.Out != nil || y.Usage != nil || y.Error != "" || y.Fallback != "" || *y.Status != 200 {
		t.Errorf("a plain call: %+v", y)
	}

	// Unchanged: nothing, until a minute is near (the router is read every 15 s when idle).
	read(routerIdle)
	read(routerIdle)
	if count() != 1 {
		t.Errorf("heard %d with nothing changed", count())
	}
	read(routerIdle)
	if count() != 2 {
		t.Errorf("heard %d after 45 s, want the minute's", count())
	}

	// A call starts: at once. Another change within the second waits for the next read.
	r.set(func(f *fakeRouter) { f.live = []map[string]any{f.call(36, "rgb", "qwen3.6:35b", 0)} })
	read(time.Second)
	if count() != 3 || len(c.Calls().Live) != 1 || c.Calls().Live[0].ID != 36 || c.Calls().Live[0].End != nil {
		t.Fatalf("a call in flight: %d %+v", count(), c.Calls())
	}
	r.set(func(f *fakeRouter) { f.live[0]["first"] = f.live[0]["start"].(int64) + 200 })
	read(400 * time.Millisecond)
	if count() != 3 || c.Calls().Live[0].First == nil {
		t.Errorf("within the second: heard %d, kept %+v", count(), c.Calls().Live[0])
	}
	read(time.Second)
	if count() != 4 || heard[3].Live[0].First == nil {
		t.Errorf("the next read: %d", count())
	}

	// It stops answering: once more, with nothing live and the last calls kept; then nothing.
	r.set(func(f *fakeRouter) { f.down = true })
	read(time.Second)
	read(routerIdle)
	read(time.Minute)
	if count() != 5 || len(heard[4].Live) != 0 || len(heard[4].Recent) != maxCalls {
		t.Errorf("down: heard %d, last %+v", count(), heard[len(heard)-1])
	}
	r.set(func(f *fakeRouter) { f.down = false })
	read(routerIdle)
	if count() != 6 || len(heard[5].Live) != 1 {
		t.Errorf("back: heard %d", count())
	}
	noSentinel(t, "the calls", heard)
	if bad := r.violations(); len(bad) > 0 {
		t.Errorf("forwarded as model calls: %v", bad)
	}
}

// The front's and the router's records carry an HTTP status that isn't 2xx,
// and the router's the API its path speaks.
func TestRecordsStatusAndAPI(t *testing.T) {
	sw := swapAnswer{Requests: []frontReq{
		{Start: ptr(1000.0), End: ptr(2000.0), Status: ptr(500.0), Model: ptr("m")},
		{Start: ptr(3000.0), End: ptr(4000.0), Status: ptr(200.0), Model: ptr("m")},
	}}
	rs := frontRequests(sw, 0)
	if len(rs) != 2 || !is(rs[0].Status, 500) || rs[1].Status != nil {
		t.Errorf("front: %+v", rs)
	}
	var q routerCall
	if err := json.Unmarshal([]byte(`{"id":4,"start":1000,"end":3000,"host":"mac","status":200,"path":"/v1/responses","model":"m"}`), &q); err != nil {
		t.Fatal(err)
	}
	if rec := (&routed{}).request(q); rec.API != "responses" || rec.Status != nil {
		t.Errorf("router: %+v", rec)
	}
	q.Status = ptr(301.0)
	if rec := (&routed{}).request(q); !is(rec.Status, 301) {
		t.Errorf("router, 301: %+v", rec)
	}
}

// While a request's prompt is read, its live prompt_tokens is the prompt's
// size where the server says (llama-server's n_prompt_tokens, PolyStrata's
// prompt_tokens), so read_tokens of prompt_tokens is how far it has got.
// Once it writes, the prompt is what was read, as before. The Mac's oMLX
// says its size too (LocalAI's omlx-launch.py /slots, since 2026-12-04);
// a server that leaves n_prompt_tokens out (mlx-lm's launch.py) has none.
func TestSamplerPromptSizeWhileReading(t *testing.T) {
	sized := func(task int, busy bool, processed, cache, decoded, prompt int) *slot {
		s := lslot(task, busy, processed, cache, decoded)
		s.NPrompt = ptr(float64(prompt))
		return s
	}
	s := newSampler(time.Second, "llama-server")
	s.observe(at(0), lslot(1, false, 0, 0, 0), "m")
	s.observe(at(time.Second), sized(2, true, 4096, 1000, 0, 20000), "m")
	if c := s.live.Current; c == nil || !is(c.Prompt, 20000) || !is(c.Read, 5096) || c.CacheHit != nil {
		t.Fatalf("reading: %+v", c)
	}
	s.observe(at(2*time.Second), sized(2, true, 19000, 1000, 5, 20005), "m")
	if c := s.live.Current; !is(c.Prompt, 20000) || s.live.Phase != PhaseDecode {
		t.Errorf("writing: %+v", c)
	}
	s.observe(at(3*time.Second), lslot(2, false, 0, 0, 0), "m")
	if r := s.recent[0]; !is(r.Prompt, 20000) {
		t.Errorf("ended: %+v", r)
	}
	// A size below what's already read isn't one.
	s.observe(at(4*time.Second), sized(3, true, 4096, 0, 0, 100), "m")
	if c := s.live.Current; c.Prompt != nil {
		t.Errorf("a size below what's read: %+v", c)
	}

	p := newSampler(time.Second, "PolyStrata")
	p.observe(at(0), polySlot(t, `{"live":{"state":"reading","prompt_tokens":30000,"prompt_read":2000,"prompt_total":6000,"reused":24000},"totals":{"requests":7}}`), "m")
	if c := p.live.Current; c == nil || !is(c.Prompt, 30000) || !is(c.Read, 26000) {
		t.Errorf("PolyStrata reading: %+v", c)
	}
	m := newSampler(time.Second, "the MLX server")
	m.observe(at(0), sized(1, true, 500, 30000, 0, 40000), "m")
	if c := m.live.Current; c == nil || !is(c.Prompt, 40000) || !is(c.Read, 30500) {
		t.Errorf("oMLX reading: %+v", c)
	}
	u := newSampler(time.Second, "the MLX server")
	u.observe(at(0), lslot(1, true, 500, 30000, 0), "m")
	if c := u.live.Current; c == nil || c.Prompt != nil {
		t.Errorf("no size said: %+v", c)
	}
}

// statusOf is ai-dash's: waiting until the first token, generating until the
// call ends, tools after one that ended on a tool call (or while the
// harness says it's busy), idle after a stop; waiting, generating and tools
// go stale after 15 minutes, idle never does.
func TestStatusOf(t *testing.T) {
	now := time.Date(2026, 12, 2, 12, 0, 0, 0, time.UTC)
	ago := func(d time.Duration) *time.Time { return ptr(now.Add(-d)) }
	upd := now.Add(-time.Hour)
	for _, c := range []struct {
		name  string
		last  *Turn
		busy  bool
		want  string
		since time.Time
	}{
		{"none", nil, false, StatusIdle, upd},
		{"waiting", &Turn{Start: *ago(time.Minute)}, false, StatusWaiting, *ago(time.Minute)},
		{"generating", &Turn{Start: *ago(time.Minute), First: ago(30 * time.Second)}, false, StatusGenerating, *ago(30 * time.Second)},
		{"tool_use", &Turn{Start: *ago(time.Minute), End: ago(10 * time.Second), Done: true, Finish: "tool_use"}, false, StatusTools, *ago(10 * time.Second)},
		{"tool-calls", &Turn{Done: true, Finish: "tool-calls", End: ago(time.Second)}, false, StatusTools, *ago(time.Second)},
		{"tool_calls", &Turn{Done: true, Finish: "tool_calls", End: ago(time.Second)}, false, StatusTools, *ago(time.Second)},
		{"busy", &Turn{Done: true, Finish: "stop", End: ago(time.Second)}, true, StatusTools, *ago(time.Second)},
		{"tools, no end", &Turn{Done: true, Finish: "tool_use"}, false, StatusStale, upd},
		{"idle", &Turn{Done: true, Finish: "end_turn", End: ago(time.Second)}, false, StatusIdle, *ago(time.Second)},
		{"idle long ago", &Turn{Done: true, Finish: "stop", End: ago(5 * time.Hour)}, false, StatusIdle, *ago(5 * time.Hour)},
		{"waiting too long", &Turn{Start: *ago(16 * time.Minute)}, false, StatusStale, *ago(16 * time.Minute)},
		{"generating too long", &Turn{Start: *ago(time.Hour), First: ago(15*time.Minute + time.Second)}, false, StatusStale, *ago(15*time.Minute + time.Second)},
		{"tools too long", &Turn{Done: true, Finish: "tool_calls", End: ago(20 * time.Minute)}, false, StatusStale, *ago(20 * time.Minute)},
	} {
		if got, since := statusOf(c.last, c.busy, upd, now); got != c.want || !since.Equal(c.since) {
			t.Errorf("%s: %s since %v, want %s since %v", c.name, got, since, c.want, c.since)
		}
	}
	ts := []Turn{{Start: *ago(3 * time.Minute)}, {Start: *ago(2 * time.Minute), Done: true, Finish: "tool_use"}, {Start: *ago(time.Minute)}}
	markInterrupted(ts)
	if !ts[0].Done || ts[0].Finish != "interrupted" || ts[1].Finish != "tool_use" || ts[2].Done {
		t.Errorf("interrupted: %+v", ts)
	}
	prev := Turn{Harness: "h", Session: "s", Model: "m", Agent: "build", Start: *ago(time.Minute), First: ago(50 * time.Second), End: ago(40 * time.Second),
		Prompt: ptr(10), Cached: ptr(5), Output: ptr(2), Finish: "tool_use", Done: true}
	p := pendingAfter(prev, *ago(10 * time.Second))
	if p.Model != "m" || p.Agent != "build" || p.Session != "s" || !p.Start.Equal(*ago(10 * time.Second)) || p.First != nil || p.End != nil ||
		p.Prompt != nil || p.Cached != nil || p.Output != nil || p.Finish != "" || p.Done || prev.End == nil {
		t.Errorf("pending: %+v (prev %+v)", p, prev)
	}
}

// Titles are one line, their whitespace collapsed, at most 120 characters
// (not bytes); agents are one short word or nothing.
func TestTitlesAndLabels(t *testing.T) {
	long := strings.Repeat("é", 200)
	for in, want := range map[string]string{
		"  Fix the\n\tbuild  ": "Fix the build",
		"a\x00b\x1bc":          "abc",
		long:                   strings.Repeat("é", 120),
		"":                     "",
		" \n ":                 "",
		"line one\r\nline two": "line one line two",
		"emoji 🦊 fine, ok":     "emoji 🦊 fine, ok",
		"tab separator here":   "tab separator here",
	} {
		if got := title(in); got != want || strings.ContainsAny(got, "\n\r\t") {
			t.Errorf("title(%q) = %q, want %q", in, got, want)
		}
	}
	for in, want := range map[string]string{"build": "build", "agent:builtin:Explore": "agent:builtin:Explore", "api_server": "api_server",
		"two words": "", "": "", strings.Repeat("a", 65): "", " cli ": "cli", "rm -rf /": ""} {
		if got := label(in); got != want {
			t.Errorf("label(%q) = %q, want %q", in, got, want)
		}
	}
}

// claude-local: its title is the first prompt of its own that isn't markup;
// each call is a turn, with its agent (the request's query source); and its
// status follows each line: waiting from a prompt or a tool's result, then
// generating, tools, waiting again, idle, and stale once nothing has moved
// for 15 minutes.
func TestClaudeLocalStatusAndTurns(t *testing.T) {
	root := t.TempDir()
	proj := filepath.Join(root, "-Users-olivia-Source-familiar")
	if err := os.MkdirAll(filepath.Join(proj, "s1", "subagents"), 0o700); err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC().Truncate(time.Second)
	l := &claudeLog{t: t, path: filepath.Join(proj, "s1.jsonl"), at: now.Add(-10 * time.Minute), prompts: 1}
	tail := newClaudeTail(root)
	read := func(at time.Time) Session {
		t.Helper()
		ss, err := tail.read(at, sessionEnv{origin: "127.0.0.1:11430"})
		if err != nil {
			t.Fatal(err)
		}
		return onlySession(t, ss, "s1")
	}
	user := func(v map[string]any) string {
		v["type"], v["sessionId"] = "user", "s1"
		return l.line(v)
	}
	block := func(id string, stop any) string {
		return l.line(map[string]any{"type": "assistant", "sessionId": "s1", "message": map[string]any{"id": id, "model": "qwen3.6:35b-mlx",
			"stop_reason": stop, "content": []any{map[string]any{"type": "text", "text": sentinel}},
			"usage": map[string]any{"input_tokens": 100, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 900, "output_tokens": 20}}})
	}

	// claude-local's own prompts, and one of markup, aren't the title, and ask nothing; a prompt's first text block is.
	l.append(user(map[string]any{"isMeta": true, "message": map[string]any{"role": "user", "content": "Caveat: " + sentinel}}) +
		user(map[string]any{"message": map[string]any{"role": "user", "content": "<command-name>/clear</command-name> " + sentinel}}))
	if s := read(l.at); s.Title != "" || s.Status != StatusIdle || s.Agent != "" {
		t.Errorf("before the title: %+v", s)
	}
	l.append(user(map[string]any{"message": map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "image", "source": sentinel}, map[string]any{"type": "text", "text": "Port\n  ai-dash to MQTT"}}}}))
	asked := l.at
	if s := read(asked.Add(time.Second)); s.Title != "Port ai-dash to MQTT" || s.Status != StatusWaiting || !s.Since.Equal(asked) {
		t.Errorf("asked: %+v", s)
	}
	l.append(`{"type":"api-request","querySource":"sdk","params":{"system":"` + sentinel + `"},"timestamp":"` + l.at.Add(time.Second).Format(time.RFC3339Nano) + `"}` + "\n")
	l.at = l.at.Add(time.Second)
	l.append(block("msg_1", nil))
	first := l.at
	if s := read(first); s.Status != StatusGenerating || !s.Since.Equal(first) || s.Agent != "sdk" {
		t.Errorf("generating: %+v", s)
	}
	l.append(block("msg_1", "tool_use"))
	ended := l.at
	if s := read(ended); s.Status != StatusTools || !s.Since.Equal(ended) {
		t.Errorf("tools: %+v", s)
	}
	l.append(user(map[string]any{"message": map[string]any{"role": "user", "content": []any{map[string]any{"type": "tool_result", "content": sentinel}}}}))
	result := l.at
	if s := read(result); s.Status != StatusWaiting || !s.Since.Equal(result) || s.Agent != "sdk" {
		t.Errorf("waiting after the tool: %+v", s)
	}
	// A call that never finished, with another after it, was interrupted.
	l.append(block("msg_2", nil) + block("msg_3", nil) + block("msg_3", "end_turn"))
	done := l.at
	ss, _ := tail.read(done, sessionEnv{origin: "127.0.0.1:11430"})
	s := onlySession(t, ss, "s1")
	if s.Status != StatusIdle || !s.Since.Equal(done) {
		t.Errorf("idle: %+v", s)
	}
	if s := read(done.Add(time.Hour)); s.Status != StatusIdle {
		t.Errorf("idle an hour on: %+v", s)
	}

	settings := filepath.Join(t.TempDir(), "settings.json")
	if err := os.WriteFile(settings, []byte(`{"env": {"ANTHROPIC_BASE_URL": "http://127.0.0.1:11430"}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	r := &sessionReader{st: sessionStores{claudeProjects: root, claudeSettings: settings}, claude: tail, codex: newCodexTail(""),
		logged: map[string]string{}, logf: t.Logf}
	out := r.read(context.Background(), done)
	if len(out.Turns) != 3 {
		t.Fatalf("turns: %+v", out.Turns)
	}
	t3, t2, t1 := out.Turns[0], out.Turns[1], out.Turns[2]
	if t1.Harness != HarnessClaudeLocal || t1.Session != "s1" || t1.Model != "qwen3.6:35b-mlx" || t1.Origin != "127.0.0.1:11430" || t1.Agent != "sdk" ||
		!t1.Start.Equal(first.Add(-time.Second)) || !t1.First.Equal(first) || !t1.End.Equal(ended) || !t1.Done || t1.Finish != "tool_use" ||
		!is(t1.Prompt, 1000) || !is(t1.Cached, 900) || !is(t1.Output, 20) {
		t.Errorf("the first call: %+v", t1)
	}
	if !t2.Done || t2.Finish != "interrupted" || !t2.Start.Equal(result) || t3.Finish != "end_turn" || !t3.Done || !t3.End.Equal(done) {
		t.Errorf("the interrupted call and the last: %+v %+v", t2, t3)
	}
	noSentinel(t, "the turns", out)

	// A prompt with no reply: waiting, then stale once 15 minutes pass; then the call
	// stays the last one's (tools, stale too).
	l.append(block("msg_4", "tool_use"))
	l.append(user(map[string]any{"message": map[string]any{"role": "user", "content": []any{map[string]any{"type": "tool_result", "content": sentinel}}}}))
	if s := read(l.at.Add(14 * time.Minute)); s.Status != StatusWaiting {
		t.Errorf("14 minutes on: %+v", s)
	}
	if s := read(l.at.Add(16 * time.Minute)); s.Status != StatusStale {
		t.Errorf("16 minutes on: %+v", s)
	}

	// A subagent's file: its agent is its query source, or "subagent" without one; no prompt, no title.
	sub := &claudeLog{t: t, path: filepath.Join(proj, "s1", "subagents", "agent-a1.jsonl"), at: now.Add(-time.Minute)}
	sub.append(sub.reply("msg_s", "end_turn", 5, 0, 0, 1, true))
	ss, _ = tail.read(now, sessionEnv{})
	if a := onlySession(t, ss, "agent-a1"); a.Agent != "subagent" || a.Title != "" || a.Status != StatusIdle {
		t.Errorf("subagent: %+v", a)
	}
	sub.append(`{"type":"api-request","querySource":"agent:builtin:Explore","isSidechain":true,"agentId":"a1"}` + "\n" + sub.reply("msg_t", "end_turn", 5, 0, 0, 1, true))
	ss, _ = tail.read(now, sessionEnv{})
	if a := onlySession(t, ss, "agent-a1"); a.Agent != "agent:builtin:Explore" {
		t.Errorf("subagent with its type: %+v", a)
	}
	noSentinel(t, "claude-local's sessions", ss)
}

// claude-local stops without a call out, and says so in its own lines: an
// API error (a reply of its own, model <synthetic>), a local command such
// as /model (markup, no call), and Esc during a reply or a tool (its note
// that the user interrupted it, or simply the next prompt). Each leaves the
// session idle, not waiting or generating until it goes stale; a prompt
// after any of them is a call out again.
func TestClaudeLocalStopsWithoutACall(t *testing.T) {
	root := t.TempDir()
	proj := filepath.Join(root, "-Users-olivia-Source-familiar")
	if err := os.MkdirAll(proj, 0o700); err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC().Truncate(time.Second)
	tail := newClaudeTail(root)
	read := func(id string, at time.Time) Session {
		t.Helper()
		ss, err := tail.read(at, sessionEnv{origin: "127.0.0.1:11430"})
		if err != nil {
			t.Fatal(err)
		}
		return onlySession(t, ss, id)
	}
	newLog := func(id string) (*claudeLog, func(content any) string, func(msg string, stop any) string) {
		l := &claudeLog{t: t, path: filepath.Join(proj, id+".jsonl"), at: now.Add(-10 * time.Minute)}
		user := func(content any) string {
			return l.line(map[string]any{"type": "user", "sessionId": id, "message": map[string]any{"role": "user", "content": content}})
		}
		block := func(msg string, stop any) string {
			return l.line(map[string]any{"type": "assistant", "sessionId": id, "message": map[string]any{"id": msg, "model": "qwen3.6:35b-mlx",
				"stop_reason": stop, "content": []any{map[string]any{"type": "text", "text": sentinel}},
				"usage": map[string]any{"input_tokens": 100, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 900, "output_tokens": 20}}})
		}
		return l, user, block
	}
	text := func(s string) []any { return []any{map[string]any{"type": "text", "text": s}} }

	// An API error: claude-local's own reply ends the call that failed, a turn with no tokens.
	l, user, block := newLog("api-error")
	l.append(user("Plan the release") + block("msg_1", "end_turn") + user(sentinel))
	asked := l.at
	if s := read("api-error", asked); s.Status != StatusWaiting {
		t.Errorf("api error, asked: %+v", s)
	}
	l.append(l.line(map[string]any{"type": "assistant", "sessionId": "api-error", "isApiErrorMessage": true,
		"message": map[string]any{"id": "e1", "model": "<synthetic>", "role": "assistant", "stop_reason": "stop_sequence",
			"content": text("API Error: 500 " + sentinel), "usage": map[string]any{"input_tokens": 0, "output_tokens": 0}}}))
	failed := l.at
	ss, _ := tail.read(failed.Add(time.Minute), sessionEnv{origin: "127.0.0.1:11430"})
	s := onlySession(t, ss, "api-error")
	if s.Status != StatusIdle || !s.Since.Equal(failed) || s.Calls != 1 || s.Turns != 1 || s.Model != "qwen3.6:35b-mlx" ||
		s.Context == nil || !is(s.Context.Used, 1000) || s.Last == nil || s.Last.Finish != "end_turn" {
		t.Errorf("api error: %+v", s)
	}
	if ts := s.turns; len(ts) != 2 || !ts[1].Done || ts[1].Finish != "error" || !ts[1].Start.Equal(asked) || !ts[1].End.Equal(failed) ||
		ts[1].Model != "" || ts[1].First != nil || ts[1].Prompt != nil || ts[1].Output != nil {
		t.Errorf("api error turns: %+v", ts)
	}
	l.append(user(sentinel))
	if s := read("api-error", l.at); s.Status != StatusWaiting || !s.Since.Equal(l.at) {
		t.Errorf("api error, asked again: %+v", s)
	}

	// /model: claude-local's caveat, the command and its output, and no call.
	l, user, block = newLog("model")
	l.append(user("Plan the release") + block("msg_1", "end_turn"))
	replied := l.at
	l.append(l.line(map[string]any{"type": "user", "sessionId": "model", "isMeta": true, "message": map[string]any{"role": "user", "content": "Caveat: " + sentinel}}) +
		user("<command-name>/model</command-name>\n            <command-message>model</command-message>\n            <command-args></command-args>") +
		user("<local-command-stdout>Set model to "+sentinel+"</local-command-stdout>") +
		user(text("<bash-input>ls</bash-input>")) + user("<bash-stdout>"+sentinel+"</bash-stdout><bash-stderr></bash-stderr>"))
	if s := read("model", l.at.Add(time.Minute)); s.Status != StatusIdle || !s.Since.Equal(replied) || s.Title != "Plan the release" {
		t.Errorf("after /model: %+v", s)
	}
	// A skill: its command, written message first, and its prompt (claude-local's own): a call goes out.
	l.append(user("<command-message>release-notes</command-message>\n<command-name>/release-notes</command-name>") +
		l.line(map[string]any{"type": "user", "sessionId": "model", "isMeta": true, "message": map[string]any{"role": "user",
			"content": text("Base directory for this skill: " + sentinel)}}))
	if s := read("model", l.at); s.Status != StatusWaiting || !s.Since.Equal(l.at.Add(-time.Second)) || s.Title != "Plan the release" {
		t.Errorf("a skill: %+v", s)
	}

	// Esc during a reply: its note, then nothing. The reply never finished: interrupted.
	l, user, block = newLog("esc")
	l.append(user("Plan the release") + block("msg_1", nil))
	if s := read("esc", l.at); s.Status != StatusGenerating {
		t.Errorf("esc, generating: %+v", s)
	}
	l.append(user(text("[Request interrupted by user]")))
	esc := l.at
	ss, _ = tail.read(esc.Add(time.Minute), sessionEnv{origin: "127.0.0.1:11430"})
	s = onlySession(t, ss, "esc")
	if s.Status != StatusIdle || !s.Since.Equal(esc) || s.Last == nil || s.Last.Finish != "interrupted" {
		t.Errorf("after Esc: %+v", s)
	}
	if ts := s.turns; len(ts) != 1 || !ts[0].Done || ts[0].Finish != "interrupted" {
		t.Errorf("after Esc, turns: %+v", ts)
	}
	l.append(user(sentinel))
	if s := read("esc", l.at); s.Status != StatusWaiting || !s.Since.Equal(l.at) {
		t.Errorf("after Esc, asked again: %+v", s)
	}

	// Esc during a reply with no note: the next prompt ends it, and is a call out.
	l, user, block = newLog("esc-prompt")
	l.append(user("Plan the release") + block("msg_1", nil) + user(sentinel))
	asked = l.at
	ss, _ = tail.read(asked, sessionEnv{origin: "127.0.0.1:11430"})
	s = onlySession(t, ss, "esc-prompt")
	if s.Status != StatusWaiting || !s.Since.Equal(asked) || len(s.turns) != 2 || s.turns[0].Finish != "interrupted" || s.turns[1].Done {
		t.Errorf("a prompt after a reply that never finished: %+v", s)
	}

	// Esc while a tool runs: the tool's result (refused), then the note. Not at its tools, nor waiting.
	l, user, block = newLog("esc-tool")
	l.append(user("Plan the release") + block("msg_1", "tool_use") +
		user([]any{map[string]any{"type": "tool_result", "is_error": true, "content": sentinel}}))
	if s := read("esc-tool", l.at); s.Status != StatusWaiting {
		t.Errorf("esc-tool, after the tool: %+v", s)
	}
	l.append(user(text("[Request interrupted by user for tool use]")))
	esc = l.at
	if s := read("esc-tool", esc.Add(time.Minute)); s.Status != StatusIdle || !s.Since.Equal(esc) {
		t.Errorf("after Esc at the tools: %+v", s)
	}
	// A compaction's summary is a prompt claude-local writes itself: no call, and no title.
	l, user, block = newLog("compact")
	l.append(l.line(map[string]any{"type": "user", "sessionId": "compact", "isCompactSummary": true, "isVisibleInTranscriptOnly": true,
		"message": map[string]any{"role": "user", "content": "This session is being continued " + sentinel}}))
	if s := read("compact", l.at.Add(time.Minute)); s.Status != StatusIdle || s.Title != "" {
		t.Errorf("a summary first: %+v", s)
	}
	l.append(user("Plan the release") + block("msg_1", "end_turn"))
	replied = l.at
	l.append(l.line(map[string]any{"type": "system", "subtype": "compact_boundary", "sessionId": "compact", "content": sentinel,
		"compactMetadata": map[string]any{"trigger": "auto", "preTokens": 60000, "postTokens": 9000}}) +
		l.line(map[string]any{"type": "user", "sessionId": "compact", "isCompactSummary": true, "isVisibleInTranscriptOnly": true,
			"message": map[string]any{"role": "user", "content": "This session is being continued " + sentinel}}))
	if s := read("compact", l.at.Add(time.Minute)); s.Status != StatusIdle || !s.Since.Equal(replied) || s.Title != "Plan the release" ||
		s.Context == nil || !is(s.Context.Used, 9000) {
		t.Errorf("after a compaction: %+v", s)
	}

	// A tool call none of whose lines has its stop reason: its tool's result ends it on the tool call.
	l, user, block = newLog("no-stop")
	l.append(user("Plan the release") + block("msg_1", nil) + block("msg_1", nil))
	if s := read("no-stop", l.at); s.Status != StatusGenerating {
		t.Errorf("no stop reason, before the tool's result: %+v", s)
	}
	l.append(user([]any{map[string]any{"type": "tool_result", "content": sentinel}}))
	result := l.at
	ss, _ = tail.read(result, sessionEnv{origin: "127.0.0.1:11430"})
	s = onlySession(t, ss, "no-stop")
	if s.Status != StatusWaiting || !s.Since.Equal(result) || len(s.turns) != 2 || s.turns[0].Finish != "tool_use" || !s.turns[0].Done ||
		s.Last == nil || s.Last.Finish != "tool_use" || s.Turns != 0 {
		t.Errorf("no stop reason, after the tool's result: %+v", s)
	}
	l.append(block("msg_2", "end_turn"))
	ss, _ = tail.read(l.at, sessionEnv{origin: "127.0.0.1:11430"})
	if s := onlySession(t, ss, "no-stop"); s.Status != StatusIdle || len(s.turns) != 2 || s.turns[0].Finish != "tool_use" || s.Turns != 1 {
		t.Errorf("no stop reason, the next call: %+v", s)
	}

	// The same, with the note in the tool's result's line.
	l, user, block = newLog("esc-tool-1")
	l.append(user("Plan the release") + block("msg_1", "tool_use") +
		user([]any{map[string]any{"type": "tool_result", "is_error": true, "content": sentinel},
			map[string]any{"type": "text", "text": "[Request interrupted by user for tool use]"}}))
	if s := read("esc-tool-1", l.at.Add(time.Minute)); s.Status != StatusIdle || !s.Since.Equal(l.at) {
		t.Errorf("after Esc at the tools, one line: %+v", s)
	}
	noSentinel(t, "the sessions", ss)
}

// codex-local: its title is the first message the user wrote (not what
// Codex adds); its status follows the items the model and its tools write:
// waiting from a turn's start or a tool's output, generating from the
// model's first output, tools from a tool call, idle once the turn
// completes, and stale after 15 minutes without a move.
func TestCodexStatus(t *testing.T) {
	home := t.TempDir()
	day := filepath.Join(home, "sessions", "2026", "12", "02")
	if err := os.MkdirAll(day, 0o700); err != nil {
		t.Fatal(err)
	}
	const id = "019adf3e-5a1c-7d42-9b6e-000000000002"
	now := time.Now().UTC().Truncate(time.Second)
	l := &codexLog{t: t, path: filepath.Join(day, "rollout-2026-12-02T10-00-00-"+id+".jsonl"), at: now.Add(-10 * time.Minute)}
	tail := newCodexTail(home)
	read := func(at time.Time) Session {
		t.Helper()
		ss, err := tail.read(at, sessionEnv{origins: map[string]string{"mac-mlx": "127.0.0.1:11430"}})
		if err != nil {
			t.Fatal(err)
		}
		return onlySession(t, ss, id)
	}
	l.add("session_meta", map[string]any{"id": id, "cwd": "/Users/olivia/Source/familiar", "model_provider": "mac-mlx"})
	l.add("turn_context", map[string]any{"model": "Qwen3.6-35B-A3B-4bit"})
	if s := read(l.at); s.Status != StatusIdle || s.Title != "" {
		t.Errorf("before a turn: %+v", s)
	}
	l.add("event_msg", map[string]any{"type": "task_started", "model_context_window": 65536})
	started := l.at
	l.add("response_item", map[string]any{"type": "message", "role": "user", "content": []any{map[string]any{"type": "input_text", "text": "<task>" + sentinel + "</task>"}}})
	if s := read(l.at); s.Status != StatusWaiting || !s.Since.Equal(started) || s.Title != "" {
		t.Errorf("waiting: %+v", s)
	}
	l.add("event_msg", map[string]any{"type": "user_message", "message": " Speed up\nthe tail "})
	l.add("response_item", map[string]any{"type": "reasoning", "summary": []any{map[string]any{"text": sentinel}}})
	gen := l.at
	if s := read(l.at); s.Status != StatusGenerating || !s.Since.Equal(gen) || s.Title != "Speed up the tail" {
		t.Errorf("generating: %+v", s)
	}
	l.add("response_item", map[string]any{"type": "function_call", "name": "shell", "arguments": sentinel})
	tool := l.at
	l.add("event_msg", tokenCount(usage(1000, 800, 50, 10), usage(1000, 800, 50, 10)))
	if s := read(l.at); s.Status != StatusTools || !s.Since.Equal(tool) {
		t.Errorf("tools: %+v", s)
	}
	l.add("response_item", map[string]any{"type": "function_call_output", "output": sentinel})
	out := l.at
	if s := read(l.at); s.Status != StatusWaiting || !s.Since.Equal(out) {
		t.Errorf("waiting after the tool: %+v", s)
	}
	if s := read(l.at.Add(16 * time.Minute)); s.Status != StatusStale {
		t.Errorf("stale: %+v", s)
	}
	l.add("response_item", map[string]any{"type": "message", "role": "assistant", "content": []any{map[string]any{"type": "output_text", "text": sentinel}}})
	l.add("event_msg", tokenCount(usage(2600, 1800, 90, 10), usage(1600, 1000, 40, 0)))
	l.add("event_msg", map[string]any{"type": "task_complete", "last_agent_message": sentinel})
	done := l.at
	s := read(done.Add(time.Hour))
	if s.Status != StatusIdle || !s.Since.Equal(done) {
		t.Errorf("idle: %+v", s)
	}
	ss, _ := tail.read(done, sessionEnv{origins: map[string]string{"mac-mlx": "127.0.0.1:11430"}})
	ts := ss[0].turns
	if len(ts) != 2 || ts[0].Model != "Qwen3.6-35B-A3B-4bit" || ts[0].Origin != "127.0.0.1:11430" || !is(ts[1].Prompt, 1600) ||
		!is(ts[1].Cached, 1000) || !is(ts[1].Output, 40) || !ts[1].Done || ts[1].End == nil || !ts[0].Start.Equal(started) {
		t.Errorf("turns: %+v", ts)
	}
	noSentinel(t, "codex-local's sessions", ss)
	noSentinel(t, "codex-local's turns", ts)
	noSentinel(t, "the tail's state", fmt.Sprintf("%+v", tail.files[l.path].conv))
}

// codex-local: Esc ends a turn with turn_aborted and no task_complete. The
// session is idle from then, not waiting, generating or at its tools until
// it goes stale; a call it had out is an interrupted turn, and a tool
// running is just stopped. The next turn is a call out again.
func TestCodexTurnAborted(t *testing.T) {
	home := t.TempDir()
	day := filepath.Join(home, "sessions", "2026", "12", "02")
	if err := os.MkdirAll(day, 0o700); err != nil {
		t.Fatal(err)
	}
	const id = "019adf3e-5a1c-7d42-9b6e-000000000003"
	now := time.Now().UTC().Truncate(time.Second)
	l := &codexLog{t: t, path: filepath.Join(day, "rollout-2026-12-02T11-00-00-"+id+".jsonl"), at: now.Add(-10 * time.Minute)}
	tail := newCodexTail(home)
	read := func(at time.Time) Session {
		t.Helper()
		ss, err := tail.read(at, sessionEnv{})
		if err != nil {
			t.Fatal(err)
		}
		return onlySession(t, ss, id)
	}
	l.add("session_meta", map[string]any{"id": id, "cwd": "/Users/olivia/Source/familiar", "model_provider": "mac-mlx"})
	l.add("turn_context", map[string]any{"model": "Qwen3.6-35B-A3B-4bit"})

	// Esc while the model writes.
	l.add("event_msg", map[string]any{"type": "task_started", "model_context_window": 65536})
	l.add("event_msg", map[string]any{"type": "user_message", "message": "Speed up the tail"})
	l.add("response_item", map[string]any{"type": "reasoning", "summary": []any{map[string]any{"text": sentinel}}})
	first := l.at
	if s := read(l.at); s.Status != StatusGenerating {
		t.Fatalf("generating: %+v", s)
	}
	l.add("event_msg", map[string]any{"type": "turn_aborted", "reason": "interrupted"})
	aborted := l.at
	s := read(aborted.Add(time.Minute))
	if s.Status != StatusIdle || !s.Since.Equal(aborted) || s.Turns != 0 || s.Calls != 0 {
		t.Errorf("after Esc: %+v", s)
	}
	if ts := s.turns; len(ts) != 1 || !ts[0].Done || ts[0].Finish != "interrupted" || ts[0].First == nil || !ts[0].First.Equal(first) ||
		!ts[0].End.Equal(aborted) || ts[0].Prompt != nil {
		t.Errorf("after Esc, turns: %+v", ts)
	}
	if s := read(aborted.Add(20 * time.Minute)); s.Status != StatusIdle {
		t.Errorf("20 minutes after Esc: %+v", s)
	}

	// Esc while a tool runs: its call finished; nothing more.
	l.add("event_msg", map[string]any{"type": "task_started"})
	started := l.at
	if s := read(l.at); s.Status != StatusWaiting || !s.Since.Equal(started) {
		t.Errorf("the next turn: %+v", s)
	}
	l.add("response_item", map[string]any{"type": "function_call", "name": "shell", "arguments": sentinel})
	l.add("event_msg", tokenCount(usage(1000, 800, 50, 10), usage(1000, 800, 50, 10)))
	if s := read(l.at); s.Status != StatusTools {
		t.Errorf("tools: %+v", s)
	}
	l.add("event_msg", map[string]any{"type": "turn_aborted", "reason": "interrupted"})
	aborted = l.at
	s = read(aborted.Add(time.Minute))
	if s.Status != StatusIdle || !s.Since.Equal(aborted) || s.Calls != 1 || len(s.turns) != 2 || s.turns[1].Finish != "" || !is(s.turns[1].Prompt, 1000) {
		t.Errorf("after Esc at the tools: %+v", s)
	}

	// Esc after the turn's last call is in, before task_complete: that call is all there is, nothing out.
	l.add("event_msg", map[string]any{"type": "task_started"})
	l.add("response_item", map[string]any{"type": "reasoning", "summary": []any{map[string]any{"text": sentinel}}})
	l.add("response_item", map[string]any{"type": "message", "role": "assistant", "content": []any{map[string]any{"type": "output_text", "text": sentinel}}})
	l.add("event_msg", tokenCount(usage(2600, 1800, 90, 10), usage(1600, 1000, 40, 0)))
	in := l.at
	s = read(in)
	if s.Status != StatusIdle || !s.Since.Equal(in) || len(s.turns) != 3 || !s.turns[2].Done || !is(s.turns[2].Prompt, 1600) {
		t.Errorf("its last call in: %+v", s)
	}
	l.add("event_msg", map[string]any{"type": "turn_aborted", "reason": "interrupted"})
	aborted = l.at
	s = read(aborted.Add(time.Minute))
	if s.Status != StatusIdle || !s.Since.Equal(aborted) || s.Calls != 2 || len(s.turns) != 3 || s.turns[2].Finish != "" {
		t.Errorf("after Esc with its last call in: %+v", s)
	}

	// Codex 0.163's order: a call's token_count comes after its tools' output, which has already opened the next
	// call. That next call stays out (waiting, then generating), and Esc during it keeps it as interrupted.
	l.add("event_msg", map[string]any{"type": "task_started"})
	l.add("response_item", map[string]any{"type": "custom_tool_call", "name": "apply_patch", "input": sentinel})
	l.add("response_item", map[string]any{"type": "custom_tool_call_output", "output": sentinel})
	opened := l.at
	l.add("event_msg", tokenCount(usage(3400, 2400, 120, 10), usage(800, 600, 30, 0)))
	if s := read(l.at); s.Status != StatusWaiting || !s.Since.Equal(opened) {
		t.Errorf("0.163 order, the next call out after the count: %+v", s)
	}
	l.add("response_item", map[string]any{"type": "reasoning", "summary": []any{map[string]any{"text": sentinel}}})
	if s := read(l.at); s.Status != StatusGenerating {
		t.Errorf("0.163 order, writing: %+v", s)
	}
	l.add("event_msg", map[string]any{"type": "turn_aborted", "reason": "interrupted"})
	aborted = l.at
	s = read(aborted.Add(time.Minute))
	if n := len(s.turns); s.Status != StatusIdle || n < 1 || s.turns[n-1].Finish != "interrupted" || !s.turns[n-1].Start.Equal(opened) {
		t.Errorf("0.163 order, after Esc: %+v", s)
	}
	noSentinel(t, "codex-local's turns", s.turns)
}

// Hermes: its title and source come from state.db; a session not ended whose
// last message is a user's or a tool's has a call out; turns come from its
// replies, with their session's model, server and source.
func TestHermesStatusAndTurns(t *testing.T) {
	now := time.Date(2026, 12, 2, 12, 0, 0, 0, time.UTC)
	at := func(ago time.Duration) float64 { return float64(now.Add(-ago).UnixMicro()) / 1e6 }
	out := sqliteJSON(t,
		map[string]any{"id": "asking", "title": "Plan the\nrelease", "source": "cli", "model": "m", "base_url": "http://127.0.0.1:11430/v1",
			"started": at(time.Hour), "updated": at(time.Minute), "last_end": at(2 * time.Minute), "last_finish": "tool_calls",
			"tail_role": "tool", "tail_at": at(time.Minute)},
		map[string]any{"id": "tools", "title": strings.Repeat("t", 130), "source": "api_server", "updated": at(time.Minute),
			"last_start": at(2 * time.Minute), "last_end": at(time.Minute), "last_finish": "tool_calls", "tail_role": "assistant", "tail_at": at(time.Minute)},
		map[string]any{"id": "done", "source": "two words", "updated": at(time.Minute), "last_end": at(time.Minute), "last_finish": "stop",
			"tail_role": "assistant", "tail_at": at(time.Minute)},
		map[string]any{"id": "ended", "updated": at(time.Minute), "ended": at(30 * time.Second), "tail_role": "user", "tail_at": at(time.Minute)},
		map[string]any{"id": "old-ask", "updated": at(time.Hour), "tail_role": "user", "tail_at": at(time.Hour)},
		map[string]any{"id": "meta", "updated": at(time.Minute), "tail_role": "session_meta", "tail_at": at(time.Minute)},
	)
	ss, pending, err := parseHermes(out, hermesWindows{}, now)
	if err != nil || len(ss) != 6 {
		t.Fatalf("%v %+v", err, ss)
	}
	want := map[string]struct {
		status string
		since  time.Time
	}{
		"asking": {StatusWaiting, now.Add(-time.Minute)}, "tools": {StatusTools, now.Add(-time.Minute)}, "done": {StatusIdle, now.Add(-time.Minute)},
		"ended": {StatusIdle, now.Add(-30 * time.Second)}, "old-ask": {StatusStale, now.Add(-time.Hour)}, "meta": {StatusIdle, now.Add(-time.Minute)},
	}
	for _, s := range ss {
		if w := want[s.ID]; s.Status != w.status || s.Since == nil || !s.Since.Equal(w.since) {
			t.Errorf("%s: %s since %v, want %s since %v", s.ID, s.Status, s.Since, w.status, w.since)
		}
	}
	if s := ss[0]; s.Title != "Plan the release" || s.Agent != "cli" {
		t.Errorf("title and agent: %+v", s)
	}
	if utf8.RuneCountInString(ss[1].Title) != 120 || ss[2].Agent != "" || ss[3].Title != "" {
		t.Errorf("clipped and absent: %+v", ss[1:4])
	}
	if len(pending) != 2 || pending[0].Session != "asking" || pending[0].Done || pending[0].Model != "m" || pending[0].Origin != "127.0.0.1:11430" ||
		pending[0].Agent != "cli" || !pending[0].Start.Equal(now.Add(-time.Minute)) || pending[1].Session != "old-ask" {
		t.Errorf("pending: %+v", pending)
	}

	ss[0].Last = &Call{End: ptr(now.Add(-2 * time.Minute)), Prompt: ptr(30000), Output: ptr(400)}
	turns, err := parseHermesTurns(sqliteJSON(t,
		map[string]any{"session": "asking", "start_at": at(3 * time.Minute), "end_at": at(2 * time.Minute), "finish": "tool_calls"},
		map[string]any{"session": "elsewhere", "start_at": at(5 * time.Minute), "end_at": at(4 * time.Minute), "finish": "Sorry " + sentinel},
		map[string]any{"session": "", "start_at": at(5 * time.Minute)},
	), ss)
	if err != nil || len(turns) != 2 {
		t.Fatalf("%v %+v", err, turns)
	}
	if x := turns[0]; x.Harness != HarnessHermes || x.Model != "m" || x.Origin != "127.0.0.1:11430" || x.Agent != "cli" || !x.Done ||
		x.Finish != "tool_calls" || !is(x.Prompt, 30000) || !is(x.Output, 400) || x.First != nil || !x.Start.Equal(now.Add(-3*time.Minute)) {
		t.Errorf("a turn: %+v", x)
	}
	if x := turns[1]; x.Model != "" || x.Finish != "" {
		t.Errorf("a session not listed: %+v", x)
	}
	noSentinel(t, "Hermes's turns", turns)
}

// OpenCode: its title and agent; the newest call, finished or not, gives the
// status, with OpenCode's own busy flag for tools; a tool that finished with
// no newer call is a call about to go out (waiting). Its turns are its
// calls, an unfinished one with a later one after it interrupted.
func TestOpenCodeStatusAndTurns(t *testing.T) {
	now := time.Date(2026, 12, 2, 12, 0, 0, 0, time.UTC)
	ms := func(ago time.Duration) float64 { return float64(now.Add(-ago).UnixMilli()) }
	row := func(id string, extra map[string]any) map[string]any {
		r := map[string]any{"id": id, "title": "Port ai-dash", "agent": "build", "provider": "rgb", "model": "qwen3.6:35b", "updated": ms(time.Minute)}
		for k, v := range extra {
			r[k] = v
		}
		return r
	}
	out := sqliteJSON(t,
		row("waiting", map[string]any{"cur_start": ms(time.Minute), "cur_agent": "explore"}),
		row("generating", map[string]any{"cur_start": ms(time.Minute), "cur_first": ms(30 * time.Second)}),
		row("tools", map[string]any{"cur_start": ms(time.Minute), "cur_end": ms(50 * time.Second), "cur_finish": "tool-calls",
			"part_type": "tool", "part_status": "running", "part_at": ms(40 * time.Second)}),
		row("next", map[string]any{"cur_start": ms(time.Minute), "cur_end": ms(50 * time.Second), "cur_finish": "tool-calls",
			"part_type": "tool", "part_status": "completed", "part_at": ms(20 * time.Second)}),
		row("busy", map[string]any{"cur_start": ms(time.Minute), "cur_end": ms(50 * time.Second), "cur_finish": "stop",
			"busy_at": ms(40 * time.Second), "idle_at": ms(45 * time.Second)}),
		row("idle", map[string]any{"cur_start": ms(time.Minute), "cur_end": ms(50 * time.Second), "cur_finish": "stop",
			"busy_at": ms(45 * time.Second), "idle_at": ms(40 * time.Second), "title": nil}),
	)
	providers := map[string]openCodeProvider{"rgb": {Options: openCodeServer{BaseURL: "http://rgb.example.ts.net:11435/v1"}}}
	ss, pending, err := parseOpenCode(out, providers, now)
	if err != nil || len(ss) != 6 {
		t.Fatalf("%v %+v", err, ss)
	}
	want := map[string]struct {
		status string
		since  time.Duration
	}{"waiting": {StatusWaiting, time.Minute}, "generating": {StatusGenerating, 30 * time.Second}, "tools": {StatusTools, 50 * time.Second},
		"next": {StatusWaiting, 20 * time.Second}, "busy": {StatusTools, 50 * time.Second}, "idle": {StatusIdle, 50 * time.Second}}
	for _, s := range ss {
		if w := want[s.ID]; s.Status != w.status || s.Since == nil || !s.Since.Equal(now.Add(-w.since)) {
			t.Errorf("%s: %s since %v, want %s", s.ID, s.Status, s.Since, w.status)
		}
	}
	if ss[0].Title != "Port ai-dash" || ss[0].Agent != "explore" || ss[1].Agent != "build" || ss[5].Title != "" {
		t.Errorf("titles and agents: %+v", ss)
	}
	if len(pending) != 1 || pending[0].Session != "next" || pending[0].Done || !pending[0].Start.Equal(now.Add(-20*time.Second)) ||
		pending[0].Origin != "rgb.example.ts.net:11435" {
		t.Errorf("pending: %+v", pending)
	}

	turns, err := parseOpenCodeTurns(sqliteJSON(t,
		map[string]any{"session": "a", "start": ms(time.Minute), "model": "qwen3.6:35b", "provider": "rgb", "agent": "build"},
		map[string]any{"session": "a", "start": ms(2 * time.Minute), "first": ms(110 * time.Second), "end": ms(100 * time.Second),
			"finish": "tool-calls", "tok_in": 500, "cache_read": 20000, "cache_write": 10, "tok_out": 100, "reasoning": 30, "provider": "rgb"},
		map[string]any{"session": "a", "start": ms(3 * time.Minute)},
		map[string]any{"session": "b", "start": ms(4 * time.Minute), "agent": "not a label"},
	), providers)
	if err != nil || len(turns) != 4 {
		t.Fatalf("%v %+v", err, turns)
	}
	if x := turns[0]; x.Done || x.Finish != "" || x.Prompt != nil || x.Agent != "build" || x.Origin != "rgb.example.ts.net:11435" {
		t.Errorf("running: %+v", x)
	}
	if x := turns[1]; !x.Done || !is(x.Prompt, 20510) || !is(x.Cached, 20000) || !is(x.Output, 130) || !x.First.Equal(now.Add(-110*time.Second)) {
		t.Errorf("finished: %+v", x)
	}
	if x := turns[2]; !x.Done || x.Finish != "interrupted" {
		t.Errorf("interrupted: %+v", x)
	}
	if x := turns[3]; x.Done || x.Agent != "" {
		t.Errorf("another session's: %+v", x)
	}
}

// The reader puts every harness's turns together, newest first, at most 80,
// and TurnsOf never sends null.
func TestTurnsTogether(t *testing.T) {
	st, r, _ := fakeStores(t)
	now := time.Date(2026, 12, 2, 12, 0, 0, 0, time.UTC)
	if err := os.WriteFile(st.hermesDB, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	r.query = func(_ context.Context, db, sql string) ([]byte, error) {
		if strings.Contains(sql, "m.role = 'assistant'") && strings.HasPrefix(sql, "SELECT m.session_id") {
			var rows []map[string]any
			for i := range 100 { // oldest first, so only the sorting puts them right
				ago := time.Duration(99-i) * time.Minute
				rows = append(rows, map[string]any{"session": "h1", "start_at": float64(now.Add(-ago).Unix()),
					"end_at": float64(now.Add(-ago + time.Second).Unix())})
			}
			return sqliteJSON(t, rows...), nil
		}
		return sqliteJSON(t, map[string]any{"id": "h1", "updated": float64(now.Unix()), "model": "m"}), nil
	}
	s := r.read(context.Background(), now)
	if len(s.Turns) != maxTurns || !s.Turns[0].Start.Equal(now) || s.Turns[0].Model != "m" {
		t.Fatalf("turns: %d %+v", len(s.Turns), s.Turns[:1])
	}
	for i := 1; i < len(s.Turns); i++ {
		if s.Turns[i].Start.After(s.Turns[i-1].Start) {
			t.Fatalf("not newest first at %d", i)
		}
	}
	b, _ := json.Marshal(TurnsOf(&Sessions{At: now}))
	if !strings.Contains(string(b), `"turns":[]`) {
		t.Errorf("no turns: %s", b)
	}
	b, _ = json.Marshal(s)
	if strings.Contains(string(b), `"turns":[`) {
		t.Errorf("the sessions message carries the turns: %s", b)
	}
}

// The conversations are read every 3 s while one is active and every 15 s
// otherwise, and OnSessions hears them only when they change.
func TestSessionsCadence(t *testing.T) {
	c := New(Config{Logf: func(string, ...any) {}})
	if c.sessionsPace(nil) != sessionsEvery || c.sessionsPace(&Sessions{Sessions: []Session{{}}}) != sessionsEvery ||
		c.sessionsPace(&Sessions{Sessions: []Session{{}, {Active: true}}}) != sessionsBusy || sessionsBusy != 3*time.Second ||
		sessionsEvery != 15*time.Second || sessionsGap != 2*time.Second {
		t.Error("pace")
	}
	a, b := &Sessions{V: 1, At: time.Now(), Sessions: []Session{{ID: "x"}}}, &Sessions{V: 1, At: time.Now().Add(time.Second), Sessions: []Session{{ID: "x"}}}
	if string(sessionsSig(a)) != string(sessionsSig(b)) {
		t.Error("a read's time is a change")
	}
	b.Turns = []Turn{{Session: "x"}}
	if string(sessionsSig(a)) == string(sessionsSig(b)) {
		t.Error("a new turn isn't a change")
	}

	st, r, _ := fakeStores(t)
	if err := os.WriteFile(st.hermesDB, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	reads, model, updated := 0, "m1", float64(time.Now().Unix()) // one time: a session updated again is a change
	r.query = func(_ context.Context, _, sql string) ([]byte, error) {
		mu.Lock()
		defer mu.Unlock()
		if strings.HasPrefix(sql, "SELECT m.session_id") {
			reads++
			return nil, nil
		}
		return sqliteJSON(t, map[string]any{"id": "h1", "updated": updated, "model": model}), nil
	}
	var heard []*Sessions
	c = New(Config{Logf: func(string, ...any) {}, OnSessions: func(s *Sessions) {
		mu.Lock()
		heard = append(heard, s)
		mu.Unlock()
	}})
	c.sess, c.sessPace, c.sessGap = r, [2]time.Duration{10 * time.Millisecond, time.Hour}, 0
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		c.runSessions(ctx)
		close(done)
	}()
	waitUntil := func(what string, ok func() bool) {
		t.Helper()
		for deadline := time.Now().Add(5 * time.Second); time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
			mu.Lock()
			yes := ok()
			mu.Unlock()
			if yes {
				return
			}
		}
		t.Fatal(what)
	}
	waitUntil("five reads", func() bool { return reads >= 5 })
	mu.Lock()
	if len(heard) != 1 {
		t.Errorf("heard %d unchanged reads, want 1", len(heard))
	}
	model = "m2"
	mu.Unlock()
	waitUntil("the change", func() bool { return len(heard) == 2 })
	mu.Lock()
	if heard[1].Sessions[0].Model != "m2" {
		t.Errorf("heard %+v", heard[1].Sessions)
	}
	mu.Unlock()
	cancel()
	<-done
}
