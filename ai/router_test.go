package ai

import (
	"context"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestSameOrigin(t *testing.T) {
	for _, u := range []string{"http://localhost:11434", "http://127.0.0.1:11434", "http://[::1]:11434", "http://LOCALHOST:11434/"} {
		if got := hostPort(u); got != "127.0.0.1:11434" {
			t.Errorf("%s: %s", u, got)
		}
	}
	r := &routed{origins: map[string]string{"mac": hostPort("http://localhost:11434"), "rgb": hostPort("http://rgb.example.ts.net:11435"),
		"mac-mlx": hostPort("http://127.0.0.1:18441")}}
	if k := r.keysFor("http://127.0.0.1:11434"); len(k) != 1 || !k["mac"] {
		t.Errorf("Ollama: %v", k)
	}
	if k := r.keysFor("http://[::1]:18441"); len(k) != 1 || !k["mac-mlx"] {
		t.Errorf("the front: %v", k)
	}
	if k := r.keysFor("http://rgb.example.ts.net:11435"); len(k) != 0 {
		t.Errorf("another machine's server is its own Familiar's: %v", k)
	}
	if k := (*routed)(nil).keysFor("http://127.0.0.1:11434"); k != nil {
		t.Errorf("no router: %v", k)
	}
}

func TestRouterState(t *testing.T) {
	clk := newClock()
	ollama := newFakeOllama(t)
	ollama.mu.Lock()
	ollama.loaded = true
	ollama.mu.Unlock()
	front := newFakeSwap(t, clk)
	front.set(func(f *fakeSwap) { f.state = frontMLX })
	_, ollamaPort, _ := strings.Cut(strings.TrimPrefix(ollama.srv.URL, "http://"), ":")
	_, frontPort, _ := strings.Cut(strings.TrimPrefix(front.srv.URL, "http://"), ":")
	r := newFakeRouter(t, clk, map[string]string{"mac": "http://localhost:" + ollamaPort, "rgb": "http://rgb.example.ts.net:11435",
		"mac-mlx": "http://[::1]:" + frontPort})
	done := func(c map[string]any, first, took time.Duration) map[string]any {
		start := c["start"].(int64)
		c["first"], c["end"], c["status"] = start+first.Milliseconds(), start+took.Milliseconds(), 200
		c["finish"], c["out"] = "stop", map[string]any{"text": 120, "thinking": 900}
		return c
	}
	r.set(func(f *fakeRouter) {
		f.hosts[1]["down"], f.hosts[1]["downSince"], f.hosts[1]["lastError"] = true, clk.Now().Add(-time.Minute).UnixMilli(), "connect ECONNREFUSED\n100.64.0.9:11435"
		fb := done(f.call(2, "mac", "qwen3:8b", time.Minute), time.Second, 5*time.Second)
		fb["fallback"] = "rgb"
		bad := f.call(3, "mac", "qwen3:8b", 50*time.Second)
		bad["status"], bad["error"], bad["end"] = 502, "upstream reset", bad["start"].(int64)+100
		f.recent = []map[string]any{done(f.call(1, "mac", "qwen3:8b", 2*time.Minute), 1500*time.Millisecond, 4*time.Second), fb, bad}
	})

	var mu sync.Mutex
	var updates []LiveUpdate
	var c *Collector
	onLive := func(u LiveUpdate) {
		mu.Lock()
		updates = append(updates, u)
		mu.Unlock()
		// When a routed call ends, the snapshot already has it.
		if u.Engine == "ollama" && u.Ended != nil {
			if o := engineNamed(t, c.Snapshot(), "ollama"); o.Last == nil || o.Last.End == nil || !o.Last.End.Equal(*u.Ended.End) {
				t.Errorf("the snapshot when Ollama's call ended: %+v, ended %+v", o.Last, u.Ended)
			}
		}
	}
	c, _ = testCollector(t, clk, []EngineConfig{{Name: "ollama", Kind: KindOllama, URL: ollama.srv.URL},
		{Name: "front", Kind: KindSwap, URL: front.srv.URL}}, []EngineConfig{{Name: "router", Kind: KindRouter, URL: r.srv.URL}})
	c.pass(context.Background(), onLive)
	var rt *engine
	for _, e := range c.engines {
		if e.cfg.Kind == KindRouter {
			rt = e
		}
	}
	readAll := func() { // the router first, so the engines read after it see its calls
		clk.add(time.Second)
		c.refresh(context.Background(), rt, onLive)
		for _, e := range slices.Clone(c.engines) {
			if e != rt {
				c.refresh(context.Background(), e, onLive)
			}
		}
	}
	readAll()

	// What it did before Familiar started isn't counted.
	s := c.Snapshot()
	if s.Router == nil || s.Router.State != StateIdle || s.Router.Live != 0 || *s.Router.Calls != 3 || s.Router.Fallbacks != 0 || s.Router.Errors != 0 ||
		s.Router.HostsDown != 1 || *s.Router.TTFT != 1 {
		t.Fatalf("router: %+v", s.Router)
	}
	if h := s.Router.Hosts[1]; h.Key != "rgb" || !h.Down || h.Error != "connect ECONNREFUSED 100.64.0.9:11435" || h.DownSince == nil {
		t.Errorf("rgb: %+v", h)
	}
	for _, e := range s.Engines {
		if e.Kind == KindRouter || e.Name == "router" {
			t.Error("the router is listed among the engines")
		}
	}
	o := engineNamed(t, s, "ollama")
	if !o.Routed || o.Busy || o.Live == nil || o.Live.Phase != PhaseIdle {
		t.Errorf("ollama idle: %+v %+v", o, o.Live)
	}
	if o.Last == nil || o.Last.Source != SourceRouter || *o.Last.TTFT != 1 || o.Last.Prefill != nil || o.Last.Effort != "high" || o.Last.Finish != "stop" {
		t.Errorf("ollama's last call, from the router: %+v", o.Last)
	}
	if d := c.refreshRouter(context.Background(), rt, nil); d != routerIdle {
		t.Errorf("idle pace %v", d)
	}

	// A call to Ollama: reading until its first token, then writing.
	r.set(func(f *fakeRouter) { f.live = []map[string]any{f.call(4, "mac", "qwen3:8b", 2*time.Second)} })
	readAll()
	s = c.Snapshot()
	if o = engineNamed(t, s, "ollama"); !o.Busy || o.State != StateBusy || o.Live.Phase != PhasePrefill || o.Live.Current.Model != "qwen3:8b" {
		t.Errorf("reading: %+v %+v", o, o.Live)
	}
	if s.Router.State != StateBusy || s.Router.Live != 1 || *s.Router.Calls != 4 {
		t.Errorf("router busy: %+v", s.Router)
	}
	if d := c.refreshRouter(context.Background(), rt, onLive); d != c.poll {
		t.Errorf("busy pace %v", d)
	}
	r.set(func(f *fakeRouter) { f.live[0]["first"] = f.live[0]["start"].(int64) + 1800 })
	readAll()
	if o = engineNamed(t, c.Snapshot(), "ollama"); o.Live.Phase != PhaseDecode || *o.Live.Current.TTFT != 1.8 {
		t.Errorf("writing: %+v", o.Live)
	}
	if f := engineNamed(t, c.Snapshot(), "front"); f.Busy || !f.Routed {
		t.Errorf("a call to Ollama made the front busy: %+v", f)
	}

	// It finishes with LocalAI's request timings; a fallback and an error follow.
	r.set(func(f *fakeRouter) {
		call := done(f.live[0], 1800*time.Millisecond, 6*time.Second)
		call["usage"] = map[string]any{"prompt": 12000, "cached": 8000, "output": 300, "promptMs": 1600, "decodeMs": 4000}
		fb := done(f.call(5, "rgb", "inkling-2-mini:26b", time.Second), 500*time.Millisecond, time.Second)
		fb["fallback"] = "mac"
		bad := f.call(6, "mac", "qwen3:8b", time.Second)
		bad["end"], bad["status"] = bad["start"].(int64)+10, 500
		f.live, f.recent = nil, append(f.recent, call, fb, bad)
	})
	mu.Lock()
	updates = nil
	mu.Unlock()
	readAll()
	s = c.Snapshot()
	if s.Router.Fallbacks != 1 || s.Router.Errors != 1 || s.Router.State != StateIdle {
		t.Errorf("counted: %+v", s.Router)
	}
	o = engineNamed(t, s, "ollama")
	if o.Busy || o.State != StateIdle || o.Last == nil || !is(o.Last.Prompt, 12000) || !is(o.Last.Cached, 8000) || *o.Last.Prefill != 2500 ||
		*o.Last.Decode != 75 || *o.Last.CacheHit != 66.7 || *o.Last.TTFT != 1.8 {
		t.Errorf("finished: %+v %+v", o, o.Last)
	}
	if o.Rates == nil || o.Rates.Decode.Source != SourceRouter || *o.Rates.Decode.Mean10m != 75 || *o.Rates.TTFT != 1.8 {
		t.Errorf("rates: %+v", o.Rates)
	}
	mu.Lock()
	var ended *LiveUpdate
	for i, u := range updates {
		if u.Engine == "ollama" && u.Ended != nil {
			ended = &updates[i]
		}
	}
	mu.Unlock()
	if ended == nil || ended.Live.Phase != PhaseIdle || !is(ended.Ended.Output, 300) {
		t.Errorf("no update when Ollama's call ended: %+v", ended)
	}

	// The front follows its own server; the router's records count for it only with timings.
	r.set(func(f *fakeRouter) {
		f.recent = append(f.recent, done(f.call(7, "mac-mlx", "qwen3.6:35b-mac", 3*time.Second), time.Second, 2*time.Second))
	})
	readAll()
	if fr := engineNamed(t, c.Snapshot(), "front"); fr.Last != nil && fr.Last.Source == SourceRouter {
		t.Errorf("an untimed router record took the front's place: %+v", fr.Last)
	}
	r.set(func(f *fakeRouter) {
		call := done(f.call(8, "mac-mlx", "qwen3.6:35b-mac", 3*time.Second), time.Second, 2*time.Second)
		call["usage"] = map[string]any{"prompt": 500, "cached": nil, "output": 40, "promptMs": 250, "decodeMs": 800}
		f.recent = append(f.recent, call)
	})
	readAll()
	if fr := engineNamed(t, c.Snapshot(), "front"); fr.Last == nil || fr.Last.Source != SourceRouter || *fr.Last.Decode != 50 {
		t.Errorf("a timed router record for the front: %+v", fr.Last)
	}

	// A call to another machine is that machine's Familiar's.
	r.set(func(f *fakeRouter) { f.live = []map[string]any{f.call(9, "rgb", "inkling-2-mini:26b", time.Second)} })
	readAll()
	if o = engineNamed(t, c.Snapshot(), "ollama"); o.Busy {
		t.Errorf("rgb's call made Ollama busy: %+v", o.Live)
	}

	// The router starts again: its numbers do too, and new failures still count.
	r.set(func(f *fakeRouter) {
		bad := f.call(1, "mac", "qwen3:8b", time.Second)
		bad["end"], bad["status"], bad["error"] = bad["start"].(int64)+10, 502, "socket hang up"
		f.live, f.recent = nil, []map[string]any{bad}
	})
	readAll()
	if s = c.Snapshot(); s.Router.Errors != 2 || *s.Router.Calls != 1 {
		t.Errorf("after a restart: %+v", s.Router)
	}

	// It stops: off, its counters kept, and Ollama goes back to saying nothing live.
	r.set(func(f *fakeRouter) { f.down = true })
	readAll()
	s = c.Snapshot()
	if s.Router.State != StateOff || s.Router.Calls != nil || s.Router.Errors != 2 {
		t.Errorf("down: %+v", s.Router)
	}
	if o = engineNamed(t, s, "ollama"); o.Routed || o.Live != nil {
		t.Errorf("ollama without the router: %+v", o)
	}
	if bad := r.violations(); len(bad) > 0 {
		t.Errorf("forwarded as model calls: %v", bad)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, p := range r.paths {
		if p != "/router/state" {
			t.Errorf("asked %s", p)
		}
	}
}

func TestRouterShape(t *testing.T) {
	clk := newClock()
	for body, want := range map[string]bool{
		`{"now":1,"hosts":[],"live":[],"recent":[]}`: true,
		`{"hosts":[],"live":[]}`:                     false,
		`{"hosts":{},"live":[],"recent":[]}`:         false,
		`[]`:                                         false,
		`{"object":"list","data":[]}`:                false,
	} {
		if got := isRouterState([]byte(body)); got != want {
			t.Errorf("%s: %v", body, got)
		}
	}
	ollama := newFakeOllama(t)
	c, logs := testCollector(t, clk, nil, []EngineConfig{{Name: "router", Kind: KindRouter, URL: ollama.srv.URL}})
	s := c.Once(context.Background())
	if s.Router != nil {
		t.Errorf("Ollama taken for the router: %+v", s.Router)
	}
	if len(*logs) != 1 || !strings.Contains((*logs)[0], "doesn't answer like router") {
		t.Errorf("logs: %v", *logs)
	}
}

// A port where the router is expected that answers /router/state like
// something else (swap.py would load a model for it) is asked once, and never
// again for as long as Familiar runs: neither as a candidate, nor once the
// router there has started answering like something else.
func TestRouterPortAskedNothingMoreOnceItIsSomethingElse(t *testing.T) {
	clk := newClock()
	ctx := context.Background()
	swap := newFakeSwap(t, clk)
	c, logs := testCollector(t, clk, nil, []EngineConfig{{Name: "router", Kind: KindRouter, URL: swap.srv.URL}})
	c.Once(ctx)
	for range 5 {
		clk.add(61 * time.Second)
		c.probe(ctx)
	}
	if got := swap.seen(); !slices.Equal(got, []string{"/router/state"}) {
		t.Errorf("swap.py on the router's port was asked %v", got)
	}
	if len(*logs) != 1 || !strings.Contains((*logs)[0], "leaving it alone") {
		t.Errorf("logs: %v", *logs)
	}

	r := newFakeRouter(t, clk, map[string]string{"mac": "http://localhost:11434"})
	c, logs = testCollector(t, clk, nil, []EngineConfig{{Name: "router", Kind: KindRouter, URL: r.srv.URL}})
	c.Once(ctx)
	if len(c.engines) != 1 {
		t.Fatalf("the router wasn't found: %v", *logs)
	}
	rt := c.engines[0]
	r.set(func(f *fakeRouter) { f.status = 503 })
	for range 5 {
		clk.add(routerIdle)
		c.refresh(ctx, rt, nil)
	}
	r.mu.Lock()
	asked := len(r.paths)
	r.mu.Unlock()
	if asked != 3 { // found, read, and the read that answered 503
		t.Errorf("asked %d times, want 3", asked)
	}
	s := c.Snapshot()
	if s.Router == nil || s.Router.State != StateOff || !strings.Contains(s.Router.Note, "doesn't answer like") {
		t.Errorf("router: %+v", s.Router)
	}
	n := 0
	for _, l := range *logs {
		if strings.Contains(l, "asking it nothing else") {
			n++
		}
	}
	if n != 1 {
		t.Errorf("logs: %v", *logs)
	}
}
