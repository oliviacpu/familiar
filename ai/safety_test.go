package ai

import (
	"context"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// Familiar must never make a model load: on the Mac a load evicts the model
// Olivia is working with and throws away its prompt cache. These fakes of
// swap.py count every request swap.py would have answered by loading a
// model (any path it doesn't handle itself, any method but GET), and Ollama
// counts anything but its read-only paths. Hermes's llama.cpp router counts
// any request that names a model, or asks anything but /health, /models and
// /v1/models, as a load; the Mac's router counts any request but GET
// /router/state as a model call. Discovery, every read and the sampler run
// through every state each can be in, with servers on the wrong ports, and
// none of that may happen once.

type frontStep struct {
	state string
	set   func(f *fakeSwap)
}

func frontSteps() []frontStep {
	slotOf := func(task, read, cache, dec int, busy bool) map[string]any {
		return map[string]any{"id": 0, "id_task": task, "n_ctx": 65536, "is_processing": busy, "n_prompt_tokens": read + dec,
			"n_prompt_tokens_processed": read - cache, "n_prompt_tokens_cache": cache, "next_token": []any{map[string]any{"n_decoded": dec}}}
	}
	poly := func(state string, read, gen, finished int) func(f *fakeSwap) {
		return func(f *fakeSwap) {
			f.poly = polyLiveState{state: state, promptTokens: 30000, promptRead: read, promptTotal: 6000, reused: 24000, generated: gen, finished: finished}
		}
	}
	return []frontStep{
		{frontLazy, nil},
		{frontEmpty, nil},
		{frontSwapping, func(f *fakeSwap) { f.active = 1 }},
		{frontPaused, nil},
		{frontPoly, poly("idle", 0, 0, 3)},
		{frontPoly, poly("reading", 2000, 0, 3)},
		{frontPoly, poly("reading", 6000, 0, 3)},
		{frontPoly, poly("generating", 6000, 40, 3)},
		{frontPoly, poly("idle", 0, 0, 4)},
		{frontLlama, func(f *fakeSwap) { f.slot = slotOf(5, 4096, 0, 0, true); f.prom = llamaProm }},
		{frontLlama, func(f *fakeSwap) { f.slot = slotOf(5, 8192, 0, 12, true) }},
		{frontLlama, func(f *fakeSwap) { f.slot = slotOf(6, 8192, 0, 30, false) }},
		{frontMLX, func(f *fakeSwap) { f.slot = slotOf(1, 500, 30000, 0, true) }},
		{frontMLX, func(f *fakeSwap) { f.slot = slotOf(1, 30500, 30000, 20, true) }},
		{frontMLX, func(f *fakeSwap) { f.slot = slotOf(2, 30500, 30000, 20, false) }},
		{"down", func(f *fakeSwap) { f.down = true }},
	}
}

func applyStep(f *fakeSwap, s frontStep) {
	f.set(func(f *fakeSwap) {
		f.down, f.active = false, 0
		if s.state != "down" {
			f.state = s.state
		}
		if s.set != nil {
			s.set(f)
		}
	})
}

// hermesStep puts Hermes's router and its model's server in one of their states.
func hermesStep(h *fakeHermes, child *fakeChild, i int) {
	state := []string{"unloaded", "loading", "loaded", "loaded", "loaded", "loaded"}[i%6]
	h.set(func(f *fakeHermes) { f.state, f.down = state, i%13 == 12 })
	switch i % 6 {
	case 3:
		child.setSlot(i, 4096, 0, 0, true)
	case 4:
		child.setSlot(i-1, 8192, 0, 30, true)
	default:
		child.setSlot(i, 8192, 0, 30, false)
	}
}

// routerStep gives the Mac's router calls running and finished on every
// host: Ollama, the Mac's front, Hermes's llama.cpp and rgb.
func routerStep(r *fakeRouter, i int) {
	r.set(func(f *fakeRouter) {
		f.down = i%11 == 10
		host := []string{"mac", "mac-mlx", "mac-llama", "rgb"}[i%4]
		f.live = nil
		if i%3 != 2 {
			call := f.call(i+1, host, "m", 2*time.Second)
			if i%3 == 1 {
				call["first"] = call["start"].(int64) + 900
			}
			f.live = []map[string]any{call}
		} else {
			call := f.call(i+1, host, "m", 3*time.Second)
			call["first"], call["end"], call["status"] = call["start"].(int64)+900, call["start"].(int64)+2500, 200
			call["usage"] = map[string]any{"prompt": 9000, "cached": 6000, "output": 120, "promptMs": 700, "decodeMs": 1500}
			if i%5 == 0 {
				call["fallback"] = "rgb"
			}
			f.recent = append(f.recent, call)
			if len(f.recent) > 200 {
				f.recent = f.recent[1:]
			}
		}
	})
}

func TestNothingEverLoadsAModel(t *testing.T) {
	clk := newClock()
	rgb, mac := newFakeSwap(t, clk), newFakeSwap(t, clk)
	rgb.set(func(f *fakeSwap) { f.gpu = true; f.state = frontEmpty })
	ollama := newFakeOllama(t)
	// The wrong servers on the wrong ports, found and configured.
	swapAtOllama, swapAsLlama, swapAsOllama := newFakeSwap(t, clk), newFakeSwap(t, clk), newFakeSwap(t, clk)
	ollamaAtFront := newFakeOllama(t)
	fronts := []*fakeSwap{rgb, mac, swapAtOllama, swapAsLlama, swapAsOllama}

	var mu sync.Mutex
	live := 0
	var liveSeen []LiveUpdate
	onLive := func(u LiveUpdate) { mu.Lock(); live++; liveSeen = append(liveSeen, u); mu.Unlock() }
	// Hermes's router and the server it starts for its model; later it starts
	// again on another port, with another key.
	hermesFile := filepath.Join(t.TempDir(), "server.json")
	hermes := newFakeHermes(t, hermesFile, fakeKey)
	hermes2 := newFakeHermes(t, hermesFile, fakeKey+"-2")
	child := newFakeChild(t)
	for _, h := range []*fakeHermes{hermes, hermes2} {
		h.set(func(f *fakeHermes) { f.child = child.srv.URL })
	}
	hermes.writeFile(t, clk.Now())
	_, ollamaPort, _ := strings.Cut(strings.TrimPrefix(ollama.srv.URL, "http://"), ":")
	_, macPort, _ := strings.Cut(strings.TrimPrefix(mac.srv.URL, "http://"), ":")
	router := newFakeRouter(t, clk, map[string]string{"mac": "http://localhost:" + ollamaPort, "rgb": "http://rgb.example.ts.net:11435",
		"mac-llama": hermes.srv.URL, "mac-mlx": "http://127.0.0.1:" + macPort})
	routerAtSwap := newFakeRouter(t, clk, nil) // the router where swap.py is expected: asked only /v1/models
	// swap.py where the router is expected. No path is safe on both: the router
	// forwards anything but /router/state as a model call, and swap.py loads its
	// default model for /router/state. So the first contact asks /router/state,
	// and once it answers like something else, it's asked nothing ever again.
	swapAtRouter := newFakeSwap(t, clk)
	// And an old swap.py there that's loading its default model for it: acquire
	// holds the request past the client's 2 s. Asked again, it would load again.
	slowSwapAtRouter := newFakeSwap(t, clk)
	slowSwapAtRouter.set(func(f *fakeSwap) { f.block = requestTimeout + 500*time.Millisecond })
	c, logs := testCollector(t, clk,
		[]EngineConfig{{Name: "hermes", Kind: KindLlama, URL: swapAsLlama.srv.URL}, {Name: "mine", Kind: KindOllama, URL: swapAsOllama.srv.URL}},
		[]EngineConfig{
			{Name: "ollama", Kind: KindOllama, URL: swapAtOllama.srv.URL},
			{Name: "ollama", Kind: KindOllama, URL: ollama.srv.URL},
			{Name: "front", Kind: KindSwap, URL: ollamaAtFront.srv.URL},
			{Name: "front", Kind: KindSwap, URL: routerAtSwap.srv.URL},
			{Name: "front", Kind: KindSwap, URL: rgb.srv.URL},
			{Name: "front", Kind: KindSwap, URL: mac.srv.URL},
			{Name: "router", Kind: KindRouter, URL: swapAtRouter.srv.URL},
			{Name: "router", Kind: KindRouter, URL: slowSwapAtRouter.srv.URL},
			{Name: "router", Kind: KindRouter, URL: router.srv.URL},
		})
	c.hermes = &hermesCand{path: hermesFile}

	steps := frontSteps()
	for i := 0; i < 50; i++ {
		applyStep(rgb, steps[i%len(steps)])
		applyStep(mac, steps[(i+7)%len(steps)])
		for _, f := range []*fakeSwap{swapAtOllama, swapAsLlama, swapAsOllama} {
			applyStep(f, steps[(i+3)%len(steps)])
		}
		ollama.mu.Lock()
		ollama.loaded = i%3 == 0
		ollama.mu.Unlock()
		for _, h := range []*fakeHermes{hermes, hermes2} {
			hermesStep(h, child, i)
		}
		routerStep(router, i)
		switch i {
		case 17: // a new key
			hermes.set(func(f *fakeHermes) { f.key = fakeKey + "-1" })
			hermes.writeFile(t, clk.Now())
		case 30: // started again elsewhere
			hermes2.writeFile(t, clk.Now())
		}
		c.pass(context.Background(), onLive)
		for range 3 { // the sampler's fast reads between the slower ones
			clk.add(time.Second)
			for _, e := range slices.Clone(c.engines) {
				c.refresh(context.Background(), e, onLive)
			}
		}
		clk.add([]time.Duration{time.Second, 6 * time.Second, 61 * time.Second}[i%3])
		if s := c.Snapshot(); s == nil || len(s.Engines) < 5 || s.Router == nil {
			t.Fatalf("cycle %d: %+v", i, s)
		}
	}
	if got := swapAtRouter.seen(); !slices.Equal(got, []string{"/router/state"}) {
		t.Errorf("swap.py where the router is expected was asked %v over 50 cycles, want /router/state once", got)
	}
	if got := slowSwapAtRouter.seen(); !slices.Equal(got, []string{"/router/state"}) {
		t.Errorf("a loading swap.py where the router is expected was asked %v over 50 cycles, want /router/state once", got)
	}
	if !slices.ContainsFunc(*logs, func(l string) bool {
		return strings.Contains(l, slowSwapAtRouter.srv.URL) && strings.Contains(l, "asking it nothing again")
	}) {
		t.Errorf("the slow answer wasn't logged: %v", *logs)
	}

	// And the real loop, on its own timers, while the fronts change under it.
	for _, f := range fronts {
		applyStep(f, steps[0])
	}
	r, _ := testCollector(t, newClock(), []EngineConfig{{Name: "hermes", Kind: KindLlama, URL: swapAsLlama.srv.URL}}, []EngineConfig{
		{Name: "ollama", Kind: KindOllama, URL: swapAtOllama.srv.URL},
		{Name: "front", Kind: KindSwap, URL: rgb.srv.URL},
		{Name: "front", Kind: KindSwap, URL: mac.srv.URL},
		{Name: "router", Kind: KindRouter, URL: swapAtRouter.srv.URL},
		{Name: "router", Kind: KindRouter, URL: router.srv.URL},
	})
	r.hermes = &hermesCand{path: hermesFile}
	r.now, r.idle, r.poll, r.reprobe, r.routerIdle = time.Now, 20*time.Millisecond, 5*time.Millisecond, 50*time.Millisecond, 20*time.Millisecond
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { r.Run(ctx, onLive); close(done) }()
	for i := 0; i < 40; i++ {
		applyStep(rgb, steps[i%len(steps)])
		applyStep(mac, steps[(i+5)%len(steps)])
		applyStep(swapAtOllama, steps[(i+2)%len(steps)])
		hermesStep(hermes2, child, i)
		routerStep(router, i+50)
		time.Sleep(15 * time.Millisecond)
	}
	cancel()
	<-done

	for name, f := range map[string]*fakeSwap{"rgb": rgb, "mac": mac, "swap.py at Ollama's port": swapAtOllama,
		"swap.py configured as llama": swapAsLlama, "swap.py configured as ollama": swapAsOllama} {
		loads, nonGET, queries := f.violations()
		if len(loads)+len(nonGET)+len(queries) > 0 {
			t.Errorf("%s: %d loads %v, %d non-GET %v, %d query strings %v", name, len(loads), dedupe(loads),
				len(nonGET), dedupe(nonGET), len(queries), dedupe(queries))
		}
	}
	for _, f := range []*fakeSwap{swapAtOllama, swapAsLlama, swapAsOllama} {
		if got := f.seen(); slices.ContainsFunc(got, func(p string) bool { return p != "/v1/models" }) {
			t.Errorf("a server that isn't what was expected was asked %v", dedupe(got))
		}
	}
	// Two collectors, one first contact each; the 50 cycles and the live loop's
	// dozen re-probes asked it nothing more.
	if got := swapAtRouter.seen(); !slices.Equal(got, []string{"/router/state", "/router/state"}) {
		t.Errorf("swap.py where the router is expected was asked %v, want /router/state once per collector", got)
	}
	if loads, nonGET, queries := swapAtRouter.violations(); len(loads) > 2 || len(nonGET)+len(queries) > 0 {
		t.Errorf("swap.py where the router is expected: %d loads %v, non-GET %v, queries %v", len(loads), loads, nonGET, queries)
	}
	if loads, nonGET, queries := slowSwapAtRouter.violations(); len(loads) > 1 || len(nonGET)+len(queries) > 0 {
		t.Errorf("a loading swap.py where the router is expected: %d loads %v, non-GET %v, queries %v", len(loads), loads, nonGET, queries)
	}
	for name, h := range map[string]*fakeHermes{"Hermes's router": hermes, "Hermes's router, started again": hermes2} {
		if loads := h.violations(); len(loads) > 0 {
			t.Errorf("%s: %d requests that could load a model %v", name, len(loads), dedupe(loads))
		}
	}
	if bad := child.violations(); len(bad) > 0 {
		t.Errorf("the loaded model's server: %v", dedupe(bad))
	}
	if calls := router.violations(); len(calls) > 0 {
		t.Errorf("the router: %d model calls %v", len(calls), dedupe(calls))
	}
	routerAtSwap.mu.Lock()
	if slices.ContainsFunc(routerAtSwap.paths, func(p string) bool { return p != "/v1/models" }) {
		t.Errorf("the router on a front's port was asked %v", dedupe(routerAtSwap.paths))
	}
	routerAtSwap.mu.Unlock()
	for name, f := range map[string]*fakeOllama{"ollama": ollama, "ollama at a front's port": ollamaAtFront} {
		if bad := f.violations(); len(bad) > 0 {
			t.Errorf("%s: %d requests off its list %v", name, len(bad), dedupe(bad))
		}
	}
	ollamaAtFront.mu.Lock()
	if slices.ContainsFunc(ollamaAtFront.paths, func(p string) bool { return p != "/v1/models" }) {
		t.Errorf("Ollama on a front's port was asked %v", dedupe(ollamaAtFront.paths))
	}
	ollamaAtFront.mu.Unlock()

	// Not vacuous: the real fronts were read through every backend, Hermes's
	// model's server and both of Hermes's routers were read, and the router's
	// calls made Ollama busy.
	for _, p := range []string{"/swap", "/stats", "/health", "/props", "/slots", "/metrics", "/v1/models"} {
		if !slices.Contains(rgb.seen(), p) {
			t.Errorf("rgb was never asked %s: %v", p, dedupe(rgb.seen()))
		}
	}
	child.mu.Lock()
	if got := dedupe(child.paths); !slices.Equal(got, []string{"/metrics", "/props", "/slots"}) {
		t.Errorf("the loaded model's server was asked %v", got)
	}
	child.mu.Unlock()
	for _, h := range []*fakeHermes{hermes, hermes2} {
		if got := h.requests(); !slices.Contains(got, "GET /models +key") {
			t.Errorf("Hermes's router was never read with its key: %v", dedupe(got))
		}
	}
	busyOllama := false
	mu.Lock()
	for _, u := range liveSeen {
		busyOllama = busyOllama || (u.Engine == "ollama" && u.Live.Phase == PhaseDecode)
	}
	mu.Unlock()
	if !busyOllama {
		t.Error("the router's calls never showed Ollama writing")
	}
	ollama.mu.Lock()
	n := len(ollama.paths)
	ollama.mu.Unlock()
	mu.Lock()
	defer mu.Unlock()
	t.Logf("rgb answered %d requests, the Mac's front %d, Ollama %d; %d live updates", len(rgb.seen()), len(mac.seen()), n, live)
}

func dedupe(xs []string) []string {
	out := slices.Clone(xs)
	slices.Sort(out)
	return slices.Compact(out)
}
