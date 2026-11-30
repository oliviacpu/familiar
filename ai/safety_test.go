package ai

import (
	"context"
	"slices"
	"sync"
	"testing"
	"time"
)

// Familiar must never make a model load: on the Mac a load evicts the model
// Olivia is working with and throws away its prompt cache. These fakes of
// swap.py count every request swap.py would have answered by loading a
// model (any path it doesn't handle itself, any method but GET), and Ollama
// counts anything but its read-only paths. Discovery, every read and the
// sampler run through every state a front can be in, with servers on the
// wrong ports, and none of that may happen once.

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
	onLive := func(LiveUpdate) { mu.Lock(); live++; mu.Unlock() }
	c, _ := testCollector(t, clk,
		[]EngineConfig{{Name: "hermes", Kind: KindLlama, URL: swapAsLlama.srv.URL}, {Name: "mine", Kind: KindOllama, URL: swapAsOllama.srv.URL}},
		[]EngineConfig{
			{Name: "ollama", Kind: KindOllama, URL: swapAtOllama.srv.URL},
			{Name: "ollama", Kind: KindOllama, URL: ollama.srv.URL},
			{Name: "front", Kind: KindSwap, URL: ollamaAtFront.srv.URL},
			{Name: "front", Kind: KindSwap, URL: rgb.srv.URL},
			{Name: "front", Kind: KindSwap, URL: mac.srv.URL},
		})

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
		c.pass(context.Background(), onLive)
		for range 3 { // the sampler's fast reads between the slower ones
			clk.add(time.Second)
			for _, e := range slices.Clone(c.engines) {
				c.refresh(context.Background(), e, onLive)
			}
		}
		clk.add([]time.Duration{time.Second, 6 * time.Second, 61 * time.Second}[i%3])
		if s := c.Snapshot(); s == nil || len(s.Engines) < 4 {
			t.Fatalf("cycle %d: %+v", i, s)
		}
	}

	// And the real loop, on its own timers, while the fronts change under it.
	for _, f := range fronts {
		applyStep(f, steps[0])
	}
	r, _ := testCollector(t, newClock(), []EngineConfig{{Name: "hermes", Kind: KindLlama, URL: swapAsLlama.srv.URL}}, []EngineConfig{
		{Name: "ollama", Kind: KindOllama, URL: swapAtOllama.srv.URL},
		{Name: "front", Kind: KindSwap, URL: rgb.srv.URL},
		{Name: "front", Kind: KindSwap, URL: mac.srv.URL},
	})
	r.now, r.idle, r.poll, r.reprobe = time.Now, 20*time.Millisecond, 5*time.Millisecond, 50*time.Millisecond
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() { r.Run(ctx, onLive); close(done) }()
	for i := 0; i < 40; i++ {
		applyStep(rgb, steps[i%len(steps)])
		applyStep(mac, steps[(i+5)%len(steps)])
		applyStep(swapAtOllama, steps[(i+2)%len(steps)])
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

	// Not vacuous: the real fronts were read through every backend.
	for _, p := range []string{"/swap", "/stats", "/health", "/props", "/slots", "/metrics", "/v1/models"} {
		if !slices.Contains(rgb.seen(), p) {
			t.Errorf("rgb was never asked %s: %v", p, dedupe(rgb.seen()))
		}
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
