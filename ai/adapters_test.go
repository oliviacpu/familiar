package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// frontNow reads the front again an idle interval later.
func frontNow(t *testing.T, c *Collector, clk *clock) Engine {
	t.Helper()
	clk.add(idleEvery)
	c.refresh(context.Background(), c.engines[0], nil)
	return engineNamed(t, c.Snapshot(), "front")
}

const llamaProm = `# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 120000
llamacpp:prompt_seconds_total 60
# TYPE llamacpp:tokens_predicted_total counter
llamacpp:tokens_predicted_total 9000
llamacpp:tokens_predicted_seconds_total 180
llamacpp:n_decode_total 9100
llamacpp:requests_processing 0
llamacpp:requests_deferred 0
llamacpp:n_tokens_max 30000
`

func TestFrontStates(t *testing.T) {
	clk := newClock()
	f := newFakeSwap(t, clk)
	f.skew = 1500 * time.Millisecond // rgb's clock, ahead of ours
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}}, nil)
	c.Once(context.Background())

	// The Mac's lazy front with nothing loaded: only /swap and /stats.
	f.forget()
	v := frontNow(t, c, clk)
	if v.State != StateUnloaded || v.Model != "" || v.Backend != "" || v.GPU != nil || len(v.Models) != 3 {
		t.Errorf("lazy: %+v", v)
	}
	if !v.Models[1].Default || v.Models[1].Loaded {
		t.Errorf("models: %+v", v.Models)
	}
	if got := f.seen(); !slices.Equal(got, []string{"/swap", "/stats"}) {
		t.Errorf("lazy front asked %v", got)
	}

	for _, s := range []struct{ state, want string }{{frontEmpty, StateUnloaded}, {frontSwapping, StateLoading}, {frontPaused, StatePaused}} {
		f.set(func(f *fakeSwap) { f.state = s.state })
		f.forget()
		if v := frontNow(t, c, clk); v.State != s.want {
			t.Errorf("%s: %+v", s.state, v)
		}
		if got := f.seen(); !slices.Equal(got, []string{"/swap", "/stats"}) {
			t.Errorf("%s: asked %v", s.state, got)
		}
	}

	// rgb with PolyStrata: its window, slot, version, totals and own records.
	t0 := clk.Now()
	f.set(func(f *fakeSwap) {
		f.state, f.gpu = frontPoly, true
		f.poly.finished = 7
		f.poly.records = []map[string]any{
			{"time": float64(t0.Add(f.skew).Add(-time.Minute).UnixNano()) / 1e9, "duration_s": 9.1, "finish": "stop", "prompt_tokens": 14202,
				"reused": 8192, "prompt_read": 6010, "output_tokens": 90, "first_engine_token_s": 7.783, "prompt_ms": 7780.9,
				"decode_ms": 1343.2, "decode_tok_s": 67.0, "hit_rate": 0.987},
			{"time": float64(t0.Add(f.skew).Add(-2*time.Minute).UnixNano()) / 1e9, "duration_s": 3, "finish": "<b>free text</b>",
				"prompt_tokens": 1000, "reused": 0, "output_tokens": 10, "prompt_ms": 500, "decode_ms": 200},
		}
		f.requests = []map[string]any{{"start": f.now() - 70_000, "model": "inkling-2-mini:26b", "effort": "high", "budget": 24576}}
	})
	v = frontNow(t, c, clk)
	if v.State != StateIdle || v.Backend != BackendPolyStrata || v.Model != "inkling-2-mini:26b" || v.Version != "PolyStrata 0.1.66" {
		t.Errorf("polystrata: %+v", v)
	}
	if v.GPU == nil || v.GPU.Name != "NVIDIA GeForce RTX 4070" || *v.GPU.MemTotal != 12282 {
		t.Errorf("gpu: %+v", v.GPU)
	}
	if v.Context == nil || *v.Context.Window != 65536 || *v.Context.Used != 14398 || *v.Context.Fill != 22 {
		t.Errorf("context: %+v", v.Context)
	}
	m := v.Models[0]
	if !m.Loaded || m.ID != "inkling-2-mini:26b" || m.File != "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf" || m.SizeBytes == nil || *m.SizeBytes != 4096 {
		t.Errorf("loaded model: %+v", m)
	}
	if v.Totals == nil || *v.Totals.Requests != 7 || *v.Totals.ReadTokens != 60000 || *v.Totals.DecodeSeconds != 150 ||
		v.Totals.Since.Sub(clk.Now().Add(-time.Hour)).Abs() > time.Millisecond {
		t.Errorf("totals: %+v", v.Totals)
	}
	if v.Last == nil || len(v.Recent) != 2 {
		t.Fatalf("records: %+v", v.Recent)
	}
	l := v.Last
	wantEnd := t0.Add(-time.Minute)
	if l.Source != SourceEngine || *l.Prompt != 14202 || *l.Cached != 8192 || *l.Output != 90 || *l.TTFT != 7.783 ||
		*l.Prefill != 772.4 || *l.Decode != 67 || *l.CacheHit != 57.7 || l.Finish != "stop" || l.Model != "inkling-2-mini:26b" {
		t.Errorf("last: %+v", l)
	}
	if d := l.End.Sub(wantEnd); d > time.Millisecond || d < -time.Millisecond {
		t.Errorf("end %v, want %v (on our clock)", l.End, wantEnd)
	}
	if d := l.End.Sub(l.Start); d != 9100*time.Millisecond {
		t.Errorf("took %v", d)
	}
	if v.Recent[1].Finish != "" || *v.Recent[1].Prefill != 2000 {
		t.Errorf("older record: %+v", v.Recent[1])
	}
	fr := frontRequests(swapAnswer{Requests: []frontReq{{Start: ptr(float64(clk.Now().Add(1500*time.Millisecond - 70*time.Second).UnixMilli())),
		Effort: ptr("high")}}}, skew(ptr(float64(clk.Now().Add(1500*time.Millisecond).UnixMilli())/1000), clk.Now()))
	if len(fr) != 1 || !fr[0].Start.Equal(clk.Now().Add(-70*time.Second)) || fr[0].Effort != "high" {
		t.Errorf("front records on our clock: %+v", fr)
	}

	f.set(func(f *fakeSwap) {
		f.poly.state, f.poly.promptTokens, f.poly.promptRead, f.poly.promptTotal, f.poly.reused, f.poly.generated = "generating", 30000, 6000, 6000, 24000, 40
	})
	if v = frontNow(t, c, clk); v.State != StateBusy || !v.Busy || *v.Context.Used != 30040 {
		t.Errorf("polystrata writing: %+v %+v", v, v.Context)
	}

	// llama-server behind the front: /props, /slots and Prometheus /metrics.
	f.set(func(f *fakeSwap) {
		f.state, f.prom, f.poly = frontLlama, llamaProm, polyLiveState{state: "idle"}
		f.slot["n_prompt_tokens"] = 20000
	})
	f.forget()
	v = frontNow(t, c, clk)
	if v.State != StateIdle || v.Backend != BackendLlama || v.Version != "b9982-abc" || v.Model != "qwen3.8:27b" {
		t.Errorf("llama: %+v", v)
	}
	if *v.Context.Window != 65536 || *v.Context.Used != 20000 {
		t.Errorf("llama context: %+v", v.Context)
	}
	if v.Totals == nil || *v.Totals.ReadTokens != 120000 || *v.Totals.OutputTokens != 9000 || *v.Totals.PromptSeconds != 60 || v.Totals.Requests != nil {
		t.Errorf("llama totals: %+v", v.Totals)
	}
	if got := f.seen(); !slices.Equal(got, []string{"/swap", "/stats", "/health", "/props", "/slots", "/metrics"}) {
		t.Errorf("llama: asked %v", got)
	}

	// The MLX server: /slots only, and no /props after the first look.
	f.set(func(f *fakeSwap) {
		f.state = frontMLX
		f.slot = map[string]any{"id": 0, "id_task": 3, "is_processing": true, "n_prompt_tokens_processed": 500,
			"n_prompt_tokens_cache": 30000, "next_token": []any{map[string]any{"n_decoded": 12}}}
	})
	v = frontNow(t, c, clk)
	f.forget()
	v = frontNow(t, c, clk)
	if v.Backend != BackendMLX || v.State != StateBusy || v.Context == nil || *v.Context.Used != 30512 || v.Context.Window != nil {
		t.Errorf("mlx: %+v %+v", v, v.Context)
	}
	if got := f.seen(); !slices.Equal(got, []string{"/swap", "/stats", "/health", "/slots"}) {
		t.Errorf("mlx: asked %v", got)
	}
	if loads, nonGET, queries := f.violations(); len(loads)+len(nonGET)+len(queries) > 0 {
		t.Errorf("loads %v, non-GET %v, queries %v", loads, nonGET, queries)
	}
}

func TestOllama(t *testing.T) {
	clk := newClock()
	f := newFakeOllama(t)
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "ollama", Kind: KindOllama, URL: f.srv.URL}}, nil)
	v := engineNamed(t, ptr(c.Once(context.Background())), "ollama")
	if v.State != StateUnloaded || v.Version != "0.40.19" || len(v.Models) != 2 || v.Context != nil || v.Model != "" {
		t.Errorf("nothing loaded: %+v", v)
	}
	f.mu.Lock()
	f.loaded = true
	f.mu.Unlock()
	clk.add(5 * time.Second)
	c.refresh(context.Background(), c.engines[0], nil)
	v = engineNamed(t, c.Snapshot(), "ollama")
	m := v.Models[0]
	if v.State != StateIdle || v.Model != "qwen3:8b" || *v.Context.Window != 16384 || !m.Loaded || *m.VRAMBytes != 6654289920 || *m.SizeBytes != 5225388164 ||
		m.Quant != "Q4_K_M" || m.Params != "8.2B" || m.ExpiresAt == nil || v.Models[1].Loaded || *v.Models[1].SizeBytes != 3338801804 {
		t.Errorf("loaded: %+v", v)
	}
	if bad := f.violations(); len(bad) > 0 {
		t.Errorf("asked %v", bad)
	}
	f.mu.Lock()
	paths := slices.Clone(f.paths)
	f.mu.Unlock()
	if n := strings.Count(strings.Join(paths, " "), "/api/tags"); n != 1 {
		t.Errorf("/api/tags read %d times in 5 s", n)
	}
}

// TestOllamaAnswered: Ollama says nothing while it works, but each call it
// finishes moves the model's expiry later. A later expiry than the last read's
// is a call answered, and so is a model loaded since the last read: onLive
// hears it after the view is stored, and Ollama is read at the busy pace for
// 30 s. The first read, an expiry that stays and an unload aren't calls.
func TestOllamaAnswered(t *testing.T) {
	clk := newClock()
	f := newFakeOllama(t)
	f.loaded = true
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "ollama", Kind: KindOllama, URL: f.srv.URL}}, nil)
	var heard []LiveUpdate
	onLive := func(u LiveUpdate) { heard = append(heard, u) }
	e := c.engines[0]
	ctx := context.Background()
	c.Once(ctx) // the first read: a sighting, not a call
	clk.add(5 * time.Second)
	if next := c.refresh(ctx, e, onLive); len(heard) != 0 || next != c.idle {
		t.Fatalf("the same expiry: heard %+v, next %v", heard, next)
	}
	f.mu.Lock()
	f.expires = "2026-11-30T12:05:07.500000-06:00"
	f.mu.Unlock()
	clk.add(5 * time.Second)
	next := c.refresh(ctx, e, onLive)
	if len(heard) != 1 || !heard[0].Answered || heard[0].Engine != "ollama" || heard[0].Ended != nil || next != c.poll {
		t.Fatalf("a later expiry: heard %+v, next %v", heard, next)
	}
	if v := engineNamed(t, c.Snapshot(), "ollama"); v.Models[0].ExpiresAt == nil || v.Models[0].ExpiresAt.Second() != 7 {
		t.Errorf("the view heard about wasn't stored first: %+v", v.Models[0])
	}
	clk.add(31 * time.Second)
	if next := c.refresh(ctx, e, onLive); len(heard) != 1 || next != c.idle {
		t.Errorf("30 s on with no call: heard %d, next %v", len(heard), next)
	}
	f.mu.Lock()
	f.loaded = false
	f.mu.Unlock()
	clk.add(5 * time.Second)
	if c.refresh(ctx, e, onLive); len(heard) != 1 {
		t.Errorf("an unload: heard %+v", heard[1:])
	}
	f.mu.Lock()
	f.loaded = true
	f.mu.Unlock()
	clk.add(5 * time.Second)
	if next := c.refresh(ctx, e, onLive); len(heard) != 2 || !heard[1].Answered || next != c.poll {
		t.Errorf("loaded again, for a call: heard %+v, next %v", heard, next)
	}
	if bad := f.violations(); len(bad) > 0 {
		t.Errorf("asked %v", bad)
	}
}

// TestOllamaNamelessModel: an /api/ps entry without a name is skipped, and
// neither crashes the collector nor makes a model on disk the loaded one.
func TestOllamaNamelessModel(t *testing.T) {
	for _, noTags := range []bool{true, false} {
		clk := newClock()
		f := newFakeOllama(t)
		f.nameless, f.noTags = true, noTags
		c, _ := testCollector(t, clk, []EngineConfig{{Name: "ollama", Kind: KindOllama, URL: f.srv.URL}}, nil)
		v := engineNamed(t, ptr(c.Once(context.Background())), "ollama")
		if v.State != StateUnloaded || v.Model != "" || v.Context != nil || slices.ContainsFunc(v.Models, func(m Model) bool { return m.Loaded }) {
			t.Errorf("no tags %v: %+v", noTags, v)
		}
	}
}

func TestLlamaServer(t *testing.T) {
	clk := newClock()
	modelPath := filepath.Join(t.TempDir(), "gemma-4-26B-00001-of-00002.gguf")
	os.WriteFile(modelPath, make([]byte, 100), 0o600)
	os.WriteFile(strings.Replace(modelPath, "00001-of", "00002-of", 1), make([]byte, 50), 0o600)
	var busy atomic.Bool
	rec := &recorder{h: func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			fmt.Fprint(w, `{"object":"list","data":[{"id":"gemma-4","object":"model","owned_by":"llamacpp","meta":{"n_ctx_train":131072}}]}`)
		case "/health":
			fmt.Fprint(w, `{"status":"ok"}`)
		case "/props":
			json.NewEncoder(w).Encode(map[string]any{"default_generation_settings": map[string]any{"n_ctx": 32768}, "model_path": modelPath, "build_info": "b9982"})
		case "/slots":
			fmt.Fprintf(w, `[{"id":0,"id_task":4,"n_ctx":32768,"is_processing":false,"n_prompt_tokens":100},
				{"id":1,"id_task":9,"n_ctx":32768,"is_processing":%v,"n_prompt_tokens":8192,"n_prompt_tokens_processed":2048,"n_prompt_tokens_cache":6144,"next_token":{"n_decoded":0}}]`, busy.Load())
		case "/metrics":
			w.WriteHeader(501)
		}
	}}
	srv := httptest.NewServer(rec)
	defer srv.Close()
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "gemma", Kind: KindLlama, URL: srv.URL}}, nil)
	v := engineNamed(t, ptr(c.Once(context.Background())), "gemma")
	if v.State != StateIdle || v.Model != "gemma-4" || v.Version != "b9982" || *v.Context.Window != 32768 || *v.Context.Used != 100 ||
		v.Totals != nil || *v.Models[0].SizeBytes != 150 {
		t.Errorf("idle: %+v", v)
	}
	busy.Store(true)
	c.refresh(context.Background(), c.engines[0], nil)
	if v = engineNamed(t, c.Snapshot(), "gemma"); v.State != StateBusy || *v.Context.Used != 8192 {
		t.Errorf("busy: %+v", v)
	}
	for _, r := range rec.got() {
		if !strings.HasPrefix(r, "GET ") || strings.Contains(r, "?") {
			t.Errorf("sent %s", r)
		}
	}
}

func TestParseProm(t *testing.T) {
	m := parseProm([]byte(llamaProm + "x{a=\"1\"} 2\nx{a=\"2\",b=\"}\"} 3 1700000000\nbroken\ny NaN\nz +Inf\nx{a=\"3\"} -Inf\n"))
	if m[promPromptTokens] != 120000 || m[promOutputSeconds] != 180 || m["x"] != 5 || len(m) != 9 {
		t.Errorf("%v", m) // NaN and infinities can't be sent as JSON: they're left out
	}
}

func TestSlots(t *testing.T) {
	slots, ok := parseSlots([]byte(`[{"id":0,"id_task":2,"is_processing":false},
		{"id":1,"id_task":7,"is_processing":true,"n_prompt_tokens_processed":300,"n_prompt_tokens_cache":9000,"next_token":[{"n_decoded":4}]},
		{"id":2,"id_task":9,"is_processing":true,"next_token":{"n_decoded":1}}]`))
	if !ok {
		t.Fatal("not read")
	}
	if s := pickSlot(slots, nil); *s.task() != 9 || s.decoded() != 1 {
		t.Errorf("newest busy: %+v", s)
	}
	if s := pickSlot(slots, ptr(7)); *s.task() != 7 || s.decoded() != 4 || *s.used() != 9304 {
		t.Errorf("tracked: %+v", s)
	}
	if s := pickSlot(slots[:1], ptr(7)); *s.task() != 2 {
		t.Errorf("idle: %+v", s)
	}
	if pickSlot(nil, nil) != nil {
		t.Error("no slots")
	}
	if _, ok := parseSlots([]byte(`{"status":"idle"}`)); ok {
		t.Error("an error object taken for slots")
	}
}

// holdsText fails when anything reachable from v (strings and bytes, raw
// JSON among them, in exported fields or not) carries text.
func holdsText(t *testing.T, what string, v any, text string) {
	t.Helper()
	var walk func(r reflect.Value, at string)
	walk = func(r reflect.Value, at string) {
		switch r.Kind() {
		case reflect.Pointer, reflect.Interface:
			if !r.IsNil() {
				walk(r.Elem(), at)
			}
		case reflect.Struct:
			for i := 0; i < r.NumField(); i++ {
				walk(r.Field(i), at+"."+r.Type().Field(i).Name)
			}
		case reflect.Slice, reflect.Array:
			if r.Type().Elem().Kind() == reflect.Uint8 {
				if r.Kind() == reflect.Slice && strings.Contains(string(r.Bytes()), text) {
					t.Errorf("%s keeps text at %s", what, at)
				}
				return
			}
			for i := 0; i < r.Len(); i++ {
				walk(r.Index(i), fmt.Sprintf("%s[%d]", at, i))
			}
		case reflect.Map:
			for _, k := range r.MapKeys() {
				walk(k, at+"{key}")
				walk(r.MapIndex(k), at+"{value}")
			}
		case reflect.String:
			if strings.Contains(r.String(), text) {
				t.Errorf("%s keeps text at %s", what, at)
			}
		}
	}
	walk(reflect.ValueOf(v), "")
}

// llama.cpp's next_token carries the stopping word: only the count is kept.
// A router call's error is published (one line of 120 at most, calls.go), and
// a field that isn't the string expected keeps nothing, but still says there
// was one.
func TestRepliesTextIsNotKept(t *testing.T) {
	const sentinel = "SENTINEL-reply-text"
	slots, ok := parseSlots([]byte(`[{"id":0,"id_task":3,"is_processing":true,"next_token":[{"has_next_token":true,"n_remain":-1,"n_decoded":7,"stopping_word":"` + sentinel + `"}]},
		{"id":1,"id_task":4,"is_processing":false,"next_token":{"n_decoded":2,"stopping_word":"` + sentinel + `"}}]`))
	if !ok || slots[0].decoded() != 7 || slots[1].decoded() != 2 {
		t.Fatalf("%v %+v", ok, slots)
	}
	holdsText(t, "a slot", slots, sentinel)
	var a routerAnswer
	if err := json.Unmarshal([]byte(`{"now":1,"hosts":[],"live":[],"recent":[{"id":1,"start":1,"end":2,"host":"mac","status":200,
		"error":{"text":"`+sentinel+`"},"fallback":{"from":"`+sentinel+`"},"out":"`+sentinel+`"},
		{"id":2,"start":1,"end":2,"host":"mac","status":200,"error":null,"fallback":null,"out":{"text":12,"thinking":3}}]}`), &a); err != nil {
		t.Fatal(err)
	}
	if !a.Recent[0].failed() || a.Recent[1].failed() || !a.Recent[0].Fallback.set || a.Recent[1].Fallback.set {
		t.Errorf("failed: %+v", a.Recent)
	}
	holdsText(t, "a router call", a, sentinel)
	r := &routed{}
	if c, _ := r.call(a.Recent[1]); c.Out == nil || c.Out.Text != 12 || c.Out.Thinking != 3 || c.Error != "" || c.Fallback != "" {
		t.Errorf("counts: %+v %+v", c, c.Out)
	}
	if c, _ := r.call(a.Recent[0]); c.Out != nil || c.Error != "" || c.Fallback != "" {
		t.Errorf("fields not the shape expected: %+v", c)
	}
}

// A split GGUF's parts are found however its folder or name is spelled, and
// the sizes kept stay few.
func TestModelFileSizes(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "models [new]")
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	write := func(name string, n int) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, make([]byte, n), 0o600); err != nil {
			t.Fatal(err)
		}
		return p
	}
	first := write("gemma[4]-00001-of-00002.gguf", 100)
	write("gemma[4]-00002-of-00002.gguf", 50)
	if n := fileSize(first); n == nil || *n != 150 {
		t.Errorf("split: %v", n)
	}
	c := New(Config{Logf: func(string, ...any) {}})
	e := &engine{cfg: EngineConfig{URL: "http://127.0.0.1:8080"}}
	for i := range 200 {
		c.modelFile(e, filepath.Join(dir, fmt.Sprintf("m%d.gguf", i)))
	}
	if len(e.sizes) > 64 {
		t.Errorf("%d sizes kept", len(e.sizes))
	}
	if name, size := c.modelFile(e, first); name != "gemma[4]-00001-of-00002.gguf" || size == nil || *size != 150 {
		t.Errorf("%q %v", name, size)
	}
}

// LocalAI's front records each request's timings: a record with prompt_ms and
// decode_ms is timed, and its speeds count; one cut off (complete false) is
// kept and never counted; one without timings (mlx-lm's) is kept with its
// counts. Behind the MLX server, which times nothing, there's no lifetime
// mean: the front's timed totals are other models' (lifetime).
func TestFrontRecordsWithTimings(t *testing.T) {
	clk := newClock()
	f := newFakeSwap(t, clk)
	f.set(func(f *fakeSwap) { f.state = frontMLX })
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}}, nil)
	c.Once(context.Background())
	var start float64
	f.set(func(f *fakeSwap) {
		start = f.now()
		f.requests = []map[string]any{
			// still running: no record yet
			{"start": start - 2_000, "model": "qwen3.6:35b-mac", "effort": "low", "budget": 4096, "path": "/v1/chat/completions", "status": 200,
				"first_ms": 600, "end": nil, "prompt": nil, "cached": nil, "output": nil, "prompt_ms": nil, "decode_ms": nil,
				"prompt_tps": nil, "decode_tps": nil, "finish": nil, "complete": nil},
			{"start": start - 30_000, "model": "qwen3.6:35b-mac", "effort": nil, "budget": nil, "path": "/v1/chat/completions", "status": 200,
				"first_ms": 900, "end": start - 29_000, "prompt": 500, "cached": 0, "output": 5, "prompt_ms": 100, "decode_ms": 100,
				"prompt_tps": 5000, "decode_tps": 50, "finish": nil, "complete": false},
			{"start": start - 60_000, "model": "qwen3.6:35b-mac", "effort": "high", "budget": 8192, "path": "/v1/chat/completions", "status": 200,
				"first_ms": 1800, "end": start - 51_000, "prompt": 12000, "cached": 8000, "output": 300, "prompt_ms": 1600, "decode_ms": 6000,
				"prompt_tps": nil, "decode_tps": nil, "finish": "stop", "complete": true},
			{"start": start - 120_000, "model": "qwen3.6:35b-mac", "effort": nil, "budget": nil, "path": "/v1/messages", "status": 200,
				"first_ms": 700, "end": start - 115_000, "prompt": 3000, "cached": 0, "output": 100, "prompt_ms": nil, "decode_ms": nil,
				"prompt_tps": nil, "decode_tps": nil, "finish": "end_turn", "complete": true},
		}
		f.totals = map[string]any{"since": start - 3_600_000, "requests": 3, "prompt": 15500, "cached": 8000, "output": 405,
			"prompt_ms": 1700, "decode_ms": 6100,
			"timed": map[string]any{"requests": 2, "prompt": 12500, "cached": 8000, "output": 305, "prompt_ms": 1700, "decode_ms": 6100}}
	})
	v := frontNow(t, c, clk)
	if v.Last == nil || v.Last.Source != SourceFront || len(v.Recent) != 3 {
		t.Fatalf("records: %+v", v.Recent)
	}
	cut, done, counts := v.Recent[0], v.Recent[1], v.Recent[2]
	if out, _ := json.Marshal(cut); !strings.Contains(string(out), `"incomplete":true`) || cut.Prefill != nil || cut.Decode != nil || !is(cut.Output, 5) {
		t.Errorf("cut off: %s", out)
	}
	if *done.Prefill != 2500 || *done.Decode != 50 || *done.TTFT != 1.8 || *done.CacheHit != 66.7 || done.Finish != "stop" ||
		done.Effort != "high" || !is(done.Budget, 8192) || !is(done.Prompt, 12000) || !done.End.Equal(time.UnixMilli(int64(start-51_000))) {
		t.Errorf("timed: %+v", done)
	}
	if counts.Prefill != nil || counts.Decode != nil || !is(counts.Output, 100) || *counts.TTFT != 0.7 || counts.Finish != "end_turn" {
		t.Errorf("counts only: %+v", counts)
	}
	r := v.Rates
	if r == nil || *r.Prefill.Mean10m != 2500 || *r.Decode.Mean10m != 50 || r.Prefill.Mean != nil || r.Decode.Mean != nil {
		t.Errorf("rates: %+v", r)
	}
	if v.Totals == nil || *v.Totals.Requests != 3 || *v.Totals.PromptTokens != 15500 || *v.Totals.OutputTokens != 405 {
		t.Errorf("totals: %+v", v.Totals)
	}
}

// A record is counted once in the 10-minute means, however long each read
// takes: the server's clock read against ours moves with that.
func TestRecordsCountOnceWhateverTheReadsTake(t *testing.T) {
	clk := newClock()
	f := newFakeSwap(t, clk)
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}}, nil)
	f.set(func(f *fakeSwap) {
		f.state, f.skew = frontPoly, 1500*time.Millisecond
		f.poly.records = []map[string]any{{"time": float64(clk.Now().Add(f.skew).Add(-time.Minute).UnixNano()) / 1e9, "duration_s": 9.1,
			"prompt_tokens": 14202, "reused": 8192, "prompt_read": 6010, "output_tokens": 90, "prompt_ms": 7780.9, "decode_ms": 1343.2}}
		start := f.now() - 70_000
		f.requests = []map[string]any{{"start": start, "model": "inkling-2-mini:26b", "first_ms": 1000, "end": start + 9000, "prompt": 14202,
			"cached": 8192, "output": 90, "prompt_ms": 7780.9, "decode_ms": 1343.2, "complete": true}}
	})
	c.Once(context.Background())
	for i := range 12 {
		f.set(func(f *fakeSwap) { f.jitter = time.Duration(i%5-2) * 170 * time.Millisecond })
		frontNow(t, c, clk)
	}
	per := map[string]int{}
	for _, w := range c.engines[0].book.ring {
		per[w.source]++
	}
	if per[SourceEngine] != 1 || per[SourceFront] != 1 {
		t.Errorf("ring entries by source: %v", per)
	}
}

func llamaBusy(task, read, decoded int) map[string]any {
	return map[string]any{"id_task": task, "is_processing": true, "n_prompt_tokens_processed": read, "n_prompt_tokens_cache": 0,
		"next_token": []any{map[string]any{"n_decoded": decoded}}}
}

// A request in flight when /slots stops answering ends, as cut off, after 5
// failed reads, or at once when the front says nothing runs; the engine goes
// back to the idle pace.
func TestBusyEndsWhenReadsFail(t *testing.T) {
	clk := newClock()
	ctx := context.Background()
	f := newFakeSwap(t, clk)
	f.set(func(f *fakeSwap) { f.state, f.prom = frontLlama, llamaProm })
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}}, nil)
	e := c.engines[0]
	c.pass(ctx, nil)
	f.set(func(f *fakeSwap) { f.slot, f.active = llamaBusy(1, 4096, 10), 1 })
	clk.add(time.Second)
	c.refresh(ctx, e, nil)
	if v := engineNamed(t, c.Snapshot(), "front"); !v.Busy || v.Live.Current == nil {
		t.Fatalf("busy: %+v", v)
	}
	f.set(func(f *fakeSwap) { f.fail = map[string]int{"/slots": 500} })
	var next time.Duration
	for range 5 {
		clk.add(time.Second)
		next = c.refresh(ctx, e, nil)
	}
	v := engineNamed(t, c.Snapshot(), "front")
	if e.samp.busy() || v.Busy || v.Live.Current != nil || next != idleEvery {
		t.Errorf("after 5 failed reads: busy %v %v, next in %v, %+v", e.samp.busy(), v.Busy, next, v.Live)
	}
	if out, _ := json.Marshal(v.Last); v.Last == nil || !strings.Contains(string(out), `"incomplete":true`) || v.Last.Decode != nil {
		t.Errorf("last: %s", out)
	}

	f.set(func(f *fakeSwap) { f.fail, f.slot = nil, llamaBusy(2, 2048, 0) })
	clk.add(time.Second)
	c.refresh(ctx, e, nil)
	if !e.samp.busy() {
		t.Fatal("the next request wasn't seen")
	}
	f.set(func(f *fakeSwap) { f.fail, f.active = map[string]int{"/slots": 500}, 0 })
	clk.add(idleEvery)
	c.refresh(ctx, e, nil)
	if e.samp.busy() {
		t.Error("still busy when the front says nothing runs")
	}
}

// A sample is stamped when its answer arrived, not when the read began.
func TestSamplesAreStampedWhenTheyArrive(t *testing.T) {
	clk := newClock()
	ctx := context.Background()
	f := newFakeSwap(t, clk)
	f.set(func(f *fakeSwap) { f.state, f.prom = frontLlama, llamaProm })
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}}, nil)
	e := c.engines[0]
	c.pass(ctx, nil)
	f.set(func(f *fakeSwap) {
		f.slot, f.latency = llamaBusy(1, 4096, 0), map[string]time.Duration{"/slots": 700 * time.Millisecond}
	})
	clk.add(time.Second)
	began := clk.Now()
	c.refresh(ctx, e, nil)
	v := engineNamed(t, c.Snapshot(), "front")
	want := began.Add(700 * time.Millisecond)
	if h := v.History[len(v.History)-1]; !h.T.Equal(want) || !v.Live.Current.Start.Equal(want) {
		t.Errorf("sample at %v, request from %v, want %v", h.T, v.Live.Current.Start, want)
	}
}

// A llama-server behind a front whose /props failed once is found again.
func TestFrontFindsLlamaServerAfterAFailedProps(t *testing.T) {
	clk := newClock()
	f := newFakeSwap(t, clk)
	f.set(func(f *fakeSwap) { f.state, f.prom, f.fail = frontLlama, llamaProm, map[string]int{"/props": 500} })
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}}, nil)
	c.Once(context.Background())
	f.set(func(f *fakeSwap) { f.fail = nil })
	clk.add(61 * time.Second)
	c.refresh(context.Background(), c.engines[0], nil)
	if v := engineNamed(t, c.Snapshot(), "front"); v.Backend != BackendLlama || v.Context == nil || *v.Context.Window != 65536 || v.Totals == nil {
		t.Errorf("%+v", v)
	}
}

// Another model loaded behind a front starts its 10-minute means again: the
// last model's requests don't count for it.
func TestModelChangeStartsTheMeansAgain(t *testing.T) {
	clk := newClock()
	f := newFakeSwap(t, clk)
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}}, nil)
	f.set(func(f *fakeSwap) {
		f.state = frontPoly
		f.poly.records = []map[string]any{{"time": float64(clk.Now().Add(-time.Minute).UnixNano()) / 1e9, "duration_s": 9.1,
			"prompt_tokens": 14202, "reused": 8192, "prompt_read": 6010, "output_tokens": 90, "prompt_ms": 7780.9, "decode_ms": 1343.2}}
		start := f.now() - 70_000
		f.requests = []map[string]any{{"start": start, "model": "inkling-2-mini:26b", "first_ms": 1000, "end": start + 9000, "prompt": 14202,
			"cached": 8192, "output": 90, "prompt_ms": 7780.9, "decode_ms": 1343.2, "complete": true}}
	})
	c.Once(context.Background())
	if v := frontNow(t, c, clk); v.Rates == nil || v.Rates.Prefill.Mean10m == nil || v.Rates.Decode.Mean10m == nil {
		t.Fatalf("inkling's means: %+v", v.Rates)
	}
	f.set(func(f *fakeSwap) { f.state, f.prom = frontLlama, llamaProm })
	frontNow(t, c, clk)
	if v := frontNow(t, c, clk); v.Model != "qwen3.8:27b" || (v.Rates != nil && (v.Rates.Prefill.Mean10m != nil || v.Rates.Decode.Mean10m != nil)) {
		t.Errorf("after the swap: %s %+v", v.Model, v.Rates)
	}
}

// Behind a front, the lifetime means are the server's own: PolyStrata's JSON
// totals or llama-server's counters, which start again with each model. A
// read of them that fails keeps the last one's, and never turns to the
// front's. The front's totals span its models: their request and token counts
// stay the counting sensors', and their timed requests give the means only
// behind a llama-server that answers /metrics 404 or 501 (no --metrics), and
// only once there are some. The MLX server times nothing, so the front's
// timed requests are always other models': there's no lifetime mean for it.
func TestFrontLifetimeMeansAreTheServers(t *testing.T) {
	clk := newClock()
	f := newFakeSwap(t, clk)
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}}, nil)
	c.Once(context.Background())
	totals := func(n int) map[string]any {
		timed := map[string]any{"requests": 0, "prompt": 0, "cached": 0, "output": 0, "prompt_ms": 0, "decode_ms": 0}
		if n > 0 { // 4500 read in 1.7 s, 305 written in 6.1 s: 2647.1 and 50 tok/s
			timed = map[string]any{"requests": n, "prompt": 12500, "cached": 8000, "output": 305, "prompt_ms": 1700, "decode_ms": 6100}
		}
		return map[string]any{"since": f.now() - 3_600_000, "requests": 7, "prompt": 40000, "cached": 8000, "output": 900,
			"prompt_ms": 1700, "decode_ms": 6100, "timed": timed}
	}
	metrics := func(status int) map[string]int { return map[string]int{"/metrics": status} }
	// In order: each case is one read after the one before.
	for _, tc := range []struct {
		name, state     string
		timed           int
		fail            map[string]int
		prefill, decode float64 // 0: none
	}{
		{"PolyStrata", frontPoly, 2, nil, 750, 60},                      // 60000 read in 80 s, 9000 written in 150 s
		{"PolyStrata, its replies untimed", frontPoly, 0, nil, 750, 60}, // no llama.cpp timings in its replies
		{"PolyStrata, one read of its /metrics failed", frontPoly, 2, metrics(500), 750, 60},
		{"llama-server", frontLlama, 2, nil, 2000, 50}, // 120000 in 60 s, 9000 in 180 s
		{"llama-server, one read of its /metrics failed", frontLlama, 2, metrics(500), 2000, 50},
		{"nothing loaded", frontLazy, 2, nil, 0, 0},
		{"llama-server, its /metrics failing from the first read", frontLlama, 2, metrics(500), 0, 0},
		{"llama-server without --metrics", frontLlama, 2, metrics(501), 2647.1, 50},
		{"llama-server without --metrics, nothing timed", frontLlama, 0, metrics(501), 0, 0},
		{"the MLX server", frontMLX, 2, nil, 0, 0}, // the front's timed requests are other models'
		{"the MLX server, nothing timed", frontMLX, 0, nil, 0, 0},
		{"nothing loaded again", frontLazy, 2, nil, 0, 0},
		{"llama-server without /metrics at all", frontLlama, 2, metrics(404), 2647.1, 50},
	} {
		f.set(func(f *fakeSwap) { f.state, f.prom, f.totals, f.fail = tc.state, llamaProm, totals(tc.timed), tc.fail })
		v := frontNow(t, c, clk)
		var prefill, decode float64
		if v.Rates != nil && v.Rates.Prefill.Mean != nil {
			prefill = *v.Rates.Prefill.Mean
		}
		if v.Rates != nil && v.Rates.Decode.Mean != nil {
			decode = *v.Rates.Decode.Mean
		}
		if prefill != tc.prefill || decode != tc.decode {
			t.Errorf("%s: means %v and %v, want %v and %v", tc.name, prefill, decode, tc.prefill, tc.decode)
		}
		if v.Totals == nil || deref64(v.Totals.Requests) != 7 || deref64(v.Totals.PromptTokens) != 40000 || deref64(v.Totals.OutputTokens) != 900 {
			t.Errorf("%s: the front's counts: %+v", tc.name, v.Totals)
		}
	}
}

// The first model Familiar sees could have been loaded at any time: what
// the front's records say another model did in the 10 minutes before never
// counts in its means, whether it was loaded when Familiar first looked or
// loaded after.
func TestTheFirstModelSeenCountsOnlyItsOwnRecords(t *testing.T) {
	rec := func(f *fakeSwap, model string, ago time.Duration, promptMs, decodeMs float64) map[string]any {
		start := f.now() - float64(ago.Milliseconds())
		return map[string]any{"start": start, "model": model, "first_ms": promptMs, "end": start + promptMs + decodeMs, "prompt": 8000,
			"cached": 0, "output": 100, "prompt_ms": promptMs, "decode_ms": decodeMs, "complete": true}
	}
	for _, first := range []string{frontLlama, frontLazy} {
		clk := newClock()
		f := newFakeSwap(t, clk)
		f.set(func(f *fakeSwap) {
			f.state, f.prom = first, llamaProm
			// inkling's: 8000 tok/s reading, 100 writing; qwen's: 2000 and 50.
			f.requests = []map[string]any{rec(f, "qwen3.8:27b", time.Minute, 4000, 2000), rec(f, "inkling-2-mini:26b", 2*time.Minute, 1000, 1000)}
		})
		c, _ := testCollector(t, clk, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}}, nil)
		c.Once(context.Background())
		f.set(func(f *fakeSwap) { f.state = frontLlama })
		v := frontNow(t, c, clk)
		if v.Model != "qwen3.8:27b" || v.Rates == nil || v.Rates.Prefill.Mean10m == nil || v.Rates.Decode.Mean10m == nil ||
			*v.Rates.Prefill.Mean10m != 2000 || *v.Rates.Decode.Mean10m != 50 {
			t.Errorf("first seen %s, then %s: %+v", first, v.Model, v.Rates)
		}
	}
}

// A front's first_ms is when the reply's first bytes came. A server that
// sends an empty first delta sends it before reading the prompt: below
// prompt_ms it's no first token.
func TestFrontFirstByteBeforeThePromptIsNoFirstToken(t *testing.T) {
	var sw swapAnswer
	if err := json.Unmarshal([]byte(`{"now": 1796050000000, "requests": [
		{"start": 1796049990000, "model": "m", "status": 200, "first_ms": 3, "end": 1796049995000, "prompt": 9000, "cached": 0,
		 "output": 50, "prompt_ms": 1600, "decode_ms": 3000, "complete": true},
		{"start": 1796049980000, "model": "m", "status": 200, "first_ms": 1800, "end": 1796049985000, "prompt": 9000, "cached": 0,
		 "output": 50, "prompt_ms": 1600, "decode_ms": 3000, "complete": true},
		{"start": 1796049970000, "model": "m", "status": 200, "first_ms": 3, "end": 1796049975000, "prompt": 9000, "output": 50,
		 "complete": true}]}`), &sw); err != nil {
		t.Fatal(err)
	}
	qs := frontRequests(sw, 0)
	if len(qs) != 3 || qs[0].TTFT != nil || qs[1].TTFT == nil || *qs[1].TTFT != 1.8 {
		t.Fatalf("%+v", qs)
	}
	if qs[2].TTFT == nil || *qs[2].TTFT != 0.003 { // without prompt_ms there's nothing to tell it by
		t.Errorf("untimed: %+v", qs[2])
	}
}

// The front's record of a request the sampler followed keeps its own first
// token time, and takes the sampler's only where it has none (its first_ms
// missing, or dropped for coming before the prompt was read), on the read
// that ends it and every read after. A request the sampler first saw already
// writing wrote its first token some time in the poll before: that's no time
// to first token, and it stays unknown.
func TestFrontRecordTakesTheSampledFirstToken(t *testing.T) {
	reading, writing := llamaBusy(1, 8000, 0), llamaBusy(1, 8000, 20)
	idle := map[string]any{"id_task": 2, "is_processing": false, "n_prompt_tokens_processed": 0, "n_prompt_tokens_cache": 0,
		"next_token": []any{map[string]any{"n_decoded": 0}}}
	for _, tc := range []struct {
		name    string
		slots   []map[string]any // read a second apart, after an idle read
		firstMs any              // the front's first_ms
		want    float64          // 0: unknown
	}{
		{"its own first token", []map[string]any{reading, writing, idle}, 1500, 1.5},
		{"its first bytes before the prompt was read", []map[string]any{reading, writing, idle}, 3, 1},
		{"no first_ms", []map[string]any{reading, writing, idle}, nil, 1},
		{"first seen already writing", []map[string]any{writing, idle}, 3, 0},
	} {
		clk := newClock()
		f := newFakeSwap(t, clk)
		f.set(func(f *fakeSwap) { f.state, f.prom = frontLlama, llamaProm })
		c, _ := testCollector(t, clk, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}}, nil)
		e := c.engines[0]
		c.pass(context.Background(), nil)
		// It arrived 300 ms before the sampler saw it start, a second after the idle read.
		start := float64(clk.Now().Add(700 * time.Millisecond).UnixMilli())
		for i, sl := range tc.slots {
			f.set(func(f *fakeSwap) {
				f.slot = sl
				if i == len(tc.slots)-1 {
					f.requests = []map[string]any{{"start": start, "model": "qwen3.8:27b", "status": 200, "first_ms": tc.firstMs, "end": f.now() + 900,
						"prompt": 8000, "cached": 0, "output": 60, "prompt_ms": 900, "decode_ms": 200, "complete": true}}
				}
			})
			clk.add(time.Second)
			c.refresh(context.Background(), e, nil)
		}
		for _, read := range []string{"the read that ended it", "the next read"} {
			v := engineNamed(t, c.Snapshot(), "front")
			if v.Last == nil || v.Last.Source != SourceFront || v.Rates == nil {
				t.Fatalf("%s, %s: last %+v", tc.name, read, v.Last)
			}
			var got, rate float64
			if v.Last.TTFT != nil {
				got = *v.Last.TTFT
			}
			if v.Rates.TTFT != nil {
				rate = *v.Rates.TTFT
			}
			if got != tc.want || rate != tc.want || (tc.want == 0 && (v.Last.TTFT != nil || v.Rates.TTFT != nil)) {
				t.Errorf("%s, %s: time to first token %v (rates %v; given: %v, %v), want %v", tc.name, read, got, rate,
					v.Last.TTFT != nil, v.Rates.TTFT != nil, tc.want)
			}
			frontNow(t, c, clk)
		}
	}
}

// A front that stops answering mid-request says so in its own name, and
// shows no request running.
func TestFrontDownMidRequest(t *testing.T) {
	clk := newClock()
	f := newFakeSwap(t, clk)
	f.set(func(f *fakeSwap) { f.state, f.prom = frontLlama, llamaProm })
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}}, nil)
	c.Once(context.Background())
	f.set(func(f *fakeSwap) { f.slot = llamaBusy(1, 4096, 10) })
	clk.add(time.Second)
	c.refresh(context.Background(), c.engines[0], nil)
	f.set(func(f *fakeSwap) { f.down = true })
	clk.add(time.Second)
	c.refresh(context.Background(), c.engines[0], nil)
	v := engineNamed(t, c.Snapshot(), "front")
	if v.State != StateOff || v.Live == nil || v.Live.Current != nil || strings.Contains(v.Live.Note, "llama-server") || !strings.Contains(v.Live.Note, "front") {
		t.Errorf("%+v %+v", v, v.Live)
	}
}
