package ai

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

// clock is a fake time that tests move by hand.
type clock struct {
	mu sync.Mutex
	t  time.Time
}

func newClock() *clock { return &clock{t: time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)} }

func (c *clock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.t
}

func (c *clock) add(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

// Front states, as swap.py can be in them.
const (
	frontLazy     = "lazy"     // the Mac's: nothing loaded, loads on the next model call
	frontEmpty    = "empty"    // not lazy, nothing loaded
	frontSwapping = "swapping" // a model loading
	frontPaused   = "paused"   // rgb's game mode
	frontPoly     = "poly"     // PolyStrata loaded
	frontLlama    = "llama"    // llama-server loaded
	frontMLX      = "mlx"      // the MLX server loaded
)

// fakeSwap answers like swap.py (LocalAI/swap/swap.py handle_any) and counts
// what would have loaded a model there: any GET of a path it doesn't handle
// itself goes to backend.acquire(None), which loads the default model, and
// any POST, PUT, DELETE or HEAD to a model path does too.
type fakeSwap struct {
	t   *testing.T
	srv *httptest.Server
	clk *clock

	mu       sync.Mutex
	state    string
	down     bool          // drop every connection, like a server that stopped
	skew     time.Duration // its clock ahead of ours
	gpu      bool
	active   int
	loads    []string // requests that would have loaded a model
	nonGET   []string
	queries  []string
	paths    []string
	poly     polyLiveState
	slot     map[string]any // the llama or MLX slot, in llama-server's shape
	prom     string
	model    string // the weights file /props names
	requests []map[string]any
}

type polyLiveState struct {
	state                                         string
	promptTokens, promptRead, promptTotal, reused int
	generated, finished                           int
	records                                       []map[string]any
}

func newFakeSwap(t *testing.T, clk *clock) *fakeSwap {
	f := &fakeSwap{t: t, clk: clk, state: frontLazy, poly: polyLiveState{state: "idle"}}
	f.model = filepath.Join(t.TempDir(), "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf")
	if err := os.WriteFile(f.model, make([]byte, 4096), 0o600); err != nil {
		t.Fatal(err)
	}
	f.slot = map[string]any{"id": 0, "id_task": 0, "n_ctx": 65536, "is_processing": false, "n_prompt_tokens": 0,
		"n_prompt_tokens_processed": 0, "n_prompt_tokens_cache": 0, "next_token": []any{map[string]any{"n_decoded": 0}}}
	f.srv = httptest.NewServer(f)
	t.Cleanup(f.srv.Close)
	return f
}

func (f *fakeSwap) set(fn func(f *fakeSwap)) {
	f.mu.Lock()
	defer f.mu.Unlock()
	fn(f)
}

func (f *fakeSwap) current() any {
	switch f.state {
	case frontPoly:
		return "inkling-2-mini:26b"
	case frontLlama:
		return "qwen3.8:27b"
	case frontMLX:
		return "qwen3.6:35b-mac"
	}
	return nil
}

func (f *fakeSwap) now() float64 { return float64(f.clk.Now().Add(f.skew).UnixMilli()) }

func reply(w http.ResponseWriter, status int, v any) {
	w.Header().Set("content-type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func (f *fakeSwap) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.down {
		if conn, _, err := w.(http.Hijacker).Hijack(); err == nil {
			conn.Close()
		}
		return
	}
	req := r.Method + " " + r.URL.RequestURI()
	f.paths = append(f.paths, r.URL.Path)
	if r.URL.RawQuery != "" || r.URL.ForceQuery {
		f.queries = append(f.queries, req)
	}
	if r.Method != http.MethodGet {
		f.nonGET = append(f.nonGET, req)
		f.loads = append(f.loads, req)
		reply(w, 503, map[string]any{"error": "fake: that would have loaded a model"})
		return
	}
	cur := f.current()
	swapping := f.state == frontSwapping
	paused := f.state == frontPaused
	models := []string{"inkling-2-mini:26b", "qwen3.6:35b", "qwen3.8:27b"}
	switch r.URL.Path {
	case "/swap":
		reply(w, 200, map[string]any{"current": cur, "swapping": swapping, "models": models, "default": "qwen3.6:35b",
			"paused": paused, "requests": f.requests, "now": f.now()})
		return
	case "/models":
		reply(w, 200, map[string]any{"data": []any{}})
		return
	case "/stats":
		var gpu any
		if f.gpu {
			gpu = map[string]any{"name": "NVIDIA GeForce RTX 4070", "util": 0, "memUsed": 11106, "memTotal": 12282, "power": 6.82, "temp": 39}
		}
		reply(w, 200, map[string]any{"gpu": gpu, "current": cur, "swapping": swapping, "active": f.active, "paused": paused})
		return
	case "/v1/models":
		var data []any
		for _, m := range models {
			data = append(data, map[string]any{"id": m, "object": "model", "owned_by": "rgb", "loaded": m == cur})
		}
		reply(w, 200, map[string]any{"object": "list", "data": data})
		return
	}
	if f.state == frontLazy {
		switch r.URL.Path {
		case "/health":
			reply(w, 200, map[string]any{"status": "ok", "loaded": nil})
			return
		case "/slots":
			reply(w, 200, []any{map[string]any{"id": 0, "id_task": 0, "is_processing": false, "n_prompt_tokens_processed": 0,
				"n_prompt_tokens_cache": 0, "next_token": []any{map[string]any{"n_decoded": 0}}}})
			return
		}
	}
	switch r.URL.Path {
	case "/health", "/metrics", "/slots", "/props":
		if cur == nil || swapping {
			status := "idle"
			if swapping {
				status = "loading"
			}
			reply(w, 503, map[string]any{"status": status, "swapping": swapping})
			return
		}
		f.backend(w, r.URL.Path)
		return
	}
	f.loads = append(f.loads, req) // backend.acquire(None)
	reply(w, 503, map[string]any{"error": "fake: that would have loaded a model"})
}

// backend answers a probe path as the loaded server would, through the front.
func (f *fakeSwap) backend(w http.ResponseWriter, path string) {
	switch f.state {
	case frontPoly:
		p := f.poly
		switch path {
		case "/health":
			reply(w, 200, map[string]any{"status": "ok", "max_context": 65536, "model": "inkling-2-mini-ud-q4_k_xl", "loaded": true, "service": "strata"})
		case "/slots":
			reply(w, 200, []any{map[string]any{"id": 0, "n_ctx": 65536, "is_processing": p.state != "idle", "n_prompt_tokens": 14398}})
		case "/props":
			reply(w, 200, map[string]any{"default_generation_settings": map[string]any{"n_ctx": 65536}, "total_slots": 1,
				"model_path": f.model, "build_info": "PolyStrata 0.1.66", "is_sleeping": false})
		case "/metrics":
			live := map[string]any{"state": p.state, "queued": 0}
			if p.state != "idle" {
				live["prompt_tokens"], live["prompt_read"], live["prompt_total"] = p.promptTokens, p.promptRead, p.promptTotal
				live["reused"], live["generated"] = p.reused, p.generated
			}
			reply(w, 200, map[string]any{
				"engine": map[string]any{"max_context": 65536, "context": 65536, "vram_free_mib": 900, "version": "0.1.66"},
				"live":   live, "requests": p.records, "requests_kept": len(p.records),
				"totals": map[string]any{"since": float64(f.clk.Now().Add(f.skew).UnixNano())/1e9 - 3600, "requests": p.finished,
					"prompt_tokens": 140000, "reused": 80000, "output_tokens": 9000, "prompt_ms": 80000, "decode_ms": 150000},
				"conversation_cache": map[string]any{"entries": 3, "tokens": 50000},
				"time":               float64(f.clk.Now().Add(f.skew).UnixNano()) / 1e9})
		}
	case frontLlama:
		switch path {
		case "/health":
			reply(w, 200, map[string]any{"status": "ok"})
		case "/slots":
			reply(w, 200, []any{f.slot})
		case "/props":
			reply(w, 200, map[string]any{"default_generation_settings": map[string]any{"n_ctx": 65536}, "total_slots": 1,
				"model_path": f.model, "build_info": "b9982-abc"})
		case "/metrics":
			w.Header().Set("content-type", "text/plain; version=0.0.4")
			fmt.Fprint(w, f.prom)
		}
	case frontMLX:
		switch path {
		case "/health":
			reply(w, 200, map[string]any{"status": "ok"})
		case "/slots":
			s := map[string]any{}
			for k, v := range f.slot {
				if k != "n_ctx" && k != "n_prompt_tokens" {
					s[k] = v
				}
			}
			reply(w, 200, []any{s})
		default:
			w.WriteHeader(404)
			fmt.Fprint(w, "Not Found")
		}
	}
}

func (f *fakeSwap) violations() (loads, nonGET, queries []string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.loads...), append([]string(nil), f.nonGET...), append([]string(nil), f.queries...)
}

func (f *fakeSwap) seen() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.paths...)
}

func (f *fakeSwap) forget() {
	f.mu.Lock()
	f.paths = nil
	f.mu.Unlock()
}

// fakeOllama answers Ollama's read-only paths. Anything else is counted.
type fakeOllama struct {
	srv *httptest.Server

	mu     sync.Mutex
	loaded bool
	bad    []string
	paths  []string
}

func newFakeOllama(t *testing.T) *fakeOllama {
	f := &fakeOllama{}
	f.srv = httptest.NewServer(f)
	t.Cleanup(f.srv.Close)
	return f
}

func (f *fakeOllama) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.paths = append(f.paths, r.URL.Path)
	if r.Method != http.MethodGet || r.URL.RawQuery != "" {
		f.bad = append(f.bad, r.Method+" "+r.URL.RequestURI())
		reply(w, 405, map[string]any{"error": "fake"})
		return
	}
	details := map[string]any{"family": "qwen3", "parameter_size": "8.2B", "quantization_level": "Q4_K_M"}
	switch r.URL.Path {
	case "/v1/models":
		reply(w, 200, map[string]any{"object": "list", "data": []any{
			map[string]any{"id": "qwen3:8b", "object": "model", "created": 1, "owned_by": "library"},
			map[string]any{"id": "gemma3:4b", "object": "model", "created": 1, "owned_by": "library"}}})
	case "/api/version":
		reply(w, 200, map[string]any{"version": "0.40.19"})
	case "/api/tags":
		reply(w, 200, map[string]any{"models": []any{
			map[string]any{"name": "gemma3:4b", "size": 3338801804, "details": map[string]any{"family": "gemma3", "parameter_size": "4.3B", "quantization_level": "Q4_K_M"}},
			map[string]any{"name": "qwen3:8b", "size": 5225388164, "details": details}}})
	case "/api/ps":
		models := []any{}
		if f.loaded {
			models = append(models, map[string]any{"name": "qwen3:8b", "model": "qwen3:8b", "size": 6654289920, "size_vram": 6654289920,
				"context_length": 16384, "expires_at": "2026-11-30T12:05:00.000000-06:00", "details": details})
		}
		reply(w, 200, map[string]any{"models": models})
	default:
		f.bad = append(f.bad, r.Method+" "+r.URL.RequestURI())
		reply(w, 404, map[string]any{"error": "fake"})
	}
}

func (f *fakeOllama) violations() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.bad...)
}

// testCollector reads the given engines and candidates on a fake clock, and
// keeps what it logs.
func testCollector(t *testing.T, clk *clock, engines []EngineConfig, cands []EngineConfig) (*Collector, *[]string) {
	var mu sync.Mutex
	logs := []string{}
	c := New(Config{Engines: engines, Logf: func(f string, a ...any) {
		mu.Lock()
		logs = append(logs, fmt.Sprintf(f, a...))
		mu.Unlock()
	}})
	c.now = clk.Now
	for _, ec := range cands {
		c.cands = append(c.cands, &candidate{cfg: ec})
	}
	return c, &logs
}

func engineNamed(t *testing.T, s *Snapshot, name string) Engine {
	t.Helper()
	if s == nil {
		t.Fatal("no snapshot")
	}
	for _, e := range s.Engines {
		if e.Name == name {
			return e
		}
	}
	t.Fatalf("no engine %s in %+v", name, s.Engines)
	return Engine{}
}
