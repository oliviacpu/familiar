package ai

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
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
	totals   map[string]any           // /swap's totals, as LocalAI's request timings add them up
	fail     map[string]int           // paths that answer with this status instead
	latency  map[string]time.Duration // how long each path takes to answer, on the fake clock
	jitter   time.Duration            // added to the times it reports, as a read's latency would be
	block    time.Duration            // how long a request it loads a model for takes, in real time, as acquire does while it loads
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

func (f *fakeSwap) now() float64 { return float64(f.clk.Now().Add(f.skew + f.jitter).UnixMilli()) }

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
	if d := f.latency[r.URL.Path]; d > 0 {
		f.clk.add(d)
	}
	if status := f.fail[r.URL.Path]; status != 0 {
		reply(w, status, map[string]any{"error": "fake"})
		return
	}
	cur := f.current()
	swapping := f.state == frontSwapping
	paused := f.state == frontPaused
	models := []string{"inkling-2-mini:26b", "qwen3.6:35b", "qwen3.8:27b"}
	switch r.URL.Path {
	case "/swap":
		answer := map[string]any{"current": cur, "swapping": swapping, "models": models, "default": "qwen3.6:35b",
			"paused": paused, "requests": f.requests, "now": f.now()}
		if f.totals != nil {
			answer["totals"] = f.totals
		}
		reply(w, 200, answer)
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
	if d := f.block; d > 0 {
		f.mu.Unlock()
		select {
		case <-time.After(d):
		case <-r.Context().Done(): // the client gave up; swap.py would load on regardless
		}
		f.mu.Lock()
	}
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
				"time": float64(f.clk.Now().Add(f.skew+f.jitter).UnixNano()) / 1e9})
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

	mu       sync.Mutex
	loaded   bool
	nameless bool   // /api/ps lists a model with no name
	noTags   bool   // /api/tags lists none
	expires  string // the loaded model's expires_at, when set
	bad      []string
	paths    []string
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
		if f.noTags {
			reply(w, 200, map[string]any{"models": []any{}})
			break
		}
		reply(w, 200, map[string]any{"models": []any{
			map[string]any{"name": "gemma3:4b", "size": 3338801804, "details": map[string]any{"family": "gemma3", "parameter_size": "4.3B", "quantization_level": "Q4_K_M"}},
			map[string]any{"name": "qwen3:8b", "size": 5225388164, "details": details}}})
	case "/api/ps":
		models := []any{}
		if f.nameless {
			models = append(models, map[string]any{"model": "qwen3:8b", "size": 6654289920, "context_length": 16384})
		}
		if f.loaded {
			expires := "2026-11-30T12:05:00.000000-06:00"
			if f.expires != "" {
				expires = f.expires
			}
			models = append(models, map[string]any{"name": "qwen3:8b", "model": "qwen3:8b", "size": 6654289920, "size_vram": 6654289920,
				"context_length": 16384, "expires_at": expires, "details": details})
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

// fakeHermes answers like Hermes's llama.cpp router: /health to anyone,
// /models and /v1/models only with its key. Anything else could load a model
// on a router, and is counted: a request naming a model, any other path or
// method, a query string.
type fakeHermes struct {
	srv  *httptest.Server
	file string // its server.json

	mu     sync.Mutex
	key    string
	state  string // unloaded, loading or loaded
	child  string // the loaded model's server
	down   bool
	loads  []string
	reqs   []string // each request, with "+key" when it carried the key
	models []string
}

const hermesModel = "Qwen3.6-35B-A3B-UD-Q4_K_M"

func newFakeHermes(t *testing.T, file, key string) *fakeHermes {
	f := &fakeHermes{file: file, key: key, state: "unloaded", models: []string{hermesModel, "gemma-4-26B"}}
	f.srv = httptest.NewServer(f)
	t.Cleanup(f.srv.Close)
	return f
}

func (f *fakeHermes) set(fn func(f *fakeHermes)) {
	f.mu.Lock()
	defer f.mu.Unlock()
	fn(f)
}

// writeFile records the server in server.json, as Hermes does when it
// starts one, dated at so the change shows.
func (f *fakeHermes) writeFile(t *testing.T, at time.Time) {
	t.Helper()
	f.mu.Lock()
	body := fmt.Sprintf(`{"base_url":%q,"api_key":%q,"pid":4242,"create_time":1796050000.5,"executable":"/opt/llama/llama-server"}`, f.srv.URL+"/v1", f.key)
	f.mu.Unlock()
	if err := os.WriteFile(f.file, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(f.file, at, at); err != nil {
		t.Fatal(err)
	}
}

func (f *fakeHermes) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.down {
		if conn, _, err := w.(http.Hijacker).Hijack(); err == nil {
			conn.Close()
		}
		return
	}
	req := r.Method + " " + r.URL.RequestURI()
	auth := r.Header.Get("Authorization")
	keyed := auth == "Bearer "+f.key
	switch {
	case keyed:
		f.reqs = append(f.reqs, req+" +key")
	case auth != "":
		f.reqs = append(f.reqs, req+" +another key")
	default:
		f.reqs = append(f.reqs, req)
	}
	named := false
	for _, m := range f.models {
		named = named || strings.Contains(r.URL.RequestURI(), m)
	}
	if r.Method != http.MethodGet || r.URL.RawQuery != "" || r.URL.ForceQuery || named ||
		(r.URL.Path != "/health" && r.URL.Path != "/models" && r.URL.Path != "/v1/models") {
		f.loads = append(f.loads, req)
		reply(w, 400, map[string]any{"error": "fake: that could have loaded a model"})
		return
	}
	if r.URL.Path == "/health" {
		reply(w, 200, map[string]any{"status": "ok"})
		return
	}
	if !keyed {
		reply(w, 401, map[string]any{"error": map[string]any{"code": 401, "message": "Invalid API Key", "type": "authentication_error"}})
		return
	}
	var data []any
	for i, m := range f.models {
		status, port := "unloaded", "0"
		if i == 0 && f.state != "unloaded" {
			status = f.state
			if f.state == "loaded" {
				_, port, _ = strings.Cut(strings.TrimPrefix(f.child, "http://127.0.0.1"), ":")
			}
		}
		data = append(data, map[string]any{"id": m, "object": "model", "owned_by": "llamacpp", "created": 1796050715, "aliases": []any{},
			"tags": []any{}, "architecture": map[string]any{"input_modalities": []any{"text"}},
			"status": map[string]any{"value": status, "preset": "[" + m + "]", "args": []any{"--host", "127.0.0.1", "--jinja", "--metrics",
				"--port", port, "--ctx-size", "262144", "--model", "/models/" + m + ".gguf", "--mmproj", "/models/mmproj.gguf"}}})
	}
	reply(w, 200, map[string]any{"object": "list", "data": data})
}

func (f *fakeHermes) violations() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.loads...)
}

func (f *fakeHermes) requests() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.reqs...)
}

// fakeChild is the llama-server a router started for its loaded model. It
// answers /props, /slots and /metrics; anything else is counted.
type fakeChild struct {
	srv *httptest.Server

	mu      sync.Mutex
	slot    map[string]any
	prom    string
	noProps bool // /props answers 503, as a server still loading does
	bad     []string
	paths   []string
	keyed   int // requests that carried a key
}

func newFakeChild(t *testing.T) *fakeChild {
	f := &fakeChild{prom: llamaProm}
	f.setSlot(0, 0, 0, 0, false)
	f.srv = httptest.NewServer(f)
	t.Cleanup(f.srv.Close)
	return f
}

func (f *fakeChild) setSlot(task, read, cache, dec int, busy bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.slot = map[string]any{"id": 0, "id_task": task, "n_ctx": 131072, "is_processing": busy, "n_prompt_tokens": read + dec,
		"n_prompt_tokens_processed": read - cache, "n_prompt_tokens_cache": cache, "next_token": []any{map[string]any{"n_decoded": dec}}}
}

func (f *fakeChild) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.paths = append(f.paths, r.URL.Path)
	if r.Header.Get("Authorization") != "" {
		f.keyed++
	}
	if r.Method != http.MethodGet || r.URL.RawQuery != "" {
		f.bad = append(f.bad, r.Method+" "+r.URL.RequestURI())
		w.WriteHeader(400)
		return
	}
	switch r.URL.Path {
	case "/props":
		if f.noProps {
			reply(w, 503, map[string]any{"error": "loading"})
			break
		}
		reply(w, 200, map[string]any{"default_generation_settings": map[string]any{"n_ctx": 131072}, "total_slots": 1,
			"model_path": "/models/" + hermesModel + ".gguf", "build_info": "b9990-hermes"})
	case "/slots":
		reply(w, 200, []any{f.slot})
	case "/metrics":
		w.Header().Set("content-type", "text/plain; version=0.0.4")
		fmt.Fprint(w, f.prom)
	default:
		f.bad = append(f.bad, r.Method+" "+r.URL.RequestURI())
		w.WriteHeader(404)
	}
}

func (f *fakeChild) violations() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.bad...)
}

// fakeRouter answers like LocalAI's router: GET /router/state, and nothing
// else. Any other request is one it would have forwarded as a model call,
// and is counted.
type fakeRouter struct {
	srv *httptest.Server
	clk *clock

	mu     sync.Mutex
	hosts  []map[string]any
	live   []map[string]any
	recent []map[string]any // oldest first; served newest first, as the router does
	down   bool
	status int // answer /router/state with this status and an error instead
	calls  []string
	paths  []string
}

func newFakeRouter(t *testing.T, clk *clock, hosts map[string]string) *fakeRouter {
	f := &fakeRouter{clk: clk}
	for _, k := range []string{"mac", "rgb", "mac-llama", "mac-mlx"} {
		if o, ok := hosts[k]; ok {
			f.hosts = append(f.hosts, map[string]any{"key": k, "origin": o, "down": false, "downSince": nil, "lastError": nil})
		}
	}
	f.srv = httptest.NewServer(f)
	t.Cleanup(f.srv.Close)
	return f
}

func (f *fakeRouter) set(fn func(f *fakeRouter)) {
	f.mu.Lock()
	defer f.mu.Unlock()
	fn(f)
}

func (f *fakeRouter) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.down {
		if conn, _, err := w.(http.Hijacker).Hijack(); err == nil {
			conn.Close()
		}
		return
	}
	f.paths = append(f.paths, r.URL.RequestURI())
	if r.Method != http.MethodGet || r.URL.RequestURI() != "/router/state" {
		f.calls = append(f.calls, r.Method+" "+r.URL.RequestURI())
		reply(w, 502, map[string]any{"error": map[string]any{"type": "router_error"}})
		return
	}
	if f.status != 0 {
		reply(w, f.status, map[string]any{"error": "fake"})
		return
	}
	recent := []any{}
	for i := len(f.recent) - 1; i >= 0; i-- {
		recent = append(recent, f.recent[i])
	}
	live := []any{}
	for _, c := range f.live {
		live = append(live, c)
	}
	reply(w, 200, map[string]any{"now": f.clk.Now().UnixMilli(), "hosts": f.hosts, "live": live, "recent": recent})
}

// call is a router call record, started ago before now on host.
func (f *fakeRouter) call(id int, host, model string, ago time.Duration) map[string]any {
	start := f.clk.Now().Add(-ago).UnixMilli()
	return map[string]any{"id": id, "start": start, "method": "POST", "path": "/v1/chat/completions", "agent": "hermes/1.0",
		"requested": model, "effort": "high", "model": model, "host": host, "fallback": nil, "status": nil, "first": nil, "end": nil,
		"events": 0, "bytes": 0, "error": nil, "unloaded": nil, "sampled": nil, "finish": nil, "out": nil}
}

func (f *fakeRouter) violations() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.calls...)
}
