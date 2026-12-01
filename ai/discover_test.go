package ai

import (
	"context"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestShapeOf(t *testing.T) {
	for body, want := range map[string]string{
		`{"object":"list","data":[{"id":"qwen3.6:35b","object":"model","owned_by":"rgb","loaded":true},{"id":"x","loaded":false}]}`: KindSwap,
		`{"object":"list","data":[{"id":"qwen3:8b","object":"model","created":1,"owned_by":"library"}]}`:                            KindOllama,
		`{"object":"list","data":[]}`: KindOllama,
		`{"models":[{"name":"m"}],"object":"list","data":[{"id":"m","object":"model","owned_by":"llamacpp","meta":{"n_ctx_train":262144}}]}`: KindLlama,
		`{"data":[{"id":"qwen","object":"model","status":{"value":"unloaded","args":["--port","1"]}}]}`:                                      KindLlamaRouter,
		`{"data":[{"id":"a","loaded":true},{"id":"b"}]}`:                                                                                     "",
		`{"data":[{"id":"a","loaded":"yes"}]}`:                                                                                               "",
		`{"data":[{"id":"a","loaded":true,"status":{}}]}`:                                                                                    "",
		`[{"id":0,"is_processing":false}]`:                                                                                                   "",
		`{"status":"ok"}`:                                                                                                                    "",
		`not json`:                                                                                                                           "",
	} {
		if got := shapeOf([]byte(body)); got != want {
			t.Errorf("%s: %q, want %q", body, got, want)
		}
	}
}

// Whatever answers on a port, nothing but /v1/models is asked until its
// answer matches the kind expected. swap.py on Ollama's port must never be
// asked /api/version: it would load a model for it.
func TestVerifyAsksNothingElseOfTheWrongServer(t *testing.T) {
	clk := newClock()
	swap := newFakeSwap(t, clk)
	ollama := newFakeOllama(t)
	openai := &recorder{h: func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/v1/models" {
			w.Write([]byte(`{"object":"list","data":[{"id":"some-model","object":"model"}]}`))
			return
		}
		w.WriteHeader(404)
	}}
	other := httptest.NewServer(openai)
	defer other.Close()
	dead := httptest.NewServer(http.NotFoundHandler())
	dead.Close()

	check := func(kind, url string, want verdict) {
		t.Helper()
		cl, err := newClient(kind, url)
		if err != nil {
			t.Fatal(err)
		}
		if got, _ := verify(context.Background(), cl); got != want {
			t.Errorf("%s at %s: %v, want %v", kind, url, got, want)
		}
	}
	check(KindOllama, swap.srv.URL, mismatched)
	check(KindLlama, swap.srv.URL, mismatched)
	check(KindSwap, ollama.srv.URL, mismatched)
	check(KindLlama, ollama.srv.URL, mismatched)
	check(KindOllama, other.URL, mismatched) // an OpenAI server without /api/version
	check(KindSwap, dead.URL, unreachable)
	check(KindSwap, swap.srv.URL, verified)
	check(KindOllama, ollama.srv.URL, verified)

	if got := swap.seen(); slices.ContainsFunc(got, func(p string) bool { return p != "/v1/models" }) {
		t.Errorf("swap.py was asked %v", got)
	}
	if loads, _, _ := swap.violations(); len(loads) > 0 {
		t.Errorf("loads: %v", loads)
	}
	if got := openai.got(); !slices.Equal(got, []string{"GET /v1/models", "GET /api/version"}) {
		t.Errorf("the OpenAI server was asked %v", got)
	}
}

func TestDiscovery(t *testing.T) {
	clk := newClock()
	mac := newFakeSwap(t, clk)
	rgb := newFakeSwap(t, clk)
	ollama := newFakeOllama(t)
	wrong := newFakeSwap(t, clk) // swap.py where Ollama was expected
	gone := httptest.NewServer(http.NotFoundHandler())
	gone.Close()
	c, logs := testCollector(t, clk, nil, []EngineConfig{
		{Name: "ollama", Kind: KindOllama, URL: wrong.srv.URL},
		{Name: "ollama", Kind: KindOllama, URL: ollama.srv.URL},
		{Name: "front", Kind: KindSwap, URL: rgb.srv.URL},
		{Name: "front", Kind: KindSwap, URL: mac.srv.URL},
		{Name: "front", Kind: KindSwap, URL: gone.URL},
	})
	s := c.Once(context.Background())
	var names []string
	for _, e := range s.Engines {
		names = append(names, e.Name)
	}
	_, macPort, _ := strings.Cut(strings.TrimPrefix(mac.srv.URL, "http://"), ":")
	if !slices.Equal(names, []string{"ollama", "front", "front_" + macPort}) {
		t.Errorf("engines %v", names)
	}
	for i := 0; i < 3; i++ { // re-probed every minute; the mismatch is logged once
		clk.add(61 * time.Second)
		c.probe(context.Background())
	}
	n := 0
	for _, l := range *logs {
		if strings.Contains(l, "doesn't answer like ollama") {
			n++
		}
	}
	if n != 1 {
		t.Errorf("mismatch logged %d times: %v", n, *logs)
	}
	if got := wrong.seen(); len(got) != 4 || slices.ContainsFunc(got, func(p string) bool { return p != "/v1/models" }) {
		t.Errorf("the wrong server was asked %v", got)
	}

	// A configured engine at a candidate's address takes its place.
	c2 := New(Config{Engines: []EngineConfig{{Name: "mine", Kind: KindOllama, URL: "http://localhost:11434"}}, Probe: true, Logf: func(string, ...any) {}})
	for _, cand := range c2.cands {
		if hostPort(cand.cfg.URL) == "127.0.0.1:11434" {
			t.Error("Ollama's port is probed besides the configured engine")
		}
	}
	if len(c2.cands) != len(loopback)-1 || len(c2.engines) != 1 { // the router is a candidate on the Mac
		t.Errorf("%d candidates, %d engines", len(c2.cands), len(c2.engines))
	}
	if c3 := New(Config{}); len(c3.cands) != 0 {
		t.Error("probing without ai_probe")
	}
}

// An engine that goes away shows as off and stays listed. When something
// answers there again, it's checked with /v1/models before anything else.
func TestEngineDownAndBack(t *testing.T) {
	clk := newClock()
	f := newFakeSwap(t, clk)
	c, _ := testCollector(t, clk, nil, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}})
	c.Once(context.Background())
	e := c.engines[0]
	f.set(func(f *fakeSwap) { f.down = true })
	c.refresh(context.Background(), e, nil)
	if v := engineNamed(t, c.Snapshot(), "front"); v.State != StateOff || v.SeenAt == nil {
		t.Errorf("down: %+v", v)
	}
	f.set(func(f *fakeSwap) { f.down = false })
	f.forget()
	c.refresh(context.Background(), e, nil)
	if got := f.seen(); len(got) < 2 || got[0] != "/v1/models" || got[1] != "/swap" {
		t.Errorf("after coming back: %v", got)
	}
	if v := engineNamed(t, c.Snapshot(), "front"); v.State != StateUnloaded {
		t.Errorf("back: %+v", v)
	}
}

// A configured engine that answers like another kind is checked again once a
// minute, not at the idle pace.
func TestMismatchedEngineBacksOff(t *testing.T) {
	clk := newClock()
	swap := newFakeSwap(t, clk)
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "mine", Kind: KindOllama, URL: swap.srv.URL}}, nil)
	e := c.engines[0]
	if d := c.pass(context.Background(), nil)[e]; d != reprobeEvery {
		t.Errorf("next in %v, want %v", d, reprobeEvery)
	}
	if d := c.refresh(context.Background(), e, nil); d != reprobeEvery {
		t.Errorf("next in %v, want %v", d, reprobeEvery)
	}
	if v := engineNamed(t, c.Snapshot(), "mine"); v.State != StateOff {
		t.Errorf("%+v", v)
	}
}

func TestModelID(t *testing.T) {
	for in, want := range map[string]string{
		"/Users/someone/models/Qwen3.6-35B-A3B-Q4_K_M.gguf": "Qwen3.6-35B-A3B-Q4_K_M.gguf",
		"~/models/x.gguf":                 "x.gguf",
		`C:\llama.cpp\models\gemma.gguf`:  "gemma.gguf",
		"D:/models/bonsai.gguf":           "bonsai.gguf",
		`models\x.gguf`:                   "x.gguf",
		"qwen3:8b":                        "qwen3:8b",
		"hf.co/unsloth/Qwen3-GGUF:Q4_K_M": "hf.co/unsloth/Qwen3-GGUF:Q4_K_M",
		"Qwen3.6-35B-A3B":                 "Qwen3.6-35B-A3B",
		"":                                "",
	} {
		if got := modelID(in); got != want {
			t.Errorf("%q: %q, want %q", in, got, want)
		}
	}
	if got := modelID(strings.Repeat("x", 300)); len(got) != 128 {
		t.Errorf("not clipped: %d", len(got))
	}
	l := modelIDs([]byte(`{"data":[{"id":"/Users/someone/models/x.gguf","meta":{"n_ctx_train":262144}}]}`))
	if len(l.ids) != 1 || l.ids[0] != "x.gguf" || l.train["x.gguf"] != 262144 {
		t.Errorf("listing: %+v", l)
	}
}
