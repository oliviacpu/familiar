package ai

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

// recorder answers 200 to everything and keeps each request it got.
type recorder struct {
	mu   sync.Mutex
	reqs []string
	h    http.HandlerFunc
}

func (r *recorder) ServeHTTP(w http.ResponseWriter, q *http.Request) {
	r.mu.Lock()
	r.reqs = append(r.reqs, q.Method+" "+q.URL.RequestURI())
	r.mu.Unlock()
	if r.h != nil {
		r.h(w, q)
		return
	}
	w.Write([]byte(`{}`))
}

func (r *recorder) got() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]string(nil), r.reqs...)
}

func TestClientAsksOnlyForItsPaths(t *testing.T) {
	rec := &recorder{}
	srv := httptest.NewServer(rec)
	defer srv.Close()
	for kind, paths := range allowed {
		cl, err := newClient(kind, srv.URL)
		if err != nil {
			t.Fatal(err)
		}
		for p := range paths {
			if _, _, err := cl.get(context.Background(), p, ""); err != nil {
				t.Errorf("%s %s: %v", kind, p, err)
			}
		}
		for _, p := range []string{"/v1/chat/completions", "/completion", "/swap/", "/v1/models/", "/api/ps?x=1", "/slots?model=qwen",
			"/health#x", "/../swap", "//swap", "/SWAP", "", "/api/generate", "/models/unload", "/router/state/", "/v1/messages"} {
			if allowed[kind][p] {
				continue
			}
			if _, _, err := cl.get(context.Background(), p, ""); !errors.Is(err, errNotAllowed) {
				t.Errorf("%s %q: err = %v, want refused", kind, p, err)
			}
		}
	}
	want := 0
	for _, paths := range allowed {
		want += len(paths)
	}
	got := rec.got()
	if len(got) != want {
		t.Errorf("the server got %d requests, want %d: %v", len(got), want, got)
	}
	for _, r := range got {
		if !strings.HasPrefix(r, "GET /") || strings.Contains(r, "?") {
			t.Errorf("sent %q", r)
		}
	}
	// Each kind's list is exactly what the plan allows.
	if len(allowed[KindSwap]) != 7 || len(allowed[KindOllama]) != 4 || len(allowed[KindLlama]) != 5 ||
		len(allowed[KindLlamaRouter]) != 3 || len(allowed[KindLlamaChild]) != 3 || len(allowed[KindRouter]) != 1 {
		t.Errorf("allowed paths changed: %v", allowed)
	}
	if allowed[KindSwap]["/models"] || allowed[KindRouter]["/v1/models"] || allowed[KindLlamaChild]["/v1/models"] {
		t.Error("a path that can load a model is allowed")
	}
}

func TestClientRefusesAddresses(t *testing.T) {
	const pw = "fake-pw-not-real"
	for _, raw := range []string{
		"http://olivia:" + pw + "@127.0.0.1:11434",
		"http://127.0.0.1:11434/v1",
		"http://127.0.0.1:11434/?model=x",
		"http://127.0.0.1:11434/#frag",
		"http://127.0.0.1:11434?",
		"ftp://127.0.0.1:11434",
		"127.0.0.1:11434",
		"http://",
		"",
	} {
		if _, err := newClient(KindOllama, raw); err == nil || strings.Contains(err.Error(), pw) {
			t.Errorf("%q: %v", raw, err)
		}
	}
	if _, err := newClient("chat", "http://127.0.0.1:1"); err == nil {
		t.Error("an unknown kind was taken")
	}
	for _, raw := range []string{"http://127.0.0.1:11434", "http://127.0.0.1:11434/", " https://localhost:8443 "} {
		if _, err := newClient(KindOllama, raw); err != nil {
			t.Errorf("%q: %v", raw, err)
		}
	}
}

// A redirect is answered, not followed: swap.py would take the second path
// for a model call.
func TestClientDoesNotFollowRedirects(t *testing.T) {
	rec := &recorder{h: func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/v1/chat/completions", http.StatusFound)
	}}
	srv := httptest.NewServer(rec)
	defer srv.Close()
	cl, _ := newClient(KindSwap, srv.URL)
	status, _, err := cl.get(context.Background(), "/health", "")
	if err != nil || status != http.StatusFound {
		t.Errorf("status %d, err %v", status, err)
	}
	if got := rec.got(); len(got) != 1 || got[0] != "GET /health" {
		t.Errorf("requests: %v", got)
	}
}

func TestClientLimits(t *testing.T) {
	big := strings.Repeat("x", maxBody+10)
	block := make(chan struct{})
	rec := &recorder{h: func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/metrics":
			w.Write([]byte(big))
		case "/slots":
			<-block
		}
	}}
	srv := httptest.NewServer(rec)
	defer srv.Close()
	defer close(block)
	cl, _ := newClient(KindLlama, srv.URL)
	if _, _, err := cl.get(context.Background(), "/metrics", "text/plain"); err == nil || !strings.Contains(err.Error(), "too large") {
		t.Errorf("a 4 MB+ answer: %v", err)
	}
	if requestTimeout != 2*time.Second || cl.http.Timeout != requestTimeout {
		t.Errorf("timeout %v", cl.http.Timeout)
	}
	cl.http.Timeout = 100 * time.Millisecond
	start := time.Now()
	if _, _, err := cl.get(context.Background(), "/slots", ""); err == nil {
		t.Error("a server that never answers didn't time out")
	}
	if time.Since(start) > time.Second {
		t.Errorf("took %v", time.Since(start))
	}
	if tr := cl.http.Transport.(*http.Transport); tr.Proxy != nil {
		t.Error("requests could go through a proxy")
	}
}
