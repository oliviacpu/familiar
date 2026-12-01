package ai

import (
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
)

const fakeKey = "fake-key-not-real-0123456789abcd"

// hermesCollector finds Hermes's server through a server.json in a temp
// folder.
func hermesCollector(t *testing.T, clk *clock) (*Collector, *fakeHermes, *fakeChild, *[]string) {
	t.Helper()
	file := filepath.Join(t.TempDir(), "server.json")
	h := newFakeHermes(t, file, fakeKey)
	child := newFakeChild(t)
	h.set(func(f *fakeHermes) { f.child = child.srv.URL })
	h.writeFile(t, clk.Now())
	c, logs := testCollector(t, clk, nil, nil)
	c.hermes = &hermesCand{path: file}
	return c, h, child, logs
}

func TestHermes(t *testing.T) {
	clk := newClock()
	c, h, child, logs := hermesCollector(t, clk)
	read := func() Engine {
		t.Helper()
		clk.add(idleEvery)
		for _, e := range slices.Clone(c.engines) {
			c.refresh(context.Background(), e, nil)
		}
		return engineNamed(t, c.Snapshot(), "hermes")
	}

	// Nothing loaded: the router's own paths only, and the key only after its 401.
	v := engineNamed(t, ptr(c.Once(context.Background())), "hermes")
	if v.State != StateUnloaded || v.Kind != KindLlamaRouter || v.Model != "" || v.Context != nil || len(v.Models) != 2 || v.URL != h.srv.URL {
		t.Errorf("unloaded: %+v", v)
	}
	if m := v.Models[0]; m.ID != hermesModel || m.Loaded || m.File != hermesModel+".gguf" || m.Context != nil {
		t.Errorf("model: %+v", m)
	}
	if got := h.requests(); len(got) != 4 || got[0] != "GET /v1/models" || got[1] != "GET /v1/models +key" || got[2] != "GET /health +key" || got[3] != "GET /models +key" {
		t.Errorf("asked %v", got)
	}

	h.set(func(f *fakeHermes) { f.state = "loading" })
	if v = read(); v.State != StateLoading {
		t.Errorf("loading: %+v", v)
	}

	// Loaded: its own server is read for the window, the slot and the counters.
	h.set(func(f *fakeHermes) { f.state = "loaded" })
	child.setSlot(3, 20000, 0, 0, false)
	v = read()
	if v.State != StateIdle || v.Model != hermesModel || v.Version != "b9990-hermes" || *v.Context.Window != 131072 || *v.Context.Used != 20000 {
		t.Errorf("loaded: %+v %+v", v, v.Context)
	}
	if m := v.Models[0]; !m.Loaded || m.File != hermesModel+".gguf" || *m.Context != 131072 {
		t.Errorf("loaded model: %+v", m)
	}
	if v.Totals == nil || *v.Totals.OutputTokens != 9000 {
		t.Errorf("totals: %+v", v.Totals)
	}
	child.setSlot(4, 30000, 20000, 0, true)
	if v = read(); v.State != StateBusy || v.Live.Phase != PhasePrefill {
		t.Errorf("reading: %+v %+v", v, v.Live)
	}
	child.setSlot(4, 30000, 20000, 25, true)
	if v = read(); v.Live.Phase != PhaseDecode || *v.Context.Used != 30025 {
		t.Errorf("writing: %+v %+v", v.Live, v.Context)
	}
	child.setSlot(4, 30000, 20000, 60, false)
	if v = read(); v.State != StateIdle || v.Last == nil || !is(v.Last.Output, 25) { // what the last busy read saw
		t.Errorf("done: %+v %+v", v, v.Last)
	}

	// Hermes gives its server a new key: the next 401 reads the file again.
	h.set(func(f *fakeHermes) { f.key = fakeKey + "-2" })
	h.writeFile(t, clk.Now().Add(time.Second))
	if v = read(); v.State != StateIdle || v.Model != hermesModel {
		t.Errorf("after a new key: %+v", v)
	}

	// Hermes starts its server again on another port: followed, and checked first.
	moved := newFakeHermes(t, h.file, fakeKey+"-3")
	moved.set(func(f *fakeHermes) { f.child = child.srv.URL })
	moved.writeFile(t, clk.Now().Add(2*time.Second))
	if v = read(); v.URL != moved.srv.URL || v.State != StateUnloaded {
		t.Errorf("moved: %+v", v)
	}
	// The key goes only to a server that has asked for it: not to the new port before its 401.
	if got := moved.requests(); len(got) < 2 || got[0] != "GET /v1/models" || got[1] != "GET /v1/models +key" {
		t.Errorf("the moved server was asked %v", got)
	}
	child.mu.Lock()
	if child.keyed != 0 {
		t.Errorf("the model's own server, which never asked for a key, got it %d times", child.keyed)
	}
	child.mu.Unlock()

	// server.json naming another machine, or gone: nothing is asked of anyone.
	before := len(moved.requests())
	os.WriteFile(h.file, []byte(`{"base_url":"http://192.0.2.7:8080/v1","api_key":"`+fakeKey+`"}`), 0o600)
	os.Chtimes(h.file, clk.Now().Add(3*time.Second), clk.Now().Add(3*time.Second))
	if v = read(); v.State != StateOff || !strings.Contains(v.Note, "another machine") {
		t.Errorf("elsewhere: %+v", v)
	}
	if runtime.GOOS != "windows" && os.Geteuid() != 0 { // root reads it anyway
		os.WriteFile(h.file, []byte(`{"base_url":"http://127.0.0.1:1/v1"}`), 0o600)
		os.Chmod(h.file, 0)
		os.Chtimes(h.file, clk.Now().Add(4*time.Second), clk.Now().Add(4*time.Second))
		if v = read(); v.State != StateOff || strings.Contains(v.Note, filepath.Dir(h.file)) || !strings.Contains(v.Note, "server.json") {
			t.Errorf("unreadable: %+v", v)
		}
		os.Chmod(h.file, 0o600)
	}
	os.Remove(h.file)
	if v = read(); v.State != StateOff || !strings.Contains(v.Note, "gone") {
		t.Errorf("gone: %+v", v)
	}
	if n := len(moved.requests()); n != before {
		t.Errorf("asked %d more requests after server.json stopped naming it", n-before)
	}

	for name, bad := range map[string][]string{"router": h.violations(), "moved router": moved.violations(), "child": child.violations()} {
		if len(bad) > 0 {
			t.Errorf("%s: %v", name, bad)
		}
	}
	out, _ := json.Marshal(c.Snapshot())
	if strings.Contains(string(out), fakeKey) || strings.Contains(strings.Join(*logs, "\n"), fakeKey) {
		t.Error("the key got into the snapshot or the log")
	}
}

func TestRouterModels(t *testing.T) {
	ms, ok := parseRouterModels([]byte(`{"object":"list","data":[
		{"id":"a","status":{"value":"loaded","args":["--host","127.0.0.1","--port","50123","-c","65536","-m","/m/a.gguf"]}},
		{"id":"b","status":{"value":"loading","args":["--port=50124","--ctx-size=8192","--model=C:\\m\\b.gguf"]}},
		{"id":"c","status":{"value":"unloaded","args":["--port","0",7,"--ctx-size","x"]}},
		{"id":"d"}]}`))
	if !ok || len(ms) != 4 {
		t.Fatalf("%v %+v", ok, ms)
	}
	if a := ms[0]; a.status != "loaded" || a.port != 50123 || *a.ctx != 65536 || a.path != "/m/a.gguf" || a.host != "127.0.0.1" {
		t.Errorf("a: %+v", a)
	}
	if b := ms[1]; b.status != "loading" || b.port != 50124 || *b.ctx != 8192 || b.path != `C:\m\b.gguf` {
		t.Errorf("b: %+v", b)
	}
	if c := ms[2]; c.port != 0 || c.ctx != nil || ms[3].status != "" {
		t.Errorf("c, d: %+v %+v", c, ms[3])
	}
	if _, ok := parseRouterModels([]byte(`{"error":"x"}`)); ok {
		t.Error("an error taken for a list")
	}

	for _, tc := range []struct {
		host string
		port int
		want string
	}{
		{"127.0.0.1", 50123, "http://127.0.0.1:50123"},
		{"", 50123, "http://127.0.0.1:50123"},
		{"0.0.0.0", 50123, "http://127.0.0.1:50123"},
		{"localhost", 50123, "http://127.0.0.1:50123"},
		{"192.168.1.20", 50123, ""}, // it listens elsewhere
		{"127.0.0.1", 0, ""},
		{"127.0.0.1", 52846, ""}, // the router's own port
	} {
		if got := childURL("http://127.0.0.1:52846", routerModel{host: tc.host, port: tc.port}); got != tc.want {
			t.Errorf("%s:%d: %q, want %q", tc.host, tc.port, got, tc.want)
		}
	}
	if got := childURL("http://192.0.2.7:52846", routerModel{port: 50123}); got != "" {
		t.Errorf("a router on another machine: %q", got)
	}
	// The router's own port, however its address spells it.
	for base, port := range map[string]int{"http://127.0.0.1": 80, "https://127.0.0.1": 443, "http://localhost:52846": 52846, "http://[::1]:8080": 8080} {
		if got := childURL(base, routerModel{host: "127.0.0.1", port: port}); got != "" {
			t.Errorf("%s, port %d: %q is the router itself", base, port, got)
		}
	}
}

func TestReadHermesBase(t *testing.T) {
	dir := t.TempDir()
	write := func(body string) string {
		p := filepath.Join(dir, "server.json")
		os.WriteFile(p, []byte(body), 0o600)
		return p
	}
	if base, _, err := readHermesBase(write(`{"base_url":"http://127.0.0.1:52846/v1","api_key":"` + fakeKey + `"}`)); err != nil || base != "http://127.0.0.1:52846" {
		t.Errorf("%q %v", base, err)
	}
	if base, _, err := readHermesBase(write(`{"base_url":"http://[::1]:52846/v1"}`)); err != nil || base != "http://[::1]:52846" {
		t.Errorf("%q %v", base, err)
	}
	for _, body := range []string{
		`{"base_url":"http://192.0.2.7:52846/v1"}`,
		`{"base_url":"http://user:` + fakeKey + `@127.0.0.1:52846/v1"}`,
		`{"base_url":"127.0.0.1:52846"}`,
		`{"api_key":"` + fakeKey + `"}`,
		`not json ` + fakeKey,
	} {
		if _, _, err := readHermesBase(write(body)); err == nil || strings.Contains(err.Error(), fakeKey) || strings.Contains(err.Error(), "192.0.2.7") {
			t.Errorf("%s: %v", body, err)
		}
	}
	if _, _, err := readHermesBase(filepath.Join(dir, "missing.json")); !errors.Is(err, fs.ErrNotExist) || strings.Contains(err.Error(), dir) {
		t.Errorf("missing: %v", err)
	}
	// Its errors become the engine's published note: the file's name, never its path.
	if runtime.GOOS != "windows" && os.Geteuid() != 0 { // root reads it anyway
		p := write(`{"base_url":"http://127.0.0.1:52846/v1"}`)
		if err := os.Chmod(p, 0); err != nil {
			t.Fatal(err)
		}
		defer os.Chmod(p, 0o600)
		if _, _, err := readHermesBase(p); err == nil || strings.Contains(err.Error(), dir) || !strings.Contains(err.Error(), "server.json") {
			t.Errorf("unreadable: %v", err)
		}
	}
}

// The key is read only when a server asks for it, and taken out of errors.
func TestKeyFile(t *testing.T) {
	p := filepath.Join(t.TempDir(), "server.json")
	os.WriteFile(p, []byte(`{"base_url":"http://127.0.0.1:1/v1","api_key":"`+fakeKey+`"}`), 0o600)
	k := &keyFile{path: p}
	if k.current() != "" {
		t.Error("read before a 401")
	}
	if k.reload() != fakeKey || k.current() != fakeKey {
		t.Error("not read on reload")
	}
	if s := k.scrub("dial: Bearer " + fakeKey + " refused"); strings.Contains(s, fakeKey) {
		t.Errorf("scrub: %q", s)
	}
	os.WriteFile(p, []byte(`{"api_key":"`+fakeKey+`-2"}`), 0o600)
	later := time.Now().Add(time.Minute)
	os.Chtimes(p, later, later)
	if k.reload() != fakeKey+"-2" {
		t.Error("a changed file wasn't read again")
	}
}

// LocalAI's router takes anything but /router/state for a model call, so no
// engine is ever at its address, however it's spelled: not a configured one,
// not Hermes's server, and not the server Hermes's /models says its model
// runs in. Each is left alone, and why is logged.
func TestNothingElseGoesToTheRoutersAddress(t *testing.T) {
	for _, u := range []string{"http://127.0.0.1:11430", "http://localhost:11430", "http://[::1]:11430", "https://127.0.0.1:11430/",
		"http://0.0.0.0:11430", "http://[::]:11430", "http://localhost.:11430", "http://LOCALHOST:11430", "http://127.0.0.2:11430"} {
		for _, kind := range []string{KindSwap, KindOllama, KindLlama} {
			if err := CheckEngines([]EngineConfig{{Name: "mine", Kind: kind, URL: u}}); err == nil || !strings.Contains(err.Error(), "router") {
				t.Errorf("%s at %s: %v", kind, u, err)
			}
		}
	}
	for _, u := range []string{"http://127.0.0.1:11431", "http://192.168.1.32:11430", "http://0.0.0.0:11434"} {
		if err := CheckEngines([]EngineConfig{{Name: "mine", Kind: KindLlama, URL: u}}); err != nil {
			t.Errorf("%s: %v", u, err)
		}
	}
	p := filepath.Join(t.TempDir(), "server.json")
	os.WriteFile(p, []byte(`{"base_url":"http://localhost:11430/v1","api_key":"`+fakeKey+`"}`), 0o600)
	if base, _, err := readHermesBase(p); err == nil || !strings.Contains(err.Error(), "router") || strings.Contains(err.Error(), "11430") {
		t.Errorf("server.json naming the router: %q %v", base, err)
	}

	// The same, with the router's address a fake router's, which counts
	// anything it would have taken for a model call.
	clk := newClock()
	ctx := context.Background()
	r := newFakeRouter(t, clk, nil)
	was := routerAddr
	routerAddr = hostPort(r.srv.URL)
	t.Cleanup(func() { routerAddr = was })

	file := filepath.Join(t.TempDir(), "server.json") // naming the router
	os.WriteFile(file, []byte(`{"base_url":"`+r.srv.URL+`/v1","api_key":"`+fakeKey+`"}`), 0o600)
	c, logs := testCollector(t, clk, []EngineConfig{{Name: "mine", Kind: KindLlama, URL: strings.Replace(r.srv.URL, "127.0.0.1", "localhost", 1)}}, nil)
	c.hermes = &hermesCand{path: file}
	c.Once(ctx)
	if len(c.engines) != 0 || !slices.ContainsFunc(*logs, func(l string) bool { return strings.Contains(l, "server.json names LocalAI's router's port") }) {
		t.Errorf("engines %d, logs %v", len(c.engines), *logs)
	}

	// Hermes's own server is fine; its model's server is on the router's port.
	c, h2, _, logs := hermesCollector(t, clk)
	h2.set(func(f *fakeHermes) { f.state, f.child = "loaded", r.srv.URL })
	for range 3 {
		c.pass(ctx, nil)
		clk.add(idleEvery)
	}
	v := engineNamed(t, c.Snapshot(), "hermes")
	if v.Model != hermesModel || !strings.Contains(v.Note, "router's port") {
		t.Errorf("hermes: %s %q", v.Model, v.Note)
	}
	n := 0
	for _, l := range *logs {
		if strings.Contains(l, "on LocalAI's router's port") {
			n++
		}
	}
	if n != 1 {
		t.Errorf("logged %d times: %v", n, *logs)
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.paths) != 0 {
		t.Errorf("the router was asked %v", r.paths)
	}
}

// TestHermesChildPropsFirst: the loaded model's server is asked for /slots and
// /metrics only once its /props has read as llama-server's.
func TestHermesChildPropsFirst(t *testing.T) {
	clk := newClock()
	ctx := context.Background()
	c, h, child, _ := hermesCollector(t, clk)
	child.mu.Lock()
	child.noProps = true
	child.mu.Unlock()
	h.set(func(f *fakeHermes) { f.state = "loaded" })
	for range 3 {
		c.pass(ctx, nil)
		clk.add(slowEvery)
	}
	child.mu.Lock()
	asked := slices.Clone(child.paths)
	child.noProps = false
	child.paths = nil
	child.mu.Unlock()
	if len(asked) == 0 || slices.ContainsFunc(asked, func(p string) bool { return p != "/props" }) {
		t.Errorf("before /props answered: %v", asked)
	}
	for range 2 {
		c.pass(ctx, nil)
		clk.add(slowEvery)
	}
	child.mu.Lock()
	defer child.mu.Unlock()
	if !slices.Contains(child.paths, "/slots") || !slices.Contains(child.paths, "/metrics") {
		t.Errorf("after: %v", child.paths)
	}
}
