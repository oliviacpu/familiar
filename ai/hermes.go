package ai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

// Hermes's llama.cpp is a llama-server in router mode. Hermes picks its port
// as it starts and records it, with a key, in
// ~/.hermes/runtimes/llamacpp/server.json. The router is asked only /health,
// /models and /v1/models: a request that names a model can make it load
// that one. A loaded model runs in a llama-server of its own (the router's
// child) on a port /models gives in the model's args, and that one is read
// like any llama-server: /props, /slots and /metrics.

// hermesFile is where Hermes records its server, or "" without a home folder.
func hermesFile() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(home, ".hermes", "runtimes", "llamacpp", "server.json")
}

// readHermesBase reads the server's address from server.json, decoding
// base_url alone. It must be on this machine, and not LocalAI's router's
// port. Its errors name the file and never its path (they become the
// engine's published note), nor the address.
func readHermesBase(path string) (string, time.Time, error) {
	name := filepath.Base(path)
	st, err := os.Stat(path)
	if err != nil {
		return "", time.Time{}, fileError{name, err}
	}
	if st.Size() > 1<<20 {
		return "", st.ModTime(), errors.New(name + " is too large")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return "", st.ModTime(), fileError{name, err}
	}
	var f struct {
		BaseURL string `json:"base_url"`
	}
	if json.Unmarshal(data, &f) != nil {
		return "", st.ModTime(), errors.New(name + " isn't JSON")
	}
	u, err := url.Parse(strings.TrimSpace(f.BaseURL))
	if err != nil || u.Host == "" || u.User != nil || (u.Scheme != "http" && u.Scheme != "https") {
		return "", st.ModTime(), errors.New(name + " has no server address in base_url")
	}
	base := u.Scheme + "://" + u.Host
	if !isLoopback(base) {
		return "", st.ModTime(), errors.New(name + " names a server on another machine; it's left alone")
	}
	if isRouterAddr(base) {
		return "", st.ModTime(), errors.New(name + " names LocalAI's router's port, which takes anything but /router/state for a model call; it's left alone")
	}
	return base, st.ModTime(), nil
}

// fileError is why a file couldn't be read, by its name alone: the path an
// os error carries names the home folder.
type fileError struct {
	name string
	err  error
}

func (f fileError) Error() string {
	switch {
	case errors.Is(f.err, fs.ErrNotExist):
		return f.name + ": not found"
	case errors.Is(f.err, fs.ErrPermission):
		return f.name + ": can't be read (permission denied)"
	}
	return f.name + ": can't be read"
}

// Unwrap is the cause without its path, for errors.Is.
func (f fileError) Unwrap() error {
	var pe *fs.PathError
	if errors.As(f.err, &pe) {
		return pe.Err
	}
	return f.err
}

// hermesCand is the search for Hermes's server, from its server.json.
type hermesCand struct {
	path   string
	next   time.Time
	found  bool
	logged string
}

// hermesState is what's kept between reads of Hermes's server.
type hermesState struct {
	path  string
	mtime time.Time
	gone  string // why server.json can't be followed now
	keys  *keyFile

	child    *client // the loaded model's own server
	childFor string  // which model, on which port
	refused  string  // the model and port last left alone for being LocalAI's router's, once logged
	props    *props
	propsAt  time.Time
}

// probeHermes looks for Hermes's server once its server.json names one on
// this machine that answers like a llama.cpp router.
func (c *Collector) probeHermes(ctx context.Context) *engine {
	h := c.hermes
	if h == nil || h.found || c.now().Before(h.next) {
		return nil
	}
	h.next = c.now().Add(c.reprobe * 9 / 10)
	base, mtime, err := readHermesBase(h.path)
	if err != nil {
		if !errors.Is(err, fs.ErrNotExist) && h.logged != err.Error() {
			c.logf("ai: Hermes's %v", err)
			h.logged = err.Error()
		}
		return nil
	}
	keys := &keyFile{path: h.path}
	cl, err := newClient(KindLlamaRouter, base)
	if err != nil {
		return nil
	}
	cl.auth = keys
	v, l := verify(ctx, cl)
	switch v {
	case unreachable:
		return nil
	case mismatched:
		if msg := "mismatch " + base; h.logged != msg {
			c.logf("ai: Hermes's server at %s doesn't answer like a llama.cpp router; leaving it alone", base)
			h.logged = msg
		}
		return nil
	}
	h.found = true
	ec := EngineConfig{Name: "hermes", Kind: KindLlamaRouter, URL: base}
	c.mu.Lock()
	for _, e := range c.engines {
		if e.cfg.Name == ec.Name {
			ec.Name += "_router"
			break
		}
	}
	e := c.newEngine(ec, cl)
	e.verified, e.list = true, l
	e.hermes = &hermesState{path: h.path, mtime: mtime, keys: keys}
	c.engines = append(c.engines, e)
	c.mu.Unlock()
	c.logf("ai: found %s (%s) at %s", ec.Name, ec.Kind, base)
	return e
}

// followHermes reads server.json again when it has changed: Hermes started
// its server again, perhaps on another port.
func (c *Collector) followHermes(e *engine, now time.Time, onLive func(LiveUpdate)) {
	h := e.hermes
	st, err := os.Stat(h.path)
	if err != nil {
		h.gone = "Hermes's server.json is gone"
		return
	}
	if st.ModTime().Equal(h.mtime) && h.gone == "" {
		return
	}
	base, mtime, err := readHermesBase(h.path)
	h.mtime = mtime
	if err != nil {
		if gone := "Hermes's " + err.Error(); gone != h.gone {
			c.logf("ai: %s: %s", e.cfg.Name, gone)
			h.gone = gone
		}
		return
	}
	h.gone = ""
	if base == e.cl.url() {
		return
	}
	cl, err := newClient(KindLlamaRouter, base)
	if err != nil {
		h.gone = "Hermes's server.json has no server address"
		return
	}
	cl.auth = h.keys
	e.cl, e.cfg.URL, e.verified = cl, base, false
	c.dropChild(e, now, onLive)
	c.logf("ai: %s moved to %s", e.cfg.Name, base)
}

// routerModel is one model in a llama.cpp router's /models: its id, whether
// it's loaded, and from its args the port its own server listens on, its
// window and its weights.
type routerModel struct {
	id, status string
	host       string
	port       int
	ctx        *int
	path       string
}

func parseRouterModels(body []byte) ([]routerModel, bool) {
	var l struct {
		Data []struct {
			ID     string `json:"id"`
			Status *struct {
				Value string `json:"value"`
				Args  []any  `json:"args"`
			} `json:"status"`
		} `json:"data"`
	}
	if json.Unmarshal(body, &l) != nil || l.Data == nil {
		return nil, false
	}
	var out []routerModel
	for _, d := range l.Data {
		if modelID(d.ID) == "" {
			continue
		}
		m := routerModel{id: modelID(d.ID)}
		if d.Status != nil {
			m.status = d.Status.Value
			var args []string
			for _, a := range d.Status.Args {
				if s, ok := a.(string); ok {
					args = append(args, s)
				} else {
					args = append(args, "")
				}
			}
			m.host = argValue(args, "--host")
			if p, err := strconv.Atoi(argValue(args, "--port")); err == nil && p > 0 && p < 65536 {
				m.port = p
			}
			if n, err := strconv.Atoi(argValue(args, "--ctx-size", "-c")); err == nil && n > 0 {
				m.ctx = &n
			}
			m.path = argValue(args, "--model", "-m")
		}
		out = append(out, m)
	}
	return out, true
}

// argValue is a flag's value in a command line: `--port 8080` or
// `--port=8080`.
func argValue(args []string, names ...string) string {
	for i, a := range args {
		for _, n := range names {
			if a == n && i+1 < len(args) {
				return args[i+1]
			}
			if v, ok := strings.CutPrefix(a, n+"="); ok {
				return v
			}
		}
	}
	return ""
}

// childURL is where a loaded model's own server answers: on this machine,
// at the port its args give. "" when that isn't on loopback, or is the
// router's own port, however the router's address spells it (a default port
// is none at all).
func childURL(routerBase string, m routerModel) string {
	u, err := url.Parse(routerBase)
	if err != nil || m.port == 0 || !isLoopback(routerBase) {
		return ""
	}
	switch h := strings.Trim(m.host, "[]"); h {
	case "", "0.0.0.0", "::":
	default:
		if ip := net.ParseIP(h); h != "localhost" && (ip == nil || !ip.IsLoopback()) {
			return ""
		}
	}
	child := u.Scheme + "://" + net.JoinHostPort(u.Hostname(), strconv.Itoa(m.port))
	if hostPort(child) == hostPort(routerBase) {
		return ""
	}
	return child
}

// refreshHermes reads Hermes's llama.cpp: the router's /health and /models
// every read, and while a model is loaded its own server's /slots and
// /metrics (and /props once a minute), which the sampler follows.
func (c *Collector) refreshHermes(ctx context.Context, e *engine, now time.Time, v *Engine, onLive func(LiveUpdate)) (time.Duration, error) {
	status, _, err := e.cl.get(ctx, "/health", "")
	if err != nil {
		return c.idle, err
	}
	if status != 200 {
		v.State, v.Note = StateOff, fmt.Sprintf("/health answered %d", status)
		c.dropChild(e, now, onLive)
		return c.idle, nil
	}
	status, body, err := e.cl.get(ctx, "/models", "")
	if err != nil {
		return c.idle, err
	}
	if status == 401 {
		v.State, v.Note = StateOff, "refuses the key in Hermes's server.json"
		c.dropChild(e, now, onLive)
		return c.idle, nil
	}
	models, ok := parseRouterModels(body)
	if status != 200 || !ok {
		return c.idle, errUnexpected
	}
	h := e.hermes
	var loaded *routerModel
	loading := false
	for i, m := range models {
		mod := Model{ID: m.id, Loaded: m.status == "loaded"}
		if m.path != "" {
			mod.File, mod.SizeBytes = c.modelFile(e, m.path)
		}
		if mod.Loaded {
			mod.Context = m.ctx
			if loaded == nil || h.childFor == m.id+"@"+strconv.Itoa(m.port) {
				loaded = &models[i]
			}
		}
		loading = loading || m.status == "loading"
		v.Models = append(v.Models, mod)
	}
	switch {
	case loaded != nil:
		v.State, v.Model = StateIdle, loaded.id
		e.book.changeModel(now, loaded.id)
	case loading:
		v.State = StateLoading
	default:
		v.State = StateUnloaded
	}
	if loaded == nil {
		c.dropChild(e, now, onLive)
		return c.next(e, now, false), nil
	}
	key := loaded.id + "@" + strconv.Itoa(loaded.port)
	base := childURL(e.cl.url(), *loaded)
	switch {
	case base == "":
		v.Note = "its model's server isn't on this machine"
	case isRouterAddr(base):
		v.Note = "its model's server is on LocalAI's router's port; it's left alone"
		if h.refused != key {
			c.logf("ai: %s: %s's server is on LocalAI's router's port, which takes anything but /router/state for a model call; asking it nothing", e.cfg.Name, loaded.id)
			h.refused = key
		}
		base = ""
	}
	if base == "" {
		c.dropChild(e, now, onLive)
		return c.next(e, now, false), nil
	}
	if h.child == nil || h.childFor != key || h.child.url() != base {
		c.dropChild(e, now, onLive)
		cl, err := newClient(KindLlamaChild, base)
		if err != nil {
			return c.next(e, now, false), nil
		}
		cl.auth = h.keys
		h.child, h.childFor = cl, key
	}
	if h.props == nil || now.Sub(h.propsAt) >= slowEvery {
		if status, body, err := h.child.get(ctx, "/props", ""); err == nil && status == 200 {
			h.props, _ = parseProps(body)
		}
		h.propsAt = now
	}
	r := llamaRead{props: h.props} // its props, with the window and weights from the router's args where it doesn't say
	if r.props == nil {
		r.props = &props{nCtx: loaded.ctx, modelPath: loaded.path}
	} else if r.props.modelPath == "" || r.props.nCtx == nil {
		p := *r.props
		if p.modelPath == "" {
			p.modelPath = loaded.path
		}
		if p.nCtx == nil {
			p.nCtx = loaded.ctx
		}
		r.props = &p
	}
	// /slots and /metrics only once the port's /props read as llama-server's; until then it's as if both failed.
	read := llamaRead{slotsAt: c.now(), promAt: c.now()}
	if h.props != nil {
		read = c.readLlama(ctx, h.child, r.props)
	}
	read.props = r.props
	c.applyLlama(e, v, read, loaded.id)
	c.count(e, read.promAt, read.prom)
	c.observe(e, read.slotsAt, followed(read, e.samp), loaded.id, onLive)
	return c.next(e, now, false), nil
}

// dropChild forgets the loaded model's server: it was unloaded, or another
// took its place. Whatever ran there is over.
func (c *Collector) dropChild(e *engine, now time.Time, onLive func(LiveUpdate)) {
	h := e.hermes
	if h.child != nil {
		h.child, h.childFor, h.props = nil, "", nil
		e.book.forget()
	}
	c.live(e, now, e.samp.unloaded(now), onLive)
}
