package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net"
	"net/url"
	"runtime"
	"strings"
)

// loopback is where Familiar looks for engines nobody configured: fixed
// ports on this machine, never a scan. Hermes's llama.cpp moves between
// ports, so it's found from its server.json instead (hermes.go).
var loopback = []EngineConfig{
	{Name: "ollama", Kind: KindOllama, URL: "http://127.0.0.1:11434"},
	{Name: "front", Kind: KindSwap, URL: "http://127.0.0.1:11435"}, // rgb's
	{Name: "front", Kind: KindSwap, URL: "http://127.0.0.1:18441"}, // the Mac's
}

// routerAddr is where LocalAI's router listens on the Mac (a variable for
// tests). It forwards any path but /router/state as a model call, so nothing
// else is ever sent there: no configured engine may be at it, and neither
// may a server Hermes's server.json or its /models name.
var routerAddr = "127.0.0.1:11430"

func init() {
	if runtime.GOOS == "darwin" { // LocalAI's router runs on the Mac
		loopback = append(loopback, EngineConfig{Name: "router", Kind: KindRouter, URL: "http://" + routerAddr})
	}
}

// isRouterAddr is whether an address is LocalAI's router's port on this
// machine, however it's spelled: localhost, 127.0.0.1, [::1], 0.0.0.0, or a
// name that resolves to one of them. A name that doesn't resolve counts too,
// since it might later.
func isRouterAddr(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	_, port, _ := net.SplitHostPort(hostPort(raw))
	if _, want, _ := net.SplitHostPort(routerAddr); port != want {
		return false
	}
	h := strings.ToLower(strings.TrimSuffix(u.Hostname(), "."))
	if h == "localhost" {
		return true
	}
	if ip := net.ParseIP(h); ip != nil {
		return ip.IsLoopback() || ip.IsUnspecified()
	}
	ips, err := net.LookupIP(h)
	if err != nil || len(ips) == 0 {
		return true
	}
	for _, ip := range ips {
		if ip.IsLoopback() || ip.IsUnspecified() {
			return true
		}
	}
	return false
}

// shapeOf says which kind of server a /v1/models answer came from, by what
// its entries carry: swap.py marks each `loaded`, a llama.cpp router gives
// each a `status`, a llama-server a `meta`, and Ollama none of them. "" is
// not a model list at all, or a mix.
func shapeOf(body []byte) string {
	var l struct {
		Data []map[string]json.RawMessage `json:"data"`
	}
	if json.Unmarshal(body, &l) != nil || l.Data == nil {
		return ""
	}
	loaded, status, meta := 0, 0, 0
	for _, m := range l.Data {
		if v, ok := m["loaded"]; ok {
			if s := string(v); s == "true" || s == "false" {
				loaded++
			} else {
				return ""
			}
		}
		if _, ok := m["status"]; ok {
			status++
		}
		if _, ok := m["meta"]; ok {
			meta++
		}
	}
	switch {
	case loaded > 0 && loaded == len(l.Data) && status == 0:
		return KindSwap
	case loaded > 0:
		return ""
	case status > 0:
		return KindLlamaRouter
	case meta > 0:
		return KindLlama
	default:
		return KindOllama
	}
}

// listing is what a /v1/models answer says: the model ids, and the window
// each was trained for where llama-server gives it (meta.n_ctx_train).
type listing struct {
	ids   []string
	train map[string]int
}

func modelIDs(body []byte) listing {
	var l struct {
		Data []struct {
			ID   string `json:"id"`
			Meta *struct {
				NCtxTrain *float64 `json:"n_ctx_train"`
			} `json:"meta"`
		} `json:"data"`
	}
	var out listing
	if json.Unmarshal(body, &l) != nil {
		return out
	}
	for _, d := range l.Data {
		id := modelID(d.ID)
		if id == "" {
			continue
		}
		out.ids = append(out.ids, id)
		if d.Meta != nil {
			if n := intp(d.Meta.NCtxTrain); n != nil && *n > 0 {
				if out.train == nil {
					out.train = map[string]int{}
				}
				out.train[id] = *n
			}
		}
	}
	return out
}

// isRouterState is whether an answer is LocalAI's router's /router/state:
// an object whose hosts, live and recent are lists.
func isRouterState(body []byte) bool {
	var m map[string]json.RawMessage
	if json.Unmarshal(body, &m) != nil {
		return false
	}
	for _, k := range []string{"hosts", "live", "recent"} {
		if v := bytes.TrimSpace(m[k]); len(v) == 0 || v[0] != '[' {
			return false
		}
	}
	return true
}

type verdict int

const (
	verified verdict = iota
	unreachable
	mismatched
	slow // the router's port took longer than requestTimeout to answer /router/state
)

// verify checks that a server is the kind expected before anything else is
// sent to it. The first request is GET /v1/models, which every model server
// answers without loading anything; only a matching answer lets other paths
// through. Ollama's list looks like any OpenAI server's, so it must also
// answer /api/version, which is only asked once the list has shown it isn't
// swap.py (whose entries carry `loaded`). Hermes's llama.cpp answers 401
// without its key; the client reads the key then and asks again. The Mac's
// router forwards /v1/models as a model call, so it's asked only for
// /router/state, which it answers in milliseconds. An answer that doesn't
// come in time is slow: an old swap.py there would be loading a model for
// it, and asked again it would load one again.
func verify(ctx context.Context, cl *client) (verdict, listing) {
	if cl.kind == KindRouter {
		status, body, err := cl.get(ctx, "/router/state", "")
		switch {
		case err != nil && ctx.Err() == nil && timedOut(err):
			return slow, listing{}
		case err != nil:
			return unreachable, listing{}
		case status != 200 || !isRouterState(body):
			return mismatched, listing{}
		}
		return verified, listing{}
	}
	status, body, err := cl.get(ctx, "/v1/models", "")
	if err != nil {
		return unreachable, listing{}
	}
	if status != 200 || shapeOf(body) != cl.kind {
		return mismatched, listing{}
	}
	l := modelIDs(body)
	if cl.kind == KindOllama {
		status, body, err := cl.get(ctx, "/api/version", "")
		if err != nil {
			return unreachable, listing{}
		}
		var v struct {
			Version string `json:"version"`
		}
		if status != 200 || json.Unmarshal(body, &v) != nil || v.Version == "" {
			return mismatched, listing{}
		}
	}
	return verified, l
}

// timedOut is whether a request gave up waiting for its answer.
func timedOut(err error) bool {
	var ne net.Error
	return errors.As(err, &ne) && ne.Timeout()
}

// hostPort is an address's host and port, with every loopback name
// (localhost, 127.0.0.1, [::1]) as 127.0.0.1: for telling whether a
// configured engine is one of the loopback candidates, and which engine a
// router host is.
func hostPort(raw string) string {
	u, err := url.Parse(raw)
	if err != nil {
		return raw
	}
	host, port := strings.ToLower(u.Hostname()), u.Port()
	if isLoopback(raw) {
		host = "127.0.0.1"
	}
	if port == "" {
		port = map[string]string{"https": "443"}[u.Scheme]
		if port == "" {
			port = "80"
		}
	}
	return net.JoinHostPort(host, port)
}

// modelID is a model id fit to publish. A llama-server started without
// --alias names its model by the weights' path (/Users/<account>/…/x.gguf,
// C:\…\x.gguf), so an id that is a path keeps only its file name. Ollama's
// names (hf.co/<user>/<repo>:<tag>) aren't paths and stay whole.
func modelID(s string) string {
	path := strings.HasPrefix(s, "/") || strings.HasPrefix(s, "~") || strings.Contains(s, `\`) ||
		(len(s) > 2 && s[1] == ':' && (s[2] == '/' || s[2] == '\\'))
	if path {
		if i := strings.LastIndexAny(s, `/\`); i >= 0 {
			s = s[i+1:]
		}
	}
	return clip(s, 128)
}

// isLoopback is whether an engine runs on this machine, so the model file its
// server names can be looked at here.
func isLoopback(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	h := strings.ToLower(u.Hostname())
	if h == "localhost" {
		return true
	}
	ip := net.ParseIP(h)
	return ip != nil && ip.IsLoopback()
}
