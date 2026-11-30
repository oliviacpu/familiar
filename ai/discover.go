package ai

import (
	"context"
	"encoding/json"
	"net"
	"net/url"
	"strings"
)

// loopback is where Familiar looks for engines nobody configured: fixed
// ports on this machine, never a scan.
var loopback = []EngineConfig{
	{Name: "ollama", Kind: KindOllama, URL: "http://127.0.0.1:11434"},
	{Name: "front", Kind: KindSwap, URL: "http://127.0.0.1:11435"}, // rgb's
	{Name: "front", Kind: KindSwap, URL: "http://127.0.0.1:18441"}, // the Mac's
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

// modelIDs lists the ids in a /v1/models answer.
func modelIDs(body []byte) []string {
	var l struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if json.Unmarshal(body, &l) != nil {
		return nil
	}
	var ids []string
	for _, d := range l.Data {
		if d.ID != "" {
			ids = append(ids, d.ID)
		}
	}
	return ids
}

type verdict int

const (
	verified verdict = iota
	unreachable
	mismatched
)

// verify checks that a server is the kind expected before anything else is
// sent to it. The first request is always GET /v1/models, which every kind
// answers without loading anything; only a matching answer lets other paths
// through. Ollama's list looks like any OpenAI server's, so it must also
// answer /api/version, which is only asked once the list has shown it isn't
// swap.py (whose entries carry `loaded`).
func verify(ctx context.Context, cl *client) (verdict, []string) {
	status, body, err := cl.get(ctx, "/v1/models", "")
	if err != nil {
		return unreachable, nil
	}
	if status != 200 || shapeOf(body) != cl.kind {
		return mismatched, nil
	}
	ids := modelIDs(body)
	if cl.kind == KindOllama {
		status, body, err := cl.get(ctx, "/api/version", "")
		if err != nil {
			return unreachable, nil
		}
		var v struct {
			Version string `json:"version"`
		}
		if status != 200 || json.Unmarshal(body, &v) != nil || v.Version == "" {
			return mismatched, nil
		}
	}
	return verified, ids
}

// hostPort is an address's host and port, with localhost as 127.0.0.1, for
// telling whether a configured engine is one of the loopback candidates.
func hostPort(raw string) string {
	u, err := url.Parse(raw)
	if err != nil {
		return raw
	}
	host, port := strings.ToLower(u.Hostname()), u.Port()
	if host == "localhost" {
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

// isLoopback is whether an engine runs on this machine, so the model file its
// server names can be looked at here.
func isLoopback(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	h := u.Hostname()
	if h == "localhost" {
		return true
	}
	ip := net.ParseIP(h)
	return ip != nil && ip.IsLoopback()
}
