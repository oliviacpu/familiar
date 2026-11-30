package ai

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// The kinds of server Familiar reads.
const (
	KindSwap        = "swap"         // LocalAI's swap.py model front
	KindOllama      = "ollama"       // Ollama
	KindLlama       = "llama"        // a llama-server on its own
	KindLlamaRouter = "llama-router" // a llama.cpp server in router mode (Hermes's)
	KindLlamaChild  = "llama-child"  // the server a llama.cpp router started for its loaded model
	KindRouter      = "router"       // LocalAI's router on the Mac
)

const (
	requestTimeout = 2 * time.Second
	maxBody        = 4 << 20
)

// allowed is every path Familiar may ask each kind of server for, and nothing
// else is ever sent: swap.py hands any other path to a model, loading its
// default one; a llama.cpp router loads a model it's asked about by name; the
// Mac's router forwards any other path as a model call. Only GET, never a
// query string.
var allowed = map[string]map[string]bool{
	KindSwap:        set("/swap", "/stats", "/v1/models", "/health", "/slots", "/metrics", "/props"),
	KindOllama:      set("/v1/models", "/api/version", "/api/ps", "/api/tags"),
	KindLlama:       set("/v1/models", "/health", "/props", "/slots", "/metrics"),
	KindLlamaRouter: set("/v1/models", "/models", "/health"),
	KindLlamaChild:  set("/props", "/slots", "/metrics"),
	KindRouter:      set("/router/state"),
}

func set(paths ...string) map[string]bool {
	m := map[string]bool{}
	for _, p := range paths {
		m[p] = true
	}
	return m
}

var errNotAllowed = errors.New("not a path Familiar reads")

// client reads one server. Its only request is a GET of an allowed path.
type client struct {
	kind  string
	base  url.URL // scheme and host, nothing else
	http  *http.Client
	auth  *keyFile    // Hermes's key, shared by the clients of its servers
	asked atomic.Bool // this server has answered 401: only then does the key go with its requests
}

func newClient(kind, raw string) (*client, error) {
	if allowed[kind] == nil {
		return nil, fmt.Errorf("unknown kind %q", kind)
	}
	u, err := checkURL(raw)
	if err != nil {
		return nil, err
	}
	return &client{kind: kind, base: *u, http: &http.Client{
		Timeout: requestTimeout,
		Transport: &http.Transport{
			Proxy:                 nil, // straight to the server, whatever HTTP_PROXY says
			MaxIdleConnsPerHost:   2,
			IdleConnTimeout:       30 * time.Second,
			ResponseHeaderTimeout: requestTimeout,
		},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}}, nil
}

// checkURL takes a server's address: http or https and a host, with no path,
// query, fragment or user. Its errors leave the address out, in case it holds
// a password.
func checkURL(raw string) (*url.URL, error) {
	u, err := url.Parse(strings.TrimSpace(raw))
	if err != nil || u.Host == "" {
		return nil, errors.New("should look like http://127.0.0.1:11434")
	}
	if u.User != nil {
		return nil, errors.New("must not hold a user or password")
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return nil, errors.New("must start with http:// or https://")
	}
	if (u.Path != "" && u.Path != "/") || u.RawPath != "" || u.RawQuery != "" || u.ForceQuery || u.Fragment != "" || u.Opaque != "" {
		return nil, errors.New("must be the server alone, without a path or query (http://127.0.0.1:11434, not …/v1)")
	}
	return &url.URL{Scheme: u.Scheme, Host: u.Host}, nil
}

// get asks for one allowed path. A status other than 200 isn't an error: a
// 503 says a front holds no model. The answer is cut off past maxBody. With
// a key file, a 401 reads the key (or reads it again, if the file changed)
// and asks once more with it; from then on the key goes with every request
// to this server, and to no other server until that one answers 401 too.
func (c *client) get(ctx context.Context, path, accept string) (int, []byte, error) {
	if !allowed[c.kind][path] {
		return 0, nil, fmt.Errorf("%s %s: %w", c.kind, path, errNotAllowed)
	}
	status, data, sent, err := c.do(ctx, path, accept)
	if err == nil && status == http.StatusUnauthorized && c.auth != nil {
		c.asked.Store(true)
		if key := c.auth.reload(); key != "" && key != sent {
			status, data, _, err = c.do(ctx, path, accept)
		}
	}
	if err != nil && c.auth != nil {
		err = errors.New(c.auth.scrub(err.Error()))
	}
	return status, data, err
}

// do sends one GET, and says which key went with it.
func (c *client) do(ctx context.Context, path, accept string) (int, []byte, string, error) {
	u := c.base
	u.Path = path
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return 0, nil, "", err
	}
	if accept == "" {
		accept = "application/json"
	}
	req.Header.Set("Accept", accept)
	req.Header.Set("User-Agent", "familiar")
	key := ""
	if c.auth != nil && c.asked.Load() {
		if key = c.auth.current(); key != "" {
			req.Header.Set("Authorization", "Bearer "+key)
		}
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return 0, nil, key, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxBody+1))
	if err == nil && len(data) > maxBody {
		err = errors.New("answer too large")
	}
	return resp.StatusCode, data, key, err
}

// keyFile is a bearer key kept in a JSON file's api_key (Hermes's
// server.json). It's read only once a server has answered 401, and again only
// when the file has changed since. It's never logged, and taken out of any
// error text.
type keyFile struct {
	path string

	mu    sync.Mutex
	key   string
	mtime time.Time
	read  bool
}

func (k *keyFile) current() string {
	k.mu.Lock()
	defer k.mu.Unlock()
	return k.key
}

// reload reads the key if it hasn't been, or if the file changed since, and
// returns it.
func (k *keyFile) reload() string {
	k.mu.Lock()
	defer k.mu.Unlock()
	st, err := os.Stat(k.path)
	if err != nil {
		return k.key
	}
	if k.read && st.ModTime().Equal(k.mtime) {
		return k.key
	}
	k.read, k.mtime = true, st.ModTime()
	data, err := os.ReadFile(k.path)
	if err != nil || len(data) > 1<<20 {
		return k.key
	}
	var f struct {
		APIKey string `json:"api_key"`
	}
	if json.Unmarshal(data, &f) == nil {
		k.key = strings.TrimSpace(f.APIKey)
	}
	return k.key
}

// scrub takes the key out of a message.
func (k *keyFile) scrub(s string) string {
	k.mu.Lock()
	defer k.mu.Unlock()
	if len(k.key) < 4 {
		return s
	}
	return strings.ReplaceAll(s, k.key, "…")
}

func (c *client) url() string { return c.base.String() }
