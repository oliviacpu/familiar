package ai

import (
	"bytes"
	"encoding/json"
	"regexp"
	"strings"
	"time"
)

// The Mac's router's calls, for familiar/<id>/ai/calls: each call in flight
// and the last 30 it finished, as /router/state has them, clipped. Counts,
// names and times only: of a reply, only how many characters it had.

// Calls is familiar/<id>/ai/calls.
type Calls struct {
	V      int          `json:"v"` // 1
	At     time.Time    `json:"at"`
	Live   []RouterCall `json:"live"`
	Recent []RouterCall `json:"recent"` // newest first, at most 30
}

// RouterCall is one call the router carried.
type RouterCall struct {
	ID        int64      `json:"id"`
	Start     time.Time  `json:"start"`
	First     *time.Time `json:"first,omitempty"` // its reply's first byte
	End       *time.Time `json:"end,omitempty"`
	Agent     string     `json:"agent,omitempty"`     // the client's user-agent product: node, claude-cli, opencode
	Method    string     `json:"method,omitempty"`    // POST
	Path      string     `json:"path,omitempty"`      // /v1/messages
	API       string     `json:"api,omitempty"`       // chat, anthropic, responses, ollama or other, from its path
	Requested string     `json:"requested,omitempty"` // the model the client named
	Model     string     `json:"model,omitempty"`     // the model served
	Host      string     `json:"host,omitempty"`      // the router's host key: rgb, mac, mac-mlx, mac-llama
	Effort    string     `json:"effort,omitempty"`
	Fallback  string     `json:"fallback,omitempty"` // why it went to another host
	Status    *int       `json:"status,omitempty"`
	Events    *int64     `json:"events,omitempty"`
	Bytes     *int64     `json:"bytes,omitempty"`
	Finish    string     `json:"finish,omitempty"`
	Out       *CallOut   `json:"out,omitempty"`
	Usage     *CallUsage `json:"usage,omitempty"`
	Error     string     `json:"error,omitempty"`
	Sampled   string     `json:"sampled,omitempty"` // the sampling settings the router added, by name
}

// CallOut is how many characters a reply had of answer and of thinking:
// counts the router took in passing, never the text.
type CallOut struct {
	Text     int64 `json:"text"`
	Thinking int64 `json:"thinking"`
}

// CallUsage is a reply's tokens, and the engine's timings where it gave them.
type CallUsage struct {
	Prompt   *int     `json:"prompt,omitempty"` // cached ones included
	Cached   *int     `json:"cached,omitempty"`
	Output   *int     `json:"output,omitempty"`
	PromptMs *float64 `json:"prompt_ms,omitempty"`
	DecodeMs *float64 `json:"decode_ms,omitempty"`
}

const (
	maxCalls   = 30                     // recent calls published
	callsGap   = 900 * time.Millisecond // at most one message a second
	callsEvery = 60 * time.Second       // and at least one a minute while the router answers
)

// text is a string field read leniently: null is none, and so is anything
// but a string (set says whether it was there and not null). A field the
// router changes never stops its answer being read, which would mark its
// port as something else's for good.
type text struct {
	set bool
	s   string
}

func (t *text) UnmarshalJSON(b []byte) error {
	b = bytes.TrimSpace(b)
	t.set = string(b) != "null"
	var s string
	if json.Unmarshal(b, &s) == nil {
		t.s = s
	}
	return nil
}

// number is a numeric field read leniently, like text.
type number struct{ v *float64 }

func (n *number) UnmarshalJSON(b []byte) error {
	var f float64
	if json.Unmarshal(b, &f) == nil {
		n.v = &f
	}
	return nil
}

// replyOut is a call's out, {text, thinking}, read leniently.
type replyOut struct{ text, thinking *float64 }

func (o *replyOut) UnmarshalJSON(b []byte) error {
	var v struct {
		Text     number `json:"text"`
		Thinking number `json:"thinking"`
	}
	if len(b) > 0 && b[0] == '{' && json.Unmarshal(b, &v) == nil {
		o.text, o.thinking = v.Text.v, v.Thinking.v
	}
	return nil
}

var agentProduct = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*`)

// agentOf is a client's user-agent product: claude-cli for
// claude-cli/2.1.3, at most 32 characters of letters, digits, dots, dashes
// and underscores.
func agentOf(ua string) string {
	return clip(agentProduct.FindString(strings.TrimSpace(ua)), 32)
}

// apiOf is the API a call's path speaks.
func apiOf(path string) string {
	under := func(p string) bool { return path == p || strings.HasPrefix(path, p+"/") }
	switch {
	case path == "":
		return ""
	case under("/v1/chat/completions") || under("/chat/completions"):
		return "chat"
	case under("/v1/messages"):
		return "anthropic"
	case under("/v1/responses") || under("/responses"):
		return "responses"
	case strings.HasPrefix(path, "/api/"):
		return "ollama"
	}
	return "other"
}

var methodWord = regexp.MustCompile(`^[A-Z]{1,10}$`)

// callPath is a call's path as published: without its query string, which
// is the client's to fill, at most 64 characters.
func callPath(p string) string {
	p, _, _ = strings.Cut(p, "?")
	return clip(p, 64)
}

// call is one of the router's calls as published, on our clock.
func (r *routed) call(q routerCall) (RouterCall, bool) {
	if q.Start == nil {
		return RouterCall{}, false
	}
	out := RouterCall{ID: q.id(), Start: msTime(*q.Start, r.off), Agent: agentOf(q.Agent.s), Path: callPath(q.Path.s),
		Requested: modelID(q.Requested.s), Model: modelID(deref(q.Model)), Host: clip(q.Host, 32), Effort: finish(deref(q.Effort)),
		Fallback: oneLine(q.Fallback.s, 80), Finish: finish(deref(q.Finish)), Error: oneLine(q.Error.s, 120), Sampled: clip(q.Sampled.s, 64),
		Status: intp(q.Status), Events: int64p(q.Events.v), Bytes: int64p(q.Bytes.v)}
	if m := strings.ToUpper(strings.TrimSpace(q.Method.s)); methodWord.MatchString(m) {
		out.Method = m
	}
	out.API = apiOf(out.Path)
	if q.First != nil {
		t := msTime(*q.First, r.off)
		out.First = &t
	}
	if q.End != nil {
		t := msTime(*q.End, r.off)
		out.End = &t
	}
	if q.Out.text != nil || q.Out.thinking != nil {
		out.Out = &CallOut{Text: int64(fnum(q.Out.text)), Thinking: int64(fnum(q.Out.thinking))}
	}
	if u := q.Usage; u != nil {
		out.Usage = &CallUsage{Prompt: intp(u.Prompt), Cached: intp(u.Cached), Output: intp(u.Output), PromptMs: atLeast0(u.PromptMs), DecodeMs: atLeast0(u.DecodeMs)}
	}
	return out, true
}

// calls are a list of the router's calls as published, at most n.
func (r *routed) calls(list []routerCall, n int) []RouterCall {
	out := []RouterCall{}
	for _, q := range list {
		if len(out) == n {
			break
		}
		if c, ok := r.call(q); ok {
			out = append(out, c)
		}
	}
	return out
}

// noteCalls keeps the router's calls for Calls, and hands them to OnCalls
// when they changed (at most once a second), and at least once a minute
// while the router answers. A router that stops answering has nothing in
// flight any more: its last calls go once more with none live.
func (c *Collector) noteCalls(now time.Time, live, recent []RouterCall, answered bool) {
	c.mu.Lock()
	prev := c.calls
	if !answered {
		if prev == nil || len(prev.Live) == 0 {
			c.mu.Unlock()
			return
		}
		live, recent = []RouterCall{}, prev.Recent
	}
	sig, _ := json.Marshal(struct{ L, R []RouterCall }{live, recent})
	since := now.Sub(c.callsSent)
	due := (string(sig) != c.callsSig && since >= callsGap) || (answered && since >= callsEvery-c.routerIdle)
	next := &Calls{V: 1, At: now, Live: live, Recent: recent}
	c.calls = next
	if due {
		c.callsSig, c.callsSent = string(sig), now
	}
	c.mu.Unlock()
	if due && c.cfg.OnCalls != nil {
		c.cfg.OnCalls(next)
	}
}

// Calls is the router's calls as last read, or nil before the router has
// answered. Each read makes a new one: don't change it.
func (c *Collector) Calls() *Calls {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.calls
}
