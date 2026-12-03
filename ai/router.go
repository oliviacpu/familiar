package ai

import (
	"context"
	"encoding/json"
	"strconv"
	"strings"
	"time"
)

// LocalAI's router on the Mac (127.0.0.1:11430) sends each model call to the
// server that has the model, on this Mac or another machine, and keeps the
// last 200 in /router/state. That's the only path Familiar asks it for: it
// forwards any other path as a model call. Its calls give Ollama, which
// reports nothing live itself, a phase (reading until the first token, then
// writing), and every engine on this Mac the router's record of its
// requests. Calls to other machines are left to the Familiar there.

const routerIdle = 15 * time.Second

type routerAnswer struct {
	Now   *float64 `json:"now"` // its clock, epoch milliseconds
	Hosts []struct {
		Key       string   `json:"key"`
		Origin    string   `json:"origin"`
		Down      bool     `json:"down"`
		DownSince *float64 `json:"downSince"`
		LastError *string  `json:"lastError"`
	} `json:"hosts"`
	Live   []routerCall `json:"live"`
	Recent []routerCall `json:"recent"`
}

// routerCall is one call in /router/state, the parts Familiar uses: what
// calls.go publishes, clipped there. The fields added for that are read
// leniently (text, number), so a change to one never stops the rest being
// read. Of the reply, only its character counts (out) are there.
type routerCall struct {
	ID        *float64 `json:"id"`
	Start     *float64 `json:"start"` // epoch milliseconds, its clock
	Host      string   `json:"host"`
	Model     *string  `json:"model"`
	Effort    *string  `json:"effort"`
	Fallback  text     `json:"fallback"`
	Status    *float64 `json:"status"`
	First     *float64 `json:"first"`
	End       *float64 `json:"end"`
	Error     text     `json:"error"`
	Finish    *string  `json:"finish"`
	Method    text     `json:"method"`
	Path      text     `json:"path"`
	Agent     text     `json:"agent"`
	Requested text     `json:"requested"`
	Events    number   `json:"events"`
	Bytes     number   `json:"bytes"`
	Sampled   text     `json:"sampled"`
	Out       replyOut `json:"out"`
	Usage     *struct {
		Prompt   *float64 `json:"prompt"` // cached ones included
		Cached   *float64 `json:"cached"`
		Output   *float64 `json:"output"`
		PromptMs *float64 `json:"promptMs"`
		DecodeMs *float64 `json:"decodeMs"`
	} `json:"usage"` // with LocalAI's request timings; null until the reply reports any
}

func (q routerCall) id() int64 {
	if q.ID == nil || *q.ID < 0 {
		return 0
	}
	return int64(*q.ID)
}

func (q routerCall) failed() bool {
	return q.Error.set || (q.Status != nil && *q.Status >= 400)
}

// routerTrack is what's kept between reads of the router.
type routerTrack struct {
	primed            bool
	counted           map[int64]bool // finished calls already counted
	top               int64          // the newest call's number at the last read
	fallbacks, errors int64
	busy              map[*engine]bool // engines with a routed call running at the last read
}

// routed is the router's last read, for the engines it sends calls to.
type routed struct {
	origins      map[string]string // host key → its origin's host and port
	live, recent []routerCall
	off          time.Duration // the router's clock ahead of ours
}

func msTime(ms float64, off time.Duration) time.Time {
	return time.UnixMilli(int64(ms)).Add(-off)
}

// refreshRouter reads /router/state: calls in flight and since it started,
// fallbacks and errors among the calls it finished since the last read,
// hosts that are down, and the newest call's time to its first token. It's
// read every 15 s, and every second while a call runs. Once its port answers
// /router/state like something else, it's asked nothing ever again
// (markNotRouter).
func (c *Collector) refreshRouter(ctx context.Context, e *engine, onLive func(LiveUpdate)) time.Duration {
	now := c.now()
	t := &e.rt
	rv := Router{URL: e.cl.url(), State: StateOff, Fallbacks: t.fallbacks, Errors: t.errors}
	const notRouter = "doesn't answer like LocalAI's router"
	if c.isNotRouter(e.cfg) {
		rv.Note = notRouter
		c.setRouter(e, rv, nil, now, onLive)
		c.noteCalls(now, nil, nil, false)
		return c.reprobe
	}
	var a routerAnswer
	status, body, err := e.cl.get(ctx, "/router/state", "")
	switch {
	case err != nil:
		rv.Note = "not answering"
	case status != 200 || !isRouterState(body) || json.Unmarshal(body, &a) != nil:
		rv.Note = notRouter
		c.markNotRouter(e.cfg)
		c.logf("ai: %s doesn't answer like LocalAI's router; asking it nothing else", e.cl.url())
	}
	if rv.Note != "" {
		c.setRouter(e, rv, nil, now, onLive)
		c.noteCalls(now, nil, nil, false)
		return c.routerIdle
	}

	var off time.Duration
	if a.Now != nil {
		off = e.skewOf(ptr(*a.Now/1000), now)
	}
	var top int64
	var newest *routerCall
	for _, list := range [][]routerCall{a.Live, a.Recent} {
		for i, q := range list {
			id := q.id()
			top = max(top, id)
			if q.First != nil && q.Start != nil && (newest == nil || id > newest.id()) {
				newest = &list[i]
			}
		}
	}
	if top < t.top { // it started again: its numbers start again too
		t.counted = nil
	}
	t.top = top
	ids := map[int64]bool{}
	for _, q := range a.Recent {
		id := q.id()
		if id <= 0 {
			continue
		}
		ids[id] = true
		if !t.primed || t.counted[id] { // what it did before Familiar started isn't counted
			continue
		}
		if q.Fallback.set {
			t.fallbacks++
		}
		if q.failed() {
			t.errors++
		}
	}
	t.counted, t.primed = ids, true

	rv.State, rv.Live, rv.Fallbacks, rv.Errors = StateIdle, len(a.Live), t.fallbacks, t.errors
	if len(a.Live) > 0 {
		rv.State = StateBusy
	}
	if top > 0 {
		rv.Calls = &top
	}
	if newest != nil && *newest.First >= *newest.Start {
		rv.TTFT = fin(round((*newest.First-*newest.Start)/1000, 3))
	}
	r := &routed{origins: map[string]string{}, live: a.Live, recent: a.Recent, off: off}
	for _, h := range a.Hosts {
		rh := RouterHost{Key: short(h.Key), Origin: short(h.Origin), Down: h.Down}
		if h.DownSince != nil {
			ds := msTime(*h.DownSince, off)
			rh.DownSince = &ds
		}
		if h.Down {
			rv.HostsDown++
			if h.LastError != nil {
				rh.Error = oneLine(*h.LastError, 80)
			}
		}
		rv.Hosts = append(rv.Hosts, rh)
		if h.Key != "" && h.Origin != "" {
			r.origins[h.Key] = hostPort(h.Origin)
		}
	}
	seen := now
	rv.SeenAt = &seen
	c.setRouter(e, rv, r, now, onLive)
	c.noteCalls(now, r.calls(a.Live, maxCalls), r.calls(a.Recent, maxCalls), true)
	if len(a.Live) > 0 {
		return c.poll
	}
	return c.routerIdle
}

// setRouter publishes a read of the router, and tells onLive (through the
// router's read, once stored) about calls running on, and just finished on,
// engines that report nothing live themselves (Ollama). Such an engine's view
// takes a call that just finished before onLive hears of it.
func (c *Collector) setRouter(e *engine, rv Router, r *routed, now time.Time, onLive func(LiveUpdate)) {
	c.mu.Lock()
	c.router, c.routed = &rv, r
	type target struct {
		e   *engine
		url string
	}
	var targets []target
	for _, x := range c.engines {
		if x.samp == nil && x.cfg.Kind != KindRouter {
			if v, ok := c.views[x]; ok {
				targets = append(targets, target{x, v.URL})
			}
		}
	}
	c.mu.Unlock()
	t := &e.rt
	if t.busy == nil {
		t.busy = map[*engine]bool{}
	}
	for _, x := range targets {
		var l *Live
		keys := r.keysFor(x.url)
		if r != nil {
			l = r.liveOn(keys)
		}
		switch {
		case l != nil:
			t.busy[x.e] = true
			if onLive != nil {
				e.out = append(e.out, LiveUpdate{Engine: x.e.cfg.Name, At: now, Live: *l})
			}
		case t.busy[x.e]:
			delete(t.busy, x.e)
			c.restate(x.e, now)
			if onLive != nil {
				u := LiveUpdate{Engine: x.e.cfg.Name, At: now, Live: Live{Phase: PhaseIdle}}
				if recs := r.requests(keys, false); len(recs) > 0 {
					u.Ended = &recs[0]
				}
				e.out = append(e.out, u)
			}
		}
	}
}

// restate gives an engine that reports nothing live itself its view again
// with the router's newest calls in it: its last request, and its speeds.
// The router's read holds the router's lock; this takes the engine's, which
// is never held while asking for the router's.
func (c *Collector) restate(e *engine, now time.Time) {
	e.mu.Lock()
	defer e.mu.Unlock()
	c.mu.Lock()
	v, ok := c.views[e]
	c.mu.Unlock()
	if !ok {
		return
	}
	v.Recent, v.Last, v.Rates = nil, nil, nil
	c.finishView(e, &v, now)
	c.publish(e, v)
}

// keysFor is the router's hosts that are the server at url, which must be on
// this machine: localhost, 127.0.0.1 and [::1] are the same.
func (r *routed) keysFor(raw string) map[string]bool {
	if r == nil || !isLoopback(raw) {
		return nil
	}
	want := hostPort(raw)
	keys := map[string]bool{}
	for k, o := range r.origins {
		if o == want {
			keys[k] = true
		}
	}
	return keys
}

// liveOn is what the newest call running on those hosts is doing: reading
// the prompt until its first token, then writing.
func (r *routed) liveOn(keys map[string]bool) *Live {
	if r == nil || len(keys) == 0 {
		return nil
	}
	var q *routerCall
	for i := range r.live {
		if keys[r.live[i].Host] && r.live[i].Start != nil && (q == nil || r.live[i].id() > q.id()) {
			q = &r.live[i]
		}
	}
	if q == nil {
		return nil
	}
	cur := Request{Source: SourceRouter, Model: modelID(short(deref(q.Model))), Start: msTime(*q.Start, r.off), Effort: finish(deref(q.Effort))}
	l := &Live{Phase: PhasePrefill, Current: &cur, Note: "from the router"}
	if q.First != nil {
		l.Phase = PhaseDecode
		if *q.First >= *q.Start {
			cur.TTFT = fin(round((*q.First-*q.Start)/1000, 3))
		}
	}
	return l
}

// requests are the calls those hosts finished, newest first, as records:
// with the reply's token counts and timings when the router has them. With
// timed, only those that do.
func (r *routed) requests(keys map[string]bool, timed bool) []Request {
	if r == nil || len(keys) == 0 {
		return nil
	}
	var out []Request
	for _, q := range r.recent {
		if !keys[q.Host] || q.Start == nil || q.End == nil || q.failed() {
			continue
		}
		rec := r.request(q)
		if timed && rec.PromptMs == nil && rec.DecodeMs == nil {
			continue
		}
		out = append(out, rec)
	}
	return out
}

func (r *routed) request(q routerCall) Request {
	end := msTime(*q.End, r.off)
	out := Request{Source: SourceRouter, Model: modelID(short(deref(q.Model))), Start: msTime(*q.Start, r.off), End: &end,
		Finish: finish(deref(q.Finish)), Effort: finish(deref(q.Effort)), Status: notOK(q.Status), API: apiOf(callPath(q.Path.s)),
		key: "router|" + strconv.FormatInt(q.id(), 10) + "|" + strconv.FormatFloat(*q.Start, 'f', -1, 64)}
	if q.First != nil && *q.First >= *q.Start {
		out.TTFT = fin(round((*q.First-*q.Start)/1000, 3))
		out.firstToken = msTime(*q.First, r.off)
	}
	if u := q.Usage; u != nil {
		out.Prompt, out.Cached, out.Output, out.PromptMs, out.DecodeMs = intp(u.Prompt), intp(u.Cached), intp(u.Output), u.PromptMs, u.DecodeMs
		read := u.Prompt
		if u.Prompt != nil && u.Cached != nil {
			read = ptr(max(0, *u.Prompt-*u.Cached))
		}
		out.Prefill, out.Decode = perSecond(read, u.PromptMs), perSecond(u.Output, u.DecodeMs)
		if read != nil && u.PromptMs != nil && *u.PromptMs > 0 {
			out.readTok, out.readSec = *read, *u.PromptMs/1000
		}
		if u.Output != nil && u.DecodeMs != nil && *u.DecodeMs > 0 {
			out.outTok, out.outSec = *u.Output, *u.DecodeMs/1000
		}
		if u.Prompt != nil && *u.Prompt > 0 && u.Cached != nil {
			out.CacheHit = fin(round(100**u.Cached / *u.Prompt, 1))
		}
	}
	return out
}

// notOK is an HTTP status that isn't 2xx, or nil.
func notOK(status *float64) *int {
	if n := intp(status); n != nil && (*n < 200 || *n > 299) {
		return n
	}
	return nil
}

// oneLine keeps a message to one short line.
func oneLine(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if r := []rune(s); len(r) > n {
		return string(r[:n-1]) + "…"
	}
	return s
}
