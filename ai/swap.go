package ai

import (
	"context"
	"encoding/json"
	"math"
	"strconv"
	"time"
)

// Behind a front: which server runs the loaded model.
const (
	BackendPolyStrata = "polystrata"
	BackendLlama      = "llama"
	BackendMLX        = "mlx"
)

// swapAnswer is swap.py's GET /swap.
type swapAnswer struct {
	Current  *string      `json:"current"`
	Swapping bool         `json:"swapping"`
	Models   []string     `json:"models"`
	Default  *string      `json:"default"`
	Paused   bool         `json:"paused"`
	Now      *float64     `json:"now"` // its clock, epoch milliseconds
	Requests []frontReq   `json:"requests"`
	Totals   *frontTotals `json:"totals"` // with LocalAI's request timings; an older front has none
}

// frontReq is one of the front's records of its last requests. Its start,
// model, effort and budget are there from when it arrives; the rest is
// LocalAI's request timings, from the reply as it ended, all null on an older
// front, and the timings null where the server gave none (mlx-lm). Its path
// isn't read.
type frontReq struct {
	Start     *float64 `json:"start"` // epoch milliseconds, its clock
	Model     *string  `json:"model"`
	Effort    *string  `json:"effort"`
	Budget    *float64 `json:"budget"`
	Status    *float64 `json:"status"`
	FirstMs   *float64 `json:"first_ms"` // from its start to the reply's first byte
	End       *float64 `json:"end"`      // epoch milliseconds, its clock
	Prompt    *float64 `json:"prompt"`   // cached ones included
	Cached    *float64 `json:"cached"`
	Output    *float64 `json:"output"`
	PromptMs  *float64 `json:"prompt_ms"`
	DecodeMs  *float64 `json:"decode_ms"`
	PromptTPS *float64 `json:"prompt_tps"` // uncached prompt tokens a second
	DecodeTPS *float64 `json:"decode_tps"`
	Finish    *string  `json:"finish"`
	Complete  *bool    `json:"complete"` // false: the reply was cut off
}

// frontTotals are the front's sums since it started: of every request, and
// (timed) of those that carried timings.
type frontTotals struct {
	Since    *float64 `json:"since"` // epoch milliseconds, its clock
	Requests *float64 `json:"requests"`
	Prompt   *float64 `json:"prompt"`
	Cached   *float64 `json:"cached"`
	Output   *float64 `json:"output"`
	PromptMs *float64 `json:"prompt_ms"`
	DecodeMs *float64 `json:"decode_ms"`
	Timed    *struct {
		Requests *float64 `json:"requests"`
		Prompt   *float64 `json:"prompt"`
		Cached   *float64 `json:"cached"`
		Output   *float64 `json:"output"`
		PromptMs *float64 `json:"prompt_ms"`
		DecodeMs *float64 `json:"decode_ms"`
	} `json:"timed"`
}

// statsAnswer is swap.py's GET /stats. gpu is null where there's no nvidia-smi.
type statsAnswer struct {
	GPU *struct {
		Name     string   `json:"name"`
		Util     *float64 `json:"util"`
		MemUsed  *float64 `json:"memUsed"`
		MemTotal *float64 `json:"memTotal"`
		Power    *float64 `json:"power"`
		Temp     *float64 `json:"temp"`
	} `json:"gpu"`
	Active *float64 `json:"active"`
}

// frontState is what's kept between reads of a front.
type frontState struct {
	backend    string // for the model in backendFor
	backendFor string
	props      *props
	propsAt    time.Time
	propsFor   string
	stats      statsAnswer // /stats, read at the idle pace (it runs nvidia-smi)
	statsAt    time.Time
	maxContext *float64             // PolyStrata's /health
	polySlots  []slot               // PolyStrata's /slots, read at the idle pace, for how full its window is
	requests   []Request            // the front's own records, on our clock
	used       map[string]time.Time // those already matched to a sampled request, by key, with their start
	ttft       map[string]float64   // and that request's time to first token, where the sampler saw it
	own        *Totals              // the server's own totals, from its last read that gave them, for the model loaded now
	noMetrics  bool                 // the llama-server behind answers /metrics 404 or 501: started without --metrics
}

// sampledFirst gives the front's records that have no time to first token of
// their own (no first_ms, or one before the prompt was read: an empty first
// delta, which frontRequests drops) the one the sampler saw for the same
// request. The front's own, timed from the request's arrival, is never
// replaced: the sampler's is good only to within a poll.
func (fs *frontState) sampledFirst() {
	for i := range fs.requests {
		q := &fs.requests[i]
		if s, ok := fs.ttft[q.key]; ok && q.TTFT == nil {
			q.TTFT, q.firstToken = &s, q.Start.Add(time.Duration(s*float64(time.Second)))
		}
	}
}

// refreshFront reads a swap.py front. /swap every read; /stats, /health and
// (PolyStrata) /slots at the idle pace; and while a model is loaded, what the
// sampler needs from the server behind: PolyStrata's /metrics, or
// llama-server's /slots and /metrics, or the MLX server's /slots. A front
// answers /health, /slots, /metrics and /props itself (503, or an idle slot)
// when nothing is loaded, and never loads a model for them.
func (c *Collector) refreshFront(ctx context.Context, e *engine, now time.Time, v *Engine, onLive func(LiveUpdate)) (time.Duration, error) {
	status, body, err := e.cl.get(ctx, "/swap", "")
	if err != nil {
		return c.idle, err
	}
	var sw swapAnswer
	if status != 200 || json.Unmarshal(body, &sw) != nil {
		return c.idle, errUnexpected
	}
	fs := &e.front
	off := e.skewOf(secs(sw.Now), now)
	fs.requests = frontRequests(sw, off)
	fs.sampledFirst()
	slow := now.Sub(fs.statsAt) >= c.idle-c.poll/2
	active, quiet := false, false // quiet: the front says nothing runs
	if slow {
		var st statsAnswer
		if status, body, err := e.cl.get(ctx, "/stats", ""); err == nil && status == 200 && json.Unmarshal(body, &st) == nil {
			fs.stats = st
			active = num(st.Active) > 0
			quiet = st.Active != nil && !active
		}
		fs.statsAt = now
	}
	if g := fs.stats.GPU; g != nil {
		v.GPU = &GPU{Name: short(g.Name), Util: g.Util, MemUsed: g.MemUsed, MemTotal: g.MemTotal, Power: g.Power, Temp: g.Temp}
	}

	cur, def := deref(sw.Current), deref(sw.Default)
	for _, id := range sw.Models {
		v.Models = append(v.Models, Model{ID: id, Loaded: id == cur, Default: id == def})
	}
	v.Model = cur
	switch {
	case sw.Paused:
		v.State = StatePaused
	case sw.Swapping:
		v.State = StateLoading
	case cur == "":
		v.State = StateUnloaded
	default:
		v.State = StateIdle
		v.Busy = active
	}
	if cur == "" || sw.Swapping || sw.Paused {
		c.unloaded(e, now, onLive)
	} else {
		c.readBackend(ctx, e, now, v, cur, slow, quiet, onLive)
	}
	// The front's counts, kept across models, win over the server's own,
	// which start again with each model: the counters stay counters. The
	// server's own, as last read, stay the lifetime means' (lifetime).
	v.own, v.noMetrics = fs.own, fs.noMetrics
	if t := frontTotalsOf(sw.Totals, off); t != nil {
		v.Totals = t
	}
	return c.next(e, now, active), nil
}

// unloaded tells the sampler nothing is loaded: whatever ran is over.
func (c *Collector) unloaded(e *engine, now time.Time, onLive func(LiveUpdate)) {
	if e.front.backendFor != "" {
		e.front.backend, e.front.backendFor = "", ""
		e.book.forget()
	}
	c.live(e, now, e.samp.unloaded(now), onLive)
}

// readBackend reads the server behind a front, which /health names:
// PolyStrata's gives its window and service, llama-server's and MLX's only a
// status, and only llama-server answers /props. quiet is the front saying
// nothing runs: a request whose slot can't be read is over.
func (c *Collector) readBackend(ctx context.Context, e *engine, now time.Time, v *Engine, cur string, slow, quiet bool, onLive func(LiveUpdate)) {
	fs := &e.front
	if fs.backendFor != cur { // another model, another server: its counters and tasks start again
		fs.backend, fs.props, fs.maxContext, fs.polySlots, fs.own, fs.noMetrics = "", nil, nil, nil, nil, false
		e.book.forget()
		e.book.changeModel(now, cur)
		e.engineRecs = nil
		c.live(e, now, e.samp.finish(now), onLive)
		e.samp.task = nil
		slow = true
	}
	if slow || fs.backend == "" {
		status, body, err := e.cl.get(ctx, "/health", "")
		if err != nil {
			c.observe(e, c.now(), nil, cur, onLive)
			return
		}
		var h struct {
			Loaded     json.RawMessage `json:"loaded"`
			MaxContext *float64        `json:"max_context"`
			Service    string          `json:"service"`
		}
		_ = json.Unmarshal(body, &h)
		if status == 503 {
			v.State = StateLoading
			return
		}
		if status != 200 {
			return
		}
		if string(h.Loaded) == "null" { // unloaded between /swap and now
			v.State, v.Model = StateUnloaded, ""
			for i := range v.Models {
				v.Models[i].Loaded = false
			}
			c.unloaded(e, now, onLive)
			return
		}
		fs.maxContext = h.MaxContext
		if h.MaxContext != nil || h.Service == "strata" {
			fs.backend = BackendPolyStrata
		}
	}
	// mlx_lm.server has no /props. A server taken for it is asked again once a
	// minute, in case it was a llama-server whose /props failed once.
	stale := now.Sub(fs.propsAt) >= slowEvery
	if (fs.backend != BackendMLX && (fs.props == nil || fs.propsFor != cur || stale)) || (fs.backend == BackendMLX && stale) {
		if status, body, err := e.cl.get(ctx, "/props", ""); err == nil {
			p, ok := parseProps(body)
			switch {
			case status == 200 && ok:
				fs.props, fs.propsFor, fs.propsAt = p, cur, now
				if fs.backend == "" || fs.backend == BackendMLX {
					fs.backend = BackendLlama
				}
			case fs.backend == "" || fs.backend == BackendMLX:
				fs.backend, fs.propsAt = BackendMLX, now
			}
		}
	}
	fs.backendFor = cur
	v.Backend = fs.backend
	e.samp.server = map[string]string{BackendPolyStrata: "PolyStrata", BackendLlama: "llama-server", BackendMLX: "the MLX server"}[fs.backend]
	e.samp.sized = fs.backend != BackendMLX // what the MLX server's n_prompt_tokens means isn't known

	var sl *slot
	switch fs.backend {
	case BackendPolyStrata:
		if slow || fs.polySlots == nil {
			if status, body, err := e.cl.get(ctx, "/slots", ""); err == nil && status == 200 {
				fs.polySlots, _ = parseSlots(body)
			}
		}
		c.applyLlama(e, v, llamaRead{props: fs.props, slots: fs.polySlots, slotsOK: fs.polySlots != nil}, cur)
		if v.Context != nil && v.Context.Window == nil && fs.maxContext != nil {
			v.Context = contextOf(intp(fs.maxContext), v.Context.Used)
		}
		status, body, err := e.cl.get(ctx, "/metrics", "application/json")
		at := c.now()
		if err == nil && status == 200 {
			if m, ok := parsePoly(body); ok {
				applyPoly(e, v, m, cur, e.skewOf(m.Time, at))
				sl = polystrataSlot(m)
			}
		}
		if v.Totals != nil { // a read that failed keeps the last one's
			fs.own = v.Totals
		}
		c.observe(e, at, sl, cur, onLive)
	case BackendLlama:
		r := c.readLlama(ctx, e.cl, fs.props)
		c.applyLlama(e, v, r, cur)
		switch {
		case v.Totals != nil:
			fs.own, fs.noMetrics = v.Totals, false
		case r.promStatus == 404 || r.promStatus == 501: // llama-server without --metrics answers 501
			fs.own, fs.noMetrics = nil, true
		} // any other failed read keeps the last one's
		c.count(e, r.promAt, r.prom)
		sl = followed(r, e.samp)
		c.observe(e, r.slotsAt, sl, cur, onLive)
	case BackendMLX:
		r := llamaRead{}
		if status, body, err := e.cl.get(ctx, "/slots", ""); err == nil && status == 200 {
			r.slots, r.slotsOK = parseSlots(body)
		}
		r.slotsAt = c.now()
		c.applyLlama(e, v, r, cur)
		sl = followed(r, e.samp)
		c.observe(e, r.slotsAt, sl, cur, onLive)
	default:
		return
	}
	if sl == nil && quiet {
		c.live(e, now, e.samp.abandon(), onLive)
	}
}

// followed is the slot the sampler follows, or nil when /slots didn't answer.
func followed(r llamaRead, s *sampler) *slot {
	if !r.slotsOK {
		return nil
	}
	return pickSlot(r.slots, s.task)
}

// count takes a read of llama-server's counters: their growth goes to the
// 10-minute means and to the request running.
func (c *Collector) count(e *engine, now time.Time, prom map[string]float64) {
	if cnt, ok := countersOf(prom); ok {
		if d, grew := e.book.step(now, cnt); grew {
			e.samp.count(d)
		}
	}
}

// applyPoly takes PolyStrata's own figures: its version, totals, last
// requests, queue, and how full its window is while it runs. off is its
// clock ahead of ours.
func applyPoly(e *engine, v *Engine, m *polyMetrics, model string, off time.Duration) {
	if m.Engine != nil && m.Engine.Version != "" && v.Version == "" {
		v.Version = short(m.Engine.Version)
	}
	v.Totals = polyTotals(m, off)
	e.engineRecs = polyRequests(m, model, off)
	e.queued = intp(m.Live.Queued)
	if m.Live.State == "reading" || m.Live.State == "generating" {
		used := num(m.Live.PromptTokens) + num(m.Live.Generated)
		if v.Context != nil && used > 0 {
			v.Context = contextOf(v.Context.Window, &used)
		}
	}
	if v.Context == nil && m.Engine != nil && m.Engine.MaxContext != nil {
		v.Context = contextOf(intp(m.Engine.MaxContext), nil)
	}
}

// frontRequests are the front's records of its last requests, on our clock
// (its own runs off ahead of ours), each known by the start it gave. With
// LocalAI's request timings, a record that has prompt_ms and decode_ms is
// timed, and its speeds count; one cut off (complete false) or failed is
// kept with its counts and never counted.
func frontRequests(sw swapAnswer, off time.Duration) []Request {
	var out []Request
	for _, r := range sw.Requests {
		if r.Start == nil {
			continue
		}
		model := deref(r.Model)
		q := Request{Source: SourceFront, Model: model, Start: msTime(*r.Start, off), Effort: finish(deref(r.Effort)), Budget: intp(r.Budget),
			Prompt: intp(r.Prompt), Cached: intp(r.Cached), Output: intp(r.Output), PromptMs: atLeast0(r.PromptMs), DecodeMs: atLeast0(r.DecodeMs),
			Finish: finish(deref(r.Finish)), Incomplete: r.Complete != nil && !*r.Complete, Status: notOK(r.Status),
			key: "front|" + strconv.FormatFloat(*r.Start, 'f', -1, 64) + "|" + model}
		if r.End != nil {
			end := msTime(*r.End, off)
			q.End = &end
		}
		// first_ms is when the reply's first bytes came. A server that sends an
		// empty first delta sends it before reading the prompt: a first_ms
		// below prompt_ms is no first token, and is left out.
		if ms := atLeast0(r.FirstMs); ms != nil && (q.PromptMs == nil || *ms >= *q.PromptMs) {
			q.TTFT = fin(round(*ms/1000, 3))
			q.firstToken = q.Start.Add(time.Duration(*ms * float64(time.Millisecond)))
		}
		if q.Prompt != nil && *q.Prompt > 0 && q.Cached != nil {
			q.CacheHit = fin(round(100*float64(*q.Cached)/float64(*q.Prompt), 1))
		}
		failed := r.Status != nil && *r.Status >= 400
		if q.End != nil && q.timed() && !q.Incomplete && !failed {
			read := r.Prompt
			if r.Prompt != nil && r.Cached != nil {
				read = ptr(max(0, *r.Prompt-*r.Cached))
			}
			q.Prefill, q.Decode = perSecond(read, q.PromptMs), perSecond(r.Output, q.DecodeMs)
			if tps := atLeast0(r.PromptTPS); tps != nil {
				q.Prefill = fin(round(*tps, 1))
			}
			if tps := atLeast0(r.DecodeTPS); tps != nil {
				q.Decode = fin(round(*tps, 1))
			}
			if read != nil && *q.PromptMs > 0 {
				q.readTok, q.readSec = *read, *q.PromptMs/1000
			}
			if r.Output != nil && *q.DecodeMs > 0 {
				q.outTok, q.outSec = *r.Output, *q.DecodeMs/1000
			}
		}
		out = append(out, q)
	}
	return out
}

// frontTotalsOf are the front's totals on our clock. Where the lifetime
// means come from them (lifetime), it's from those of the timed requests
// (Totals.Timed), never from all of them: a request without timings adds
// tokens and no time.
func frontTotalsOf(t *frontTotals, off time.Duration) *Totals {
	if t == nil {
		return nil
	}
	out := &Totals{Requests: int64p(t.Requests), PromptTokens: int64p(t.Prompt), CachedTokens: int64p(t.Cached), OutputTokens: int64p(t.Output),
		PromptSeconds: secs(t.PromptMs), DecodeSeconds: secs(t.DecodeMs)}
	if t.Prompt != nil && t.Cached != nil {
		out.ReadTokens = int64p(ptr(max(0, *t.Prompt-*t.Cached)))
	}
	if t.Since != nil && *t.Since > 0 {
		s := msTime(*t.Since, off)
		out.Since = &s
	}
	if d := t.Timed; d != nil {
		out.Timed = &TimedTotals{Requests: int64p(d.Requests), PromptTokens: int64p(d.Prompt), CachedTokens: int64p(d.Cached),
			OutputTokens: int64p(d.Output), PromptSeconds: secs(d.PromptMs), DecodeSeconds: secs(d.DecodeMs)}
	}
	return out
}

// atLeast0 is a figure that can't be negative, or nil.
func atLeast0(p *float64) *float64 {
	if p == nil || *p < 0 || math.IsNaN(*p) || math.IsInf(*p, 0) {
		return nil
	}
	return p
}

func deref(s *string) string {
	if s == nil {
		return ""
	}
	return *s
}
