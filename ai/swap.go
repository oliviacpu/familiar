package ai

import (
	"context"
	"encoding/json"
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
	Current  *string    `json:"current"`
	Swapping bool       `json:"swapping"`
	Models   []string   `json:"models"`
	Default  *string    `json:"default"`
	Paused   bool       `json:"paused"`
	Now      *float64   `json:"now"` // its clock, epoch milliseconds
	Requests []frontReq `json:"requests"`
}

type frontReq struct {
	Start  *float64 `json:"start"` // epoch milliseconds, its clock
	Model  *string  `json:"model"`
	Effort *string  `json:"effort"`
	Budget *float64 `json:"budget"`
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
	maxContext *float64       // PolyStrata's /health
	polySlots  []slot         // PolyStrata's /slots, read at the idle pace, for how full its window is
	requests   []Request      // the front's own records, on our clock
	used       map[int64]bool // those already matched to a sampled request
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
	fs.requests = frontRequests(sw, now)
	slow := now.Sub(fs.statsAt) >= c.idle-c.poll/2
	active := false
	if slow {
		var st statsAnswer
		if status, body, err := e.cl.get(ctx, "/stats", ""); err == nil && status == 200 && json.Unmarshal(body, &st) == nil {
			fs.stats = st
			active = num(st.Active) > 0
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
		return c.next(e, now, active), nil
	}
	c.readBackend(ctx, e, now, v, cur, slow, onLive)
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
// status, and only llama-server answers /props.
func (c *Collector) readBackend(ctx context.Context, e *engine, now time.Time, v *Engine, cur string, slow bool, onLive func(LiveUpdate)) {
	fs := &e.front
	if fs.backendFor != cur { // another model, another server: its counters and tasks start again
		fs.backend, fs.props, fs.maxContext, fs.polySlots = "", nil, nil, nil
		e.book.forget()
		e.engineRecs = nil
		c.live(e, now, e.samp.finish(now), onLive)
		e.samp.task = nil
		slow = true
	}
	if slow || fs.backend == "" {
		status, body, err := e.cl.get(ctx, "/health", "")
		if err != nil {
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
	if fs.backend != BackendMLX && (fs.props == nil || fs.propsFor != cur || now.Sub(fs.propsAt) >= slowEvery) {
		if status, body, err := e.cl.get(ctx, "/props", ""); err == nil {
			p, ok := parseProps(body)
			switch {
			case status == 200 && ok:
				fs.props, fs.propsFor, fs.propsAt = p, cur, now
				if fs.backend == "" {
					fs.backend = BackendLlama
				}
			case fs.backend == "":
				fs.backend = BackendMLX // mlx_lm.server has no /props
			}
		}
	}
	fs.backendFor = cur
	v.Backend = fs.backend
	e.samp.server = map[string]string{BackendPolyStrata: "PolyStrata", BackendLlama: "llama-server", BackendMLX: "the MLX server"}[fs.backend]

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
		var sl *slot
		if status, body, err := e.cl.get(ctx, "/metrics", "application/json"); err == nil && status == 200 {
			if m, ok := parsePoly(body); ok {
				applyPoly(e, v, m, cur, now)
				sl, _ = polystrataSlot(m)
			}
		}
		c.observe(e, now, sl, cur, onLive)
	case BackendLlama:
		r := llamaRead{props: fs.props}
		if status, body, err := e.cl.get(ctx, "/slots", ""); err == nil && status == 200 {
			r.slots, r.slotsOK = parseSlots(body)
		}
		if status, body, err := e.cl.get(ctx, "/metrics", "text/plain"); err == nil && status == 200 {
			r.prom = parseProm(body)
		}
		c.applyLlama(e, v, r, cur)
		c.count(e, now, r.prom)
		c.observe(e, now, followed(r, e.samp), cur, onLive)
	case BackendMLX:
		r := llamaRead{}
		if status, body, err := e.cl.get(ctx, "/slots", ""); err == nil && status == 200 {
			r.slots, r.slotsOK = parseSlots(body)
		}
		c.applyLlama(e, v, r, cur)
		c.observe(e, now, followed(r, e.samp), cur, onLive)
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
// requests, queue, and how full its window is while it runs.
func applyPoly(e *engine, v *Engine, m *polyMetrics, model string, now time.Time) {
	if m.Engine != nil && m.Engine.Version != "" && v.Version == "" {
		v.Version = short(m.Engine.Version)
	}
	v.Totals = polyTotals(m, now)
	e.engineRecs = polyRequests(m, model, now)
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

// frontRequests are the front's records of its last requests (start, model,
// effort, budget), on our clock: its own runs ahead or behind ours.
func frontRequests(sw swapAnswer, now time.Time) []Request {
	var off time.Duration
	if sw.Now != nil {
		off = skew(ptr(*sw.Now/1000), now)
	}
	var out []Request
	for _, r := range sw.Requests {
		if r.Start == nil {
			continue
		}
		q := Request{Source: SourceFront, Model: deref(r.Model), Start: time.UnixMilli(int64(*r.Start)).Add(-off),
			Effort: finish(deref(r.Effort)), Budget: intp(r.Budget)}
		out = append(out, q)
	}
	return out
}

func deref(s *string) string {
	if s == nil {
		return ""
	}
	return *s
}
