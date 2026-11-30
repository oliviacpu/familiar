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
	requests   []Request // the front's own records, on our clock
}

// refreshFront reads a swap.py front: /swap and /stats for its state, and
// while a model is loaded, the server behind it. A front answers /health,
// /slots, /metrics and /props itself (503, or an idle slot) when nothing is
// loaded, and never loads a model for them.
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
	var st statsAnswer
	if status, body, err := e.cl.get(ctx, "/stats", ""); err == nil && status == 200 {
		_ = json.Unmarshal(body, &st)
	}
	if g := st.GPU; g != nil {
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
	case num(st.Active) > 0:
		v.State, v.Busy = StateBusy, true
	default:
		v.State = StateIdle
	}
	if cur == "" || sw.Swapping || sw.Paused {
		return c.idle, nil
	}
	c.readBackend(ctx, e, now, v, cur)
	return c.idle, nil
}

// readBackend reads the server behind a front, which /health names:
// PolyStrata's gives its window and service, llama-server's and MLX's only a
// status, and only llama-server answers /props.
func (c *Collector) readBackend(ctx context.Context, e *engine, now time.Time, v *Engine, cur string) {
	fs := &e.front
	status, body, err := e.cl.get(ctx, "/health", "")
	if err != nil {
		return
	}
	var h struct {
		Status     string          `json:"status"`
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
		return
	}
	if fs.backendFor != cur {
		fs.backend, fs.props = "", nil
	}
	if h.MaxContext != nil || h.Service == "strata" {
		fs.backend = BackendPolyStrata
	}
	if fs.props == nil || fs.propsFor != cur || now.Sub(fs.propsAt) >= slowEvery {
		if fs.backend != BackendMLX {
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
	}
	fs.backendFor = cur
	v.Backend = fs.backend

	switch fs.backend {
	case BackendPolyStrata:
		r := llamaRead{props: fs.props}
		if status, body, err := e.cl.get(ctx, "/slots", ""); err == nil && status == 200 {
			r.slots, r.slotsOK = parseSlots(body)
		}
		c.applyLlama(e, v, r, cur)
		if v.Context != nil && v.Context.Window == nil && h.MaxContext != nil {
			v.Context = contextOf(intp(h.MaxContext), v.Context.Used)
		}
		if status, body, err := e.cl.get(ctx, "/metrics", "application/json"); err == nil && status == 200 {
			if m, ok := parsePoly(body); ok {
				applyPoly(v, m, cur, now)
			}
		}
	case BackendLlama:
		r := llamaRead{props: fs.props}
		if status, body, err := e.cl.get(ctx, "/slots", ""); err == nil && status == 200 {
			r.slots, r.slotsOK = parseSlots(body)
		}
		if status, body, err := e.cl.get(ctx, "/metrics", "text/plain"); err == nil && status == 200 {
			r.prom = parseProm(body)
		}
		c.applyLlama(e, v, r, cur)
	case BackendMLX:
		r := llamaRead{}
		if status, body, err := e.cl.get(ctx, "/slots", ""); err == nil && status == 200 {
			r.slots, r.slotsOK = parseSlots(body)
		}
		c.applyLlama(e, v, r, cur)
	}
}

// applyPoly takes PolyStrata's own figures: its version, totals, last
// requests, and what it's doing now.
func applyPoly(v *Engine, m *polyMetrics, model string, now time.Time) {
	if m.Engine != nil && m.Engine.Version != "" && v.Version == "" {
		v.Version = short(m.Engine.Version)
	}
	v.Totals = polyTotals(m, now)
	v.Recent = polyRequests(m, model, now)
	if len(v.Recent) > 0 {
		v.Last = &v.Recent[0]
	}
	if m.Live.State == "reading" || m.Live.State == "generating" {
		v.Busy, v.State = true, StateBusy
		L := m.Live
		used := num(L.PromptTokens) + num(L.Generated)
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
