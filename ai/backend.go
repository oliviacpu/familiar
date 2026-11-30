package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"
)

// props is a llama-server's (or PolyStrata's) /props.
type props struct {
	nCtx      *int
	modelPath string
	build     string
}

func parseProps(body []byte) (*props, bool) {
	var p struct {
		DGS *struct {
			NCtx *float64 `json:"n_ctx"`
		} `json:"default_generation_settings"`
		ModelPath string `json:"model_path"`
		BuildInfo string `json:"build_info"`
	}
	if json.Unmarshal(body, &p) != nil || p.DGS == nil {
		return nil, false
	}
	return &props{nCtx: intp(p.DGS.NCtx), modelPath: p.ModelPath, build: short(p.BuildInfo)}, true
}

// slot is one of a llama-server's /slots, in the shape the MLX backend and
// polystrataSlot also give. Only counts are decoded.
type slot struct {
	ID        *float64  `json:"id"`
	IDTask    *float64  `json:"id_task"`
	NCtx      *float64  `json:"n_ctx"`
	Busy      bool      `json:"is_processing"`
	NPrompt   *float64  `json:"n_prompt_tokens"`
	Processed *float64  `json:"n_prompt_tokens_processed"`
	Cache     *float64  `json:"n_prompt_tokens_cache"`
	NextToken nextToken `json:"next_token"`

	dec *int // tokens written, for a slot made from PolyStrata's metrics
}

// nextToken is a slot's next_token, of which only n_decoded is kept: it's a
// list on newer builds, one object on older ones. The rest of it (the
// stopping word among it) is skipped by the decoder, never kept.
type nextToken struct{ decoded *float64 }

func (n *nextToken) UnmarshalJSON(b []byte) error {
	type token struct {
		NDecoded *float64 `json:"n_decoded"`
	}
	var list []token
	if json.Unmarshal(b, &list) == nil {
		if len(list) > 0 {
			n.decoded = list[0].NDecoded
		}
		return nil
	}
	var one token
	if json.Unmarshal(b, &one) == nil {
		n.decoded = one.NDecoded
	}
	return nil
}

func parseSlots(body []byte) ([]slot, bool) {
	var s []slot
	if json.Unmarshal(body, &s) != nil {
		return nil, false
	}
	return s, true
}

// decoded is the tokens written so far.
func (s slot) decoded() int {
	if s.dec != nil {
		return *s.dec
	}
	return num(s.NextToken.decoded)
}

func (s slot) task() *int { return intp(s.IDTask) }

// used is how much of the window the slot's conversation takes.
func (s slot) used() *int {
	if s.NPrompt != nil {
		return intp(s.NPrompt)
	}
	if s.Processed == nil && s.Cache == nil {
		return nil
	}
	n := num(s.Processed) + num(s.Cache) + s.decoded()
	return &n
}

// pickSlot is the slot to follow: the one running the tracked task, else the
// busy one with the newest task, else the first (idle).
func pickSlot(slots []slot, task *int) *slot {
	var busy []slot
	for _, s := range slots {
		if s.Busy {
			busy = append(busy, s)
		}
	}
	if task != nil {
		for i := range busy {
			if t := busy[i].task(); t != nil && *t == *task {
				return &busy[i]
			}
		}
	}
	if len(busy) > 0 {
		sort.SliceStable(busy, func(i, j int) bool { return num(busy[i].IDTask) > num(busy[j].IDTask) })
		return &busy[0]
	}
	if len(slots) > 0 {
		return &slots[0]
	}
	return nil
}

// polyMetrics is PolyStrata's JSON /metrics, the parts Familiar uses.
// conversation_cache and history are left out.
type polyMetrics struct {
	Engine *struct {
		MaxContext *float64 `json:"max_context"`
		Version    string   `json:"version"`
	} `json:"engine"`
	Live     *polyLive     `json:"live"`
	Requests []polyRequest `json:"requests"`
	Totals   *struct {
		Since        *float64 `json:"since"`
		Requests     *float64 `json:"requests"`
		PromptTokens *float64 `json:"prompt_tokens"`
		Reused       *float64 `json:"reused"`
		OutputTokens *float64 `json:"output_tokens"`
		PromptMs     *float64 `json:"prompt_ms"`
		DecodeMs     *float64 `json:"decode_ms"`
	} `json:"totals"`
	Time *float64 `json:"time"` // its clock, epoch seconds
}

type polyLive struct {
	State        string   `json:"state"` // idle, reading or generating
	Queued       *float64 `json:"queued"`
	PromptTokens *float64 `json:"prompt_tokens"`
	PromptRead   *float64 `json:"prompt_read"`
	PromptTotal  *float64 `json:"prompt_total"`
	Reused       *float64 `json:"reused"`
	Generated    *float64 `json:"generated"`
}

type polyRequest struct {
	Time         *float64 `json:"time"` // when it ended, epoch seconds
	Duration     *float64 `json:"duration_s"`
	Finish       string   `json:"finish"`
	PromptTokens *float64 `json:"prompt_tokens"`
	Reused       *float64 `json:"reused"`
	PromptRead   *float64 `json:"prompt_read"`
	OutputTokens *float64 `json:"output_tokens"`
	FirstToken   *float64 `json:"first_engine_token_s"`
	PromptMs     *float64 `json:"prompt_ms"`
	DecodeMs     *float64 `json:"decode_ms"`
	DecodeTokS   *float64 `json:"decode_tok_s"`
}

func parsePoly(body []byte) (*polyMetrics, bool) {
	var m polyMetrics
	if json.Unmarshal(body, &m) != nil || m.Live == nil || m.Live.State == "" {
		return nil, false
	}
	return &m, true
}

// skew is how far ahead of ours a server's clock (epoch seconds) runs.
func skew(theirs *float64, now time.Time) time.Duration {
	if theirs == nil || *theirs <= 0 {
		return 0
	}
	return time.Duration((*theirs - float64(now.UnixNano())/1e9) * float64(time.Second))
}

// polyRequests are PolyStrata's own records of its last requests, on our
// clock (its own runs off ahead of ours), newest first. Each is known by the
// time PolyStrata gave it, which no read's latency moves.
func polyRequests(m *polyMetrics, model string, off time.Duration) []Request {
	var out []Request
	for _, r := range m.Requests {
		if r.Time == nil {
			continue
		}
		end := time.Unix(0, int64(*r.Time*1e9)).Add(-off)
		start := end
		if r.Duration != nil {
			start = end.Add(-time.Duration(*r.Duration * float64(time.Second)))
		}
		q := Request{Source: SourceEngine, Model: model, Start: start, End: &end, Prompt: intp(r.PromptTokens),
			Cached: intp(r.Reused), Output: intp(r.OutputTokens), TTFT: r.FirstToken, PromptMs: r.PromptMs, DecodeMs: r.DecodeMs,
			Finish: finish(r.Finish), key: "engine|" + strconv.FormatFloat(*r.Time, 'f', -1, 64)}
		read := r.PromptRead
		if read == nil && r.PromptTokens != nil && r.Reused != nil {
			v := *r.PromptTokens - *r.Reused
			read = &v
		}
		q.Prefill = perSecond(read, r.PromptMs)
		q.Decode = r.DecodeTokS
		if q.Decode == nil {
			q.Decode = perSecond(r.OutputTokens, r.DecodeMs)
		}
		if read != nil && r.PromptMs != nil {
			q.readTok, q.readSec = *read, *r.PromptMs/1000
		}
		if r.OutputTokens != nil && r.DecodeMs != nil {
			q.outTok, q.outSec = *r.OutputTokens, *r.DecodeMs/1000
		}
		if r.PromptTokens != nil && *r.PromptTokens > 0 && r.Reused != nil {
			q.CacheHit = fin(round(100**r.Reused / *r.PromptTokens, 1))
		}
		out = append(out, q)
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].End.After(*out[j].End) })
	return out
}

func polyTotals(m *polyMetrics, off time.Duration) *Totals {
	t := m.Totals
	if t == nil {
		return nil
	}
	out := &Totals{Requests: int64p(t.Requests), PromptTokens: int64p(t.PromptTokens), CachedTokens: int64p(t.Reused),
		OutputTokens: int64p(t.OutputTokens), PromptSeconds: secs(t.PromptMs), DecodeSeconds: secs(t.DecodeMs)}
	if t.PromptTokens != nil && t.Reused != nil {
		out.ReadTokens = int64p(ptr(*t.PromptTokens - *t.Reused))
	}
	if t.Since != nil && *t.Since > 0 {
		s := time.Unix(0, int64(*t.Since*1e9)).Add(-off)
		out.Since = &s
	}
	return out
}

// Prometheus counters llama-server keeps with --metrics.
const (
	promPromptTokens  = "llamacpp:prompt_tokens_total"
	promPromptSeconds = "llamacpp:prompt_seconds_total"
	promOutputTokens  = "llamacpp:tokens_predicted_total"
	promOutputSeconds = "llamacpp:tokens_predicted_seconds_total"
)

func promTotals(m map[string]float64) *Totals {
	if m == nil {
		return nil
	}
	get := func(k string) *float64 {
		if v, ok := m[k]; ok {
			return &v
		}
		return nil
	}
	t := &Totals{ReadTokens: int64p(get(promPromptTokens)), PromptSeconds: get(promPromptSeconds),
		OutputTokens: int64p(get(promOutputTokens)), DecodeSeconds: get(promOutputSeconds)}
	if t.ReadTokens == nil && t.OutputTokens == nil {
		return nil
	}
	return t
}

// llamaState is what's kept between reads of a llama-server.
type llamaState struct {
	props   *props
	propsAt time.Time
}

// refreshLlama reads a llama-server on its own: /health and what the sampler
// needs (/slots, and /metrics when it was started with --metrics) every read,
// /props once a minute. Its model is the one /v1/models named.
func (c *Collector) refreshLlama(ctx context.Context, e *engine, now time.Time, v *Engine, onLive func(LiveUpdate)) (time.Duration, error) {
	status, _, err := e.cl.get(ctx, "/health", "")
	if err != nil {
		return c.idle, err
	}
	if status == 503 {
		v.State = StateLoading
		c.live(e, now, e.samp.unloaded(now), onLive)
		return c.idle, nil
	}
	if status != 200 {
		v.State, v.Note = StateOff, fmt.Sprintf("/health answered %d", status)
		return c.idle, nil
	}
	v.State = StateIdle
	if len(e.list.ids) > 0 {
		v.Model = e.list.ids[0]
	}
	e.book.changeModel(now, v.Model)
	st := &e.llama
	if st.props == nil || now.Sub(st.propsAt) >= slowEvery {
		if status, body, err := e.cl.get(ctx, "/props", ""); err == nil && status == 200 {
			st.props, _ = parseProps(body)
		}
		st.propsAt = now
	}
	r := c.readLlama(ctx, e.cl, st.props)
	c.applyLlama(e, v, r, v.Model)
	c.count(e, r.promAt, r.prom)
	c.observe(e, r.slotsAt, followed(r, e.samp), v.Model, onLive)
	return c.next(e, now, false), nil
}

// llamaRead is one read of a llama-server's /props, /slots and /metrics, and
// when the /slots and /metrics answers arrived: a sample's time is its
// answer's, not when the read began. promStatus is /metrics' status, 0 when
// it didn't answer.
type llamaRead struct {
	props           *props
	slots           []slot
	slotsOK         bool
	prom            map[string]float64
	promStatus      int
	slotsAt, promAt time.Time
}

// readLlama reads a llama-server's /slots and /metrics.
func (c *Collector) readLlama(ctx context.Context, cl *client, p *props) llamaRead {
	r := llamaRead{props: p}
	if status, body, err := cl.get(ctx, "/slots", ""); err == nil && status == 200 {
		r.slots, r.slotsOK = parseSlots(body)
	}
	r.slotsAt = c.now()
	if status, body, err := cl.get(ctx, "/metrics", "text/plain"); err == nil {
		r.promStatus = status
		if status == 200 {
			r.prom = parseProm(body)
		}
	}
	r.promAt = c.now()
	return r
}

// applyLlama fills in an engine from a llama-server read: its model, window,
// how full that is, whether it's busy, and its counters.
func (c *Collector) applyLlama(e *engine, v *Engine, r llamaRead, model string) {
	var window, used *int
	if r.props != nil {
		window = r.props.nCtx
		v.Version = r.props.build
	}
	if r.slotsOK {
		var task *int
		if e.samp != nil {
			task = e.samp.task
		}
		if s := pickSlot(r.slots, task); s != nil {
			used = s.used()
			if window == nil {
				window = intp(s.NCtx)
			}
		}
	}
	if window == nil && e.cfg.Context > 0 {
		window = &e.cfg.Context
	}
	v.Context = contextOf(window, used)
	if model != "" {
		m := Model{ID: model, Loaded: true, Context: window}
		if n, ok := e.list.train[model]; ok {
			m.Train = &n
		}
		if r.props != nil {
			m.File, m.SizeBytes = c.modelFile(e, r.props.modelPath)
		}
		if len(v.Models) == 0 {
			v.Models = []Model{m}
		} else {
			for i := range v.Models {
				if v.Models[i].ID == model {
					m.Default = v.Models[i].Default
					v.Models[i] = m
				}
			}
		}
	}
	v.Totals = promTotals(r.prom)
}

// contextOf is a window and the tokens in it, and how full that is: an
// engine's, or a session's as of its last call.
func contextOf(window, used *int) *Context {
	if window == nil && used == nil {
		return nil
	}
	c := &Context{Window: window, Used: used}
	if window != nil && used != nil && *window > 0 {
		c.Fill = fin(round(100*float64(*used)/float64(*window), 1))
	}
	return c
}

// maxSizes is how many model files' sizes an engine keeps; past it they're
// looked up again.
const maxSizes = 64

// modelFile is the name of the weights a server says it loaded, and their
// size when the file is on this machine (a server on loopback). Sizes are
// looked up once per path.
func (c *Collector) modelFile(e *engine, path string) (string, *int64) {
	if path == "" {
		return "", nil
	}
	name := path[strings.LastIndexAny(path, `/\`)+1:]
	if !isLoopback(e.cfg.URL) {
		return name, nil
	}
	size, ok := e.sizes[path]
	if !ok {
		if e.sizes == nil || len(e.sizes) >= maxSizes {
			e.sizes = map[string]*int64{}
		}
		size = fileSize(path)
		e.sizes[path] = size
	}
	return name, size
}

var splitGGUF = regexp.MustCompile(`^(.*)-(\d{5})-of-(\d{5})\.gguf$`)

// escapeGlob makes a path match only itself as a filepath.Glob pattern: a
// folder or model named with [, * or ? is no pattern.
func escapeGlob(s string) string {
	var b strings.Builder
	for _, r := range s {
		switch {
		case r == '*' || r == '?' || r == '[':
			b.WriteString("[" + string(r) + "]")
		case r == '\\' && runtime.GOOS != "windows": // on Windows it's the separator, never an escape
			b.WriteString(`\\`)
		default:
			b.WriteRune(r)
		}
	}
	return b.String()
}

// fileSize is a model's size on disk: the file, every part of a split GGUF,
// or the files in a model folder.
func fileSize(path string) *int64 {
	st, err := os.Stat(path)
	if err != nil {
		return nil
	}
	if !st.IsDir() {
		n := st.Size()
		if m := splitGGUF.FindStringSubmatch(path); m != nil {
			if parts, err := filepath.Glob(escapeGlob(m[1]) + "-[0-9][0-9][0-9][0-9][0-9]-of-" + m[3] + ".gguf"); err == nil && len(parts) > 1 {
				n = 0
				for _, p := range parts {
					if s, err := os.Stat(p); err == nil {
						n += s.Size()
					}
				}
			}
		}
		return &n
	}
	entries, err := os.ReadDir(path)
	if err != nil {
		return nil
	}
	var n int64
	for _, d := range entries {
		if i, err := d.Info(); err == nil && i.Mode().IsRegular() {
			n += i.Size()
		}
	}
	return &n
}

var finishWord = regexp.MustCompile(`^[a-z][a-z_-]{0,31}$`)

// finish keeps a finish reason (stop, length, tool_calls, tool-calls,
// end_turn…) or an effort only when it's one short word: never free text.
func finish(s string) string {
	if s = strings.ToLower(s); finishWord.MatchString(s) {
		return s
	}
	return ""
}

// short keeps a version or build string to one short printable line.
func short(s string) string {
	s = strings.TrimSpace(s)
	if i := strings.IndexAny(s, "\r\n"); i >= 0 {
		s = s[:i]
	}
	if len(s) > 64 {
		s = s[:64]
	}
	return s
}

func perSecond(tokens, ms *float64) *float64 {
	if tokens == nil || ms == nil || *ms <= 0 || *tokens < 0 {
		return nil
	}
	return fin(round(*tokens*1000 / *ms, 1))
}

// fin is v, or nil when it's NaN or infinite, which JSON can't carry: a
// snapshot with one couldn't be sent at all.
func fin(v float64) *float64 {
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return nil
	}
	return &v
}

func secs(ms *float64) *float64 {
	if ms == nil {
		return nil
	}
	return ptr(*ms / 1000)
}

func num(p *float64) int {
	if p == nil || math.IsNaN(*p) {
		return 0
	}
	return int(*p)
}

func intp(p *float64) *int {
	if p == nil || math.IsNaN(*p) || math.IsInf(*p, 0) {
		return nil
	}
	n := int(*p)
	return &n
}

func int64p(p *float64) *int64 {
	if p == nil || math.IsNaN(*p) || math.IsInf(*p, 0) {
		return nil
	}
	n := int64(*p)
	return &n
}

func ptr[T any](v T) *T { return &v }

func round(v float64, places int) float64 {
	p := math.Pow(10, float64(places))
	return math.Round(v*p) / p
}
