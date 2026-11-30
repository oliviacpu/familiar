package ai

import (
	"fmt"
	"time"
)

// counters are llama-server's Prometheus totals of prompt tokens read and
// tokens written, and the engine time each took.
type counters struct{ readTok, readSec, outTok, outSec float64 }

func (a counters) plus(b counters) counters {
	return counters{a.readTok + b.readTok, a.readSec + b.readSec, a.outTok + b.outTok, a.outSec + b.outSec}
}

func countersOf(m map[string]float64) (counters, bool) {
	rt, ok1 := m[promPromptTokens]
	rs, ok2 := m[promPromptSeconds]
	ot, ok3 := m[promOutputTokens]
	osec, ok4 := m[promOutputSeconds]
	return counters{rt, rs, ot, osec}, ok1 && ok2 && ok3 && ok4
}

// window is work measured over some span: tokens read or written and the
// seconds they took. Each request carries its own; counter deltas are some.
type window struct {
	at     time.Time
	source string
	model  string // the request's, where its record names one
	counters
}

// rateBook keeps the last 10 minutes of measured work per source, for the
// 10-minute means, and the last counter read, for deltas. The means are of
// one model's work: another model loaded starts them again, and a record
// that names another model never counts.
type rateBook struct {
	base    *counters
	ring    []window
	counted map[string]time.Time // records already in the ring, by key
	model   string               // the model loaded now
	since   time.Time            // when it was loaded, if Familiar saw another before it
}

// step takes a new read of the counters and returns their growth since the
// last one. A counter that went down means the server restarted (a model
// swapped in behind a front): the read is only a new starting point.
func (b *rateBook) step(t time.Time, c counters) (counters, bool) {
	if b.base == nil || c.readTok < b.base.readTok || c.readSec < b.base.readSec || c.outTok < b.base.outTok || c.outSec < b.base.outSec {
		b.base = &c
		return counters{}, false
	}
	d := counters{c.readTok - b.base.readTok, c.readSec - b.base.readSec, c.outTok - b.base.outTok, c.outSec - b.base.outSec}
	b.base = &c
	if d.readSec > 0 || d.outSec > 0 {
		b.add(window{at: t, source: SourceEngine, counters: d})
	}
	return d, d != counters{}
}

// forget drops the counter baseline, when the server behind changes.
func (b *rateBook) forget() { b.base = nil }

// changeModel takes the model loaded now. When it's another than before, the
// ring starts again, and a request that ended before now is never the new
// model's. The first model Familiar sees could have been loaded at any time:
// what the records it already holds say other models did is dropped, and
// record keeps any more out.
func (b *rateBook) changeModel(t time.Time, model string) {
	if model == "" || model == b.model {
		return
	}
	if b.model != "" {
		b.ring, b.since = nil, t
	} else {
		keep := b.ring[:0]
		for _, w := range b.ring {
			if w.model == "" || w.model == model {
				keep = append(keep, w)
			}
		}
		b.ring = keep
	}
	b.model = model
}

// record puts a finished request's work in the ring, once: by the key its
// server gave it, which no read's latency moves. A request cut off, one
// from before the model loaded now, or one whose record names another model
// is left out.
func (b *rateBook) record(t time.Time, q Request) {
	if q.End == nil || t.Sub(*q.End) > meanWindow || (q.readSec <= 0 && q.outSec <= 0) || q.Incomplete || q.End.Before(b.since) ||
		(b.model != "" && q.Model != "" && q.Model != b.model) {
		return
	}
	key := q.key
	if key == "" {
		key = fmt.Sprintf("%s|%d|%d|%v|%v", q.Source, q.Start.UnixMilli(), q.End.UnixMilli(), deref0(q.Prompt), deref0(q.Output))
	}
	if b.counted == nil {
		b.counted = map[string]time.Time{}
	}
	if _, ok := b.counted[key]; ok {
		return
	}
	b.counted[key] = *q.End
	b.add(window{at: *q.End, source: q.Source, model: q.Model, counters: counters{q.readTok, q.readSec, q.outTok, q.outSec}})
}

func (b *rateBook) add(w window) { b.ring = append(b.ring, w) }

func (b *rateBook) prune(t time.Time) {
	keep := b.ring[:0]
	for _, w := range b.ring {
		if t.Sub(w.at) <= meanWindow {
			keep = append(keep, w)
		}
	}
	b.ring = keep
	for k, at := range b.counted {
		if t.Sub(at) > meanWindow {
			delete(b.counted, k)
		}
	}
}

var precedence = []string{SourceEngine, SourceFront, SourceRouter, SourceSampled}

// mean10m is tokens over seconds in the last 10 minutes, from the best
// source that measured any.
func (b *rateBook) mean10m(t time.Time) (prefill, decode *float64) {
	b.prune(t)
	for _, src := range precedence {
		var c counters
		for _, w := range b.ring {
			if w.source == src {
				c = c.plus(w.counters)
			}
		}
		if prefill == nil && c.readSec > 0 {
			prefill = fin(round(c.readTok/c.readSec, 1))
		}
		if decode == nil && c.outSec > 0 {
			decode = fin(round(c.outTok/c.outSec, 1))
		}
	}
	return prefill, decode
}

// best picks the requests to show: the best source with a record in the
// last 10 minutes, else the best source with any. Front records count only
// once they carry timings.
func best(t time.Time, bySource map[string][]Request) []Request {
	for _, recent := range []bool{true, false} {
		for _, src := range precedence {
			for _, q := range bySource[src] {
				at := q.Start
				if q.End != nil {
					at = *q.End
				}
				if (!recent || t.Sub(at) <= meanWindow) && (src != SourceFront || q.timed()) {
					return bySource[src]
				}
			}
		}
	}
	return nil
}

// rates fills in a request's speeds from what it measured.
func (q *Request) rates() {
	if q.Prefill == nil && q.readSec > 0 {
		q.Prefill = fin(round(q.readTok/q.readSec, 1))
	}
	if q.Decode == nil && q.outSec > 0 {
		q.Decode = fin(round(q.outTok/q.outSec, 1))
	}
}

// lifetime is what an engine's lifetime means come from. A server's own
// totals count since it loaded its model, so behind a front they're the
// model loaded now's: PolyStrata's JSON totals (prompt and reused tokens,
// and milliseconds, taken as seconds) or llama-server's Prometheus counters
// (tokens read and written, and seconds), from the last read that gave them:
// a read that fails never turns the means to another source. A front's
// totals span its models, so the means come from them only behind a
// llama-server that keeps none (it answered /metrics 404 or 501: no
// --metrics): from the front's timed requests, and only once there are some.
// The MLX server keeps no totals either, but mlx-lm times nothing, so the
// front's timed requests are always other models': there's no lifetime mean
// for it. Nor is there with no server known behind (nothing loaded, or one
// loading). A front's request and token counts stay its own (Totals), for
// the sensors that count up across models.
func lifetime(v *Engine) *Totals {
	if v.Kind != KindSwap {
		return v.Totals
	}
	switch v.Backend {
	case BackendPolyStrata:
		return v.own
	case BackendLlama:
		if !v.noMetrics {
			return v.own
		}
	default: // the MLX server, or none known
		return nil
	}
	if v.Totals == nil || v.Totals.Timed == nil || deref64(v.Totals.Timed.Requests) <= 0 {
		return nil
	}
	d := v.Totals.Timed
	out := &Totals{PromptSeconds: d.PromptSeconds, OutputTokens: d.OutputTokens, DecodeSeconds: d.DecodeSeconds}
	if d.PromptTokens != nil {
		out.ReadTokens = ptr(max(0, *d.PromptTokens-deref64(d.CachedTokens)))
	}
	return out
}

// timed is whether a request carries the engine's own timings of its reading
// and writing.
func (q Request) timed() bool { return q.PromptMs != nil && q.DecodeMs != nil }

// engineRates are an engine's speeds: its last request's, the last 10
// minutes', and since it started (from lifetime's totals: tokens read over
// the seconds reading took, tokens written over the seconds writing took).
func engineRates(t time.Time, last *Request, b *rateBook, totals *Totals) *Rates {
	r := &Rates{}
	if last != nil {
		at := last.Start
		if last.End != nil {
			at = *last.End
		}
		for _, x := range []*Rate{&r.Prefill, &r.Decode} {
			x.Source, x.Model, x.At = last.Source, last.Model, &at
		}
		r.Prefill.Last, r.Decode.Last, r.TTFT = last.Prefill, last.Decode, last.TTFT
	}
	r.Prefill.Mean10m, r.Decode.Mean10m = b.mean10m(t)
	if totals != nil {
		read, readSec, out, outSec := totals.ReadTokens, totals.PromptSeconds, totals.OutputTokens, totals.DecodeSeconds
		if read != nil && readSec != nil && *readSec > 0 {
			r.Prefill.Mean = fin(round(float64(*read) / *readSec, 1))
		}
		if out != nil && outSec != nil && *outSec > 0 {
			r.Decode.Mean = fin(round(float64(*out) / *outSec, 1))
		}
	}
	if r.Prefill.Last == nil && r.Decode.Last == nil && r.TTFT == nil && r.Prefill.Mean10m == nil && r.Decode.Mean10m == nil &&
		r.Prefill.Mean == nil && r.Decode.Mean == nil {
		return nil
	}
	return r
}

// withEffort gives each request the effort and budget its front recorded:
// the front record that started closest to it, from `before` ahead of it to
// a second after it ended, each used once (used: by key, with its start).
// With fix, a request whose start the sampler didn't see takes the front's
// start, and its time to first token from that. It returns the front record
// each row took (nil for none). ai-dash's withEffort (LocalAI/dash/match.ts).
func withEffort(rows []Request, front []Request, before time.Duration, used map[string]time.Time, fix bool) []*Request {
	if used == nil {
		used = map[string]time.Time{}
	}
	keyOf := func(f *Request) string {
		if f.key != "" {
			return f.key
		}
		return fmt.Sprint(f.Start.UnixMilli())
	}
	picks := make([]*Request, len(rows))
	for i := range rows {
		r := &rows[i]
		until := r.Start
		if r.End != nil {
			until = *r.End
		}
		until = until.Add(time.Second)
		var pick *Request
		var gap time.Duration
		for j := range front {
			f := &front[j]
			if _, taken := used[keyOf(f)]; taken || f.Start.Before(r.Start.Add(-before)) || f.Start.After(until) {
				continue
			}
			if d := f.Start.Sub(r.Start).Abs(); pick == nil || d < gap {
				pick, gap = f, d
			}
		}
		if pick == nil {
			continue
		}
		used[keyOf(pick)] = pick.Start
		picks[i] = pick
		r.Effort, r.Budget = pick.Effort, pick.Budget
		if fix && r.TTFT == nil && pick.Start.Before(r.Start) {
			r.Start = pick.Start
			if !r.firstToken.IsZero() {
				r.TTFT = fin(round(r.firstToken.Sub(r.Start).Seconds(), 3))
			}
		}
	}
	return picks
}

func deref0(p *int) int {
	if p == nil {
		return -1
	}
	return *p
}

func deref64(p *int64) int64 {
	if p == nil {
		return 0
	}
	return *p
}
