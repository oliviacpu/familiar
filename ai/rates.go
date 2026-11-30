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
	counters
}

// rateBook keeps the last 10 minutes of measured work per source, for the
// 10-minute means, and the last counter read, for deltas.
type rateBook struct {
	base    *counters
	ring    []window
	counted map[string]time.Time // records already in the ring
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

// record puts a finished request's work in the ring, once.
func (b *rateBook) record(t time.Time, q Request) {
	if q.End == nil || t.Sub(*q.End) > meanWindow || (q.readSec <= 0 && q.outSec <= 0) {
		return
	}
	key := fmt.Sprintf("%s|%d|%d|%v|%v", q.Source, q.Start.UnixMilli(), q.End.UnixMilli(), deref0(q.Prompt), deref0(q.Output))
	if b.counted == nil {
		b.counted = map[string]time.Time{}
	}
	if _, ok := b.counted[key]; ok {
		return
	}
	b.counted[key] = *q.End
	b.add(window{at: *q.End, source: q.Source, counters: counters{q.readTok, q.readSec, q.outTok, q.outSec}})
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
			prefill = ptr(round(c.readTok/c.readSec, 1))
		}
		if decode == nil && c.outSec > 0 {
			decode = ptr(round(c.outTok/c.outSec, 1))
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
		q.Prefill = ptr(round(q.readTok/q.readSec, 1))
	}
	if q.Decode == nil && q.outSec > 0 {
		q.Decode = ptr(round(q.outTok/q.outSec, 1))
	}
}

func (q Request) timed() bool { return q.PromptMs != nil || q.DecodeMs != nil || q.TTFT != nil }

// engineRates are an engine's speeds: its last request's, the last 10
// minutes', and since it started (from its totals).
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
		if totals.ReadTokens != nil && totals.PromptSeconds != nil && *totals.PromptSeconds > 0 {
			r.Prefill.Mean = ptr(round(float64(*totals.ReadTokens) / *totals.PromptSeconds, 1))
		}
		if totals.OutputTokens != nil && totals.DecodeSeconds != nil && *totals.DecodeSeconds > 0 {
			r.Decode.Mean = ptr(round(float64(*totals.OutputTokens) / *totals.DecodeSeconds, 1))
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
// a second after it ended, each used once. With fix, a request whose start
// the sampler didn't see takes the front's start, and its time to first token
// from that. ai-dash's withEffort (LocalAI/dash/match.ts).
func withEffort(rows []Request, front []Request, before time.Duration, used map[int64]bool, fix bool) {
	if used == nil {
		used = map[int64]bool{}
	}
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
			if f.Start.Before(r.Start.Add(-before)) || f.Start.After(until) || used[f.Start.UnixMilli()] {
				continue
			}
			if d := f.Start.Sub(r.Start).Abs(); pick == nil || d < gap {
				pick, gap = f, d
			}
		}
		if pick == nil {
			continue
		}
		used[pick.Start.UnixMilli()] = true
		r.Effort, r.Budget = pick.Effort, pick.Budget
		if fix && r.TTFT == nil && pick.Start.Before(r.Start) {
			r.Start = pick.Start
			if !r.firstToken.IsZero() {
				r.TTFT = ptr(round(r.firstToken.Sub(r.Start).Seconds(), 3))
			}
		}
	}
}

func deref0(p *int) int {
	if p == nil {
		return -1
	}
	return *p
}
