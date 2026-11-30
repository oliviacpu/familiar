package ai

import (
	"testing"
	"time"
)

func TestCounterDeltas(t *testing.T) {
	var b rateBook
	if _, grew := b.step(at(0), counters{1000, 1, 500, 10}); grew {
		t.Error("the first read is only a starting point")
	}
	d, grew := b.step(at(time.Second), counters{5000, 3, 600, 12})
	if !grew || d != (counters{4000, 2, 100, 2}) || len(b.ring) != 1 {
		t.Errorf("growth %+v %v, ring %+v", d, grew, b.ring)
	}
	if _, grew := b.step(at(2*time.Second), counters{5000, 3, 600, 12}); grew || len(b.ring) != 1 {
		t.Error("no work, no growth")
	}
	// The server restarted (a model swapped in behind a front): its counters start again.
	if _, grew := b.step(at(3*time.Second), counters{200, 0.1, 0, 0}); grew || len(b.ring) != 1 {
		t.Error("a counter that went down was taken for growth")
	}
	if d, _ := b.step(at(4*time.Second), counters{1200, 0.6, 50, 1}); d != (counters{1000, 0.5, 50, 1}) {
		t.Errorf("after the restart: %+v", d)
	}
	b.forget()
	if _, grew := b.step(at(5*time.Second), counters{9e9, 9e9, 9e9, 9e9}); grew {
		t.Error("forget didn't drop the baseline")
	}
}

func TestMean10m(t *testing.T) {
	var b rateBook
	end := func(d time.Duration) *time.Time { x := at(d); return &x }
	sampled := Request{Source: SourceSampled, Start: at(0), End: end(10 * time.Second), Prompt: ptr(1000), Output: ptr(100)}
	sampled.readTok, sampled.readSec, sampled.outTok, sampled.outSec = 1000, 2, 100, 4
	b.record(at(11*time.Second), sampled)
	b.record(at(12*time.Second), sampled) // the same request again: counted once
	p, d := b.mean10m(at(12 * time.Second))
	if *p != 500 || *d != 25 {
		t.Errorf("sampled: %v %v", *p, *d)
	}
	// The engine's own measure, once there is one, wins.
	b.add(window{at: at(20 * time.Second), source: SourceEngine, counters: counters{3000, 1, 0, 0}})
	b.add(window{at: at(30 * time.Second), source: SourceEngine, counters: counters{1000, 1, 0, 0}})
	if p, d = b.mean10m(at(31 * time.Second)); *p != 2000 || *d != 25 {
		t.Errorf("engine for reading, sampled for writing: %v %v", *p, *d)
	}
	// Ten minutes on, only what's newer counts.
	if p, d = b.mean10m(at(10*time.Minute + 25*time.Second)); *p != 1000 || d != nil {
		t.Errorf("after 10 minutes: %v %v", p, d)
	}
	if p, _ = b.mean10m(at(11 * time.Minute)); p != nil || len(b.ring) != 0 || len(b.counted) != 0 {
		t.Errorf("all gone: %v %+v %v", p, b.ring, b.counted)
	}
	b.record(at(20*time.Minute), sampled) // too old to count
	if len(b.ring) != 0 {
		t.Error("an old record went into the 10-minute ring")
	}
}

func TestBestSource(t *testing.T) {
	now := at(time.Hour)
	rec := func(src string, ago time.Duration, timed bool) Request {
		e := now.Add(-ago)
		q := Request{Source: src, Start: e.Add(-time.Second), End: &e, TTFT: ptr(0.5)}
		if timed {
			q.PromptMs, q.DecodeMs = ptr(300.0), ptr(700.0)
		}
		return q
	}
	engine := []Request{rec(SourceEngine, time.Minute, true)}
	sampled := []Request{rec(SourceSampled, 50*time.Second, true)}
	front := []Request{rec(SourceFront, 40*time.Second, false)}
	for _, c := range []struct {
		name string
		by   map[string][]Request
		want string
	}{
		{"engine over sampled", map[string][]Request{SourceEngine: engine, SourceSampled: sampled}, SourceEngine},
		{"a front record without timings never counts", map[string][]Request{SourceFront: front, SourceSampled: sampled}, SourceSampled},
		{"a timed front record beats sampled", map[string][]Request{SourceFront: {rec(SourceFront, 40*time.Second, true)}, SourceSampled: sampled}, SourceFront},
		{"an engine record over 10 minutes old loses to a recent one",
			map[string][]Request{SourceEngine: {rec(SourceEngine, 11*time.Minute, true)}, SourceSampled: sampled}, SourceSampled},
		{"with nothing recent, precedence still decides",
			map[string][]Request{SourceEngine: {rec(SourceEngine, 30*time.Minute, true)}, SourceSampled: {rec(SourceSampled, 20*time.Minute, true)}}, SourceEngine},
		{"nothing", map[string][]Request{SourceFront: front}, ""},
	} {
		got := best(now, c.by)
		src := ""
		if len(got) > 0 {
			src = got[0].Source
		}
		if src != c.want {
			t.Errorf("%s: %q, want %q", c.name, src, c.want)
		}
	}
}

func TestEngineRates(t *testing.T) {
	var b rateBook
	if engineRates(at(0), nil, &b, nil) != nil {
		t.Error("rates from nothing")
	}
	totals := &Totals{ReadTokens: ptr(int64(60000)), PromptSeconds: ptr(30.0), OutputTokens: ptr(int64(9000)), DecodeSeconds: ptr(150.0)}
	end := at(-time.Minute)
	last := &Request{Source: SourceEngine, Model: "inkling", Start: end.Add(-9 * time.Second), End: &end, Prefill: ptr(772.4), Decode: ptr(67.0), TTFT: ptr(7.783)}
	r := engineRates(at(0), last, &b, totals)
	if *r.Prefill.Last != 772.4 || *r.Decode.Last != 67 || *r.TTFT != 7.783 || *r.Prefill.Mean != 2000 || *r.Decode.Mean != 60 ||
		r.Prefill.Mean10m != nil || r.Decode.Source != SourceEngine || r.Prefill.Model != "inkling" || !r.Decode.At.Equal(end) {
		t.Errorf("%+v", r)
	}
}
