package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"
)

// Ported from ai-dash's dash/live.test.ts (L-RGB-*, L-POLY-*, L-LLAMA-1),
// on a fake clock instead of a fake server: the sampler reads no network
// itself. L-RGB-3 (an answer arriving after the page closed) has no
// counterpart: a read and its sample happen in one step here.

var t0 = time.Date(2026, 11, 30, 12, 0, 0, 0, time.UTC)

func at(d time.Duration) time.Time { return t0.Add(d) }

// lslot is a llama-server slot.
func lslot(task int, busy bool, processed, cache, decoded int) *slot {
	raw, _ := json.Marshal(map[string]any{"id": 0, "id_task": task, "is_processing": busy, "n_prompt_tokens_processed": processed,
		"n_prompt_tokens_cache": cache, "next_token": []any{map[string]any{"n_decoded": decoded}}})
	var s slot
	_ = json.Unmarshal(raw, &s)
	return &s
}

func polySlot(t *testing.T, body string) *slot {
	t.Helper()
	var m polyMetrics
	if err := json.Unmarshal([]byte(body), &m); err != nil {
		t.Fatal(err)
	}
	s := polystrataSlot(&m)
	if s == nil {
		t.Fatal("not PolyStrata's metrics")
	}
	return s
}

func is(p *int, v int) bool { return p != nil && *p == v }

// L-RGB-1
func TestSamplerFollowsLlamaServer(t *testing.T) {
	s := newSampler(time.Second, "llama-server")
	s.observe(at(0), lslot(1, false, 0, 0, 0), "m")
	if s.live.Phase != PhaseIdle {
		t.Errorf("phase %s", s.live.Phase)
	}
	s.observe(at(1*time.Second), lslot(2, true, 0, 0, 0), "m")
	if s.live.Phase != PhasePrefill {
		t.Errorf("phase %s", s.live.Phase)
	}
	s.observe(at(2*time.Second), lslot(2, true, 4096, 0, 0), "m")
	if !is(s.live.Current.Read, 4096) {
		t.Errorf("read %+v", s.live.Current)
	}
	s.observe(at(3*time.Second), lslot(2, true, 8192, 0, 12), "m")
	if s.live.Phase != PhaseDecode || s.live.Current.TTFT == nil || *s.live.Current.TTFT != 2 {
		t.Errorf("writing: %s %+v", s.live.Phase, s.live.Current)
	}
	ended := s.observe(at(4*time.Second), lslot(3, true, 0, 0, 0), "m") // the next request, back to back
	if ended == nil || !is(s.recent[0].Output, 12) || !is(ended.Prompt, 8192) || s.live.Phase != PhasePrefill {
		t.Errorf("the finished request: %+v, phase %s", ended, s.live.Phase)
	}
	s.observe(at(5*time.Second), lslot(3, false, 0, 0, 0), "m")
	if s.live.Phase != PhaseIdle || len(s.recent) != 2 {
		t.Errorf("idle: %s, %d kept", s.live.Phase, len(s.recent))
	}
	s.observe(at(6*time.Second), nil, "m")
	if s.live.Phase != PhaseUnknown || !strings.Contains(s.live.Note, "not answering") {
		t.Errorf("down: %+v", s.live)
	}
}

// L-RGB-2: the reading speed holds between llama-server's 4096-token steps
// instead of dropping to 0.
func TestSamplerPrefillHoldsBetweenSteps(t *testing.T) {
	s := newSampler(time.Second, "llama-server")
	s.observe(at(0), lslot(7, true, 0, 0, 0), "m")
	s.observe(at(200*time.Millisecond), lslot(7, true, 4096, 0, 0), "m")
	step := s.live.Prefill
	if step == nil || *step <= 0 {
		t.Fatalf("rate %v", step)
	}
	s.observe(at(400*time.Millisecond), lslot(7, true, 4096, 0, 0), "m") // no new step yet
	if s.live.Prefill == nil || *s.live.Prefill != *step {
		t.Errorf("rate %v, want %v", s.live.Prefill, *step)
	}
	s.observe(at(600*time.Millisecond), lslot(7, true, 4100, 0, 1), "m")
	if !is(s.live.Current.Prompt, 4100) {
		t.Errorf("the prompt size is what was read when writing began: %+v", s.live.Current)
	}
	if s.finish(at(time.Second)) == nil || s.cur != nil {
		t.Error("a model swapped out ends the request")
	}
}

// L-RGB-4
func TestSamplerKeepsWhatWasReadWhenItEndsBetweenSamples(t *testing.T) {
	s := newSampler(time.Second, "llama-server")
	s.observe(at(0), lslot(4, true, 4096, 1000, 0), "m")
	s.observe(at(time.Second), lslot(4, false, 0, 0, 0), "m")
	if !is(s.recent[0].Prompt, 5096) {
		t.Errorf("%+v", s.recent[0])
	}
}

// L-RGB-5
func TestSamplerDecodeStartsAtTheFirstToken(t *testing.T) {
	s := newSampler(time.Second, "llama-server")
	s.observe(at(0), lslot(5, true, 4096, 0, 0), "m")
	s.observe(at(100*time.Millisecond), lslot(5, true, 4096, 0, 0), "m")
	s.observe(at(110*time.Millisecond), lslot(5, true, 4096, 0, 12), "m")
	if s.live.Decode != nil {
		t.Errorf("one writing sample: %v, want no speed rather than one dragged toward 0", *s.live.Decode)
	}
	s.observe(at(310*time.Millisecond), lslot(5, true, 4096, 0, 24), "m")
	if s.live.Decode == nil || *s.live.Decode <= 30 {
		t.Errorf("writing %v tok/s from 12 tokens in 0.2 s", s.live.Decode)
	}
}

// L-RGB-6: a conversation restored from a cache but reported as read is
// counted as cached, and the reading speed starts after it (rgb, 2026-12-03
// 09:05: 0 to 44,941 read within a second, shown as 44,941 tok/s falling to
// 5,505 while the engine's timings said 519.6).
func TestSamplerCacheRestoreReportedAsRead(t *testing.T) {
	s := newSampler(time.Second, "PolyStrata")
	s.observe(at(0), lslot(4, false, 0, 0, 0), "m")
	s.observe(at(time.Second), lslot(5, true, 0, 0, 0), "m")
	s.observe(at(1300*time.Millisecond), lslot(5, true, 44941, 0, 0), "m")
	if !is(s.live.Current.Cached, 44941) || s.live.Prefill != nil {
		t.Errorf("the restored prefix is cached, with no reading speed yet: %+v, %v", s.live.Current, s.live.Prefill)
	}
	s.observe(at(1800*time.Millisecond), lslot(5, true, 45200, 0, 0), "m")
	if r := s.live.Prefill; r == nil || *r < 100 || *r > 2000 {
		t.Errorf("reading speed %v, want about 518 tok/s, the 259 tokens actually read", r)
	}
	s.observe(at(2*time.Second), lslot(5, true, 45300, 0, 3), "m")
	s.observe(at(3*time.Second), lslot(5, false, 0, 0, 0), "m")
	if r := s.recent[0]; !is(r.Cached, 44941) || !is(r.Prompt, 45300) {
		t.Errorf("the record: %+v", r)
	}
	// llama-server's 4,096-token steps, however fast, are reading.
	l := newSampler(time.Second, "llama-server")
	l.observe(at(0), lslot(8, true, 0, 0, 0), "m")
	l.observe(at(100*time.Millisecond), lslot(8, true, 4096, 0, 0), "m")
	if !is(l.live.Current.Cached, 0) || l.live.Prefill == nil {
		t.Errorf("a llama-server step taken for a restore: %+v", l.live.Current)
	}
}

// L-POLY-1
func TestSamplerPolyStrata(t *testing.T) {
	s := newSampler(time.Second, "PolyStrata")
	s.observe(at(0), polySlot(t, `{"live":{"state":"idle"},"totals":{"requests":7}}`), "m")
	if s.live.Phase != PhaseIdle {
		t.Error(s.live.Phase)
	}
	s.observe(at(time.Second), polySlot(t, `{"live":{"state":"reading","prompt_tokens":30000,"prompt_read":2000,"prompt_total":6000,"reused":24000,"generated":0},"totals":{"requests":7}}`), "m")
	if s.live.Phase != PhasePrefill || !is(s.live.Current.Cached, 24000) || !is(s.live.Current.Read, 26000) {
		t.Errorf("reading: %+v", s.live.Current)
	}
	s.observe(at(2*time.Second), polySlot(t, `{"live":{"state":"generating","prompt_tokens":30000,"reused":24000,"generated":40},"totals":{"requests":7}}`), "m")
	if s.live.Phase != PhaseDecode || !is(s.live.Current.Prompt, 30000) || s.live.Current.TTFT == nil {
		t.Errorf("writing: %+v", s.live.Current)
	}
	// It ended between samples and the next one is already reading: a new request.
	s.observe(at(3*time.Second), polySlot(t, `{"live":{"state":"reading","prompt_tokens":31000,"prompt_read":500,"prompt_total":1000,"reused":30000,"generated":0},"totals":{"requests":8}}`), "m")
	if !is(s.recent[0].Output, 40) || s.live.Phase != PhasePrefill {
		t.Errorf("next: %+v %s", s.recent[0], s.live.Phase)
	}
	s.observe(at(4*time.Second), polySlot(t, `{"live":{"state":"idle"},"totals":{"requests":9}}`), "m")
	if s.live.Phase != PhaseIdle || len(s.recent) != 2 {
		t.Errorf("idle: %s %d", s.live.Phase, len(s.recent))
	}
	var m polyMetrics
	if json.Unmarshal([]byte(`[{"id":0,"is_processing":false}]`), &m) == nil {
		t.Fatal("slots read as metrics")
	}
	if polystrataSlot(&polyMetrics{}) != nil {
		t.Error("metrics without live taken for PolyStrata's")
	}
}

// L-LLAMA-1: with several slots it follows the busy one; with no model
// loaded it asks nothing (the front adapter doesn't read /slots then; see
// TestFrontStates) and says so.
func TestSamplerFollowsTheBusySlot(t *testing.T) {
	slots, _ := parseSlots([]byte(`[{"id":0,"id_task":2,"is_processing":false},
		{"id":1,"id_task":7,"is_processing":true,"n_prompt_tokens_processed":300,"n_prompt_tokens_cache":9000,"next_token":[{"n_decoded":0}]},
		{"id":2,"id_task":5,"is_processing":false}]`))
	s := newSampler(time.Second, "llama-server")
	s.observe(at(0), pickSlot(slots, s.task), "m")
	if s.live.Phase != PhasePrefill || !is(s.live.Current.Cached, 9000) {
		t.Errorf("%+v", s.live)
	}
	slots[1].Busy = false
	s.observe(at(time.Second), pickSlot(slots, s.task), "m")
	if s.live.Phase != PhaseIdle || !is(s.recent[0].Prompt, 9300) {
		t.Errorf("%+v", s.recent)
	}
	s.unloaded(at(2 * time.Second))
	if s.live.Note != "no model loaded" {
		t.Errorf("note %q", s.live.Note)
	}
}

// L-POLY-2: a stale reused count never doubles the prompt, and cached tokens
// are not counted as read.
func TestSamplerPolyStrataReusedPrefix(t *testing.T) {
	s := newSampler(time.Second, "PolyStrata")
	s.observe(at(0), polySlot(t, `{"live":{"state":"idle"},"totals":{"requests":3}}`), "m")
	// A cache miss read in full while `reused` still holds the previous request's 54K (seen on rgb at 07:51).
	s.observe(at(time.Second), polySlot(t, `{"live":{"state":"reading","prompt_tokens":55000,"prompt_read":55000,"prompt_total":55000,"reused":54000,"generated":0},"totals":{"requests":3}}`), "m")
	if !is(s.live.Current.Read, 55000) || !is(s.live.Current.Cached, 0) {
		t.Errorf("never more than the prompt: %+v", s.live.Current)
	}
	s.observe(at(2*time.Second), polySlot(t, `{"live":{"state":"generating","prompt_tokens":55000,"reused":54000,"generated":5},"totals":{"requests":3}}`), "m")
	if !is(s.live.Current.Prompt, 55000) || !is(s.live.Current.Cached, 0) {
		t.Errorf("what reading found, not the stale count: %+v", s.live.Current)
	}
	// A fully reused prefix with 500 new tokens: the reading speed is about those 500, not the 54.5K reused.
	s.observe(at(3*time.Second), polySlot(t, `{"live":{"state":"idle"},"totals":{"requests":4}}`), "m")
	s.observe(at(4*time.Second), polySlot(t, `{"live":{"state":"reading","prompt_tokens":55000,"prompt_read":0,"prompt_total":500,"reused":54500,"generated":0},"totals":{"requests":4}}`), "m")
	s.observe(at(4400*time.Millisecond), polySlot(t, `{"live":{"state":"reading","prompt_tokens":55000,"prompt_read":400,"prompt_total":500,"reused":54500,"generated":0},"totals":{"requests":4}}`), "m")
	if s.live.Prefill == nil || *s.live.Prefill >= 5000 || !is(s.live.Current.Cached, 54500) {
		t.Errorf("reading speed %v counts cached tokens; %+v", s.live.Prefill, s.live.Current)
	}
}

// A sampled record: the reading speed over the samples that saw reading, the
// writing speed over the whole reply, and a time to first token only when
// the request's start was seen within a poll.
func TestSamplerRecord(t *testing.T) {
	s := newSampler(time.Second, "the MLX server")
	s.observe(at(0), lslot(1, false, 0, 0, 0), "qwen")
	s.observe(at(1*time.Second), lslot(1, true, 1000, 30000, 0), "qwen")
	s.observe(at(2*time.Second), lslot(1, true, 3000, 30000, 0), "qwen")
	s.observe(at(3*time.Second), lslot(1, true, 5000, 30000, 0), "qwen")
	s.observe(at(4*time.Second), lslot(1, true, 6000, 30000, 30), "qwen")
	s.observe(at(5*time.Second), lslot(1, true, 6000, 30000, 70), "qwen")
	s.observe(at(6*time.Second), lslot(1, true, 6000, 30000, 110), "qwen")
	r := s.observe(at(7*time.Second), lslot(2, false, 6000, 30000, 110), "qwen")
	if r == nil {
		t.Fatal("no record")
	}
	if r.Source != SourceSampled || r.Model != "qwen" || !is(r.Prompt, 36000) || !is(r.Cached, 30000) || !is(r.Output, 110) ||
		*r.TTFT != 3 || *r.Prefill != 2000 || *r.Decode != 40 || *r.CacheHit != 83.3 || !r.End.Equal(at(7*time.Second)) || r.Read != nil {
		t.Errorf("record: %+v", r)
	}
	if r.readTok != 4000 || r.readSec != 2 || r.outTok != 80 || r.outSec != 2 {
		t.Errorf("windows: %v %v %v %v", r.readTok, r.readSec, r.outTok, r.outSec)
	}

	// Seen 5 s after the last idle read: its start isn't known, so no time to first token...
	late := newSampler(time.Second, "llama-server")
	late.observe(at(0), lslot(1, false, 0, 0, 0), "m")
	late.observe(at(5*time.Second), lslot(2, true, 500, 0, 0), "m")
	late.observe(at(6*time.Second), lslot(2, true, 500, 0, 4), "m")
	if r := late.observe(at(7*time.Second), lslot(3, false, 0, 0, 0), "m"); r.TTFT != nil || !r.firstToken.Equal(at(6*time.Second)) {
		t.Errorf("late: %+v", r)
	}
	// ...unless the front saw it arrive.
	late.onEnd = func(r *Request) {
		rows := []Request{*r}
		front := []Request{{Source: SourceFront, Start: at(10500 * time.Millisecond), Effort: "high", Budget: ptr(16384)}}
		withEffort(rows, front, 6500*time.Millisecond, map[string]time.Time{}, true)
		*r = rows[0]
	}
	late.observe(at(15*time.Second), lslot(4, true, 500, 0, 0), "m")
	late.observe(at(16*time.Second), lslot(4, true, 500, 0, 9), "m")
	r = late.observe(at(17*time.Second), lslot(5, false, 0, 0, 0), "m")
	if r.TTFT == nil || *r.TTFT != 5.5 || !r.Start.Equal(at(10500*time.Millisecond)) || r.Effort != "high" || !is(r.Budget, 16384) ||
		late.recent[0].Effort != "high" {
		t.Errorf("from the front: %+v", r)
	}
}

// llama-server's counters give a request its exact reading and writing time,
// growth read just before its first sample included.
func TestSamplerCountsEngineTime(t *testing.T) {
	s := newSampler(time.Second, "llama-server")
	s.observe(at(0), lslot(1, false, 0, 0, 0), "m")
	s.count(counters{readTok: 2048, readSec: 1})
	s.observe(at(time.Second), lslot(2, true, 2048, 0, 0), "m")
	s.count(counters{readTok: 6000, readSec: 2})
	s.observe(at(2*time.Second), lslot(2, true, 8048, 0, 3), "m")
	s.count(counters{outTok: 100, outSec: 2.5})
	r := s.observe(at(3*time.Second), lslot(2, false, 0, 0, 0), "m")
	if *r.Prefill != 2682.7 || *r.Decode != 40 || *r.PromptMs != 3000 || *r.DecodeMs != 2500 {
		t.Errorf("%+v", r)
	}
	s.count(counters{readTok: 50, readSec: 1}) // a request that came and went between reads: not the next one's
	s.observe(at(4*time.Second), lslot(3, false, 0, 0, 0), "m")
	s.observe(at(5*time.Second), lslot(4, true, 10, 0, 0), "m")
	if s.cur.counted {
		t.Error("counter growth from before the last read went to a later request")
	}
}

func TestWithEffort(t *testing.T) {
	ms := func(n int64) time.Time { return time.UnixMilli(n) }
	row := func(start, end int64) Request { e := ms(end); return Request{Start: ms(start), End: &e} }
	// rgb on 2026-11-29 13:42: the rows' times come from a poll and can lead the front's by ~2 s.
	rows := []Request{row(350_718, 351_718), row(331_680, 350_718), row(327_682, 328_686), row(322_666, 324_680), row(400_000, 401_000)}
	front := []Request{{Start: ms(352_247), Effort: "none"}, {Start: ms(333_583), Effort: "low", Budget: ptr(4096)},
		{Start: ms(329_076)}, {Start: ms(324_411), Effort: "high", Budget: ptr(16384)}}
	withEffort(rows, front, 1500*time.Millisecond, nil, false)
	var got []string
	for _, r := range rows {
		got = append(got, r.Effort)
	}
	if strings.Join(got, ",") != "none,low,,high," || !is(rows[1].Budget, 4096) {
		t.Errorf("efforts %q, %+v", got, rows[1])
	}
	two := []Request{row(10_000, 20_000), row(10_400, 21_000)}
	withEffort(two, []Request{{Start: ms(10_200), Effort: "low"}}, 1500*time.Millisecond, nil, false)
	if (two[0].Effort != "") == (two[1].Effort != "") {
		t.Errorf("one front request, one row: %+v", two)
	}
}

// A front is read once a second while it runs a request and for 10 s after,
// otherwise every 5; onLive hears each sample while it runs, then the end.
func TestCadenceAndLiveUpdates(t *testing.T) {
	clk := newClock()
	f := newFakeSwap(t, clk)
	f.set(func(f *fakeSwap) { f.state, f.prom = frontLlama, llamaProm })
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}}, nil)
	var mu sync.Mutex
	var got []LiveUpdate
	onLive := func(u LiveUpdate) { mu.Lock(); got = append(got, u); mu.Unlock() }
	e := c.engines[0]
	read := func(d time.Duration) time.Duration {
		clk.add(d)
		return c.refresh(context.Background(), e, onLive)
	}
	if n := c.pass(context.Background(), onLive)[e]; n != idleEvery {
		t.Errorf("idle: next in %v", n)
	}
	prom := func(read, readSec, out, outSec int) string {
		return fmt.Sprintf("%s %d\n%s %d\n%s %d\n%s %d\n", promPromptTokens, 120000+read, promPromptSeconds, 60+readSec,
			promOutputTokens, 9000+out, promOutputSeconds, 180+outSec)
	}
	steps := []struct {
		slot map[string]any
		prom string
	}{
		{map[string]any{"id_task": 1, "is_processing": true, "n_prompt_tokens_processed": 4096, "n_prompt_tokens_cache": 0, "next_token": []any{map[string]any{"n_decoded": 0}}}, prom(0, 0, 0, 0)},
		{map[string]any{"id_task": 1, "is_processing": true, "n_prompt_tokens_processed": 8000, "n_prompt_tokens_cache": 0, "next_token": []any{map[string]any{"n_decoded": 20}}}, prom(8000, 4, 0, 0)},
		{map[string]any{"id_task": 1, "is_processing": true, "n_prompt_tokens_processed": 8000, "n_prompt_tokens_cache": 0, "next_token": []any{map[string]any{"n_decoded": 60}}}, prom(8000, 4, 0, 0)},
		{map[string]any{"id_task": 2, "is_processing": false, "n_prompt_tokens_processed": 0, "n_prompt_tokens_cache": 0, "next_token": []any{map[string]any{"n_decoded": 0}}}, prom(8000, 4, 100, 2)},
	}
	for i, st := range steps {
		f.set(func(f *fakeSwap) { f.slot, f.prom = st.slot, st.prom })
		if n := read(time.Second); n != time.Second {
			t.Errorf("step %d: next in %v", i, n)
		}
	}
	mu.Lock()
	if len(got) != 4 || got[0].Live.Phase != PhasePrefill || got[2].Live.Phase != PhaseDecode || got[3].Ended == nil || got[3].Live.Phase != PhaseIdle {
		t.Errorf("live updates: %+v", got)
	}
	mu.Unlock()
	if n := read(8 * time.Second); n != time.Second {
		t.Errorf("9 s after: next in %v", n)
	}
	if n := read(2 * time.Second); n != idleEvery {
		t.Errorf("11 s after: next in %v", n)
	}
	v := engineNamed(t, c.Snapshot(), "front")
	// Its output is what the counters counted, the same tokens its writing speed is measured over.
	if v.Last == nil || v.Last.Source != SourceSampled || !is(v.Last.Output, 100) || v.Rates == nil {
		t.Fatalf("last: %+v", v.Last)
	}
	// The counters' growth is the request's: 8000 read in 4 s and 100 written in 2 s of the engine's own time.
	l, r := v.Last, v.Rates
	if *l.PromptMs != 4000 || *l.DecodeMs != 2000 || *l.Prefill != 2000 || *l.Decode != 50 || *l.TTFT != 1 {
		t.Errorf("last: %+v", l)
	}
	if *r.Prefill.Last != 2000 || *r.Decode.Last != 50 || *r.Prefill.Mean10m != 2000 || *r.Decode.Mean10m != 50 ||
		*r.Prefill.Mean != 2000 || *r.Decode.Mean != 50 || *r.TTFT != 1 || r.Prefill.Source != SourceSampled || r.Decode.Model != "qwen3.8:27b" {
		t.Errorf("rates: %+v", r)
	}
}

// When onLive hears that a request ended, the snapshot already has it: what
// goes out then (familiar/<id>/ai) shows the request that ended, not the one
// before.
func TestEndedRequestIsInTheSnapshotFirst(t *testing.T) {
	clk := newClock()
	f := newFakeSwap(t, clk)
	f.set(func(f *fakeSwap) { f.state, f.prom = frontLlama, llamaProm })
	c, _ := testCollector(t, clk, []EngineConfig{{Name: "front", Kind: KindSwap, URL: f.srv.URL}}, nil)
	ends := 0
	onLive := func(u LiveUpdate) {
		if u.Ended == nil {
			return
		}
		ends++
		v := engineNamed(t, c.Snapshot(), "front")
		if v.Last == nil || v.Last.End == nil || !v.Last.End.Equal(*u.Ended.End) || v.Busy || v.Live.Phase != PhaseIdle {
			t.Errorf("the snapshot when the request ended: %+v %+v", v.Last, v.Live)
		}
	}
	e := c.engines[0]
	c.pass(context.Background(), onLive)
	for _, sl := range []map[string]any{
		{"id_task": 1, "is_processing": true, "n_prompt_tokens_processed": 4096, "n_prompt_tokens_cache": 0, "next_token": []any{map[string]any{"n_decoded": 0}}},
		{"id_task": 1, "is_processing": true, "n_prompt_tokens_processed": 4096, "n_prompt_tokens_cache": 0, "next_token": []any{map[string]any{"n_decoded": 30}}},
		{"id_task": 2, "is_processing": false, "n_prompt_tokens_processed": 0, "n_prompt_tokens_cache": 0, "next_token": []any{map[string]any{"n_decoded": 0}}},
	} {
		f.set(func(f *fakeSwap) { f.slot = sl })
		clk.add(time.Second)
		c.refresh(context.Background(), e, onLive)
	}
	if ends != 1 {
		t.Errorf("%d ends heard", ends)
	}
}
