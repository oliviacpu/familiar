package ai

import (
	"math"
	"strconv"
	"time"
)

// The sampler follows the request an engine is running from its slot state,
// a sample a second while busy: ai-dash's rgbSampler (LocalAI/dash/live.ts),
// with the same fixes. It reads llama-server's and the MLX server's /slots,
// and PolyStrata's JSON /metrics through polystrataSlot.

const (
	keepRequests = 12
	historyLen   = 180
	decodeWindow = 3500 * time.Millisecond
	fastAfter    = 10 * time.Second // keep sampling fast this long after a request
	meanWindow   = 10 * time.Minute
	maxFailed    = 5 // reads in a row that didn't answer, after which a request running is over
)

type point struct {
	t time.Time
	v float64
}

// rateOf is tokens per second between the first and last point, or nil.
func rateOf(points ...point) *float64 {
	if len(points) < 2 {
		return nil
	}
	a, b := points[0], points[len(points)-1]
	if !b.t.After(a.t) || b.v < a.v {
		return nil
	}
	return fin(round((b.v-a.v)/b.t.Sub(a.t).Seconds(), 1))
}

// polystrataSlot puts PolyStrata's live figures in llama-server's slot shape,
// so one sampler reads both. Its task id is how many requests have finished
// (one slot: it moves on when a request ends), the tokens written are
// `generated`, the cached ones the prompt less `prompt_total` (what it has to
// read), and the tokens read are those plus `prompt_read` while reading, and
// the whole prompt once writing.
//
// `reused` alone can still hold the previous request's count until the new one
// reports its own, and added to the read position it doubled a 55K prompt to
// 109K on 2026-11-29. So the reused prefix comes from the two totals when there
// are both, and never runs past the prompt. Cached tokens are never counted as
// read: a reused 55K prefix counted as read made a reading peak of 55,369 tok/s.
func polystrataSlot(m *polyMetrics) *slot {
	if m == nil || m.Live == nil || m.Live.State == "" {
		return nil
	}
	L := m.Live
	busy := L.State == "reading" || L.State == "generating"
	prompt := fnum(L.PromptTokens)
	promptCap := prompt
	if prompt == 0 {
		promptCap = math.Inf(1)
	}
	total := L.PromptTotal
	var cached float64
	switch {
	case !busy:
	case total != nil && prompt != 0:
		cached = math.Max(0, prompt-*total)
	default:
		cached = math.Min(fnum(L.Reused), promptCap)
	}
	var read float64
	switch {
	case L.State == "generating":
		read = prompt
	case busy:
		totalCap := math.Inf(1)
		if total != nil {
			totalCap = *total
		}
		read = math.Min(cached+math.Min(fnum(L.PromptRead), totalCap), promptCap)
	}
	decoded := 0.0
	if busy {
		decoded = fnum(L.Generated)
	}
	var task float64
	if m.Totals != nil {
		task = fnum(m.Totals.Requests)
	}
	processed := math.Max(0, read-cached)
	sl := &slot{ID: ptr(0.0), IDTask: &task, Busy: busy, Cache: &cached, Processed: &processed, dec: ptr(int(decoded))}
	if busy && prompt > 0 {
		sl.NPrompt = &prompt // the prompt's size, for how far reading it has got
	}
	return sl
}

func fnum(p *float64) float64 {
	if p == nil || math.IsNaN(*p) {
		return 0
	}
	return *p
}

// running is the request being followed.
type running struct {
	start, last time.Time
	startSeen   bool // a sample just before it was idle or another request, so start is within a poll
	model       string
	prompt      *int // known once writing starts
	size        *int // the prompt's size while it's read, where the server says (sized)
	cached      int
	processed   int // prompt tokens read so far, cached ones included
	decoded     int
	ttft        *float64
	prefillEnd  *time.Time
	decFirst    *point // the first sample with a written token, and the latest
	decLast     *point
	grown       counters // the engine's counters' growth over it (llama-server)
	counted     bool
	restored    int // tokens that came back from a cache but were reported as read (maxReadTPS)
}

// A conversation restored from an engine's RAM cache can come back counted as
// read, not cached: on 2026-12-03 rgb's PolyStrata put a 44,429-token prefix
// into its read count within a second, and the live reading speed showed
// 44,941 tok/s falling to 5,505, where the engine's own timings said 519.6.
// Nothing here reads faster than maxReadTPS, so a step of at least minRestore
// tokens at a faster rate is a restore: counted as cached, and the reading
// speed starts after it. llama-server's 4,096-token steps stay under
// minRestore. (ai-dash's L-RGB-6, LocalAI cdf6ee7.)
const (
	maxReadTPS = 10_000
	minRestore = 12_000
)

// sampler follows one engine.
type sampler struct {
	poll      time.Duration
	server    string // for its note: PolyStrata, llama-server
	sized     bool   // its slot's n_prompt_tokens is the prompt's size while it's read: PolyStrata's and llama-server's
	live      Live
	cur       *running
	recent    []Request // newest first
	history   []Sample  // oldest first
	task      *int
	firstRead *point // the request's first sample of tokens read (cached ones not)
	lastRead  *point // when that last went up, while reading
	dec       []point
	prevAt    time.Time
	lastBusy  time.Time
	pending   *counters      // counter growth read before the request it belongs to was seen
	onEnd     func(*Request) // what the caller knows about a finished request (its effort, a start the front saw)
	failed    int            // reads in a row that didn't answer
	lost      bool           // a request was given up on: the next one's start isn't known
}

func newSampler(poll time.Duration, server string) *sampler {
	return &sampler{poll: poll, server: server, sized: true, live: Live{Phase: PhaseIdle}}
}

func (s *sampler) busy() bool { return s.cur != nil }

// fast is whether the engine should be read again soon: it's busy, or was
// in the last few seconds (an agent's next call follows its last).
func (s *sampler) fast(t time.Time) bool {
	return s.cur != nil || (!s.lastBusy.IsZero() && t.Sub(s.lastBusy) < fastAfter)
}

// observe takes one read of the engine's slot (nil: it didn't answer) at t,
// and returns the request that ended with it, if one did.
func (s *sampler) observe(t time.Time, sl *slot, model string) *Request {
	defer func() { s.prevAt, s.pending = t, nil }()
	if sl == nil {
		return s.miss(t, s.server)
	}
	s.failed = 0
	s.live.Note = ""
	decoded := sl.decoded()
	cached := num(sl.Cache)
	read := num(sl.Processed) + cached
	var ended *Request
	if sl.Busy && (s.cur == nil || !sameTask(sl.task(), s.task)) {
		ended = s.finish(t)
		seen := !s.prevAt.IsZero() && t.Sub(s.prevAt) <= s.poll*3/2 && !s.lost
		s.lost = false
		s.cur = &running{start: t, last: t, startSeen: seen, model: model, cached: cached, processed: read}
		if s.pending != nil { // what the counters grew by since the last read went into this request
			s.cur.grown, s.cur.counted = *s.pending, true
		}
		s.firstRead = &point{t, float64(read - cached)}
		s.lastRead = s.firstRead
	}
	s.task = sl.task()
	if !sl.Busy {
		if e := s.finish(t); e != nil {
			ended = e
		}
		s.live.Phase, s.live.Current = PhaseIdle, nil
		s.live.Prefill, s.live.Decode = nil, nil
		s.sample(t)
		return ended
	}
	s.lastBusy = t
	c := s.cur
	c.last = t
	if decoded == 0 {
		if step := float64(read-cached-c.restored) - s.lastRead.v; step >= minRestore &&
			step/math.Max(t.Sub(s.lastRead.t).Seconds(), 0.001) > maxReadTPS {
			c.restored += int(step)
			s.firstRead = &point{t, s.lastRead.v}
			s.lastRead = s.firstRead
		}
		c.cached = cached + c.restored // what reading found cached; a writing answer may report a stale count
		if v := float64(read - cached - c.restored); v > s.lastRead.v {
			s.lastRead = &point{t, v}
		}
		// While it reads, the prompt's size, where the server says: n_prompt_tokens
		// runs ahead of what's read then (and grows with what's written after).
		if n := intp(sl.NPrompt); s.sized && n != nil && *n >= read && *n > 0 {
			c.size = n
		}
	}
	c.processed = max(c.processed, read)
	c.decoded = decoded
	if decoded > 0 && c.prefillEnd == nil {
		end := t
		c.prefillEnd = &end
		// First seen already writing, its first token came some time since the
		// last read: under a poll after it started, which is no time to first
		// token. It stays unknown, never 0.
		if c.startSeen && t.After(c.start) {
			c.ttft = fin(round(t.Sub(c.start).Seconds(), 3))
		}
		c.prompt = ptr(c.processed)
		s.dec = nil // the reading samples would drag the writing speed down
		c.decFirst = &point{t, float64(decoded)}
	}
	if decoded > 0 {
		c.decLast = &point{t, float64(decoded)}
	}
	s.dec = append(s.dec, point{t, float64(decoded)})
	for len(s.dec) > 0 && t.Sub(s.dec[0].t) > decodeWindow {
		s.dec = s.dec[1:]
	}
	s.live.Prefill, s.live.Decode = nil, nil
	if decoded > 0 {
		s.live.Phase = PhaseDecode
		s.live.Decode = rateOf(s.dec...)
	} else {
		s.live.Phase = PhasePrefill
		s.live.Prefill = rateOf(*s.firstRead, *s.lastRead)
	}
	cur := c.request()
	s.live.Current = &cur
	s.sample(t)
	return ended
}

// miss is a read at t whose slot didn't answer, from who. After maxFailed
// in a row, the request running is given up on.
func (s *sampler) miss(t time.Time, who string) *Request {
	s.failed++
	s.live.Phase, s.live.Note = PhaseUnknown, who+" not answering"
	s.live.Prefill, s.live.Decode = nil, nil
	var ended *Request
	if s.failed >= maxFailed {
		ended = s.abandon()
	}
	s.sample(t)
	return ended
}

// down is a read at t of an engine that isn't answering at all: what it was
// running shows no more, and is given up on if it stays down.
func (s *sampler) down(t time.Time, who string) *Request {
	ended := s.miss(t, who)
	s.live.Current = nil
	s.prevAt = t
	return ended
}

// abandon ends the request running as incomplete, when Familiar can no longer
// see it (the server stopped answering, or the front says nothing runs), and
// goes back to the idle pace. What ran after the last sample that saw it
// isn't known, so it ends there and its speeds don't count.
func (s *sampler) abandon() *Request {
	if s.cur == nil {
		return nil
	}
	ended := s.end(s.cur.last, true)
	s.live.Current = nil
	s.lastBusy, s.lost = time.Time{}, true
	return ended
}

// unloaded is a read while the engine holds no model: whatever ran is over,
// and nothing is asked of the server.
func (s *sampler) unloaded(t time.Time) *Request {
	ended := s.finish(t)
	s.task, s.pending, s.failed = nil, nil, 0
	s.live = Live{Phase: PhaseIdle, Note: "no model loaded"}
	s.sample(t)
	s.prevAt = t
	return ended
}

// count adds the engine's counters' growth since the last read to the
// running request. With none running, it's kept for one that this read finds
// started.
func (s *sampler) count(d counters) {
	if s.cur != nil {
		s.cur.grown = s.cur.grown.plus(d)
		s.cur.counted = true
		return
	}
	s.pending = &d
}

func sameTask(a, b *int) bool { return a != nil && b != nil && *a == *b }

// finish closes the running request at t, keeping what was read as its prompt
// size if it ended between samples.
func (s *sampler) finish(t time.Time) *Request {
	if s.cur == nil {
		return nil
	}
	return s.end(t, false)
}

// end closes the running request at t. One that's incomplete keeps its counts
// and no speeds.
func (s *sampler) end(t time.Time, incomplete bool) *Request {
	c := s.cur
	end := t
	if c.last.After(end) {
		end = c.last
	}
	if c.prompt == nil {
		c.prompt = ptr(c.processed)
	}
	r := c.request()
	r.End = &end
	r.Read = nil
	r.key = "sampled|" + strconv.FormatInt(c.start.UnixNano(), 10)
	if s.firstRead != nil && s.lastRead != nil && s.lastRead.t.After(s.firstRead.t) {
		r.readTok, r.readSec = s.lastRead.v-s.firstRead.v, s.lastRead.t.Sub(s.firstRead.t).Seconds()
	}
	if c.decFirst != nil && c.decLast != nil && c.decLast.t.After(c.decFirst.t) {
		r.outTok, r.outSec = c.decLast.v-c.decFirst.v, c.decLast.t.Sub(c.decFirst.t).Seconds()
	}
	if c.counted { // the engine's own timing beats a sampled one
		if c.grown.readSec > 0 {
			r.readTok, r.readSec = c.grown.readTok, c.grown.readSec
			r.PromptMs = fin(round(c.grown.readSec*1000, 1))
		}
		if c.grown.outSec > 0 {
			// Its output is the tokens the counters timed, so it agrees with its writing speed.
			r.outTok, r.outSec = c.grown.outTok, c.grown.outSec
			r.DecodeMs = fin(round(c.grown.outSec*1000, 1))
			r.Output = ptr(int(c.grown.outTok))
		}
	}
	if incomplete {
		r.Incomplete = true
		r.readTok, r.readSec, r.outTok, r.outSec = 0, 0, 0, 0
		r.PromptMs, r.DecodeMs = nil, nil
	}
	r.rates()
	if c.prefillEnd != nil && c.prefillEnd.After(c.start) { // one first seen already writing has no first token time (observe)
		r.firstToken = *c.prefillEnd
	}
	if s.onEnd != nil {
		s.onEnd(&r)
	}
	s.recent = append([]Request{r}, s.recent...)
	if len(s.recent) > keepRequests {
		s.recent = s.recent[:keepRequests]
	}
	s.cur, s.firstRead, s.lastRead, s.dec = nil, nil, nil, nil
	return &r
}

// request is the running request as a record so far.
func (c *running) request() Request {
	r := Request{Source: SourceSampled, Model: c.model, Start: c.start, Cached: ptr(c.cached), Output: ptr(c.decoded), TTFT: c.ttft,
		Read: ptr(c.processed)}
	switch {
	case c.prompt != nil:
		r.Prompt = ptr(*c.prompt)
		if *c.prompt > 0 {
			r.CacheHit = fin(round(100*float64(c.cached)/float64(*c.prompt), 1))
		}
	case c.size != nil: // still reading: how far it has got is read_tokens of prompt_tokens
		r.Prompt = ptr(*c.size)
	}
	return r
}

func (s *sampler) sample(t time.Time) {
	s.history = append(s.history, Sample{T: t, Prefill: s.live.Prefill, Decode: s.live.Decode})
	if len(s.history) > historyLen {
		s.history = s.history[len(s.history)-historyLen:]
	}
}

// view is a copy of what the sampler shows, safe to publish.
func (s *sampler) view() (Live, []Sample, []Request) {
	l := s.live
	if l.Current != nil {
		c := *l.Current
		l.Current = &c
	}
	return l, append([]Sample(nil), s.history...), append([]Request(nil), s.recent...)
}
