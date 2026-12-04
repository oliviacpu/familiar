// Package ai reads this machine's local model servers (LocalAI's swap.py
// fronts, Ollama, llama-server, Hermes's llama.cpp) and the Mac's model
// router for Familiar: what's loaded, how full its context is, and how fast
// it reads and writes.
//
// It only ever sends GET requests, for a fixed list of paths per kind of
// server (client.go), and checks what a server is before asking it anything
// else (discover.go): on these servers the wrong path loads a model. It reads
// numbers and names, never prompt or reply text.
package ai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/url"
	"regexp"
	"sync"
	"time"
)

// EngineConfig is one model server set in Familiar's settings.
type EngineConfig struct {
	Name    string `json:"name"`
	Kind    string `json:"kind"`              // swap, ollama or llama
	URL     string `json:"url"`               // the server alone: http://127.0.0.1:11434
	Context int    `json:"context,omitempty"` // its window, for a server that doesn't say
}

// Config is what the collector needs.
type Config struct {
	Engines  []EngineConfig
	Probe    bool          // also look on the known loopback ports
	Poll     time.Duration // how often a busy engine is sampled; 1 s if unset
	Sessions bool          // read the harnesses' conversations (sessions.go; the Mac only)
	Logf     func(format string, args ...any)

	// OnCalls hears the router's calls when they change (calls.go), and
	// OnSessions the conversations when they change (runSessions). Both are
	// called from Run's reads, and should hand the work on rather than wait.
	OnCalls    func(*Calls)
	OnSessions func(*Sessions)
}

var engineName = regexp.MustCompile(`^[a-z0-9_]{1,32}$`)

// configurable are the kinds that can be set in ai_engines.
var configurable = map[string]bool{KindSwap: true, KindOllama: true, KindLlama: true}

// CheckEngines checks configured engines: names are unique slugs, kinds are
// known, and addresses are a server alone, with no user or password, and not
// LocalAI's router's. Its errors leave the address out.
func CheckEngines(es []EngineConfig) error {
	seen := map[string]bool{}
	for _, e := range es {
		if !engineName.MatchString(e.Name) {
			return fmt.Errorf("ai_engines: name %q may only have a-z, 0-9 and _ (at most 32)", e.Name)
		}
		if e.Name == "router" {
			return errors.New("ai_engines: router is the Mac's model router's name; pick another")
		}
		if seen[e.Name] {
			return fmt.Errorf("ai_engines: %s is named twice", e.Name)
		}
		seen[e.Name] = true
		if !configurable[e.Kind] {
			return fmt.Errorf("ai_engines %s: kind %q should be swap, ollama or llama", e.Name, e.Kind)
		}
		if _, err := checkURL(e.URL); err != nil {
			return fmt.Errorf("ai_engines %s: url %w", e.Name, err)
		}
		if isRouterAddr(e.URL) {
			return fmt.Errorf("ai_engines %s: url is LocalAI's router's port, which takes anything but /router/state for a model call; familiar finds the router itself", e.Name)
		}
		if e.Context < 0 {
			return fmt.Errorf("ai_engines %s: context can't be negative", e.Name)
		}
	}
	return nil
}

const (
	idleEvery    = 5 * time.Second
	reprobeEvery = 60 * time.Second
	slowEvery    = 60 * time.Second // things that rarely change: versions, model lists, /props
)

// Collector reads the engines in the background and keeps a snapshot.
type Collector struct {
	cfg        Config
	now        func() time.Time
	logf       func(string, ...any)
	poll       time.Duration
	idle       time.Duration
	reprobe    time.Duration
	routerIdle time.Duration
	hermes     *hermesCand
	sessPace   [2]time.Duration // how often the conversations are read: while one is active, and else
	sessGap    time.Duration    // OnSessions hears of a change at most this often

	mu        sync.Mutex
	engines   []*engine // the router too, which the snapshot shows apart
	cands     []*candidate
	views     map[*engine]Engine
	ready     bool
	router    *Router         // the router's last read
	routed    *routed         // and the calls in it, for the engines it sends them to
	notRouter map[string]bool // host:ports where /router/state was answered by something else: never asked again

	sess     *sessionReader // nil when the harnesses' conversations aren't read
	sessions *Sessions      // their last read

	calls     *Calls    // the router's calls, as last read
	callsSig  string    // what OnCalls last heard, without its time
	callsSent time.Time // and when
}

type candidate struct {
	cfg    EngineConfig
	next   time.Time
	logged bool
	found  bool
}

// engine is one server being read, and what's kept between reads. mu makes
// one read at a time.
type engine struct {
	mu       sync.Mutex
	cfg      EngineConfig
	cl       *client
	verified bool
	logged   bool
	list     listing // from /v1/models
	seenAt   time.Time

	front  frontState
	ollama ollamaState
	llama  llamaState
	hermes *hermesState // Hermes's llama.cpp, followed through its server.json
	rt     routerTrack  // the Mac's router
	sizes  map[string]*int64

	samp       *sampler // nil for Ollama, which reports nothing live
	book       rateBook
	engineRecs []Request // the engine's own records (PolyStrata)
	queued     *int
	skew       *time.Duration // its clock ahead of ours, once known
	out        []LiveUpdate   // what onLive hears once this read's view is stored
}

// skewMoves is how far a server's clock, read against ours, may move before
// it's taken as set again rather than as a read's latency.
const skewMoves = 2 * time.Second

// skewOf is how far ahead of ours the engine's clock runs: from the first
// answer that gives its time (epoch seconds), and again only when that moves
// by more than skewMoves. Each read's latency moves the estimate a little,
// and times taken from the server's clock must not move with it.
func (e *engine) skewOf(theirs *float64, now time.Time) time.Duration {
	if theirs != nil && *theirs > 0 {
		if est := skew(theirs, now); e.skew == nil || (est-*e.skew).Abs() > skewMoves {
			e.skew = &est
		}
	}
	if e.skew == nil {
		return 0
	}
	return *e.skew
}

func (c *Collector) newEngine(ec EngineConfig, cl *client) *engine {
	e := &engine{cfg: ec, cl: cl}
	if ec.Kind == KindSwap || ec.Kind == KindLlama || ec.Kind == KindLlamaRouter {
		e.samp = newSampler(c.poll, "llama-server")
	}
	if ec.Kind == KindSwap {
		e.front.used, e.front.ttft = map[string]time.Time{}, map[string]float64{}
		e.samp.onEnd = func(r *Request) {
			// The front saw the request arrive: its effort, and its start if the
			// sampler missed it. Its record of the same request takes the
			// sampler's time to first token where it has none of its own
			// (frontState.sampledFirst).
			rows := []Request{*r}
			f := withEffort(rows, e.front.requests, c.idle+1500*time.Millisecond, e.front.used, true)[0]
			*r = rows[0]
			if f != nil && f.key != "" && r.TTFT != nil {
				e.front.ttft[f.key] = *r.TTFT
				e.front.sampledFirst()
			}
		}
	}
	return e
}

// New makes a collector. Engines that fail CheckEngines are left out, and
// so is a second engine with a name or address already taken.
func New(cfg Config) *Collector {
	c := &Collector{cfg: cfg, now: time.Now, logf: cfg.Logf, poll: cfg.Poll, idle: idleEvery, reprobe: reprobeEvery,
		routerIdle: routerIdle, views: map[*engine]Engine{}, notRouter: map[string]bool{},
		sessPace: [2]time.Duration{sessionsBusy, sessionsEvery}, sessGap: sessionsGap}
	if c.logf == nil {
		c.logf = log.Printf
	}
	if c.poll <= 0 {
		c.poll = time.Second
	}
	taken, named := map[string]bool{}, map[string]bool{}
	for _, ec := range cfg.Engines {
		if CheckEngines([]EngineConfig{ec}) != nil || taken[hostPort(ec.URL)] || named[ec.Name] {
			continue
		}
		cl, _ := newClient(ec.Kind, ec.URL)
		c.engines = append(c.engines, c.newEngine(ec, cl))
		taken[hostPort(ec.URL)], named[ec.Name] = true, true
	}
	if cfg.Probe {
		for _, ec := range loopback {
			if !taken[hostPort(ec.URL)] {
				c.cands = append(c.cands, &candidate{cfg: ec})
			}
		}
		if p := hermesFile(); p != "" {
			c.hermes = &hermesCand{path: p}
		}
	}
	if cfg.Sessions {
		if st, ok := sessionStorePaths(); ok {
			c.sess = newSessionReader(st, c.logf)
		}
	}
	return c
}

// Run reads the engines until ctx ends: each on its own schedule, and the
// loopback ports for engines not yet found every minute. onLive, if given,
// hears each sample while an engine is busy.
func (c *Collector) Run(ctx context.Context, onLive func(LiveUpdate)) {
	var wg sync.WaitGroup
	if c.sess != nil {
		wg.Add(1)
		go func() {
			defer wg.Done()
			c.runSessions(ctx)
		}()
	}
	start := func(e *engine, d time.Duration) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			t := time.NewTimer(d)
			defer t.Stop()
			for {
				select {
				case <-ctx.Done():
					return
				case <-t.C:
				}
				t.Reset(c.refresh(ctx, e, onLive))
			}
		}()
	}
	for e, d := range c.pass(ctx, onLive) {
		start(e, d)
	}
	t := time.NewTicker(c.reprobe)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			wg.Wait()
			return
		case <-t.C:
			for _, e := range c.probe(ctx) {
				start(e, c.refresh(ctx, e, onLive))
			}
		}
	}
}

// runSessions reads the harnesses' conversations until ctx ends: every 3
// seconds while any session is active, else every 15 (sessPace). When what
// it read changed, OnSessions hears it, at most every 2 seconds (sessGap).
func (c *Collector) runSessions(ctx context.Context) {
	t := time.NewTimer(0)
	defer t.Stop()
	var sent []byte
	var sentAt time.Time
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
		}
		s := c.ReadSessions(ctx)
		if sig := sessionsSig(s); !bytes.Equal(sig, sent) && c.cfg.OnSessions != nil && time.Since(sentAt) >= c.sessGap {
			sent, sentAt = sig, time.Now()
			c.cfg.OnSessions(s)
		}
		t.Reset(c.sessionsPace(s))
	}
}

// sessionsPace is when the conversations are read next: soon while any is
// active.
func (c *Collector) sessionsPace(s *Sessions) time.Duration {
	if s != nil {
		for _, x := range s.Sessions {
			if x.Active {
				return c.sessPace[0]
			}
		}
	}
	return c.sessPace[1]
}

// sessionsSig is what a read of the conversations says, without when it was
// read, for telling whether anything changed.
func sessionsSig(s *Sessions) []byte {
	if s == nil {
		return nil
	}
	x := *s
	x.At = time.Time{}
	b, _ := json.Marshal(struct {
		S Sessions
		T []Turn
	}{x, s.Turns})
	return b
}

// SessionsOn is whether the harnesses' conversations are read here.
func (c *Collector) SessionsOn() bool { return c.sess != nil }

// ReadSessions reads the harnesses' conversations now, keeps them for
// Sessions and returns them; nil when they aren't read here.
func (c *Collector) ReadSessions(ctx context.Context) *Sessions {
	if c.sess == nil {
		return nil
	}
	s := c.sess.read(ctx, c.now())
	c.mu.Lock()
	c.sessions = s
	c.mu.Unlock()
	return s
}

// Sessions is the harnesses' conversations as last read, or nil before the
// first read. Each read makes a new one, so it's never changed after: don't
// change it either.
func (c *Collector) Sessions() *Sessions {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.sessions
}

// Once reads everything one time and returns the snapshot.
func (c *Collector) Once(ctx context.Context) Snapshot {
	c.pass(ctx, nil)
	return *c.Snapshot()
}

// pass looks for engines and reads each one once, all at the same time. It
// returns when each should next be read.
func (c *Collector) pass(ctx context.Context, onLive func(LiveUpdate)) map[*engine]time.Duration {
	c.probe(ctx)
	c.mu.Lock()
	engines := append([]*engine(nil), c.engines...)
	c.mu.Unlock()
	next := make([]time.Duration, len(engines))
	var wg sync.WaitGroup
	for i, e := range engines {
		wg.Add(1)
		go func() {
			defer wg.Done()
			next[i] = c.refresh(ctx, e, onLive)
		}()
	}
	wg.Wait()
	c.mu.Lock()
	c.ready = true
	c.mu.Unlock()
	out := map[*engine]time.Duration{}
	for i, e := range engines {
		out[e] = next[i]
	}
	return out
}

// probe tries the loopback candidates that are due, and adds those that turn
// out to be the kind expected. One that's something else is logged once and
// asked nothing but /v1/models again; where the router was expected, it's
// asked nothing ever again (markNotRouter), and nor is one that took too long
// to answer there.
func (c *Collector) probe(ctx context.Context) []*engine {
	var found []*engine
	for _, cand := range c.cands {
		if cand.found || c.now().Before(cand.next) || c.isNotRouter(cand.cfg) {
			continue
		}
		cand.next = c.now().Add(c.reprobe * 9 / 10) // due by the next tick, whatever the timer's jitter
		cl, err := newClient(cand.cfg.Kind, cand.cfg.URL)
		if err != nil {
			continue
		}
		v, l := verify(ctx, cl)
		switch v {
		case unreachable:
			cand.logged = false
			continue
		case mismatched:
			c.markNotRouter(cand.cfg)
			if !cand.logged {
				c.logf("ai: %s doesn't answer like %s; leaving it alone", cand.cfg.URL, cand.cfg.Kind)
				cand.logged = true
			}
			continue
		case slow: // only ever the router's port
			c.markNotRouter(cand.cfg)
			c.logf("ai: %s took over %v to answer /router/state, which LocalAI's router answers at once; asking it nothing again", cand.cfg.URL, requestTimeout)
			continue
		}
		cand.found = true
		ec := cand.cfg
		c.mu.Lock()
		for _, e := range c.engines {
			if e.cfg.Name == ec.Name {
				u, _ := url.Parse(ec.URL)
				ec.Name += "_" + u.Port()
				break
			}
		}
		e := c.newEngine(ec, cl)
		e.verified, e.list = true, l
		c.engines = append(c.engines, e)
		c.mu.Unlock()
		c.logf("ai: found %s (%s) at %s", ec.Name, ec.Kind, ec.URL)
		found = append(found, e)
	}
	if e := c.probeHermes(ctx); e != nil {
		found = append(found, e)
	}
	return found
}

// markNotRouter remembers a port where the router was expected and something
// else answered /router/state, or nothing did in time: swap.py would load a
// model for it, so it's never asked again while Familiar runs.
func (c *Collector) markNotRouter(ec EngineConfig) {
	if ec.Kind != KindRouter {
		return
	}
	c.mu.Lock()
	c.notRouter[hostPort(ec.URL)] = true
	c.mu.Unlock()
}

func (c *Collector) isNotRouter(ec EngineConfig) bool {
	if ec.Kind != KindRouter {
		return false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.notRouter[hostPort(ec.URL)]
}

var errUnexpected = errors.New("unexpected answer")

// refresh reads one engine and publishes what it found, then tells onLive
// what happened during the read: only once the view is stored, so a
// snapshot taken when a request ends has it. It returns when the engine
// should next be read.
func (c *Collector) refresh(ctx context.Context, e *engine, onLive func(LiveUpdate)) time.Duration {
	e.mu.Lock()
	next := c.read(ctx, e, onLive)
	out := e.out
	e.out = nil
	e.mu.Unlock()
	if onLive != nil {
		for _, u := range out {
			onLive(u)
		}
	}
	return next
}

// read is refresh's read, with e.mu held.
func (c *Collector) read(ctx context.Context, e *engine, onLive func(LiveUpdate)) time.Duration {
	if e.cfg.Kind == KindRouter {
		return c.refreshRouter(ctx, e, onLive)
	}
	now := c.now()
	if e.hermes != nil {
		c.followHermes(e, now, onLive)
		if e.hermes.gone != "" { // nothing is asked of a server Hermes no longer names
			v := Engine{Name: e.cfg.Name, Kind: e.cfg.Kind, URL: e.cl.url(), State: StateOff, Note: e.hermes.gone}
			e.verified = false
			c.dropChild(e, now, onLive)
			c.offline(e, &v, now, onLive)
			return c.idle
		}
	}
	v := Engine{Name: e.cfg.Name, Kind: e.cfg.Kind, URL: e.cl.url(), State: StateOff}
	if !e.verified {
		switch verdict, l := verify(ctx, e.cl); verdict {
		case verified:
			e.verified, e.logged, e.list = true, false, l
		case unreachable:
			v.Note = "not answering"
			c.offline(e, &v, now, onLive)
			return c.idle
		case mismatched:
			if !e.logged {
				c.logf("ai: %s (%s) doesn't answer like %s; asking it only /v1/models, once a minute", e.cfg.Name, e.cfg.URL, e.cfg.Kind)
				e.logged = true
			}
			v.Note = "doesn't answer like " + e.cfg.Kind
			c.offline(e, &v, now, onLive)
			return c.reprobe
		}
	}
	next := c.idle
	var err error
	switch e.cfg.Kind {
	case KindSwap:
		next, err = c.refreshFront(ctx, e, now, &v, onLive)
	case KindOllama:
		next, err = c.refreshOllama(ctx, e, now, &v)
	case KindLlama:
		next, err = c.refreshLlama(ctx, e, now, &v, onLive)
	case KindLlamaRouter:
		next, err = c.refreshHermes(ctx, e, now, &v, onLive)
	}
	if err != nil {
		// Down, or something else now: check what it is again before asking anything more.
		e.verified = false
		if e.hermes != nil {
			c.dropChild(e, now, onLive)
		}
		v = Engine{Name: e.cfg.Name, Kind: e.cfg.Kind, URL: e.cl.url(), State: StateOff, Note: "not answering"}
		c.offline(e, &v, now, onLive)
		return c.idle
	}
	e.seenAt = now
	c.finishView(e, &v, now)
	c.publish(e, v)
	return next
}

// serverName is what an engine's live note calls it when it doesn't answer.
var serverName = map[string]string{KindSwap: "the front", KindLlama: "llama-server", KindLlamaRouter: "Hermes's llama.cpp"}

// offline publishes an engine that isn't answering, keeping its last
// requests and speeds; a request it was running shows no more, and ends,
// cut off, if it stays down (sampler.miss).
func (c *Collector) offline(e *engine, v *Engine, now time.Time, onLive func(LiveUpdate)) {
	if e.samp != nil {
		c.live(e, now, e.samp.down(now, serverName[e.cfg.Kind]), onLive)
	}
	c.finishView(e, v, now)
	v.Busy = false
	c.publish(e, *v)
}

// finishView adds what's kept across reads: what's running, the speed
// history, the last requests from the best source, and the speeds. The
// router's records count for an engine that reports nothing live itself
// (Ollama), and for one that does once they carry the reply's timings.
func (c *Collector) finishView(e *engine, v *Engine, now time.Time) {
	var frontDone []Request // a request still running is no record yet; withEffort matches all of them
	for _, q := range e.front.requests {
		if q.End != nil {
			frontDone = append(frontDone, q)
		}
	}
	bySource := map[string][]Request{SourceFront: frontDone}
	c.mu.Lock()
	r := c.routed
	c.mu.Unlock()
	if routedRecs := r.requests(r.keysFor(e.cfg.URL), e.samp != nil); len(routedRecs) > 0 {
		for _, q := range routedRecs {
			e.book.record(now, q)
		}
		bySource[SourceRouter] = routedRecs
	}
	if e.samp != nil {
		live, hist, sampled := e.samp.view()
		if live.Current != nil {
			live.Queued = e.queued
		}
		v.Live, v.History = &live, hist
		bySource[SourceSampled] = sampled
		if e.samp.busy() {
			v.Busy = true
		}
	}
	if v.Busy && v.State == StateIdle {
		v.State = StateBusy
	}
	recs := append([]Request(nil), e.engineRecs...)
	withEffort(recs, e.front.requests, 1500*time.Millisecond, nil, false)
	for _, q := range recs {
		e.book.record(now, q)
	}
	for _, q := range e.front.requests {
		e.book.record(now, q)
	}
	bySource[SourceEngine] = recs
	if recent := best(now, bySource); len(recent) > 0 {
		v.Recent = append([]Request(nil), recent[:min(len(recent), keepRequests)]...)
		v.Last = &v.Recent[0]
	}
	v.Rates = engineRates(now, v.Last, &e.book, lifetime(v))
	for k, at := range e.front.used {
		if now.Sub(at) > meanWindow {
			delete(e.front.used, k)
			delete(e.front.ttft, k)
		}
	}
	if !e.seenAt.IsZero() {
		t := e.seenAt
		v.SeenAt = &t
	}
}

// observe gives the sampler one read of the engine's slot, taken at at
// (when the answer arrived), and tells onLive while a request runs and when
// it ends.
func (c *Collector) observe(e *engine, at time.Time, sl *slot, model string, onLive func(LiveUpdate)) {
	c.live(e, at, e.samp.observe(at, sl, model), onLive)
}

// live keeps what onLive hears about a sample: refresh tells it once the
// read's view is stored.
func (c *Collector) live(e *engine, now time.Time, ended *Request, onLive func(LiveUpdate)) {
	if ended != nil {
		e.book.record(now, *ended)
	}
	if onLive == nil || (ended == nil && !e.samp.busy()) {
		return
	}
	l, _, _ := e.samp.view()
	u := LiveUpdate{Engine: e.cfg.Name, At: now, Live: l}
	if ended != nil {
		q := *ended
		u.Ended = &q
	}
	e.out = append(e.out, u)
}

// next is when an engine should be read again: soon while it's busy and for
// a little after, otherwise at the idle pace.
func (c *Collector) next(e *engine, now time.Time, active bool) time.Duration {
	if active || (e.samp != nil && e.samp.fast(now)) {
		return c.poll
	}
	return c.idle
}

func (c *Collector) publish(e *engine, v Engine) {
	c.mu.Lock()
	c.views[e] = v
	c.mu.Unlock()
}

// Snapshot is a copy of what was last read, or nil before the first read.
// An engine the router sends calls to shows what the router says runs on it
// when it can't say itself (Ollama).
func (c *Collector) Snapshot() *Snapshot {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !c.ready {
		return nil
	}
	s := &Snapshot{V: 1, At: c.now(), Engines: []Engine{}}
	for _, e := range c.engines {
		v, ok := c.views[e]
		if !ok || e.cfg.Kind == KindRouter {
			continue
		}
		if keys := c.routed.keysFor(v.URL); len(keys) > 0 {
			v.Routed = true
			if e.samp == nil {
				routedLive(&v, c.routed.liveOn(keys))
			}
		}
		s.Engines = append(s.Engines, v)
	}
	if c.router != nil {
		r := *c.router
		r.Hosts = append([]RouterHost(nil), r.Hosts...)
		s.Router = &r
	}
	return s
}

// routedLive gives an engine the router's view of what runs on it.
func routedLive(v *Engine, l *Live) {
	if l == nil {
		v.Live = &Live{Phase: PhaseIdle}
		return
	}
	c := *l
	if l.Current != nil {
		cur := *l.Current
		c.Current = &cur
	}
	v.Live, v.Busy = &c, true
	if v.State == StateIdle || v.State == StateUnloaded {
		v.State = StateBusy
	}
}
