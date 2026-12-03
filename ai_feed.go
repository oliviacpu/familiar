package main

import (
	"context"
	"sync"

	"github.com/oliviacpu/familiar/ai"
)

// The AI topics that follow changes rather than the reading's tick (MQTT
// only): familiar/<id>/ai/calls, the router's calls, when the collector
// says they changed, and again with each reading while the broker hasn't
// taken the newest (the collector says nothing more once the router stops
// answering, so its last word, nothing in flight, would otherwise be lost);
// and familiar/<id>/ai/sessions with familiar/<id>/ai/turns,
// the harnesses' conversations and their calls, when the collector says they
// changed (at most every 2 seconds: ai.Collector.runSessions) and with each
// reading. Each topic's messages go out one at a time through a latest, the
// newest, so an older one never lands after it, and changes that come while
// one is going out make one message, not one each.

type aiFeed struct {
	calls    latest // the router's calls going out
	sessions latest // the conversations and their turns going out

	mu          sync.Mutex
	stopped     bool
	callsNewest *ai.Calls // the newest calls the collector gave
	callsUnsent bool      // and the broker hasn't taken them

	callsErr string // under agent.aiMu, like the other topics' errors
}

// latest runs the newest function it's given, one at a time: one given while
// another runs replaces any still waiting.
type latest struct {
	mu      sync.Mutex
	next    func()
	running bool
}

func (l *latest) put(f func()) {
	l.mu.Lock()
	l.next = f
	if l.running {
		l.mu.Unlock()
		return
	}
	l.running = true
	l.mu.Unlock()
	go func() {
		for {
			l.mu.Lock()
			f := l.next
			l.next = nil
			if f == nil {
				l.running = false
				l.mu.Unlock()
				return
			}
			l.mu.Unlock()
			f()
		}
	}()
}

// publishCalls sends the router's calls to familiar/<id>/ai/calls (retained,
// QoS 1). It's the collector's OnCalls, and never waits for the broker.
func (a *agent) publishCalls(c *ai.Calls) {
	t, ok := a.transport.(topics)
	f := &a.feed
	if !ok || c == nil || f.isStopped() {
		return
	}
	f.mu.Lock()
	f.callsNewest, f.callsUnsent = c, true
	f.mu.Unlock()
	f.calls.put(a.sendCalls(t))
}

// resendCalls sends the newest calls again, with a reading, when the broker
// didn't take them.
func (a *agent) resendCalls() {
	t, ok := a.transport.(topics)
	f := &a.feed
	if !ok {
		return
	}
	f.mu.Lock()
	unsent := f.callsUnsent && !f.stopped
	f.mu.Unlock()
	if unsent {
		f.calls.put(a.sendCalls(t))
	}
}

// sendCalls sends whatever calls are newest when it runs, not when it was
// queued, and only while the broker hasn't taken them: a resend queued just
// before the collector's next calls can't put the older ones back on the
// retained topic.
func (a *agent) sendCalls(t topics) func() {
	f := &a.feed
	return func() {
		f.mu.Lock()
		c, unsent, stopped := f.callsNewest, f.callsUnsent, f.stopped
		f.mu.Unlock()
		if stopped || c == nil || !unsent {
			return
		}
		err := sendJSON(context.Background(), t, "ai/calls", c, true, 1)
		f.mu.Lock()
		if f.callsNewest == c {
			f.callsUnsent = err != nil
		}
		f.mu.Unlock()
		a.aiMu.Lock()
		logOnce(&f.callsErr, "sending the router's calls", err)
		a.aiMu.Unlock()
	}
}

// publishSessions sends the harnesses' conversations to
// familiar/<id>/ai/sessions and their calls to familiar/<id>/ai/turns (both
// retained, QoS 1): the newest of s and the collector's last read. It's the
// collector's OnSessions, and goes with each reading; it never waits for the
// broker. Only the MQTT transport has topics.
func (a *agent) publishSessions(s *ai.Sessions) {
	t, ok := a.transport.(topics)
	if !ok || a.feed.isStopped() {
		return
	}
	a.feed.sessions.put(func() {
		if a.feed.isStopped() {
			return
		}
		if a.ai != nil {
			if n := a.ai.Sessions(); n != nil && (s == nil || n.At.After(s.At)) {
				s = n
			}
		}
		if s == nil {
			return
		}
		err := sendJSON(context.Background(), t, "ai/sessions", s, true, 1)
		if err == nil {
			err = sendJSON(context.Background(), t, "ai/turns", ai.TurnsOf(s), true, 1)
		}
		a.aiMu.Lock()
		logOnce(&a.sessErr, "sending the harnesses' conversations", err)
		a.aiMu.Unlock()
	})
}

func (f *aiFeed) isStopped() bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.stopped
}

// stop sends no more, when reporting stops.
func (f *aiFeed) stop() {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.stopped = true
}
