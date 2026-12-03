package ai

import (
	"regexp"
	"sort"
	"strings"
	"time"
)

// What each conversation is doing, and the harnesses' own model calls
// (turns): ai-dash's statusOf, pendingAfter and markInterrupted
// (LocalAI/dash/server.ts).

// Session statuses.
const (
	StatusWaiting    = "waiting"    // a call is out, and no token has come back yet
	StatusGenerating = "generating" // its first token came, and it hasn't ended
	StatusTools      = "tools"      // the last call ended on a tool call, and no newer call is out yet
	StatusIdle       = "idle"       // the last call ended with a stop, or the session ended
	StatusStale      = "stale"      // waiting, generating or at its tools for 15 minutes
)

const (
	staleAfter = activeWithin
	maxTurns   = 80 // turns published, newest first
)

// Turns is familiar/<id>/ai/turns: the harnesses' own model calls, newest
// first, published with the sessions.
type Turns struct {
	V     int       `json:"v"` // 1
	At    time.Time `json:"at"`
	Turns []Turn    `json:"turns"`
}

// Turn is one model call a harness made, as the harness recorded it.
type Turn struct {
	Harness string     `json:"harness"`
	Session string     `json:"session"`
	Model   string     `json:"model,omitempty"`
	Origin  string     `json:"origin,omitempty"` // host:port of the server it went to
	Start   time.Time  `json:"start"`
	First   *time.Time `json:"first,omitempty"` // its first token, where the harness says
	End     *time.Time `json:"end,omitempty"`
	Prompt  *int       `json:"prompt,omitempty"` // tokens, cached ones included
	Cached  *int       `json:"cached,omitempty"`
	Output  *int       `json:"output,omitempty"`
	Finish  string     `json:"finish,omitempty"`
	Done    bool       `json:"done"`
	Agent   string     `json:"agent,omitempty"`
}

// TurnsOf is the turns message for a read of the conversations.
func TurnsOf(s *Sessions) Turns {
	t := Turns{V: 1, At: s.At, Turns: s.Turns}
	if t.Turns == nil {
		t.Turns = []Turn{}
	}
	return t
}

// statusOf is what a session is doing, from its last call: busy is the
// harness saying it's at work between calls (OpenCode). Waiting, generating
// and tools go stale after 15 minutes; idle never does.
func statusOf(last *Turn, busy bool, updated, now time.Time) (string, time.Time) {
	if last == nil {
		return StatusIdle, updated
	}
	var s string
	var since time.Time
	switch {
	case !last.Done && last.First == nil:
		s, since = StatusWaiting, last.Start
	case !last.Done:
		s, since = StatusGenerating, *last.First
	case busy || toolFinish(last.Finish):
		s, since = StatusTools, orTime(last.End, updated)
	default:
		return StatusIdle, orTime(last.End, updated)
	}
	if now.Sub(since) > staleAfter {
		return StatusStale, since
	}
	return s, since
}

func toolFinish(f string) bool { return f == "tool_use" || f == "tool-calls" || f == "tool_calls" }

func orTime(t *time.Time, or time.Time) time.Time {
	if t != nil {
		return *t
	}
	return or
}

// pendingAfter is a call the harness has made (or is about to) that it
// hasn't recorded yet, after prev.
func pendingAfter(prev Turn, start time.Time) Turn {
	prev.Start, prev.First, prev.End, prev.Prompt, prev.Cached, prev.Output, prev.Finish, prev.Done = start, nil, nil, nil, nil, nil, "", false
	return prev
}

// markInterrupted ends each unfinished call (oldest first) that has a later
// one after it: it was interrupted (Esc, a retry), not still running.
func markInterrupted(ts []Turn) {
	for i := 0; i < len(ts)-1; i++ {
		if !ts[i].Done {
			ts[i].Done, ts[i].Finish = true, "interrupted"
		}
	}
}

// setStatus gives a session its status from its last call.
func (s *Session) setStatus(last *Turn, busy bool, now time.Time) {
	st, since := statusOf(last, busy, s.Updated, now)
	s.Status, s.Since = st, timep(since)
}

// newestTurns keeps the newest n turns, newest first. One without a start
// is left out.
func newestTurns(ts []Turn, n int) []Turn {
	out := make([]Turn, 0, min(len(ts), n))
	for _, t := range ts {
		if !t.Start.IsZero() {
			out = append(out, t)
		}
	}
	sort.SliceStable(out, func(i, j int) bool {
		if !out[i].Start.Equal(out[j].Start) {
			return out[i].Start.After(out[j].Start)
		}
		return latestOf(out[i]).After(latestOf(out[j])) // asked together (after one tool's result): the one that went on later
	})
	if len(out) > n {
		out = out[:n]
	}
	return out
}

// latestOf is the last moment a turn says anything happened.
func latestOf(t Turn) time.Time {
	l := t.Start
	for _, x := range []*time.Time{t.First, t.End} {
		if x != nil && x.After(l) {
			l = *x
		}
	}
	return l
}

const maxTitle = 120

// title is a conversation's title as published: one line, its whitespace
// collapsed, at most 120 characters.
func title(s string) string {
	return clip(strings.Join(strings.Fields(s), " "), maxTitle)
}

var labelWord = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9:_.-]{0,63}$`)

// label keeps an agent's name (build, explore, agent:builtin:Explore, cli)
// only when it's one short word: never free text.
func label(s string) string {
	if s = strings.TrimSpace(s); labelWord.MatchString(s) {
		return s
	}
	return ""
}
