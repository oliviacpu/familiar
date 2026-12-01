package ai

import (
	"bufio"
	"bytes"
	"encoding/json"
	"math"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// codex-local (Codex with CODEX_HOME=~/.codex-local) writes each conversation
// as JSON lines, in sessions/YYYY/MM/DD/rollout-<time>-<id>.jsonl. Of each
// line Familiar decodes only: the first session_meta's id, parent, working
// folder and provider (not its instructions), turn_context's model and
// folder, token_count's usage and window, task_started's time, whether a
// turn failed (not its message), and compactions. Everything else, the text
// included, is skipped by the decoder, never kept.

func newCodexTail(home string) *jsonlTail {
	root := ""
	if home != "" {
		root = filepath.Join(home, "sessions")
	}
	return &jsonlTail{root: root, globs: []string{"*/*/*/rollout-*.jsonl"},
		newConv: func(_, path string) jsonlConv { return newCodexConv(path) }, maxLine: maxJSONLine, files: map[string]*tailFile{}}
}

type codexConv struct {
	id, parent, project, provider, model string
	meta                                 bool // a session_meta was read: the first is the conversation's own (a fork's copies of its source's come after)
	started, updated                     time.Time
	window                               *int
	calls, turns                         int
	turnCalls                            int        // calls before the current turn
	sum                                  codexUsage // over the calls counted, each call's own usage added up
	last                                 *codexUsage
	lastTotal, lastLast                  int64 // Codex's total_tokens and last_token_usage's, as of the last count read
	callStart, callEnd, turnStart        time.Time
	failed                               bool // the latest turn failed after one of its calls
	full                                 bool // the server said the context was full, since the last call
	estimate                             *int // Codex's estimate of the context since the last call (after a compaction)
	compactions                          int
	compacted                            *Compaction
	compactedLast                        bool // the last compaction came after the last call
}

// codexLine is all Familiar decodes of a line.
type codexLine struct {
	Type      string       `json:"type"`
	Timestamp string       `json:"timestamp"`
	Payload   codexPayload `json:"payload"`
}

type codexPayload struct {
	Type      string          `json:"type"`
	ID        string          `json:"id"`               // session_meta
	Parent    string          `json:"parent_thread_id"` // session_meta: a subagent's
	Cwd       string          `json:"cwd"`              // session_meta, turn_context: only its name is kept
	Provider  string          `json:"model_provider"`   // session_meta
	Model     string          `json:"model"`            // turn_context
	Info      *codexInfo      `json:"info"`             // token_count
	Window    *float64        `json:"model_context_window"`
	StartedAt *float64        `json:"started_at"` // task_started: epoch seconds
	Error     json.RawMessage `json:"error"`      // task_complete: only whether there is one is looked at, never kept
}

type codexInfo struct {
	Total  *codexUsage `json:"total_token_usage"`
	Last   *codexUsage `json:"last_token_usage"`
	Window *float64    `json:"model_context_window"`
}

// codexUsage is Codex's count, OpenAI's way: input_tokens includes the cached
// ones, and output_tokens the reasoning ones.
type codexUsage struct {
	Input      int64 `json:"input_tokens"`
	Cached     int64 `json:"cached_input_tokens"`
	CacheWrite int64 `json:"cache_write_input_tokens"`
	Output     int64 `json:"output_tokens"`
	Reasoning  int64 `json:"reasoning_output_tokens"`
	Total      int64 `json:"total_tokens"`
}

func (u *codexUsage) add(v codexUsage) {
	u.Input += v.Input
	u.Cached += v.Cached
	u.CacheWrite += v.CacheWrite
	u.Output += v.Output
	u.Reasoning += v.Reasoning
	u.Total += v.Total
}

// A payload that isn't an object (some lines' are other things) decodes as
// nothing, rather than failing the line.
func (p *codexPayload) UnmarshalJSON(b []byte) error {
	if len(b) == 0 || b[0] != '{' {
		return nil
	}
	type plain codexPayload
	return json.Unmarshal(b, (*plain)(p))
}

func newCodexConv(path string) *codexConv {
	// rollout-2026-11-20T14-11-26-<thread id>.jsonl, or after a revert
	// rollout-<time>-<thread id>_<rollout id>.jsonl: its id until session_meta gives it.
	name, _, _ := strings.Cut(strings.TrimSuffix(filepath.Base(path), ".jsonl"), "_")
	id := name
	if len(name) > 36 {
		id = name[len(name)-36:]
	}
	return &codexConv{id: clip(id, 128)}
}

func positive(f *float64) *int {
	if f == nil || *f < 1 || *f > math.MaxInt32 {
		return nil
	}
	n := int(*f)
	return &n
}

func (c *codexConv) add(line []byte) {
	var l codexLine
	if json.Unmarshal(line, &l) != nil {
		return
	}
	ts, _ := time.Parse(time.RFC3339Nano, l.Timestamp)
	if !ts.IsZero() {
		if c.started.IsZero() || ts.Before(c.started) {
			c.started = ts
		}
		if ts.After(c.updated) {
			c.updated = ts
		}
	}
	p := l.Payload
	switch {
	case l.Type == "session_meta":
		if c.meta {
			return // a fork's copy of its source's
		}
		c.meta = true
		if p.ID != "" {
			c.id = clip(p.ID, 128)
		}
		c.parent = clip(p.Parent, 128)
		c.provider = clip(p.Provider, 128)
		if p.Cwd != "" {
			c.project = clip(projectName(p.Cwd), 128)
		}
	case l.Type == "turn_context":
		if p.Model != "" {
			c.model = modelID(p.Model)
		}
		if p.Cwd != "" {
			c.project = clip(projectName(p.Cwd), 128)
		}
	case l.Type == "compacted": // the conversation's history was summarized
		c.compactions++
		c.compacted = &Compaction{At: timep(ts), Post: c.estimate} // an estimate Codex gave just before, if it did
		c.compactedLast = true
	case l.Type == "event_msg" && p.Type == "task_started":
		c.turnStart = ts
		if ts.IsZero() && p.StartedAt != nil {
			c.turnStart = time.Unix(int64(*p.StartedAt), 0)
		}
		c.turnCalls, c.failed = c.calls, false
		if w := positive(p.Window); w != nil {
			c.window = w
		}
	case l.Type == "event_msg" && p.Type == "task_complete":
		c.turns++
		failed := len(p.Error) > 0 && string(p.Error) != "null"
		c.failed = failed && c.calls > c.turnCalls // a turn that failed before any call (its server down) marks no earlier call
	case l.Type == "event_msg" && p.Type == "token_count" && p.Info != nil:
		c.count(p.Info, ts)
	}
}

// count takes a token_count. A new total is a new call, whose own usage is
// added up (Codex's total restarts when it marks the context full). The same
// total again is no call: a repeat, or after a compaction Codex's estimate of
// what's left (its last_token_usage).
func (c *codexConv) count(info *codexInfo, ts time.Time) {
	if w := positive(info.Window); w != nil {
		c.window = w
	}
	t, l := info.Total, info.Last
	if t == nil {
		return
	}
	lt := int64(0)
	if l != nil {
		lt = l.Total
	}
	switch {
	case t.Total == c.lastTotal && lt == c.lastLast:
		return // the same count again
	case t.Total == c.lastTotal:
		// The same total with a new last count: Codex's estimate of the context, after a compaction.
		c.lastLast = lt
		if lt > 0 {
			n := int(lt)
			c.estimate, c.full = &n, false
			if c.compactedLast && c.compacted != nil {
				cc := *c.compacted // a copy: the one published before is never changed
				cc.Post = &n
				c.compacted = &cc
			}
		}
		return
	case t.Input == 0 && t.Output == 0 && t.Total > 0 && (l == nil || (l.Input == 0 && l.Output == 0)):
		// The server said the context was full: Codex sets its total to the window, every count but the total at 0.
		c.full, c.lastTotal, c.lastLast = true, t.Total, lt
		return
	}
	c.calls++
	c.lastTotal, c.lastLast = t.Total, lt
	if l != nil {
		c.sum.add(*l)
		u := *l
		c.last = &u
	}
	c.callStart = c.turnStart
	if c.callEnd.After(c.callStart) { // a later call in the same turn began when the one before it ended
		c.callStart = c.callEnd
	}
	c.callEnd = ts
	c.full, c.estimate, c.compactedLast = false, nil, false
}

// session is the conversation so far. Its context is its last call's prompt;
// full (the window) when the server has said so since; after a compaction,
// Codex's estimate of what's left, or unknown until the next call.
func (c *codexConv) session(env sessionEnv, mtime time.Time) (Session, bool) {
	s := Session{Harness: HarnessCodexLocal, ID: c.id, Parent: c.parent, Subagent: c.parent != "", Model: c.model,
		Origin: env.origins[c.provider], Project: c.project, Started: timep(c.started), Updated: c.updated,
		Turns: c.turns, Calls: c.calls, Compactions: c.compactions}
	if c.compacted != nil {
		cc := *c.compacted
		s.Compacted = &cc
	}
	if s.Updated.IsZero() {
		if c.calls == 0 && c.compactions == 0 {
			return s, false // nothing of a conversation yet
		}
		s.Updated = mtime
	}
	if c.calls > 0 {
		u := c.sum
		reasoning := u.Reasoning
		s.Tokens = SessionTokens{In: max(u.Input-u.Cached, 0), Out: u.Output, CacheRead: u.Cached, CacheWrite: u.CacheWrite, Reasoning: &reasoning}
	}
	window := c.window
	if window == nil {
		window = env.window
	}
	var used *int
	switch {
	case c.full && window != nil:
		used = window
	case c.estimate != nil:
		used = c.estimate
	case c.compactedLast:
	case c.last != nil:
		n := int(c.last.Input)
		used = &n
	}
	if l := c.last; l != nil {
		prompt, cached, out := int(l.Input), int(l.Cached), int(l.Output)
		fin := ""
		if c.failed {
			fin = "error"
		}
		s.Last = &Call{Start: timep(c.callStart), End: timep(c.callEnd), Prompt: &prompt, Cached: &cached, Output: &out, Finish: fin}
	}
	s.Context = contextOf(window, used)
	return s, true
}

// newestByID keeps one session per id, the most recently updated: a reverted
// codex-local conversation goes on in a second file under the same id.
func newestByID(ss []Session) []Session {
	at := map[string]int{}
	var out []Session
	for _, s := range ss {
		if i, ok := at[s.ID]; ok {
			if s.Updated.After(out[i].Updated) {
				out[i] = s
			}
			continue
		}
		at[s.ID] = len(out)
		out = append(out, s)
	}
	return out
}

// codex-local: ~/.codex-local/config.toml.

// readCodexConfig reads each model provider's server from codex-local's
// config.toml: base_url under [model_providers.<name>], or in an inline table
// under [model_providers], and nothing else. Its TOML is read line by line,
// for those keys only, so no TOML parser is needed; a provider it can't read
// has no origin.
func readCodexConfig(path string) map[string]string {
	data, err := readSmall(path)
	if err != nil {
		return nil
	}
	out := map[string]string{}
	table := ""
	sc := bufio.NewScanner(bytes.NewReader(data))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if strings.HasPrefix(line, "[") {
			if i := strings.LastIndex(line, "]"); i >= 0 {
				line = line[:i+1] // without a comment after it
			}
			var parts []string
			for _, p := range strings.Split(strings.Trim(line, "[] "), ".") {
				parts = append(parts, strings.Trim(strings.TrimSpace(p), `"'`))
			}
			table = strings.Join(parts, ".")
			continue
		}
		key, value, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		key = strings.Trim(strings.TrimSpace(key), `"'`)
		switch {
		case strings.HasPrefix(table, "model_providers.") && key == "base_url":
			if o := origin(tomlString(value)); o != "" {
				out[strings.TrimPrefix(table, "model_providers.")] = o
			}
		case table == "model_providers" && strings.HasPrefix(strings.TrimSpace(value), "{"): // mac = { base_url = "…", … }
			if m := inlineBaseURL.FindStringSubmatch(value); m != nil {
				if o := origin(m[1]); o != "" {
					out[key] = o
				}
			}
		}
	}
	return out
}

var inlineBaseURL = regexp.MustCompile(`(?:^|[{,\s])base_url\s*=\s*["']([^"']*)["']`)

// tomlString is a one-line TOML string's value, without its quotes or a
// comment after it.
func tomlString(v string) string {
	v = strings.TrimSpace(v)
	if v == "" {
		return ""
	}
	if q := v[0]; q == '"' || q == '\'' {
		if i := strings.IndexByte(v[1:], q); i >= 0 {
			return v[1 : i+1]
		}
		return ""
	}
	v, _, _ = strings.Cut(v, "#")
	return strings.TrimSpace(v)
}
