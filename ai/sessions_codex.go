package ai

import (
	"bufio"
	"bytes"
	"encoding/json"
	"path/filepath"
	"strings"
	"time"
)

// codex-local (Codex with CODEX_HOME=~/.codex-local) writes each conversation
// as JSON lines, in sessions/YYYY/MM/DD/rollout-<time>-<id>.jsonl. Of each
// line Familiar decodes only: session_meta's id, working folder and provider
// (not its instructions), turn_context's model, token_count's usage and
// window, task_started's and task_complete's times and whether the turn
// failed (not its message), and compactions. Everything else, the text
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
	id, project, provider, model string
	started, updated             time.Time
	window                       *int
	calls, turns                 int
	total                        *codexUsage // over the conversation, as Codex counts it
	last                         *codexUsage // its last call's
	lastTotal                    int64       // total_tokens as of the last call counted: a token_count that repeats it is no new call
	callStart, callEnd           time.Time
	turnStart                    time.Time
	failed                       bool // the latest turn ended in an error
	compactions                  int
	compacted                    *Compaction
	compactedLast                bool // the last compaction came after the last call
}

// codexLine is all Familiar decodes of a line.
type codexLine struct {
	Type      string       `json:"type"`
	Timestamp string       `json:"timestamp"`
	Payload   codexPayload `json:"payload"`
}

type codexPayload struct {
	Type      string     `json:"type"`
	ID        string     `json:"id"`             // session_meta
	Cwd       string     `json:"cwd"`            // session_meta, turn_context: only its name is kept
	Provider  string     `json:"model_provider"` // session_meta
	Model     string     `json:"model"`          // turn_context
	Info      *codexInfo `json:"info"`           // token_count
	Window    *int       `json:"model_context_window"`
	StartedAt *int64     `json:"started_at"` // task_started, task_complete: epoch seconds
	Error     *struct{}  `json:"error"`      // task_complete: whether the turn failed, never what it said
}

type codexInfo struct {
	Total  *codexUsage `json:"total_token_usage"`
	Last   *codexUsage `json:"last_token_usage"`
	Window *int        `json:"model_context_window"`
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
	// rollout-2026-11-20T14-11-26-<uuid>.jsonl: its id until session_meta gives it.
	name := strings.TrimSuffix(filepath.Base(path), ".jsonl")
	id := name
	if len(name) > 36 {
		id = name[len(name)-36:]
	}
	return &codexConv{id: clip(id, 128)}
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
	if p.Cwd != "" && (l.Type == "session_meta" || l.Type == "turn_context") {
		c.project = clip(projectName(p.Cwd), 128)
	}
	switch {
	case l.Type == "session_meta":
		if p.ID != "" {
			c.id = clip(p.ID, 128)
		}
		if p.Provider != "" {
			c.provider = clip(p.Provider, 128)
		}
	case l.Type == "turn_context":
		if p.Model != "" {
			c.model = modelID(p.Model)
		}
	case l.Type == "compacted": // the conversation's history was summarized; Codex gives no sizes
		c.compactions++
		c.compacted = &Compaction{At: timep(ts)}
		c.compactedLast = true
	case l.Type == "event_msg" && p.Type == "task_started":
		c.turnStart = ts
		if p.StartedAt != nil && *p.StartedAt > 0 {
			c.turnStart = time.Unix(*p.StartedAt, 0)
		}
		c.failed = false
		if p.Window != nil && *p.Window > 0 {
			c.window = p.Window
		}
	case l.Type == "event_msg" && p.Type == "task_complete":
		c.turns++
		c.failed = p.Error != nil
	case l.Type == "event_msg" && p.Type == "token_count" && p.Info != nil:
		if p.Info.Window != nil && *p.Info.Window > 0 {
			c.window = p.Info.Window
		}
		if p.Info.Total == nil || p.Info.Total.Total == c.lastTotal {
			return // the same count again, or none: no new call
		}
		c.calls++
		c.total, c.last, c.lastTotal = p.Info.Total, p.Info.Last, p.Info.Total.Total
		c.callStart = c.turnStart
		if c.callEnd.After(c.callStart) { // a later call in the same turn began when the one before it ended
			c.callStart = c.callEnd
		}
		c.callEnd = ts
		c.compactedLast = false
	}
}

// session is the conversation so far. Its context is its last call's prompt;
// a compaction since leaves it unknown until the next call, since Codex gives
// no size after one.
func (c *codexConv) session(env sessionEnv, mtime time.Time) (Session, bool) {
	s := Session{Harness: HarnessCodexLocal, ID: c.id, Model: c.model, Origin: env.origins[c.provider], Project: c.project,
		Started: timep(c.started), Updated: c.updated, Turns: c.turns, Calls: c.calls, Compactions: c.compactions, Compacted: c.compacted}
	if s.Updated.IsZero() {
		if c.calls == 0 && c.compactions == 0 {
			return s, false // nothing of a conversation yet
		}
		s.Updated = mtime
	}
	if t := c.total; t != nil {
		reasoning := t.Reasoning
		s.Tokens = SessionTokens{In: max(t.Input-t.Cached, 0), Out: t.Output, CacheRead: t.Cached, CacheWrite: t.CacheWrite, Reasoning: &reasoning}
	}
	window := c.window
	if window == nil {
		window = env.window
	}
	var used *int
	if l := c.last; l != nil {
		prompt, cached, out := int(l.Input), int(l.Cached), int(l.Output)
		if !c.compactedLast {
			used = &prompt
		}
		fin := ""
		if c.failed {
			fin = "error"
		}
		s.Last = &Call{Start: timep(c.callStart), End: timep(c.callEnd), Prompt: &prompt, Cached: &cached, Output: &out, Finish: fin}
	}
	s.Context = contextOf(window, used)
	return s, true
}

// codex-local: ~/.codex-local/config.toml.

// readCodexConfig reads each model provider's server from codex-local's
// config.toml: base_url under [model_providers.<name>] and nothing else. Its
// TOML is read line by line, for those keys only, so no TOML parser is
// needed; a provider it can't read has no origin.
func readCodexConfig(path string) map[string]string {
	data, err := readSmall(path)
	if err != nil {
		return nil
	}
	out := map[string]string{}
	provider := ""
	sc := bufio.NewScanner(bytes.NewReader(data))
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if strings.HasPrefix(line, "[") {
			provider = ""
			table := strings.Trim(line, "[] ")
			if name, ok := strings.CutPrefix(table, "model_providers."); ok {
				provider = strings.Trim(name, `"'`)
			}
			continue
		}
		key, value, ok := strings.Cut(line, "=")
		if !ok || provider == "" || strings.TrimSpace(key) != "base_url" {
			continue
		}
		value = strings.TrimSpace(value)
		if i := strings.Index(value, " #"); i >= 0 {
			value = strings.TrimSpace(value[:i])
		}
		if o := origin(strings.Trim(value, `"'`)); o != "" {
			out[provider] = o
		}
	}
	return out
}
