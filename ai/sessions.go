package ai

// Conversations: what the agent harnesses on this computer (Hermes, OpenCode,
// claude-local and codex-local) have been doing, read from their own stores every 15
// seconds: sessions, token totals, how full each one's context is, and its
// last model call. Numbers, ids and names only: no prompt or reply text, and
// no titles, which are written from prompts.
//
// The SQLite stores are read with the sqlite3 program, read-only, with fixed
// SELECTs that return numbers, ids, model names, the server's address and the
// project folder's name: message text never leaves SQLite. claude-local's
// and codex-local's JSON lines are decoded into structs with only the fields
// used (sessions_claude.go, sessions_codex.go), so the text on them is
// skipped, never kept.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

// The harnesses whose conversations Familiar reads.
const (
	HarnessHermes      = "hermes"
	HarnessOpenCode    = "opencode"
	HarnessClaudeLocal = "claude_local"
	HarnessCodexLocal  = "codex_local"
)

const (
	sessionsEvery  = 15 * time.Second // how often the stores are read
	activeWithin   = 15 * time.Minute // a session updated this recently, and not ended, is active
	sessionsWithin = 24 * time.Hour   // how far back sessions are published
	maxSessions    = 50
	sqliteTimeout  = 3 * time.Second
	maxConfigFile  = 1 << 20
)

// Sessions is familiar/<id>/ai/sessions: the conversations this computer's
// harnesses had in the last day.
type Sessions struct {
	V         int       `json:"v"` // 1
	At        time.Time `json:"at"`
	Harnesses []Harness `json:"harnesses"` // those whose store is on this computer
	Sessions  []Session `json:"sessions"`  // updated in the last day, newest first, at most 50
}

// Harness is one harness's conversations, summed up.
type Harness struct {
	Name      string   `json:"name"`
	Active    int      `json:"active"`            // sessions active (updated in the last 15 minutes, not ended), subagents apart
	Subagents int      `json:"subagents_active"`  // subagents active
	Recent    int      `json:"sessions_24h"`      // sessions updated in the last day, subagents included (at most 50)
	Session   string   `json:"session,omitempty"` // the latest active session
	Model     string   `json:"model,omitempty"`   // its model
	Context   *Context `json:"context,omitempty"` // its context, as of its last call
	Error     string   `json:"error,omitempty"`   // why the store couldn't be read
}

// Session is one conversation, or one subagent's.
type Session struct {
	Harness     string        `json:"harness"`
	ID          string        `json:"id"`
	Parent      string        `json:"parent,omitempty"`
	Subagent    bool          `json:"subagent,omitempty"`
	Model       string        `json:"model,omitempty"`   // its latest call's
	Origin      string        `json:"origin,omitempty"`  // host:port of the server its calls go to
	Project     string        `json:"project,omitempty"` // the folder it runs in, by name
	Started     *time.Time    `json:"started,omitempty"`
	Updated     time.Time     `json:"updated"`
	Ended       *time.Time    `json:"ended,omitempty"`
	Active      bool          `json:"active"`
	Turns       int           `json:"turns"` // replies that handed back to the user (not tool calls)
	Calls       int           `json:"calls"` // model calls
	Tokens      SessionTokens `json:"tokens"`
	Context     *Context      `json:"context,omitempty"` // as of its last call
	Compactions int           `json:"compactions"`
	Compacted   *Compaction   `json:"last_compaction,omitempty"`
	Last        *Call         `json:"last,omitempty"`
}

// SessionTokens are a session's token counts over all its calls.
type SessionTokens struct {
	In         int64  `json:"in"` // prompt tokens read, cached ones apart
	Out        int64  `json:"out"`
	CacheRead  int64  `json:"cache_read"`
	CacheWrite int64  `json:"cache_write"`
	Reasoning  *int64 `json:"reasoning,omitempty"`
}

// Call is a session's last model call.
type Call struct {
	Start  *time.Time `json:"start,omitempty"`
	End    *time.Time `json:"end,omitempty"`
	Prompt *int       `json:"prompt,omitempty"` // tokens, cached ones included
	Cached *int       `json:"cached,omitempty"`
	Output *int       `json:"output,omitempty"`
	Finish string     `json:"finish,omitempty"`
}

// Compaction is when a session's context was last summarized, and its size
// before and after where the harness says.
type Compaction struct {
	At   *time.Time `json:"at,omitempty"`
	Pre  *int       `json:"pre,omitempty"`
	Post *int       `json:"post,omitempty"`
}

// sessionStores is where each harness keeps its sessions on this computer
// (sessions_darwin.go). An empty path is a store not read.
type sessionStores struct {
	sqlite         string // the sqlite3 program
	hermesDB       string // ~/.hermes/state.db
	hermesConfig   string // ~/.hermes/config.yaml
	hermesWindows  string // ~/.hermes/context_length_cache.yaml
	openCodeDB     string // ~/.local/share/opencode/opencode.db
	openCodeConfig string // ~/.config/opencode/opencode.json
	claudeProjects string // ~/.claude-local/projects
	claudeSettings string // ~/.claude-local/settings.json
	codexHome      string // ~/.codex-local: sessions/ and config.toml
}

// sessionReader reads the stores. mu makes one read at a time: the claude-local
// and codex-local tails keep where they got to in each file.
type sessionReader struct {
	mu     sync.Mutex
	st     sessionStores
	query  func(ctx context.Context, db, sql string) ([]byte, error)
	logf   func(string, ...any)
	logged map[string]string // per harness, the error last logged
	claude *jsonlTail
	codex  *jsonlTail
}

func newSessionReader(st sessionStores, logf func(string, ...any)) *sessionReader {
	r := &sessionReader{st: st, logf: logf, logged: map[string]string{}, claude: newClaudeTail(st.claudeProjects), codex: newCodexTail(st.codexHome)}
	r.query = func(ctx context.Context, db, sql string) ([]byte, error) { return querySQLite(ctx, st.sqlite, db, sql) }
	return r
}

// read reads each harness whose store is on this computer.
func (r *sessionReader) read(ctx context.Context, now time.Time) *Sessions {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := &Sessions{V: 1, At: now, Harnesses: []Harness{}, Sessions: []Session{}}
	for _, src := range []struct {
		name, store string
		read        func() ([]Session, error)
	}{
		{HarnessHermes, r.st.hermesDB, func() ([]Session, error) { return r.readHermes(ctx, now) }},
		{HarnessOpenCode, r.st.openCodeDB, func() ([]Session, error) { return r.readOpenCode(ctx, now) }},
		{HarnessClaudeLocal, r.st.claudeProjects, func() ([]Session, error) {
			window, origin := readClaudeSettings(r.st.claudeSettings)
			return r.claude.read(now, sessionEnv{window: window, origin: origin})
		}},
		{HarnessCodexLocal, r.st.codexHome, func() ([]Session, error) {
			ss, err := r.codex.read(now, sessionEnv{origins: readCodexConfig(filepath.Join(r.st.codexHome, "config.toml"))})
			return newestByID(ss), err
		}},
	} {
		if src.store == "" {
			continue
		}
		if _, err := os.Stat(src.store); err != nil {
			continue // not on this computer
		}
		ss, err := src.read()
		ss = recent(ss, now)
		h := summarize(src.name, ss)
		if err != nil {
			h.Error = err.Error() // published: no paths
			detail := h.Error
			var se *sqliteError
			if errors.As(err, &se) {
				detail = se.detail // the log on this computer may name them
			}
			if r.logged[src.name] != detail {
				r.logf("ai: %s's sessions: %s", src.name, detail)
				r.logged[src.name] = detail
			}
		} else {
			delete(r.logged, src.name)
		}
		out.Harnesses = append(out.Harnesses, h)
		out.Sessions = append(out.Sessions, ss...)
	}
	newestFirst(out.Sessions)
	if len(out.Sessions) > maxSessions {
		out.Sessions = out.Sessions[:maxSessions]
	}
	return out
}

// recent keeps the sessions updated in the last day, newest first, and marks
// those active.
func recent(ss []Session, now time.Time) []Session {
	out := make([]Session, 0, len(ss))
	for _, s := range ss {
		if s.Updated.IsZero() || now.Sub(s.Updated) > sessionsWithin {
			continue
		}
		s.Active = s.Ended == nil && now.Sub(s.Updated) <= activeWithin
		out = append(out, s)
	}
	newestFirst(out)
	if len(out) > maxSessions {
		out = out[:maxSessions]
	}
	return out
}

func newestFirst(ss []Session) {
	sort.SliceStable(ss, func(i, j int) bool { return ss[i].Updated.After(ss[j].Updated) })
}

// summarize counts a harness's active sessions, newest first, and takes the
// latest one's context.
func summarize(name string, ss []Session) Harness {
	h := Harness{Name: name, Recent: len(ss)}
	for _, s := range ss {
		switch {
		case !s.Active:
		case s.Subagent:
			h.Subagents++
		default:
			h.Active++
			if h.Session == "" {
				h.Session, h.Model, h.Context = s.ID, s.Model, s.Context
			}
		}
	}
	return h
}

// querySQLite runs one fixed SELECT with the sqlite3 program, read-only: the
// -readonly flag and a mode=ro address, so it can neither change a database
// nor make one, waiting up to a second while a harness is writing. -init
// keeps a ~/.sqliterc from changing what it prints. Its errors say what went
// wrong in a few fixed words (sqliteError): sqlite3's own first line, which
// names the query's fault and never a row, also names the database's path.
func querySQLite(ctx context.Context, bin, db, query string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, sqliteTimeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, "-readonly", "-json", "-init", os.DevNull, "-cmd", ".timeout 1000", sqliteURI(db), query)
	out, errOut := &capped{max: maxBody}, &capped{max: 4096}
	cmd.Stdout, cmd.Stderr = out, errOut
	err := cmd.Run()
	name := filepath.Base(db)
	switch {
	case ctx.Err() != nil:
		return nil, fmt.Errorf("%s: sqlite3 took too long", name)
	case err != nil:
		msg, _, _ := strings.Cut(strings.TrimSpace(errOut.String()), "\n")
		if msg == "" {
			msg = err.Error()
		}
		return nil, &sqliteError{public: name + ": " + sqliteProblem(msg), detail: name + ": " + clip(msg, 160)}
	case out.over:
		return nil, fmt.Errorf("%s: sqlite3's answer is too large", name)
	}
	return out.Bytes(), nil
}

// sqliteError is a query that failed: what's published (public), and
// sqlite3's own first line (detail), which names the database's path, for
// this computer's log alone.
type sqliteError struct{ public, detail string }

func (e *sqliteError) Error() string { return e.public }

// sqliteProblem is what sqlite3 said went wrong, in a few fixed words.
func sqliteProblem(msg string) string {
	m := strings.ToLower(msg)
	for _, p := range []struct{ has, says string }{
		{"unable to open", "unable to open"},
		{"locked", "database is locked"},
		{"busy", "database is busy"},
		{"not a database", "not a database"},
		{"malformed", "database is malformed"},
		{"no such table", "not the tables expected"},
		{"no such column", "not the columns expected"},
		{"readonly", "read-only"},
		{"read-only", "read-only"},
	} {
		if strings.Contains(m, p.has) {
			return p.says
		}
	}
	return "sqlite3 failed"
}

// sqliteURI is a read-only file: address for a database path.
func sqliteURI(path string) string {
	var b strings.Builder
	b.WriteString("file:")
	for i := 0; i < len(path); i++ {
		c := path[i]
		if c == '?' || c == '#' || c == '%' || c <= ' ' || c >= 0x7f {
			fmt.Fprintf(&b, "%%%02X", c)
		} else {
			b.WriteByte(c)
		}
	}
	return b.String() + "?mode=ro"
}

// capped keeps at most max bytes of a program's output.
type capped struct {
	bytes.Buffer
	max  int
	over bool
}

func (c *capped) Write(p []byte) (int, error) {
	if room := c.max - c.Len(); len(p) > room {
		c.over = true
		if room > 0 {
			c.Buffer.Write(p[:room])
		}
		return len(p), nil
	}
	return c.Buffer.Write(p)
}

// rows decodes sqlite3 -json output; no rows is no output at all.
func rows[T any](name string, out []byte) ([]T, error) {
	var rs []T
	if len(bytes.TrimSpace(out)) == 0 {
		return nil, nil
	}
	if err := json.Unmarshal(out, &rs); err != nil {
		return nil, fmt.Errorf("%s: sqlite3's answer isn't the JSON expected", name)
	}
	return rs, nil
}

// Hermes: ~/.hermes/state.db.

// hermesSQL reads the Hermes sessions updated since a time (Unix seconds,
// the %d): their own counters; the model and server of their latest main
// calls (session_model_usage, task ”); the folder's name; how many replies
// ended a turn and how many compression summaries there are (COUNT only);
// the last reply's time and finish reason, and when its call was asked; and
// the prompt and reply sizes of the last call (model_config._usage_anchor,
// what Hermes measures its context from). Subagents are Hermes's delegates.
const hermesSQL = `SELECT s.id AS id, s.parent_session_id AS parent,
 (s.source = 'subagent' OR json_extract(CASE WHEN json_valid(s.model_config) THEN s.model_config END, '$._delegate_from') IS NOT NULL) AS subagent,
 COALESCE(u.model, s.model) AS model,
 COALESCE(u.billing_base_url, s.billing_base_url) AS base_url,
 replace(s.cwd, rtrim(s.cwd, replace(s.cwd, '/', '')), '') AS project,
 s.started_at AS started, COALESCE(s.last_activity_at, s.started_at) AS updated, s.ended_at AS ended,
 s.api_call_count AS calls, s.input_tokens AS tok_in, s.output_tokens AS tok_out,
 s.cache_read_tokens AS cache_read, s.cache_write_tokens AS cache_write, s.reasoning_tokens AS reasoning,
 json_extract(CASE WHEN json_valid(s.model_config) THEN s.model_config END, '$._usage_anchor.prompt_tokens') AS last_prompt,
 json_extract(CASE WHEN json_valid(s.model_config) THEN s.model_config END, '$._usage_anchor.completion_tokens') AS last_output,
 (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id AND m.role = 'assistant'
   AND m.finish_reason IS NOT NULL AND m.finish_reason <> 'tool_calls') AS turns,
 (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id AND m._compressed_summary = 1) AS compactions,
 (SELECT MAX(m.timestamp) FROM messages m WHERE m.session_id = s.id AND m._compressed_summary = 1) AS compacted_at,
 (SELECT p.timestamp FROM messages p WHERE p.session_id = s.id AND p.id < a.id ORDER BY p.id DESC LIMIT 1) AS last_start,
 a.timestamp AS last_end, a.finish_reason AS last_finish
FROM sessions s
LEFT JOIN session_model_usage u ON u.rowid = (SELECT x.rowid FROM session_model_usage x
   WHERE x.session_id = s.id AND x.task = '' ORDER BY x.last_seen DESC LIMIT 1)
LEFT JOIN messages a ON a.id = (SELECT MAX(x.id) FROM messages x WHERE x.session_id = s.id AND x.role = 'assistant')
WHERE COALESCE(s.last_activity_at, s.started_at) >= %d
ORDER BY updated DESC LIMIT 50`

type hermesRow struct {
	ID          string   `json:"id"`
	Parent      string   `json:"parent"`
	Subagent    float64  `json:"subagent"`
	Model       string   `json:"model"`
	BaseURL     string   `json:"base_url"`
	Project     string   `json:"project"`
	Started     *float64 `json:"started"`
	Updated     *float64 `json:"updated"`
	Ended       *float64 `json:"ended"`
	Calls       float64  `json:"calls"`
	In          float64  `json:"tok_in"`
	Out         float64  `json:"tok_out"`
	CacheRead   float64  `json:"cache_read"`
	CacheWrite  float64  `json:"cache_write"`
	Reasoning   *float64 `json:"reasoning"`
	LastPrompt  *float64 `json:"last_prompt"`
	LastOutput  *float64 `json:"last_output"`
	Turns       float64  `json:"turns"`
	Compactions float64  `json:"compactions"`
	CompactedAt *float64 `json:"compacted_at"`
	LastStart   *float64 `json:"last_start"`
	LastEnd     *float64 `json:"last_end"`
	LastFinish  string   `json:"last_finish"`
}

func (r *sessionReader) readHermes(ctx context.Context, now time.Time) ([]Session, error) {
	out, err := r.query(ctx, r.st.hermesDB, fmt.Sprintf(hermesSQL, now.Add(-sessionsWithin).Unix()))
	if err != nil {
		return nil, err
	}
	cfg, _ := readSmall(r.st.hermesConfig)
	cache, _ := readSmall(r.st.hermesWindows)
	return parseHermes(out, hermesWindows{parseHermesConfig(cfg), parseHermesWindows(cache)})
}

// parseHermes turns hermesSQL's rows into sessions, with each one's window
// from Hermes's settings.
func parseHermes(out []byte, windows hermesWindows) ([]Session, error) {
	rs, err := rows[hermesRow]("state.db", out)
	if err != nil {
		return nil, err
	}
	var ss []Session
	for _, r := range rs {
		updated := unixSecs(r.Updated)
		if r.ID == "" || updated == nil {
			continue
		}
		s := Session{Harness: HarnessHermes, ID: clip(r.ID, 128), Parent: clip(r.Parent, 128), Subagent: r.Subagent != 0,
			Model: clip(r.Model, 128), Origin: origin(r.BaseURL), Project: clip(homeAlias(r.Project), 128),
			Started: unixSecs(r.Started), Updated: *updated, Ended: unixSecs(r.Ended),
			Turns: int(r.Turns), Calls: int(r.Calls), Compactions: int(r.Compactions),
			Tokens: SessionTokens{In: int64(r.In), Out: int64(r.Out), CacheRead: int64(r.CacheRead), CacheWrite: int64(r.CacheWrite), Reasoning: int64p(r.Reasoning)}}
		if r.CompactedAt != nil {
			s.Compacted = &Compaction{At: unixSecs(r.CompactedAt)}
		}
		used := intp(r.LastPrompt)
		s.Context = contextOf(windows.window(r.Model, r.BaseURL), used)
		if used != nil || r.LastEnd != nil {
			s.Last = &Call{Start: unixSecs(r.LastStart), End: unixSecs(r.LastEnd), Prompt: used, Output: intp(r.LastOutput), Finish: finish(r.LastFinish)}
		}
		ss = append(ss, s)
	}
	return ss, nil
}

// hermesWindows are where Hermes's windows are set: config.yaml, and the
// cache of the ones it found itself.
type hermesWindows struct {
	cfg   *hermesConfig
	cache map[string]int
}

// window is a model's window at a server: as config.yaml sets it for the
// provider at that address, or for that provider; for the model under any
// provider, when they agree; as the main model's; else as Hermes found it.
func (w hermesWindows) window(model, base string) *int {
	if model == "" {
		return nil
	}
	if c := w.cfg; c != nil {
		o := origin(base)
		names := make([]string, 0, len(c.providers))
		for n := range c.providers {
			names = append(names, n)
		}
		sort.Strings(names)
		if o != "" {
			for _, n := range names {
				if p := c.providers[n]; p.origin == o && p.models[model] > 0 {
					return ptr(p.models[model])
				}
			}
			for _, n := range names {
				if p := c.providers[n]; p.origin == o && p.window > 0 {
					return ptr(p.window)
				}
			}
		}
		found := 0
		for _, n := range names {
			if v := c.providers[n].models[model]; v > 0 {
				if found != 0 && found != v {
					found = -1
					break
				}
				found = v
			}
		}
		if found > 0 {
			return ptr(found)
		}
		if c.window > 0 && (model == c.model || (o != "" && o == c.origin)) {
			return ptr(c.window)
		}
	}
	return hermesWindow(w.cache, model, base)
}

// hermesConfig is what config.yaml says about windows: the main model's
// (model:), and each provider's and its models' (providers:).
type hermesConfig struct {
	model, origin string
	window        int
	providers     map[string]*hermesProvider
}

type hermesProvider struct {
	origin string
	window int
	models map[string]int
}

// parseHermesConfig reads config.yaml's windows. It's a small reader of
// YAML's block style that follows the keys by their indentation and keeps the
// values of context_length, api, base_url and default only (addresses as
// host:port alone): every other value, keys among them, is passed over and
// never kept.
func parseHermesConfig(data []byte) *hermesConfig {
	if len(data) == 0 {
		return nil
	}
	c := &hermesConfig{providers: map[string]*hermesProvider{}}
	provider := func(name string) *hermesProvider {
		p := c.providers[name]
		if p == nil {
			p = &hermesProvider{models: map[string]int{}}
			c.providers[name] = p
		}
		return p
	}
	type level struct {
		indent int
		key    string
	}
	var path []level
	skip := -1 // inside a block of text (key: |), the indent it's under
	for _, raw := range strings.Split(string(data), "\n") {
		line := strings.TrimRight(raw, " \t\r")
		t := strings.TrimLeft(line, " ")
		indent := len(line) - len(t)
		if t == "" || strings.HasPrefix(t, "#") {
			continue
		}
		if skip >= 0 {
			if indent > skip {
				continue
			}
			skip = -1
		}
		for len(path) > 0 && path[len(path)-1].indent >= indent {
			path = path[:len(path)-1]
		}
		if strings.HasPrefix(t, "-") {
			continue // a list's items: nothing read is in one
		}
		key, value, ok := strings.Cut(t, ": ")
		if !ok {
			if !strings.HasSuffix(t, ":") {
				continue
			}
			key, value = strings.TrimSuffix(t, ":"), ""
		}
		key = strings.Trim(strings.TrimSpace(key), `"'`)
		value, _, _ = strings.Cut(value, " #")
		value = strings.Trim(strings.TrimSpace(value), `"'`)
		if value == "" {
			path = append(path, level{indent, key})
			continue
		}
		if strings.HasPrefix(value, "|") || strings.HasPrefix(value, ">") {
			skip = indent
			continue
		}
		at := make([]string, 0, len(path)+1)
		for _, l := range path {
			at = append(at, l.key)
		}
		at = append(at, key)
		n, _ := strconv.Atoi(value)
		switch {
		case len(at) == 2 && at[0] == "model":
			switch at[1] {
			case "context_length":
				c.window = n
			case "default":
				c.model = clip(value, 128)
			case "base_url":
				c.origin = origin(value)
			}
		case len(at) == 3 && at[0] == "providers":
			switch at[2] {
			case "context_length":
				provider(at[1]).window = n
			case "api", "base_url":
				provider(at[1]).origin = origin(value)
			}
		case len(at) == 5 && at[0] == "providers" && at[2] == "models" && at[4] == "context_length" && n > 0:
			provider(at[1]).models[at[3]] = n
		}
	}
	return c
}

// parseHermesWindows reads context_length_cache.yaml: under context_lengths:,
// one model@server: tokens per line.
func parseHermesWindows(data []byte) map[string]int {
	m := map[string]int{}
	for _, line := range strings.Split(string(data), "\n") {
		t := strings.TrimSpace(line)
		i := strings.LastIndex(t, ":")
		if i < 0 || strings.HasPrefix(t, "#") {
			continue
		}
		n, err := strconv.Atoi(strings.TrimSpace(t[i+1:]))
		key := strings.Trim(strings.TrimSpace(t[:i]), `"'`)
		if err == nil && n > 0 && strings.Contains(key, "@") {
			m[key] = n
		}
	}
	return m
}

// hermesWindow is a model's window at a server, or at any other server when
// they all agree.
func hermesWindow(m map[string]int, model, base string) *int {
	if model == "" {
		return nil
	}
	if n, ok := m[model+"@"+base]; ok {
		return &n
	}
	found := 0
	for k, n := range m {
		if strings.HasPrefix(k, model+"@") {
			if found != 0 && found != n {
				return nil
			}
			found = n
		}
	}
	if found == 0 {
		return nil
	}
	return &found
}

// OpenCode: ~/.local/share/opencode/opencode.db.

// openCodeSQL reads the OpenCode sessions updated since a time (Unix
// milliseconds, the %d): their own token counters; the model, the folder's
// name; how many calls and how many ended a turn, and how many compactions
// (COUNT only); and from the last finished call, its token counts, times,
// model and finish reason. json_extract pulls only those numbers and names
// out of each message's JSON. Subagents are sessions with a parent.
const openCodeSQL = `WITH s AS (SELECT id, parent_id, model, directory, time_created, time_updated,
   tokens_input, tokens_output, tokens_reasoning, tokens_cache_read, tokens_cache_write
 FROM session_v2 WHERE time_updated >= %d ORDER BY time_updated DESC LIMIT 50)
SELECT s.id AS id, s.parent_id AS parent,
 json_extract(CASE WHEN json_valid(s.model) THEN s.model END, '$.id') AS model,
 json_extract(CASE WHEN json_valid(s.model) THEN s.model END, '$.providerID') AS provider,
 replace(s.directory, rtrim(s.directory, replace(s.directory, '/', '')), '') AS project,
 s.time_created AS started, s.time_updated AS updated,
 s.tokens_input AS tok_in, s.tokens_output AS tok_out, s.tokens_reasoning AS reasoning,
 s.tokens_cache_read AS cache_read, s.tokens_cache_write AS cache_write,
 (SELECT COUNT(*) FROM session_message m WHERE m.session_id = s.id AND m.type = 'assistant') AS calls,
 (SELECT COUNT(*) FROM session_message m WHERE m.session_id = s.id AND m.type = 'assistant'
   AND json_extract(CASE WHEN json_valid(m.data) THEN m.data END, '$.finish') NOT IN ('tool-calls', 'tool_calls', 'unknown')) AS turns,
 (SELECT COUNT(*) FROM session_message m WHERE m.session_id = s.id AND m.type = 'compaction') AS compactions,
 (SELECT MAX(m.time_created) FROM session_message m WHERE m.session_id = s.id AND m.type = 'compaction') AS compacted_at,
 json_extract(l.data, '$.model.id') AS last_model, json_extract(l.data, '$.model.providerID') AS last_provider,
 json_extract(l.data, '$.tokens.input') AS last_in, json_extract(l.data, '$.tokens.cache.read') AS last_cache_read,
 json_extract(l.data, '$.tokens.cache.write') AS last_cache_write, json_extract(l.data, '$.tokens.output') AS last_out,
 json_extract(l.data, '$.time.created') AS last_start, json_extract(l.data, '$.time.completed') AS last_end,
 json_extract(l.data, '$.finish') AS last_finish
FROM s LEFT JOIN session_message l ON l.id = (SELECT m.id FROM session_message m
   WHERE m.session_id = s.id AND m.type = 'assistant' AND json_valid(m.data)
   AND json_extract(CASE WHEN json_valid(m.data) THEN m.data END, '$.time.completed') IS NOT NULL
   ORDER BY m.seq DESC LIMIT 1)
ORDER BY s.time_updated DESC`

type openCodeRow struct {
	ID             string   `json:"id"`
	Parent         string   `json:"parent"`
	Model          string   `json:"model"`
	Provider       string   `json:"provider"`
	Project        string   `json:"project"`
	Started        *float64 `json:"started"`
	Updated        *float64 `json:"updated"`
	In             float64  `json:"tok_in"`
	Out            float64  `json:"tok_out"`
	Reasoning      *float64 `json:"reasoning"`
	CacheRead      float64  `json:"cache_read"`
	CacheWrite     float64  `json:"cache_write"`
	Calls          float64  `json:"calls"`
	Turns          float64  `json:"turns"`
	Compactions    float64  `json:"compactions"`
	CompactedAt    *float64 `json:"compacted_at"`
	LastModel      string   `json:"last_model"`
	LastProvider   string   `json:"last_provider"`
	LastIn         *float64 `json:"last_in"`
	LastCacheRead  *float64 `json:"last_cache_read"`
	LastCacheWrite *float64 `json:"last_cache_write"`
	LastOut        *float64 `json:"last_out"`
	LastStart      *float64 `json:"last_start"`
	LastEnd        *float64 `json:"last_end"`
	LastFinish     string   `json:"last_finish"`
}

func (r *sessionReader) readOpenCode(ctx context.Context, now time.Time) ([]Session, error) {
	out, err := r.query(ctx, r.st.openCodeDB, fmt.Sprintf(openCodeSQL, now.Add(-sessionsWithin).UnixMilli()))
	if err != nil {
		return nil, err
	}
	data, _ := readSmall(r.st.openCodeConfig)
	return parseOpenCode(out, parseOpenCodeConfig(data))
}

// parseOpenCode turns openCodeSQL's rows into sessions, with each one's
// window and server from OpenCode's settings.
func parseOpenCode(out []byte, providers map[string]openCodeProvider) ([]Session, error) {
	rs, err := rows[openCodeRow]("opencode.db", out)
	if err != nil {
		return nil, err
	}
	var ss []Session
	for _, r := range rs {
		updated := unixMillis(r.Updated)
		if r.ID == "" || updated == nil {
			continue
		}
		model, provider := r.Model, r.Provider
		if r.LastModel != "" {
			model, provider = r.LastModel, r.LastProvider
		}
		p := providers[provider]
		s := Session{Harness: HarnessOpenCode, ID: clip(r.ID, 128), Parent: clip(r.Parent, 128), Subagent: r.Parent != "",
			Model: clip(model, 128), Origin: origin(p.baseURL()), Project: clip(homeAlias(r.Project), 128),
			Started: unixMillis(r.Started), Updated: *updated,
			Turns: int(r.Turns), Calls: int(r.Calls), Compactions: int(r.Compactions),
			Tokens: SessionTokens{In: int64(r.In), Out: int64(r.Out), CacheRead: int64(r.CacheRead), CacheWrite: int64(r.CacheWrite), Reasoning: int64p(r.Reasoning)}}
		if r.CompactedAt != nil {
			s.Compacted = &Compaction{At: unixMillis(r.CompactedAt)}
		}
		var used *int
		if r.LastIn != nil {
			n := int(*r.LastIn + val(r.LastCacheRead) + val(r.LastCacheWrite))
			used = &n
		}
		s.Context = contextOf(p.window(model), used)
		if r.LastEnd != nil {
			s.Last = &Call{Start: unixMillis(r.LastStart), End: unixMillis(r.LastEnd), Prompt: used, Cached: intp(r.LastCacheRead),
				Output: intp(r.LastOut), Finish: finish(r.LastFinish)}
		}
		ss = append(ss, s)
	}
	return ss, nil
}

// openCodeConfig is opencode.json, decoding only each provider's server and
// its models' windows: the rest (API keys among it) is skipped by the
// decoder, never kept. OpenCode has called the map both provider and
// providers, and the server's settings both options and settings.
type openCodeConfig struct {
	Provider  map[string]openCodeProvider `json:"provider"`
	Providers map[string]openCodeProvider `json:"providers"`
}

type openCodeProvider struct {
	Options  openCodeServer           `json:"options"`
	Settings openCodeServer           `json:"settings"`
	Models   map[string]openCodeModel `json:"models"`
}

type openCodeServer struct {
	BaseURL string `json:"baseURL"`
}

type openCodeModel struct {
	ModelID string `json:"modelID"`
	Limit   struct {
		Context int `json:"context"`
	} `json:"limit"`
}

func parseOpenCodeConfig(data []byte) map[string]openCodeProvider {
	var c openCodeConfig
	if json.Unmarshal(data, &c) != nil {
		return nil
	}
	out := map[string]openCodeProvider{}
	for k, p := range c.Provider {
		out[k] = p
	}
	for k, p := range c.Providers {
		out[k] = p
	}
	return out
}

func (p openCodeProvider) baseURL() string {
	if p.Settings.BaseURL != "" {
		return p.Settings.BaseURL
	}
	return p.Options.BaseURL
}

// window is a model's window: under its own name, else the model whose
// upstream id it is.
func (p openCodeProvider) window(model string) *int {
	m, ok := p.Models[model]
	if !ok {
		for _, x := range p.Models {
			if x.ModelID == model && model != "" {
				m, ok = x, true
				break
			}
		}
	}
	if !ok || m.Limit.Context <= 0 {
		return nil
	}
	n := m.Limit.Context
	return &n
}

// claude-local: ~/.claude-local/settings.json.

// readClaudeSettings reads the window and server claude-local is set to,
// decoding env's CLAUDE_CODE_MAX_CONTEXT_TOKENS and ANTHROPIC_BASE_URL only.
func readClaudeSettings(path string) (*int, string) {
	data, err := readSmall(path)
	if err != nil {
		return nil, ""
	}
	var f struct {
		Env struct {
			Max  json.RawMessage `json:"CLAUDE_CODE_MAX_CONTEXT_TOKENS"`
			Base string          `json:"ANTHROPIC_BASE_URL"`
		} `json:"env"`
	}
	if json.Unmarshal(data, &f) != nil {
		return nil, ""
	}
	var s string
	if json.Unmarshal(f.Env.Max, &s) != nil {
		s = string(f.Env.Max)
	}
	var window *int
	if n, err := strconv.Atoi(strings.TrimSpace(s)); err == nil && n > 0 {
		window = &n
	}
	return window, origin(f.Env.Base)
}

// readSmall reads a settings file, if it's small enough to be one.
func readSmall(path string) ([]byte, error) {
	if path == "" {
		return nil, os.ErrNotExist
	}
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if st.Size() > maxConfigFile {
		return nil, errors.New("too large")
	}
	return os.ReadFile(path)
}

// origin is a server address's host:port alone.
func origin(raw string) string {
	u, err := url.Parse(strings.TrimSpace(raw))
	if err != nil || u.Host == "" {
		return ""
	}
	return clip(u.Host, 128)
}

// clip keeps an id or name to n runes, and drops control characters.
func clip(s string, n int) string {
	s = strings.Map(func(r rune) rune {
		if r < ' ' || r == 0x7f {
			return -1
		}
		return r
	}, s)
	if r := []rune(s); len(r) > n {
		s = string(r[:n])
	}
	return s
}

func unixSecs(f *float64) *time.Time {
	if f == nil || *f <= 0 {
		return nil
	}
	t := time.UnixMicro(int64(math.Round(*f * 1e6))).UTC()
	return &t
}

func unixMillis(f *float64) *time.Time {
	if f == nil || *f <= 0 {
		return nil
	}
	t := time.UnixMilli(int64(*f)).UTC()
	return &t
}

func val(f *float64) float64 {
	if f == nil {
		return 0
	}
	return *f
}

// homeAlias publishes a folder named like the home folder as "~": SQLite hands back only the last part of the
// working folder, and the home folder's last part is the account name.
func homeAlias(name string) string {
	if home, err := os.UserHomeDir(); err == nil && name != "" && name == filepath.Base(strings.TrimRight(home, `/\`)) {
		return "~"
	}
	return name
}
