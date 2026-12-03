package ai

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// The stores' own tables, as Hermes and OpenCode create them (their
// indexes, triggers and full-text tables left out).
const hermesSchema = `CREATE TABLE sessions (
    id TEXT PRIMARY KEY, source TEXT NOT NULL, created_source TEXT, user_id TEXT, session_key TEXT, chat_id TEXT,
    chat_type TEXT, thread_id TEXT, display_name TEXT, origin_json TEXT, expiry_finalized INTEGER DEFAULT 0, model TEXT,
    model_config TEXT, system_prompt TEXT, system_prompt_hash TEXT, parent_session_id TEXT, started_at REAL NOT NULL,
    ended_at REAL, end_reason TEXT, message_count INTEGER DEFAULT 0, tool_call_count INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0, cache_read_tokens INTEGER DEFAULT 0,
    cache_write_tokens INTEGER DEFAULT 0, reasoning_tokens INTEGER DEFAULT 0, cwd TEXT, git_branch TEXT, git_repo_root TEXT,
    git_metadata_generation INTEGER NOT NULL DEFAULT 0, billing_provider TEXT, billing_base_url TEXT, billing_mode TEXT,
    estimated_cost_usd REAL, actual_cost_usd REAL, cost_status TEXT, cost_source TEXT, pricing_version TEXT, title TEXT,
    title_source TEXT, last_activity_at REAL, last_activity_description TEXT, last_activity_provenance TEXT,
    api_call_count INTEGER DEFAULT 0, compression_fallback_streak INTEGER NOT NULL DEFAULT 0,
    compression_ineffective_count INTEGER NOT NULL DEFAULT 0, archived INTEGER NOT NULL DEFAULT 0, tool_names TEXT,
    FOREIGN KEY (parent_session_id) REFERENCES sessions(id));
CREATE TABLE session_model_usage (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE, model TEXT NOT NULL,
    billing_provider TEXT NOT NULL DEFAULT '', billing_base_url TEXT NOT NULL DEFAULT '', billing_mode TEXT NOT NULL DEFAULT '',
    task TEXT NOT NULL DEFAULT '', api_call_count INTEGER NOT NULL DEFAULT 0, input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0, cache_read_tokens INTEGER NOT NULL DEFAULT 0, cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0, estimated_cost_usd REAL NOT NULL DEFAULT 0, actual_cost_usd REAL NOT NULL DEFAULT 0,
    cost_status TEXT, cost_source TEXT, first_seen REAL, last_seen REAL,
    PRIMARY KEY (session_id, model, billing_provider, billing_base_url, billing_mode, task));
CREATE TABLE messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL REFERENCES sessions(id), role TEXT NOT NULL, content TEXT,
    tool_call_id TEXT, tool_calls TEXT, tool_name TEXT, effect_disposition TEXT, timestamp REAL NOT NULL, token_count INTEGER,
    finish_reason TEXT, reasoning TEXT, reasoning_content TEXT, reasoning_details TEXT, platform_message_id TEXT,
    observed INTEGER DEFAULT 0, _compressed_summary INTEGER NOT NULL DEFAULT 0, active INTEGER NOT NULL DEFAULT 1,
    compacted INTEGER NOT NULL DEFAULT 0, api_content TEXT, display_kind TEXT, display_metadata TEXT, message_uid TEXT);
CREATE INDEX idx_messages_session ON messages(session_id, timestamp);
`

const openCodeSchema = "CREATE TABLE `session_v2` (`id` text PRIMARY KEY, `project_id` text NOT NULL, `workspace_id` text, `parent_id` text," +
	" `fork_session_id` text, `fork_boundary` text, `slug` text NOT NULL, `directory` text NOT NULL, `path` text, `title` text," +
	" `version` text NOT NULL, `share_url` text, `summary_additions` integer, `summary_deletions` integer, `summary_files` integer," +
	" `summary_diffs` text, `metadata` text, `cost` real DEFAULT 0 NOT NULL, `tokens_input` integer DEFAULT 0 NOT NULL," +
	" `tokens_output` integer DEFAULT 0 NOT NULL, `tokens_reasoning` integer DEFAULT 0 NOT NULL, `tokens_cache_read` integer DEFAULT 0 NOT NULL," +
	" `tokens_cache_write` integer DEFAULT 0 NOT NULL, `revert` text, `permission` text, `agent` text, `model` text," +
	" `time_created` integer NOT NULL, `time_updated` integer NOT NULL, `time_busy` integer, `time_idle` integer, `time_viewed` integer," +
	" `idle_outcome` text, `time_compacting` integer, `time_archived` integer, `time_suspended` integer, `resume_attempts` integer DEFAULT 0 NOT NULL);\n" +
	"CREATE TABLE `session_message` (`id` text PRIMARY KEY, `session_id` text NOT NULL, `type` text NOT NULL, `seq` integer NOT NULL," +
	" `time_created` integer NOT NULL, `time_updated` integer NOT NULL, `data` text NOT NULL);\n" +
	"CREATE UNIQUE INDEX `session_message_session_seq_idx` ON `session_message` (`session_id`,`seq`);\n" +
	"CREATE INDEX `session_message_time_created_idx` ON `session_message` (`time_created`);\n" +
	"CREATE TABLE `session_part` (`message_id` text NOT NULL, `session_id` text NOT NULL, `ordinal` integer NOT NULL, `type` text NOT NULL," +
	" `call_id` text, `time_created` integer NOT NULL, `time_updated` integer NOT NULL, `data` text NOT NULL," +
	" CONSTRAINT `session_part_pk` PRIMARY KEY(`message_id`, `ordinal`));\n" +
	"CREATE INDEX `session_part_session_message_idx` ON `session_part` (`session_id`,`message_id`,`ordinal`);\n"

func sqliteExec(t *testing.T, bin, db, sql string) {
	t.Helper()
	cmd := exec.Command(bin, db)
	cmd.Stdin = strings.NewReader(sql)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("building %s: %v: %s", filepath.Base(db), err, out)
	}
}

func q(s string) string { return "'" + strings.ReplaceAll(s, "'", "''") + "'" }

func js(t *testing.T, v any) string {
	t.Helper()
	out, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return q(string(out))
}

// The SELECTs run on real databases with sqlite3: a Hermes one that another
// sqlite3 is writing (WAL, rows not yet checkpointed, a transaction open)
// and an OpenCode one. Prompts, replies, reasoning and keys are all the
// sentinel, and none of it comes out; the titles do.
func TestSQLiteStores(t *testing.T) {
	bin, err := exec.LookPath("sqlite3")
	if err != nil {
		t.Skip("no sqlite3 here")
	}
	dir := t.TempDir()
	now := time.Now().UTC().Truncate(time.Second)
	sec := func(ago time.Duration) string { return fmt.Sprintf("%.6f", float64(now.Add(-ago).UnixMicro())/1e6) }
	ms := func(ago time.Duration) int64 { return now.Add(-ago).UnixMilli() }
	st := sessionStores{
		sqlite:         bin,
		hermesDB:       filepath.Join(dir, "hermes", "state.db"),
		hermesConfig:   filepath.Join(dir, "hermes", "config.yaml"),
		openCodeDB:     filepath.Join(dir, "opencode", "opencode.db"),
		openCodeConfig: filepath.Join(dir, "opencode.json"),
	}
	for _, d := range []string{filepath.Dir(st.hermesDB), filepath.Dir(st.openCodeDB)} {
		if err := os.MkdirAll(d, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	files := map[string]string{
		st.hermesConfig: "model:\n  default: x\n  api_key: " + sentinel + "\nproviders:\n  mac-mlx:\n    api: http://127.0.0.1:11430/v1\n" +
			"    api_key: " + sentinel + "\n    models:\n      Qwen3.6-35B-A3B-4bit:\n        context_length: 65536\n",
		st.openCodeConfig: `{"provider": {"rgb": {"options": {"baseURL": "http://rgb.example.ts.net:11435/v1", "apiKey": "` + sentinel + `"},` +
			` "models": {"qwen3.6:35b": {"limit": {"context": 131072}}}}}}`,
	}
	for p, body := range files {
		if err := os.WriteFile(p, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	// Hermes: a conversation, its delegate, one with model_config that isn't JSON, and one too old.
	cfg := js(t, map[string]any{"model": "x", "_usage_anchor": map[string]any{"prompt_tokens": 30000, "completion_tokens": 400,
		"base_count": 4, "base_last_role": sentinel, "base_last_fp": sentinel}, "_reset_from": sentinel})
	var h strings.Builder
	h.WriteString("PRAGMA journal_mode=WAL;\n" + hermesSchema)
	fmt.Fprintf(&h, `INSERT INTO sessions (id, source, model, model_config, system_prompt, title, parent_session_id, started_at, ended_at,
  message_count, input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens, cwd, billing_base_url,
  last_activity_at, api_call_count, origin_json, display_name, last_activity_description) VALUES
 ('h1', 'cli', 'qwen3.6:35b-mlx', %[1]s, %[2]s, 'Plan the
 release', NULL, %[3]s, NULL, 5, 1200, 450, 28000, 0, 0, '/Users/x/Source/record-crate',
  'http://127.0.0.1:11430/v1', %[4]s, 3, %[2]s, %[2]s, %[2]s),
 ('h1-delegate', 'subagent', 'qwen3.8:27b', '{"_delegate_from": "h1"}', %[2]s, NULL, 'h1', %[5]s, %[5]s, 2, 10, 5, 0, 0, 1,
  '/Users/x/Source/record-crate', 'http://rgb.example.ts.net:11435/v1', %[5]s, 1, NULL, NULL, NULL),
 ('h2', 'oneshot', 'm', 'not json', %[2]s, NULL, NULL, %[6]s, NULL, 0, 0, 0, 0, 0, 0, '/', NULL, %[6]s, 0, NULL, NULL, NULL),
 ('h-old', 'cli', 'm', NULL, %[2]s, %[2]s, NULL, %[7]s, NULL, 0, 0, 0, 0, 0, 0, NULL, NULL, %[7]s, 0, NULL, NULL, NULL);
INSERT INTO session_model_usage (session_id, model, billing_provider, billing_base_url, task, api_call_count, first_seen, last_seen) VALUES
 ('h1', 'qwen3.6:35b-mlx', 'custom', 'http://127.0.0.1:11434/v1', '', 1, %[3]s, %[3]s),
 ('h1', 'Qwen3.6-35B-A3B-4bit', 'custom', 'http://127.0.0.1:11430/v1', '', 2, %[3]s, %[4]s),
 ('h1', 'gemma-4', 'custom', 'http://127.0.0.1:18441/v1', 'title_generation', 1, %[4]s, %[4]s);
INSERT INTO messages (session_id, role, content, tool_calls, reasoning, timestamp, finish_reason, _compressed_summary) VALUES
 ('h1', 'user', %[2]s, NULL, NULL, %[8]s, NULL, 0),
 ('h1', 'assistant', %[2]s, %[2]s, %[2]s, %[9]s, 'tool_calls', 0),
 ('h1', 'tool', %[2]s, NULL, NULL, %[10]s, NULL, 0),
 ('h1', 'assistant', %[2]s, NULL, %[2]s, %[4]s, 'stop', 0),
 ('h1', 'user', %[2]s, NULL, NULL, %[11]s, NULL, 1),
 ('h1-delegate', 'assistant', %[2]s, NULL, NULL, %[5]s, %[12]s, 0);
`, cfg, q(sentinel), sec(time.Hour), sec(time.Minute), sec(3*time.Minute), sec(30*time.Minute), sec(48*time.Hour),
		sec(5*time.Minute), sec(4*time.Minute), sec(2*time.Minute), sec(50*time.Minute), q(sentinel+" here"))
	sqliteExec(t, bin, st.hermesDB, h.String())

	// Another sqlite3 writes to it: a session committed but not checkpointed, and one in a transaction still open.
	w := exec.Command(bin, st.hermesDB)
	stdin, err := w.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	w.Stdout, w.Stderr = io.Discard, io.Discard
	if err := w.Start(); err != nil {
		t.Fatal(err)
	}
	marker := filepath.Join(dir, "writing")
	fmt.Fprintf(stdin, `PRAGMA wal_autocheckpoint=0;
INSERT INTO sessions (id, source, started_at, last_activity_at, api_call_count) VALUES ('h-wal', 'cli', %[1]s, %[1]s, 7);
BEGIN IMMEDIATE;
INSERT INTO sessions (id, source, started_at, last_activity_at) VALUES ('h-uncommitted', 'cli', %[1]s, %[1]s);
.output %[2]s
SELECT 'ready';
.output stdout
`, sec(10*time.Second), marker)
	defer func() {
		stdin.Close()
		_ = w.Wait()
	}()
	for deadline := time.Now().Add(10 * time.Second); ; {
		if b, _ := os.ReadFile(marker); strings.TrimSpace(string(b)) == "ready" {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("the writer didn't start")
		}
		time.Sleep(20 * time.Millisecond)
	}
	if st, err := os.Stat(st.hermesDB + "-wal"); err != nil || st.Size() == 0 {
		t.Fatalf("no WAL: %v", err)
	}

	// OpenCode: a conversation with a call still running, a compaction and a row that isn't JSON; its subagent.
	var o strings.Builder
	o.WriteString("PRAGMA journal_mode=WAL;\n" + openCodeSchema)
	model := js(t, map[string]any{"id": "qwen3.6:35b", "providerID": "rgb", "variant": "high"})
	fmt.Fprintf(&o, "INSERT INTO session_v2 (id, project_id, parent_id, slug, directory, title, version, tokens_input, tokens_output,"+
		" tokens_reasoning, tokens_cache_read, tokens_cache_write, model, time_created, time_updated, summary_diffs, metadata) VALUES"+
		" ('ses_1', 'p', NULL, %[1]s, '/Users/x/Source/familiar', 'Port ai-dash to MQTT', '1', 900, 300, 20, 40000, 0, %[2]s, %[3]d, %[4]d, %[1]s, %[1]s),"+
		" ('ses_2', 'p', 'ses_1', 's', '/Users/x/Source/familiar', NULL, '1', 5, 5, 0, 0, 0, %[2]s, %[4]d, %[4]d, NULL, NULL);\n",
		q(sentinel), model, ms(time.Hour), ms(2*time.Minute))
	msg := func(id string, seq int, typ, data string) {
		fmt.Fprintf(&o, "INSERT INTO session_message VALUES (%s, 'ses_1', %s, %d, %d, %d, %s);\n", q(id), q(typ), seq, ms(time.Hour), ms(time.Hour), data)
	}
	call := func(finish string, in, read, out int, started, done time.Duration) string {
		d := map[string]any{"time": map[string]any{"created": ms(started)}, "agent": "build",
			"model":   map[string]any{"id": "qwen3.6:35b", "providerID": "rgb"},
			"content": []any{map[string]any{"type": "text", "text": sentinel}, map[string]any{"type": "reasoning", "text": sentinel}},
			"tokens":  map[string]any{"input": in, "output": out, "reasoning": 0, "cache": map[string]any{"read": read, "write": 0}}}
		if finish != "" {
			d["finish"] = finish
			d["time"].(map[string]any)["completed"] = ms(done)
		}
		return js(t, d)
	}
	msg("m1", 1, "user", js(t, map[string]any{"content": []any{map[string]any{"type": "text", "text": sentinel}}}))
	msg("m2", 2, "assistant", call("tool-calls", 500, 0, 100, 10*time.Minute, 9*time.Minute))
	msg("m3", 3, "compaction", js(t, map[string]any{"summary": sentinel, "status": "done", "reason": sentinel}))
	msg("m4", 4, "assistant", call("stop", 400, 20000, 200, 5*time.Minute, 4*time.Minute))
	msg("m5", 5, "assistant", call("", 0, 0, 0, time.Minute, 0))
	msg("m6", 6, "assistant", q("{not json "+sentinel))
	fmt.Fprintf(&o, "INSERT INTO session_part VALUES ('m2', 'ses_1', 0, 'tool', 'c1', %[1]d, %[2]d, %[3]s), ('m4', 'ses_1', 0, 'text', NULL, %[1]d, %[1]d, %[4]s);\n",
		ms(10*time.Minute), ms(9*time.Minute), js(t, map[string]any{"type": "tool", "state": map[string]any{"status": "completed", "output": sentinel}}),
		js(t, map[string]any{"type": "text", "text": sentinel}))
	sqliteExec(t, bin, st.openCodeDB, o.String())

	r := newSessionReader(st, t.Logf)
	s := r.read(context.Background(), now)
	noSentinel(t, "the sessions", s)
	for _, h := range s.Harnesses {
		if h.Error != "" {
			t.Errorf("%s: %s", h.Name, h.Error)
		}
	}
	if len(s.Harnesses) != 2 {
		t.Fatalf("harnesses: %+v", s.Harnesses)
	}
	byID := map[string]Session{}
	for _, x := range s.Sessions {
		byID[x.ID] = x
	}
	if _, ok := byID["h-uncommitted"]; ok {
		t.Error("read a transaction not committed")
	}
	if _, ok := byID["h-old"]; ok {
		t.Error("read a session two days old")
	}
	if x, ok := byID["h-wal"]; !ok || x.Calls != 7 || !x.Active {
		t.Errorf("the session in the WAL: %+v", x)
	}
	h1 := byID["h1"]
	if h1.Model != "Qwen3.6-35B-A3B-4bit" || h1.Origin != "127.0.0.1:11430" || h1.Project != "record-crate" || h1.Calls != 3 ||
		h1.Turns != 1 || h1.Compactions != 1 || h1.Tokens.In != 1200 || h1.Tokens.CacheRead != 28000 || !h1.Active || h1.Subagent {
		t.Errorf("h1: %+v", h1)
	}
	if c := h1.Context; c == nil || *c.Used != 30000 || *c.Window != 65536 || *c.Fill != 45.8 {
		t.Errorf("h1's context: %+v", c)
	}
	if l := h1.Last; l == nil || l.Finish != "stop" || *l.Output != 400 || !l.End.Equal(now.Add(-time.Minute)) || !l.Start.Equal(now.Add(-2*time.Minute)) {
		t.Errorf("h1's last call: %+v", l)
	}
	if d := byID["h1-delegate"]; !d.Subagent || d.Parent != "h1" || d.Ended == nil || d.Active || d.Last == nil || d.Last.Finish != "" {
		t.Errorf("delegate: %+v", d)
	}
	if h2 := byID["h2"]; h2.Context != nil || h2.Project != "" {
		t.Errorf("h2: %+v", h2)
	}
	o1 := byID["ses_1"]
	if o1.Model != "qwen3.6:35b" || o1.Origin != "rgb.example.ts.net:11435" || o1.Project != "familiar" || o1.Calls != 4 || o1.Turns != 1 ||
		o1.Compactions != 1 || o1.Tokens.CacheRead != 40000 || *o1.Tokens.Reasoning != 20 || o1.Subagent {
		t.Errorf("ses_1: %+v", o1)
	}
	if c := o1.Context; c == nil || *c.Used != 20400 || *c.Window != 131072 || *c.Fill != 15.6 {
		t.Errorf("ses_1's context: %+v", c)
	}
	if l := o1.Last; l == nil || l.Finish != "stop" || *l.Cached != 20000 || *l.Output != 200 || !l.End.Equal(now.Add(-4*time.Minute)) {
		t.Errorf("ses_1's last call: %+v", l)
	}
	if o2 := byID["ses_2"]; !o2.Subagent || o2.Parent != "ses_1" || o2.Last != nil || o2.Title != "" || o2.Status != StatusIdle {
		t.Errorf("ses_2: %+v", o2)
	}
	// Titles, agents and statuses, from the real tables: h1's last message by time is its reply (its
	// compaction summary came later by id); ses_1's newest call that's JSON is still running.
	if h1.Title != "Plan the release" || h1.Agent != "cli" || h1.Status != StatusIdle || !h1.Since.Equal(now.Add(-time.Minute)) {
		t.Errorf("h1's title and status: %q %q %s %v", h1.Title, h1.Agent, h1.Status, h1.Since)
	}
	if h2 := byID["h2"]; h2.Title != "" || h2.Agent != "oneshot" || h2.Status != StatusIdle {
		t.Errorf("h2's title and status: %+v", h2)
	}
	if o1.Title != "Port ai-dash to MQTT" || o1.Agent != "build" || o1.Status != StatusWaiting || !o1.Since.Equal(now.Add(-time.Minute)) {
		t.Errorf("ses_1's title and status: %q %q %s %v", o1.Title, o1.Agent, o1.Status, o1.Since)
	}
	type key struct {
		harness, session string
		done             bool
		finish           string
	}
	var got []key
	for _, x := range s.Turns {
		got = append(got, key{x.Harness, x.Session, x.Done, x.Finish})
	}
	// Newest first by when each call was asked: ses_1's running call (1 min ago), h1's last (asked at its tool's
	// result, 2 min), the delegate's (its session's start, 3 min), then h1's and ses_1's first two (5 and 10 min).
	want := []key{{HarnessOpenCode, "ses_1", false, ""}, {HarnessHermes, "h1", true, "stop"}, {HarnessHermes, "h1-delegate", true, ""},
		{HarnessHermes, "h1", true, "tool_calls"}, {HarnessOpenCode, "ses_1", true, "stop"}, {HarnessOpenCode, "ses_1", true, "tool-calls"}}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("turns:\n got %v\nwant %v", got, want)
	}
	for _, x := range s.Turns {
		if x.Session == "h1" && x.Finish == "stop" && (!x.Start.Equal(now.Add(-2*time.Minute)) || x.Model != "Qwen3.6-35B-A3B-4bit" || !is(x.Prompt, 30000)) {
			t.Errorf("h1's last turn: %+v", x)
		}
		if x.Session == "ses_1" && x.Finish == "stop" && (!is(x.Prompt, 20400) || !is(x.Output, 200) || x.Agent != "build" || x.Origin != "rgb.example.ts.net:11435") {
			t.Errorf("ses_1's finished turn: %+v", x)
		}
	}
	noSentinel(t, "the turns", s.Turns)
	hs := map[string]Harness{}
	for _, h := range s.Harnesses {
		hs[h.Name] = h
	}
	if h := hs[HarnessHermes]; h.Active != 2 || h.Session != "h-wal" {
		t.Errorf("hermes: %+v", h)
	}
	if h := hs[HarnessOpenCode]; h.Active != 1 || h.Subagents != 1 || h.Session != "ses_1" || *h.Context.Used != 20400 {
		t.Errorf("opencode: %+v", h)
	}

	// Read-only: the writer's transaction commits after the reads.
	fmt.Fprint(stdin, "COMMIT;\n")
	stdin.Close()
	if err := w.Wait(); err != nil {
		t.Errorf("the writer: %v", err)
	}
	if out, err := querySQLite(context.Background(), bin, st.hermesDB, "SELECT COUNT(*) AS n FROM sessions"); err != nil || !strings.Contains(string(out), `"n":6`) {
		t.Errorf("after the writer: %s %v", out, err)
	}
	if _, err := querySQLite(context.Background(), bin, st.hermesDB, "INSERT INTO sessions (id, source, started_at) VALUES ('x', 'cli', 1)"); err == nil {
		t.Error("a write went through")
	}
	if _, err := querySQLite(context.Background(), bin, filepath.Join(dir, "missing.db"), "SELECT 1"); err == nil {
		t.Error("a database made")
	} else if _, statErr := os.Stat(filepath.Join(dir, "missing.db")); statErr == nil {
		t.Error("a database made")
	} else if err.Error() != "missing.db: unable to open" {
		// Published as the harness's error: sqlite3's own message names the whole path, home folder and all.
		t.Errorf("error %q", err)
	}
	junk := filepath.Join(dir, "junk.db")
	if err := os.WriteFile(junk, []byte(strings.Repeat("not a database ", 100)), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := querySQLite(context.Background(), bin, junk, "SELECT 1 FROM sessions"); err == nil || strings.Contains(err.Error(), dir) ||
		!strings.HasPrefix(err.Error(), "junk.db: ") {
		t.Errorf("error %v", err)
	}
}
