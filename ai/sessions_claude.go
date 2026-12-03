package ai

import (
	"bufio"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

// claude-local writes each conversation as JSON lines, in
// projects/<project>/<session>.jsonl, and each subagent's in
// projects/<project>/<session>/subagents/agent-<id>.jsonl. Familiar reads the
// files changed in the last 12 hours from where it left off, and decodes each
// line into claudeLine: ids, times, the model, the stop reason, token counts,
// compaction sizes, whether a prompt is claude-local's own (isMeta), whether
// a reply is its own report of an API error (isApiErrorMessage) and the query
// source of its requests (sdk, agent:builtin:Explore). Everything else on a
// line (the text) is skipped by the decoder, never kept, but for what a
// user's line is (claudeContent): a tool's result, the markup claude-local
// writes for a local or shell command, its note that the user interrupted,
// or a prompt, the first of which is the conversation's title. A prompt's
// text is looked at only to tell those apart, and kept only as the title.

const (
	tailWithin  = 12 * time.Hour
	maxJSONLine = 16 << 20 // a longer line (a huge tool result) is skipped
)

// jsonlTail follows a harness's conversation files (claude-local's here,
// codex-local's in sessions_codex.go): those under root matching globs,
// changed in the last 12 hours, each read from where the last read stopped.
type jsonlTail struct {
	root    string
	globs   []string
	newConv func(root, path string) jsonlConv
	maxLine int
	files   map[string]*tailFile
}

// jsonlConv is what's been read of one conversation's file.
type jsonlConv interface {
	add(line []byte)
	session(env sessionEnv, mtime time.Time) (Session, bool)
}

// sessionEnv is what a harness's settings say of its conversations, and
// when they're read.
type sessionEnv struct {
	window  *int
	origin  string            // host:port of the server every conversation's calls go to
	origins map[string]string // or by provider name (codex-local's model_providers)
	now     time.Time
}

type tailFile struct {
	info   os.FileInfo
	offset int64 // where the next line starts
	conv   jsonlConv
}

// claudeConv is what's been read of one file.
type claudeConv struct {
	id, parent, project string
	subagent            bool
	started, updated    time.Time
	calls               map[string]*claudeCall // by message id: a reply's blocks come as lines of their own
	last                *claudeCall
	recent              []*claudeCall // the last 80, oldest first, for its turns
	asked               time.Time     // the newest line's time before the current call: when it was asked
	compactions         int
	compacted           *Compaction
	compactedLast       bool      // the last compaction came after the last call
	title               string    // its first prompt's text, as a title
	lastUser            time.Time // its newest prompt or tool result: a call goes out after it
	stopped             time.Time // when claude-local last stopped without a call: the user interrupted it, or it answered itself
	query               string    // its newest request's query source
}

type claudeCall struct {
	model                          string
	in, cacheWrite, cacheRead, out int64
	stop                           string
	start, first, end              time.Time
	agent                          string
	interrupted                    bool // it never finished: the user interrupted it, or asked again
	failed                         bool // claude-local's report of an API error: a call that failed, with no tokens
}

// done is whether a call has ended, and how.
func (k *claudeCall) done() (bool, string) {
	switch {
	case k.failed:
		return true, "error"
	case k.stop != "":
		return true, finish(k.stop)
	case k.interrupted:
		return true, "interrupted"
	}
	return false, ""
}

// claudeLine is all Familiar decodes of a line. Of cwd, only the folder's
// name is kept (projectName).
type claudeLine struct {
	Type        string        `json:"type"`
	Subtype     string        `json:"subtype"`
	SessionID   string        `json:"sessionId"`
	IsSidechain bool          `json:"isSidechain"`
	IsMeta      bool          `json:"isMeta"`            // a prompt claude-local wrote itself
	IsAPIError  bool          `json:"isApiErrorMessage"` // a reply claude-local wrote itself, for an API error
	IsSummary   bool          `json:"isCompactSummary"`  // the summary a compaction left, as a prompt: no call goes out for it
	QuerySource string        `json:"querySource"`       // an api-request line's: sdk, agent:builtin:Explore
	Timestamp   string        `json:"timestamp"`
	Cwd         string        `json:"cwd"`
	Message     claudeMessage `json:"message"`
	Compact     claudeCompact `json:"compactMetadata"`
}

type claudeMessage struct {
	ID         string       `json:"id"`
	Model      string       `json:"model"`
	StopReason string       `json:"stop_reason"`
	Usage      *claudeUsage `json:"usage"`
}

type claudeUsage struct {
	Input       int64 `json:"input_tokens"`
	CacheCreate int64 `json:"cache_creation_input_tokens"`
	CacheRead   int64 `json:"cache_read_input_tokens"`
	Output      int64 `json:"output_tokens"`
}

type claudeCompact struct {
	PreTokens  *int `json:"preTokens"`
	PostTokens *int `json:"postTokens"`
}

// A user line's message is an object too, and some lines' are other things:
// those decode as nothing, rather than failing the line.
func (m *claudeMessage) UnmarshalJSON(b []byte) error {
	if len(b) == 0 || b[0] != '{' {
		return nil
	}
	type plain claudeMessage
	return json.Unmarshal(b, (*plain)(m))
}

func (c *claudeCompact) UnmarshalJSON(b []byte) error {
	if len(b) == 0 || b[0] != '{' {
		return nil
	}
	type plain claudeCompact
	return json.Unmarshal(b, (*plain)(c))
}

func newClaudeTail(root string) *jsonlTail {
	return &jsonlTail{root: root, globs: []string{"*/*.jsonl", "*/*/subagents/*.jsonl"},
		newConv: func(root, path string) jsonlConv { return newClaudeConv(root, path) }, maxLine: maxJSONLine, files: map[string]*tailFile{}}
}

// read reads what's been added to each file since the last read, and returns
// every conversation followed.
func (t *jsonlTail) read(now time.Time, env sessionEnv) ([]Session, error) {
	if t.root == "" {
		return nil, nil
	}
	var paths []string
	for _, g := range t.globs {
		m, _ := filepath.Glob(filepath.Join(t.root, filepath.FromSlash(g)))
		paths = append(paths, m...)
	}
	seen := map[string]bool{}
	var firstErr error
	for _, p := range paths {
		info, err := os.Lstat(p)
		if err != nil || !info.Mode().IsRegular() {
			continue
		}
		tf := t.files[p]
		if tf == nil {
			if now.Sub(info.ModTime()) > tailWithin {
				continue
			}
			tf = &tailFile{conv: t.newConv(t.root, p)}
			t.files[p] = tf
		}
		if now.Sub(info.ModTime()) > sessionsWithin {
			continue // and forgotten below
		}
		seen[p] = true
		if tf.info != nil && (!os.SameFile(tf.info, info) || info.Size() < tf.offset) {
			// Another file in its place, or cut short: read it again from the start.
			*tf = tailFile{conv: t.newConv(t.root, p)}
		}
		tf.info = info
		if info.Size() > tf.offset {
			if err := t.readFile(p, tf); err != nil && firstErr == nil {
				firstErr = readError(err)
			}
		}
	}
	var out []Session
	env.now = now
	for p, tf := range t.files {
		if !seen[p] {
			delete(t.files, p)
			continue
		}
		if s, ok := tf.conv.session(env, tf.info.ModTime()); ok {
			out = append(out, s)
		}
	}
	return out, firstErr
}

// readFile reads the complete lines after tf.offset. A line still being
// written is left for the next read.
func (t *jsonlTail) readFile(path string, tf *tailFile) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	if _, err := f.Seek(tf.offset, io.SeekStart); err != nil {
		return err
	}
	br := bufio.NewReaderSize(f, 256<<10)
	for {
		line, n, complete, err := readLine(br, t.maxLine)
		if !complete {
			if err != nil && !errors.Is(err, io.EOF) {
				return &os.PathError{Op: "read", Path: path, Err: err}
			}
			return nil
		}
		tf.offset += int64(n)
		if line != nil {
			tf.conv.add(line)
		}
	}
}

// readLine reads one line and its end. A line longer than max is consumed
// and returned as nil; one without its end yet is not complete.
func readLine(br *bufio.Reader, max int) (line []byte, n int, complete bool, err error) {
	long := false
	for {
		chunk, err := br.ReadSlice('\n')
		n += len(chunk)
		if !long {
			if len(line)+len(chunk) > max {
				long, line = true, nil
			} else {
				line = append(line, chunk...)
			}
		}
		switch {
		case err == nil:
			return line, n, true, nil
		case errors.Is(err, bufio.ErrBufferFull):
		default:
			return nil, n, false, err
		}
	}
}

// readError says why a file couldn't be read, without its path.
func readError(err error) error {
	var pe *os.PathError
	if errors.As(err, &pe) {
		err = pe.Err
	}
	return errors.New("reading a conversation: " + err.Error())
}

func newClaudeConv(root, path string) *claudeConv {
	c := &claudeConv{calls: map[string]*claudeCall{}}
	rel, err := filepath.Rel(root, path)
	if err != nil {
		rel = filepath.Base(path)
	}
	parts := strings.Split(filepath.ToSlash(rel), "/") // parts[0] is the whole working folder's path, encoded: never published
	c.id = clip(strings.TrimSuffix(parts[len(parts)-1], ".jsonl"), 128)
	if len(parts) == 4 && parts[2] == "subagents" {
		c.parent, c.subagent = clip(parts[1], 128), true
	}
	return c
}

// add takes one line. One that isn't JSON is skipped, and so is a
// subagent's line in its conversation's own file (older claude-local kept
// them there): its subagent's context isn't the conversation's.
func (c *claudeConv) add(line []byte) {
	var l claudeLine
	if json.Unmarshal(line, &l) != nil || (l.IsSidechain && !c.subagent) {
		return
	}
	if l.Cwd != "" {
		c.project = clip(projectName(l.Cwd), 128)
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
	m := l.Message
	switch {
	case l.Type == "assistant" && m.Model == "<synthetic>":
		// claude-local's own reply: no call answered it. For an API error, the
		// call that failed is a turn of its own.
		if !ts.IsZero() {
			c.stopped = ts
		}
		if l.IsAPIError {
			c.keep(&claudeCall{start: c.asked, end: ts, agent: c.agent(), failed: true})
		}
		return
	case l.Type == "assistant" && m.ID != "" && m.Usage != nil:
		call := c.calls[m.ID]
		if call == nil {
			call = &claudeCall{start: c.asked, first: ts, agent: c.agent()}
			c.calls[m.ID] = call
			c.last, c.compactedLast = call, false
			c.keep(call)
		}
		call.model = clip(m.Model, 128)
		call.in, call.cacheWrite, call.cacheRead, call.out = m.Usage.Input, m.Usage.CacheCreate, m.Usage.CacheRead, m.Usage.Output
		if m.StopReason != "" {
			call.stop = m.StopReason
		}
		if !ts.IsZero() {
			call.end = ts
		}
		return
	case l.Type == "system" && l.Subtype == "compact_boundary":
		c.compactions++
		c.compacted = &Compaction{At: timep(ts), Pre: l.Compact.PreTokens, Post: l.Compact.PostTokens}
		c.compactedLast = true
	case l.Type == "api-request":
		if q := label(l.QuerySource); q != "" {
			c.query = q
		}
	case l.Type == "user" && !l.IsMeta && !l.IsSummary:
		c.user(line, ts)
	}
	if l.Type != "assistant" && !ts.IsZero() {
		c.asked = ts
	}
}

// agent is the agent a new call is made for: its query source, or a
// subagent's file's "subagent".
func (c *claudeConv) agent() string {
	if c.query == "" && c.subagent {
		return "subagent"
	}
	return c.query
}

// keep adds a call to the turns kept, the last 80.
func (c *claudeConv) keep(k *claudeCall) {
	if c.recent = append(c.recent, k); len(c.recent) > maxTurns {
		c.recent = c.recent[1:]
	}
}

// user takes a user's line that isn't claude-local's own (nor a compaction's
// summary): a tool's result or a prompt, after which a call goes out;
// claude-local's markup for a local command (/model) or a shell one (!ls) and
// their output, after which none does; or its note that the user interrupted
// it (Esc). A prompt or that note after a call that hasn't finished means it
// never will; a tool's result means it ended on a tool call (some never say).
func (c *claudeConv) user(line []byte, ts time.Time) {
	var l struct {
		Message struct {
			Content claudeContent `json:"content"`
		} `json:"message"`
	}
	if json.Unmarshal(line, &l) != nil {
		return
	}
	p := l.Message.Content
	note := strings.HasPrefix(p.text, claudeInterrupted)
	k := c.last
	if k != nil && (k.stop != "" || len(c.recent) == 0 || c.recent[len(c.recent)-1] != k) {
		k = nil // only the newest turn, unfinished
	}
	switch {
	case p.toolResult && !note:
		if k != nil {
			k.stop = "tool_use" // its tool's result: it ended on a tool call, though none of its lines said so
		}
		if !ts.IsZero() {
			c.lastUser = ts
		}
		return
	case claudeMarkup(p.text):
		return
	}
	if k != nil {
		k.interrupted = true
	}
	if note {
		if !ts.IsZero() {
			c.stopped = ts
		}
		return
	}
	if !ts.IsZero() {
		c.lastUser = ts
	}
	if c.title == "" && p.text != "" && !strings.HasPrefix(p.text, "<") {
		c.title = title(p.text)
	}
}

// claudeContent is what Familiar looks at of a user's message: whether it's
// a tool's result, and its text (the content when that's a string, else its
// first text block), only to tell markup, the note and a prompt apart, and
// for the title. A tool's result's own content is never decoded.
type claudeContent struct {
	text       string
	toolResult bool
}

func (c *claudeContent) UnmarshalJSON(b []byte) error {
	switch {
	case len(b) == 0:
	case b[0] == '"':
		var s string
		if json.Unmarshal(b, &s) == nil {
			c.text = strings.TrimSpace(s)
		}
	case b[0] == '[':
		var blocks []struct {
			Type string  `json:"type"`
			Text *string `json:"text"`
		}
		if json.Unmarshal(b, &blocks) != nil {
			return nil
		}
		for _, x := range blocks {
			switch {
			case x.Type == "tool_result":
				c.toolResult = true
			case x.Type == "text" && x.Text != nil && c.text == "":
				c.text = strings.TrimSpace(*x.Text)
			}
		}
	}
	return nil
}

// claudeInterrupted starts claude-local's note that the user interrupted it:
// "[Request interrupted by user]", or "… for tool use]".
const claudeInterrupted = "[Request interrupted by user"

// claudeMarkup is whether a user's line is claude-local's markup for a local
// command and its output (<command-name>/model</command-name>…,
// <local-command-stdout>) or a shell command and its output (<bash-input>,
// <bash-stdout>): nothing a model is asked. A command whose prompt goes to
// the model (a skill, a command of one's own) is written the other way
// round, <command-message>…</command-message><command-name>…, and its
// prompt follows as claude-local's own line: that line is a call going out.
func claudeMarkup(text string) bool {
	for _, tag := range []string{"<command-name>", "<command-args>", "<local-command-stdout>",
		"<bash-input>", "<bash-stdout>", "<bash-stderr>"} {
		if strings.HasPrefix(text, tag) {
			return true
		}
	}
	return false
}

// turns are the conversation's calls, oldest first, and what it's doing
// now: its last call, or the next one, once a prompt or a tool's result
// came after the last that finished (claude-local records a call only once
// its reply starts) and after claude-local last stopped; or nothing since
// it stopped, when that came after its last call.
func (c *claudeConv) turns(env sessionEnv) ([]Turn, *Turn) {
	ts := make([]Turn, 0, len(c.recent)+1)
	for _, k := range c.recent {
		t := Turn{Harness: HarnessClaudeLocal, Session: c.id, Model: k.model, Origin: env.origin, Start: k.start, First: timep(k.first),
			End: timep(k.end), Agent: k.agent}
		t.Done, t.Finish = k.done()
		for _, at := range []time.Time{k.first, k.end} {
			if t.Start.IsZero() {
				t.Start = at
			}
		}
		if !k.failed {
			prompt, cached, out := int(k.in+k.cacheWrite+k.cacheRead), int(k.cacheRead), int(k.out)
			t.Prompt, t.Cached, t.Output = &prompt, &cached, &out
		}
		ts = append(ts, t)
	}
	markInterrupted(ts)
	var last *Turn
	if len(ts) > 0 {
		l := ts[len(ts)-1]
		last = &l
	}
	switch {
	case !c.lastUser.IsZero() && (last == nil || (last.Done && (last.End == nil || c.lastUser.After(*last.End)))) &&
		c.lastUser.After(c.stopped) && env.now.Sub(c.lastUser) < staleAfter:
		base := Turn{Harness: HarnessClaudeLocal, Session: c.id, Origin: env.origin}
		if last != nil {
			base = *last
		}
		p := pendingAfter(base, c.lastUser)
		ts = append(ts, p)
		last = &p
	case !c.stopped.IsZero() && (last == nil || c.stopped.After(latestOf(*last))):
		stop := Turn{Harness: HarnessClaudeLocal, Session: c.id, Origin: env.origin, Start: c.stopped, End: timep(c.stopped), Done: true}
		if last != nil {
			stop.Agent = last.Agent
		}
		last = &stop
	}
	return ts, last
}

// session is the conversation so far. Its context is its last call's prompt,
// or what a compaction since left of it.
func (c *claudeConv) session(env sessionEnv, mtime time.Time) (Session, bool) {
	s := Session{Harness: HarnessClaudeLocal, ID: c.id, Parent: c.parent, Subagent: c.subagent, Project: c.project, Title: c.title,
		Origin: env.origin, Started: timep(c.started), Updated: c.updated, Compactions: c.compactions, Compacted: c.compacted}
	if s.Updated.IsZero() {
		if len(c.calls) == 0 && c.compactions == 0 {
			return s, false // nothing of a conversation yet
		}
		s.Updated = mtime
	}
	for _, k := range c.calls {
		s.Calls++
		if k.stop != "" && k.stop != "tool_use" {
			s.Turns++
		}
		s.Tokens.In += k.in
		s.Tokens.Out += k.out
		s.Tokens.CacheRead += k.cacheRead
		s.Tokens.CacheWrite += k.cacheWrite
	}
	used := (*int)(nil)
	if l := c.last; l != nil {
		s.Model = l.model
		prompt, cached, out := int(l.in+l.cacheWrite+l.cacheRead), int(l.cacheRead), int(l.out)
		used = &prompt
		_, fin := l.done()
		s.Last = &Call{Start: timep(l.start), End: timep(l.end), Prompt: &prompt, Cached: &cached, Output: &out, Finish: fin}
	}
	if c.compactedLast && c.compacted != nil && c.compacted.Post != nil {
		post := *c.compacted.Post
		used = &post
	}
	s.Context = contextOf(env.window, used)
	var last *Turn
	s.turns, last = c.turns(env)
	if last != nil {
		s.Agent = last.Agent
	}
	s.setStatus(last, false, env.now)
	return s, true
}

// projectName is what a conversation's working folder is published as: its
// name, or "~" for the home folder, whose name is the account's.
func projectName(cwd string) string {
	if home, err := os.UserHomeDir(); err == nil && home != "" && samePath(cwd, home) {
		return "~"
	}
	return folderName(cwd)
}

// samePath is whether two paths name the same folder, trailing separators
// aside; on a Mac or Windows, whatever their case.
func samePath(a, b string) bool {
	a, b = strings.TrimRight(a, `/\`), strings.TrimRight(b, `/\`)
	if runtime.GOOS == "darwin" || runtime.GOOS == "windows" {
		return strings.EqualFold(a, b)
	}
	return a == b
}

// folderName is the last part of a folder's path: the rest names the home
// folder, and isn't published.
func folderName(p string) string {
	p = strings.TrimRight(p, `/\`)
	return p[strings.LastIndexAny(p, `/\`)+1:]
}

func timep(t time.Time) *time.Time {
	if t.IsZero() {
		return nil
	}
	u := t.UTC()
	return &u
}
