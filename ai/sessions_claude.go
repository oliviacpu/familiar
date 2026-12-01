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
// line into claudeLine: ids, times, the model, the stop reason, token counts
// and compaction sizes. Everything else on a line (the text) is skipped by
// the decoder, never kept.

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

// sessionEnv is what a harness's settings say of its conversations.
type sessionEnv struct {
	window  *int
	origin  string            // host:port of the server every conversation's calls go to
	origins map[string]string // or by provider name (codex-local's model_providers)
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
	asked               time.Time // the newest line's time before the current call: when it was asked
	compactions         int
	compacted           *Compaction
	compactedLast       bool // the last compaction came after the last call
}

type claudeCall struct {
	model                          string
	in, cacheWrite, cacheRead, out int64
	stop                           string
	start, end                     time.Time
}

// claudeLine is all Familiar decodes of a line. Of cwd, only the folder's
// name is kept (projectName).
type claudeLine struct {
	Type        string        `json:"type"`
	Subtype     string        `json:"subtype"`
	SessionID   string        `json:"sessionId"`
	IsSidechain bool          `json:"isSidechain"`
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
	case l.Type == "assistant" && m.ID != "" && m.Usage != nil && m.Model != "<synthetic>":
		call := c.calls[m.ID]
		if call == nil {
			call = &claudeCall{start: c.asked}
			c.calls[m.ID] = call
			c.last, c.compactedLast = call, false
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
	}
	if l.Type != "assistant" && !ts.IsZero() {
		c.asked = ts
	}
}

// session is the conversation so far. Its context is its last call's prompt,
// or what a compaction since left of it.
func (c *claudeConv) session(env sessionEnv, mtime time.Time) (Session, bool) {
	s := Session{Harness: HarnessClaudeLocal, ID: c.id, Parent: c.parent, Subagent: c.subagent, Project: c.project,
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
		s.Last = &Call{Start: timep(l.start), End: timep(l.end), Prompt: &prompt, Cached: &cached, Output: &out, Finish: finish(l.stop)}
	}
	if c.compactedLast && c.compacted != nil && c.compacted.Post != nil {
		post := *c.compacted.Post
		used = &post
	}
	s.Context = contextOf(env.window, used)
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
