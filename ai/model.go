package ai

import "time"

// Snapshot is everything Familiar knows about this machine's model servers.
// Numbers and names only: no prompt or reply text, and no titles.
type Snapshot struct {
	V       int       `json:"v"` // 1
	At      time.Time `json:"at"`
	Engines []Engine  `json:"engines"`
	Router  *Router   `json:"router,omitempty"`
}

// Engine states.
const (
	StateOff      = "off"      // not answering, or not the kind of server expected
	StatePaused   = "paused"   // a front paused for a game: nothing loads
	StateLoading  = "loading"  // a model is loading or being swapped in
	StateUnloaded = "unloaded" // answering, with no model loaded
	StateIdle     = "idle"     // a model loaded, nothing running
	StateBusy     = "busy"     // a request running
)

// Engine is one model server: a front, Ollama or a llama-server.
type Engine struct {
	Name    string     `json:"name"`
	Kind    string     `json:"kind"`
	URL     string     `json:"url"`
	State   string     `json:"state"`
	Busy    bool       `json:"busy"`
	Backend string     `json:"backend,omitempty"` // behind a front: polystrata, llama or mlx
	Version string     `json:"version,omitempty"`
	Model   string     `json:"model,omitempty"` // the loaded model
	Models  []Model    `json:"models,omitempty"`
	Context *Context   `json:"context,omitempty"`
	GPU     *GPU       `json:"gpu,omitempty"` // a front's own nvidia-smi reading
	Live    *Live      `json:"live,omitempty"`
	Last    *Request   `json:"last,omitempty"`
	Recent  []Request  `json:"recent,omitempty"` // newest first
	Totals  *Totals    `json:"totals,omitempty"`
	Rates   *Rates     `json:"rates,omitempty"`
	History []Sample   `json:"history,omitempty"` // oldest first
	Note    string     `json:"note,omitempty"`
	SeenAt  *time.Time `json:"seen_at,omitempty"` // when it last answered
	Routed  bool       `json:"routed,omitempty"`  // the Mac's router sends calls here, and says when one runs

	// own are the server's own totals behind a front, whose Totals are the
	// front's: the lifetime means come from them (lifetime). noMetrics is a
	// llama-server behind it that keeps none (no --metrics).
	own       *Totals
	noMetrics bool
}

// Model is one model a server can run.
type Model struct {
	ID        string     `json:"id"`
	Loaded    bool       `json:"loaded"`
	Default   bool       `json:"default,omitempty"`
	File      string     `json:"file,omitempty"` // the weights' file name
	SizeBytes *int64     `json:"size_bytes,omitempty"`
	VRAMBytes *int64     `json:"vram_bytes,omitempty"`
	Context   *int       `json:"context,omitempty"`       // its window, when loaded
	Train     *int       `json:"context_train,omitempty"` // the window it was trained for
	Family    string     `json:"family,omitempty"`
	Params    string     `json:"params,omitempty"`
	Quant     string     `json:"quant,omitempty"`
	ExpiresAt *time.Time `json:"expires_at,omitempty"` // Ollama: when it unloads
}

// Context is the loaded model's window and how much of it the conversation in
// its slot takes.
type Context struct {
	Window *int     `json:"window,omitempty"`
	Used   *int     `json:"used,omitempty"`
	Fill   *float64 `json:"fill,omitempty"` // percent
}

// GPU is what a front reports about its machine's GPU.
type GPU struct {
	Name     string   `json:"name,omitempty"`
	Util     *float64 `json:"util,omitempty"`      // %
	MemUsed  *float64 `json:"mem_used,omitempty"`  // MiB
	MemTotal *float64 `json:"mem_total,omitempty"` // MiB
	Power    *float64 `json:"power,omitempty"`     // W
	Temp     *float64 `json:"temp,omitempty"`      // °C
}

// Request sources, best first: the engine's own record, the front's, the
// router's, and what Familiar's sampler saw.
const (
	SourceEngine  = "engine"
	SourceFront   = "front"
	SourceRouter  = "router"
	SourceSampled = "sampled"
)

// Request is one model call's figures.
type Request struct {
	Source   string     `json:"source"`
	Model    string     `json:"model,omitempty"`
	Start    time.Time  `json:"start"`
	End      *time.Time `json:"end,omitempty"`
	Prompt   *int       `json:"prompt_tokens,omitempty"` // cached ones included
	Read     *int       `json:"read_tokens,omitempty"`   // while running: read so far, cached ones included
	Cached   *int       `json:"cached_tokens,omitempty"`
	Output   *int       `json:"output_tokens,omitempty"`
	TTFT     *float64   `json:"ttft_s,omitempty"`
	Prefill  *float64   `json:"prefill_tok_s,omitempty"`
	Decode   *float64   `json:"decode_tok_s,omitempty"`
	PromptMs *float64   `json:"prompt_ms,omitempty"`
	DecodeMs *float64   `json:"decode_ms,omitempty"`
	CacheHit *float64   `json:"cache_hit,omitempty"` // % of the prompt served from cache
	Finish   string     `json:"finish,omitempty"`    // stop, length…
	Effort   string     `json:"effort,omitempty"`    // what the front ran it at
	Budget   *int       `json:"budget,omitempty"`    // its thinking budget
	Status   *int       `json:"status,omitempty"`    // its HTTP status, when it wasn't 2xx
	API      string     `json:"api,omitempty"`       // chat, anthropic, responses, ollama or other (the router's records)
	// Incomplete: it was cut off, or Familiar lost sight of it before it
	// ended. Kept with its counts; its speeds never count.
	Incomplete bool `json:"incomplete,omitempty"`

	// What it measured, for the 10-minute means: tokens read and the seconds
	// that took, tokens written and theirs. When its first token came. key is
	// how its server knows it (PolyStrata's time, the router's call id, the
	// front's start), for counting it once.
	readTok, readSec, outTok, outSec float64
	firstToken                       time.Time
	key                              string
}

// Totals are an engine's counters since it started: a front's since the
// front started, across models.
type Totals struct {
	Since         *time.Time `json:"since,omitempty"`
	Requests      *int64     `json:"requests,omitempty"`
	PromptTokens  *int64     `json:"prompt_tokens,omitempty"` // cached ones included
	ReadTokens    *int64     `json:"read_tokens,omitempty"`   // prompt tokens actually read
	CachedTokens  *int64     `json:"cached_tokens,omitempty"`
	OutputTokens  *int64     `json:"output_tokens,omitempty"`
	PromptSeconds *float64   `json:"prompt_seconds,omitempty"`
	DecodeSeconds *float64   `json:"decode_seconds,omitempty"`
	// Timed are the totals of the requests that carried their timings (a
	// front's, with LocalAI's request timings). The lifetime means come from
	// these only where the server behind keeps no totals of its own.
	Timed *TimedTotals `json:"timed,omitempty"`
}

// TimedTotals are a front's totals of the requests whose replies gave their
// timings.
type TimedTotals struct {
	Requests      *int64   `json:"requests,omitempty"`
	PromptTokens  *int64   `json:"prompt_tokens,omitempty"` // cached ones included
	CachedTokens  *int64   `json:"cached_tokens,omitempty"`
	OutputTokens  *int64   `json:"output_tokens,omitempty"`
	PromptSeconds *float64 `json:"prompt_seconds,omitempty"`
	DecodeSeconds *float64 `json:"decode_seconds,omitempty"`
}

// Rates are an engine's reading (prefill) and writing (decode) speeds.
type Rates struct {
	Prefill Rate     `json:"prefill"`
	Decode  Rate     `json:"decode"`
	TTFT    *float64 `json:"ttft_s,omitempty"` // the last request's
}

// Rate is one speed in tokens per second.
type Rate struct {
	Last    *float64   `json:"last,omitempty"`     // the last request's
	Mean10m *float64   `json:"mean_10m,omitempty"` // over the last 10 minutes
	Mean    *float64   `json:"mean,omitempty"`     // since the server started (behind a front, the model loaded now; see lifetime)
	Source  string     `json:"source,omitempty"`
	Model   string     `json:"model,omitempty"`
	At      *time.Time `json:"at,omitempty"`
}

// Live phases.
const (
	PhaseIdle    = "idle"
	PhasePrefill = "prefill" // reading the prompt
	PhaseDecode  = "decode"  // writing the reply
	PhaseUnknown = "unknown"
)

// Live is what an engine is doing now.
type Live struct {
	Phase   string   `json:"phase"`
	Current *Request `json:"current,omitempty"`
	Prefill *float64 `json:"prefill_tok_s,omitempty"`
	Decode  *float64 `json:"decode_tok_s,omitempty"`
	Queued  *int     `json:"queued,omitempty"`
	Note    string   `json:"note,omitempty"`
}

// Sample is one point of an engine's speed history.
type Sample struct {
	T       time.Time `json:"t"`
	Prefill *float64  `json:"prefill,omitempty"`
	Decode  *float64  `json:"decode,omitempty"`
}

// LiveUpdate goes to Run's callback on each sample while an engine is busy,
// and once when its request ends.
type LiveUpdate struct {
	Engine string    `json:"engine"`
	At     time.Time `json:"at"`
	Live   Live      `json:"live"`
	Ended  *Request  `json:"ended,omitempty"`
	// Answered: an engine Familiar can't follow live (Ollama) has answered a
	// call since the last read, so the snapshot has news to send now.
	Answered bool `json:"-"`
}

// Router is LocalAI's router on the Mac: the model calls it carries, to
// this Mac's servers and to other machines'.
type Router struct {
	URL       string       `json:"url"`
	State     string       `json:"state"`           // off, idle or busy
	Live      int          `json:"live"`            // calls in flight
	Calls     *int64       `json:"calls,omitempty"` // since it started (its newest call's number)
	Fallbacks int64        `json:"fallbacks"`       // calls sent to another host, since Familiar started
	Errors    int64        `json:"errors"`          // calls that failed, since Familiar started
	HostsDown int          `json:"hosts_down"`
	Hosts     []RouterHost `json:"hosts,omitempty"`
	TTFT      *float64     `json:"ttft_s,omitempty"` // the newest call's time to its first token
	Note      string       `json:"note,omitempty"`
	SeenAt    *time.Time   `json:"seen_at,omitempty"`
}

// RouterHost is one server the router sends calls to.
type RouterHost struct {
	Key       string     `json:"key"`
	Origin    string     `json:"origin"`
	Down      bool       `json:"down"`
	DownSince *time.Time `json:"down_since,omitempty"`
	Error     string     `json:"error,omitempty"` // why, while it's down
}
