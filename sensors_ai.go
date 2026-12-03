package main

import (
	"fmt"
	"math"
	"net/url"
	"regexp"
	"strings"
	"time"

	"github.com/oliviacpu/familiar/ai"
)

// The model servers' sensors (package ai): a fixed set per engine, ai_<name>:
// each one the engine's kind can supply, on every reading, unknown (a nil
// state) while it has no value. So the computer is described once, when the
// engine is first found, not again as each sensor first gets a value. Names,
// icons and whether a sensor has attributes never change with the state:
// MQTT takes them only from discovery, and a change would describe the
// computer again. Detail that changes with each request goes to
// familiar/<id>/ai, not into the state's attributes: no lists of requests
// there, and no GPU figures (Familiar has its own GPU sensors). Sensors of
// their own, each ending in _detail, read that detail as attributes from the
// AI topics instead (AttrTopic): each engine's last requests, the router's
// calls and each harness's sessions, trimmed by their templates (below). They
// change with every call, so they're kept apart from the sensors whose
// history and statistics matter, for Home Assistant's recorder to leave out
// (sensor.*_ai_*_detail*): their names start with "AI", so their entity IDs
// match that, with a _2 after them too.

var aiSensorID = regexp.MustCompile(`^[a-z0-9_]{1,32}$`)

// aiKindName is what Home Assistant calls each kind of engine.
var aiKindName = map[string]string{
	ai.KindOllama:      "Ollama",
	ai.KindSwap:        "Model front",
	ai.KindLlama:       "llama.cpp",
	ai.KindLlamaRouter: "Hermes llama.cpp",
}

// aiUsualName is the name each kind is found under on its usual port; any
// other name (a configured engine, a second front) is added to its own.
var aiUsualName = map[string]string{ai.KindOllama: "ollama", ai.KindSwap: "front", ai.KindLlamaRouter: "hermes"}

func aiEngineName(e ai.Engine) string {
	n := aiKindName[e.Kind]
	if n == "" {
		n = e.Kind
	}
	if e.Name != aiUsualName[e.Kind] {
		n += " (" + e.Name + ")"
	}
	return n
}

func aiSensors(s *ai.Snapshot) []Sensor {
	if s == nil {
		return nil
	}
	var out []Sensor
	seen := map[string]bool{}
	add := func(xs []Sensor) {
		for _, x := range xs {
			if !seen[x.UniqueID] { // an engine whose sensors another's would take is left that one's
				seen[x.UniqueID] = true
				out = append(out, x)
			}
		}
	}
	if s.Router != nil {
		add(routerSensors(*s.Router))
	}
	for _, e := range s.Engines {
		add(engineSensors(e))
	}
	return out
}

// aiCan is what an engine's kind can report besides its status.
type aiCan struct {
	busy     bool // whether a request runs
	model    bool // its model, the model's size and its window
	used     bool // how full the window is
	speeds   bool // prefill and decode speeds, time to first token, cache hit
	tokens   bool // prompt and output tokens since it started
	requests bool // requests since it started
}

func aiCanOf(e ai.Engine) aiCan {
	switch e.Kind {
	case ai.KindOllama: // nothing live of its own: what the Mac's router carries to it
		return aiCan{busy: e.Routed, model: true, speeds: e.Routed}
	case ai.KindSwap:
		return aiCan{busy: true, model: true, used: true, speeds: true, tokens: true, requests: true}
	}
	return aiCan{busy: true, model: true, used: true, speeds: true, tokens: true} // llama-server counts no requests
}

func engineSensors(e ai.Engine) []Sensor {
	if !aiSensorID.MatchString(e.Name) || e.Name == "router" {
		return nil
	}
	id, name, can := "ai_"+e.Name, aiEngineName(e), aiCanOf(e)
	measure := func(suffix, label, icon, unit, class string, v any, attrs map[string]any) Sensor {
		return Sensor{UniqueID: id + suffix, Type: "sensor", Name: name + " " + label, Icon: icon, State: v, Unit: unit,
			DeviceClass: class, StateClass: "measurement", Attributes: attrs}
	}
	total := func(suffix, label, icon, unit string, v *int64) Sensor {
		return Sensor{UniqueID: id + suffix, Type: "sensor", Name: name + " " + label, Icon: icon, State: orNil(v), Unit: unit, StateClass: "total_increasing"}
	}
	out := []Sensor{{UniqueID: id, Type: "sensor", Name: name, Icon: "mdi:robot", State: e.State, Attributes: engineAttributes(e)},
		detailSensor(id+"_detail", name, len(e.Recent), "requests", "ai", requestsTemplate(e.Name))}
	if can.busy {
		var busy any
		if e.State != ai.StateOff {
			busy = e.Busy
		}
		out = append(out, Sensor{UniqueID: id + "_busy", Type: "binary_sensor", Name: name + " busy", State: busy, DeviceClass: "running"})
	}
	var loaded *ai.Model
	for i := range e.Models {
		if e.Models[i].ID == e.Model && e.Model != "" {
			loaded = &e.Models[i]
		}
	}
	c := e.Context
	if c == nil {
		c = &ai.Context{}
	}
	if can.model {
		var model, size any
		if e.Model != "" {
			model = e.Model
		}
		if loaded != nil && loaded.SizeBytes != nil {
			size = round(float64(*loaded.SizeBytes)/1e9, 2)
		}
		out = append(out, Sensor{UniqueID: id + "_model", Type: "sensor", Name: name + " model", Icon: "mdi:brain", State: model,
			Attributes: modelAttributes(loaded)},
			measure("_model_size", "model size", "mdi:database", "GB", "data_size", size, nil),
			measure("_context", "context", "mdi:text-box-outline", "tokens", "", orNil(c.Window), nil))
	}
	if can.used {
		out = append(out, measure("_context_used", "context used", "mdi:text-box", "tokens", "", orNil(c.Used), nil),
			measure("_context_fill", "context fill", "mdi:gauge", "%", "", rounded(c.Fill, 1), nil))
	}
	if can.speeds {
		r := e.Rates
		if r == nil {
			r = &ai.Rates{}
		}
		speed := func(suffix, label, icon string, x ai.Rate) Sensor {
			v := x.Last
			if v == nil {
				v = x.Mean10m
			}
			return measure(suffix, label, icon, "tok/s", "", rounded(v, 1), rateAttributes(x))
		}
		var hit *float64
		if e.Last != nil {
			hit = e.Last.CacheHit
		}
		out = append(out, speed("_prefill_speed", "prefill speed", "mdi:speedometer-slow", r.Prefill),
			speed("_decode_speed", "decode speed", "mdi:speedometer", r.Decode),
			measure("_first_token", "first token", "mdi:timer-outline", "s", "duration", rounded(r.TTFT, 2), nil),
			measure("_cache_hit", "cache hit", "mdi:cached", "%", "", rounded(hit, 1), nil))
	}
	t := e.Totals
	if t == nil {
		t = &ai.Totals{}
	}
	if can.tokens {
		prompt := t.PromptTokens
		if prompt == nil {
			prompt = t.ReadTokens // llama-server counts only the ones it read
		}
		out = append(out, total("_prompt_tokens", "prompt tokens", "mdi:import", "tokens", prompt),
			total("_output_tokens", "output tokens", "mdi:export", "tokens", t.OutputTokens))
	}
	if can.requests {
		out = append(out, total("_requests", "requests", "mdi:counter", "requests", t.Requests))
	}
	return out
}

// detailSensor is one of the sensors that carry the AI topics' detail as
// attributes, kept apart for the recorder to leave out: "AI <what> detail",
// whose state is how many items the topic has for it, with no state class,
// so it has no statistics.
func detailSensor(id, what string, n any, unit, topic, template string) Sensor {
	return Sensor{UniqueID: id, Type: "sensor", Name: "AI " + what + " detail", Icon: "mdi:format-list-bulleted", State: n, Unit: unit,
		AttrTopic: topic, AttrTemplate: template}
}

// orNil is a value as a sensor's state: nil (unknown) for none.
func orNil[T any](p *T) any {
	if p == nil {
		return nil
	}
	return *p
}

// rounded is orNil for a measurement, rounded.
func rounded(p *float64, places int) any {
	if p == nil {
		return nil
	}
	return round(*p, places)
}

// engineAttributes are the engine's slow-changing facts, on its status.
func engineAttributes(e ai.Engine) map[string]any {
	a := map[string]any{"kind": e.Kind}
	if e.Backend != "" {
		a["backend"] = e.Backend
	}
	if e.Version != "" {
		a["version"] = e.Version
	}
	if u, err := url.Parse(e.URL); err == nil && u.Host != "" {
		a["url"] = u.Host
	}
	if e.Kind == ai.KindSwap {
		a["paused"] = e.State == ai.StatePaused
	}
	if e.Live != nil && e.Live.Queued != nil {
		a["queued"] = *e.Live.Queued
	}
	if e.Note != "" {
		a["error"] = e.Note
	}
	var models []map[string]any
	for _, m := range e.Models {
		if m.Default {
			a["default_model"] = m.ID
		}
		if len(models) < 12 {
			x := map[string]any{"id": m.ID, "loaded": m.Loaded}
			if m.SizeBytes != nil {
				x["size_gb"] = round(float64(*m.SizeBytes)/1e9, 2)
			}
			models = append(models, x)
		}
	}
	if models != nil {
		a["models"] = models
	}
	return a
}

// modelAttributes are the loaded model's facts; none (but still attributes,
// so the sensor is described the same) when nothing is loaded.
func modelAttributes(m *ai.Model) map[string]any {
	a := map[string]any{}
	if m == nil {
		return a
	}
	for k, v := range map[string]string{"params": m.Params, "quant": m.Quant, "family": m.Family, "file": m.File} {
		if v != "" {
			a[k] = v
		}
	}
	if m.Train != nil {
		a["context_train"] = *m.Train
	}
	if m.ExpiresAt != nil {
		a["expires_at"] = m.ExpiresAt.UTC().Format(time.RFC3339)
	}
	return a
}

func rateAttributes(x ai.Rate) map[string]any {
	a := map[string]any{}
	if x.Mean10m != nil {
		a["mean_10m"] = round(*x.Mean10m, 1)
	}
	if x.Mean != nil {
		a["mean"] = round(*x.Mean, 1)
	}
	if x.Source != "" {
		a["source"] = x.Source
	}
	if x.Model != "" {
		a["model"] = x.Model
	}
	if x.At != nil {
		a["at"] = x.At.UTC().Format(time.RFC3339)
	}
	return a
}

// routerSensors are the Mac's model router's.
func routerSensors(r ai.Router) []Sensor {
	attrs := map[string]any{}
	if u, err := url.Parse(r.URL); err == nil && u.Host != "" {
		attrs["url"] = u.Host
	}
	var hosts, down []string
	for _, h := range r.Hosts {
		hosts = append(hosts, h.Key)
		if h.Down {
			down = append(down, h.Key)
			if _, ok := attrs["error"]; !ok && h.Error != "" {
				attrs["error"] = h.Key + ": " + h.Error
			}
		}
	}
	if hosts != nil {
		attrs["hosts"] = hosts
		attrs["down"] = append([]string{}, down...)
	}
	if r.Note != "" {
		attrs["error"] = r.Note
	}
	out := []Sensor{{UniqueID: "ai_router", Type: "sensor", Name: "Router", Icon: "mdi:call-split", State: r.State, Attributes: attrs}}
	total := func(id, name, icon string, v any) Sensor {
		return Sensor{UniqueID: id, Type: "sensor", Name: name, Icon: icon, State: v, Unit: "calls", StateClass: "total_increasing"}
	}
	var live, hostsDown any // unknown while it's off
	if r.State != ai.StateOff {
		live, hostsDown = r.Live, r.HostsDown
	}
	return append(out,
		Sensor{UniqueID: "ai_router_calls_live", Type: "sensor", Name: "Router calls in flight", Icon: "mdi:message-processing",
			State: live, Unit: "calls", StateClass: "measurement"},
		Sensor{UniqueID: "ai_router_hosts_down", Type: "sensor", Name: "Router hosts down", Icon: "mdi:lan-disconnect",
			State: hostsDown, StateClass: "measurement"},
		total("ai_router_calls", "Router calls", "mdi:counter", orNil(r.Calls)),
		total("ai_router_fallbacks", "Router fallbacks", "mdi:swap-horizontal", r.Fallbacks),
		total("ai_router_errors", "Router errors", "mdi:alert-circle-outline", r.Errors),
		Sensor{UniqueID: "ai_router_first_token", Type: "sensor", Name: "Router first token", Icon: "mdi:timer-outline",
			State: rounded(r.TTFT, 2), Unit: "s", DeviceClass: "duration", StateClass: "measurement"},
		detailSensor("ai_router_detail", "router", live, "calls", "ai/calls", callsTemplate))
}

// aiHarnessName is what Home Assistant calls each agent harness.
var aiHarnessName = map[string]string{ai.HarnessHermes: "Hermes", ai.HarnessOpenCode: "OpenCode", ai.HarnessClaudeLocal: "claude-local", ai.HarnessCodexLocal: "codex-local"}

// harnessSensors are the agent harnesses' (package ai, sessions.go): a fixed
// five per harness whose store is on this computer, ai_harness_<name>, on
// every reading. How many sessions are active, the latest one's context,
// unknown while there's none, and what its latest session is doing (its
// status, one of statusOptions); and its detail sensor, with its last 12
// sessions as attributes from familiar/<id>/ai/sessions. A harness whose
// store couldn't be read shows unknown, with the error.
func harnessSensors(s *ai.Sessions) []Sensor {
	if s == nil {
		return nil
	}
	var out []Sensor
	for _, h := range s.Harnesses {
		name, ok := aiHarnessName[h.Name]
		if !ok {
			continue
		}
		id := "ai_harness_" + h.Name
		attrs := map[string]any{"sessions_24h": h.Recent, "subagents_active": h.Subagents}
		if h.Model != "" {
			attrs["model"] = h.Model
		}
		var state any = h.Active
		if h.Error != "" {
			state, attrs["error"] = nil, h.Error
		}
		c := h.Context
		if c == nil {
			c = &ai.Context{}
		}
		window := map[string]any{}
		if c.Window != nil {
			window["window"] = *c.Window
		}
		out = append(out, Sensor{UniqueID: id + "_sessions", Type: "sensor", Name: name + " sessions", Icon: "mdi:forum",
			State: state, Unit: "sessions", StateClass: "measurement", Attributes: attrs},
			Sensor{UniqueID: id + "_context_used", Type: "sensor", Name: name + " context used", Icon: "mdi:text-box",
				State: orNil(c.Used), Unit: "tokens", StateClass: "measurement", Attributes: window},
			Sensor{UniqueID: id + "_context_fill", Type: "sensor", Name: name + " context fill", Icon: "mdi:gauge",
				State: rounded(c.Fill, 1), Unit: "%", StateClass: "measurement"},
			Sensor{UniqueID: id + "_status", Type: "sensor", Name: name + " status", Icon: "mdi:forum-outline",
				State: latestStatus(s, h), Options: statusOptions},
			detailSensor(id+"_detail", name+" sessions", state, "sessions", "ai/sessions", harnessTemplate(h.Name)))
	}
	return out
}

// statusOptions are what a harness's status can be: an enum in Home
// Assistant, whose history keeps each change and nothing else.
var statusOptions = []string{ai.StatusGenerating, ai.StatusWaiting, ai.StatusTools, ai.StatusIdle, ai.StatusStale}

// latestStatus is what a harness's latest session (subagents apart) is
// doing: generating, waiting, tools, idle or stale; unknown with none, or
// when its store couldn't be read.
func latestStatus(s *ai.Sessions, h ai.Harness) any {
	if h.Error != "" {
		return nil
	}
	for _, x := range s.Sessions { // newest first
		if x.Harness == h.Name && !x.Subagent && x.Status != "" {
			return x.Status
		}
	}
	return nil
}

// The attribute templates (Jinja, rendered by Home Assistant on each
// message to the topic) pick a short list and a few fields from the AI
// topics, and give a JSON object, as json_attributes_template must. With
// every field at its longest they come to at most 15 calls (14.2 KB), 12
// sessions (14.8 KB) or 12 requests (6.4 KB), under the 16 KB of attributes
// Home Assistant's recorder keeps, when ids and the names of models, hosts
// and folders are plain ASCII, as they are here (their limits count
// characters, and another script takes up to 4 bytes a character); titles
// are counted at 4 bytes a character. The recorder is best told to leave
// these sensors out anyway (they change with every call).

// callsTemplate makes the router's calls (familiar/<id>/ai/calls) into
// {"calls": [...]}: those in flight, then the newest finished, 15 in all,
// each marked live or not.
const callsTemplate = `{%- set live = (value_json.live or [])[:15] -%}
{%- set ns = namespace(calls=[]) -%}
{%- for c in live + (value_json.recent or [])[:15 - (live | length)] -%}
{%- set u = c.get('usage') or {} -%}
{%- set ns.calls = ns.calls + [{'live': loop.index <= (live | length), 'id': c.get('id'), 'start': c.get('start'), 'first': c.get('first'), 'end': c.get('end'), 'agent': c.get('agent'), 'api': c.get('api'), 'host': c.get('host'), 'model': c.get('model'), 'requested': c.get('requested'), 'effort': c.get('effort'), 'status': c.get('status'), 'finish': c.get('finish'), 'fallback': c.get('fallback'), 'error': c.get('error'), 'prompt': u.get('prompt'), 'cached': u.get('cached'), 'output': u.get('output')}] -%}
{%- endfor -%}
{{ {'calls': ns.calls} | tojson }}`

// harnessTemplate makes one harness's sessions (familiar/<id>/ai/sessions,
// newest first) into {"sessions": [...]}, at most 12, without their parent
// and server (the topic has them).
func harnessTemplate(harness string) string {
	return `{%- set ns = namespace(sessions=[]) -%}
{%- for s in ((value_json.sessions or []) | selectattr('harness', 'eq', '` + harness + `') | list)[:12] -%}
{%- set ns.sessions = ns.sessions + [{'id': s.get('id'), 'subagent': s.get('subagent', false), 'title': s.get('title'), 'agent': s.get('agent'), 'status': s.get('status'), 'since': s.get('since'), 'model': s.get('model'), 'project': s.get('project'), 'updated': s.get('updated'), 'active': s.get('active'), 'turns': s.get('turns'), 'calls': s.get('calls'), 'context': s.get('context')}] -%}
{%- endfor -%}
{{ {'sessions': ns.sessions} | tojson }}`
}

// requestsTemplate makes one engine's last requests (familiar/<id>/ai,
// newest first) into {"recent": [...]}, at most 12.
func requestsTemplate(engine string) string {
	return `{%- set ns = namespace(recent=[]) -%}
{%- for e in (value_json.engines or []) | selectattr('name', 'eq', '` + engine + `') -%}
{%- for r in (e.get('recent') or [])[:12] -%}
{%- set ns.recent = ns.recent + [{'source': r.get('source'), 'model': r.get('model'), 'start': r.get('start'), 'end': r.get('end'), 'prompt_tokens': r.get('prompt_tokens'), 'cached_tokens': r.get('cached_tokens'), 'output_tokens': r.get('output_tokens'), 'ttft_s': r.get('ttft_s'), 'prefill_tok_s': r.get('prefill_tok_s'), 'decode_tok_s': r.get('decode_tok_s'), 'cache_hit': r.get('cache_hit'), 'finish': r.get('finish'), 'effort': r.get('effort'), 'status': r.get('status'), 'incomplete': r.get('incomplete', false)}] -%}
{%- endfor -%}
{%- endfor -%}
{{ {'recent': ns.recent} | tojson }}`
}

// aiLine is the menu's one line about the model servers: what the busiest
// is doing ("AI: Qwen3.6 decode 42 tok/s · 31% of 131K"), else the model
// loaded, else idle. "" when there's no engine, which hides it.
func aiLine(s *ai.Snapshot) string {
	if s == nil || len(s.Engines) == 0 {
		return ""
	}
	rank := func(e ai.Engine) int {
		switch {
		case e.Live != nil && e.Live.Phase == ai.PhaseDecode:
			return 3
		case e.Live != nil && e.Live.Phase == ai.PhasePrefill:
			return 2
		case e.Model != "" && e.State != ai.StateOff:
			return 1
		}
		return 0
	}
	var pick *ai.Engine
	for i := range s.Engines {
		if r := rank(s.Engines[i]); r > 0 && (pick == nil || r > rank(*pick)) {
			pick = &s.Engines[i]
		}
	}
	if pick == nil {
		return "AI: idle"
	}
	model := pick.Model
	if l := pick.Live; model == "" && l != nil && l.Current != nil {
		model = l.Current.Model
	}
	line := "AI: " + shortModel(model)
	if rank(*pick) == 1 {
		return line
	}
	phase, rate := ai.PhaseDecode, pick.Live.Decode
	if pick.Live.Phase == ai.PhasePrefill {
		phase, rate = ai.PhasePrefill, pick.Live.Prefill
	}
	line += " " + phase
	if rate != nil {
		line += fmt.Sprintf(" %.0f tok/s", *rate)
	}
	if c := pick.Context; c != nil && c.Window != nil && *c.Window > 0 {
		k := fmt.Sprintf("%dK", int(math.Round(float64(*c.Window)/1000)))
		if c.Fill != nil {
			line += fmt.Sprintf(" · %.0f%% of %s", *c.Fill, k)
		} else {
			line += " · " + k
		}
	}
	return line
}

var sizePart = regexp.MustCompile(`(?i)^(\d+(\.\d+)?[bm]|a\d+(\.\d+)?b|ud|i?q\d.*|f16|bf16|f32|gguf|instruct|it)$`)

// shortModel is a model's family name: Qwen3.6 for
// Qwen3.6-35B-A3B-UD-Q4_K_M or qwen3.6:35b-mac.
func shortModel(id string) string {
	id, _, _ = strings.Cut(id, ":")
	parts := strings.Split(id, "-")
	keep := parts[:1]
	for _, p := range parts[1:] {
		if sizePart.MatchString(p) {
			break
		}
		keep = append(keep, p)
	}
	s := strings.Join(keep, "-")
	if r := []rune(s); len(r) > 24 {
		s = string(r[:23]) + "…"
	}
	return s
}

// liveMessage is familiar/<id>/ai/live: what each engine is doing, with u's
// engine as u has it (newer than the snapshot) and the request that just
// ended there, and whether any is busy.
func liveMessage(s *ai.Snapshot, u *ai.LiveUpdate) (liveMsg, bool) {
	m := liveMsg{V: 1, At: time.Now(), Engines: []liveEngine{}}
	if u != nil {
		m.At = u.At
	}
	if s == nil {
		return m, false
	}
	busy := false
	for _, e := range s.Engines {
		l := ai.Live{Phase: ai.PhaseIdle}
		if e.Live != nil {
			l = *e.Live
		}
		var ended *ai.Request
		if u != nil && u.Engine == e.Name {
			l, ended = u.Live, u.Ended
		}
		busy = busy || l.Phase == ai.PhasePrefill || l.Phase == ai.PhaseDecode
		m.Engines = append(m.Engines, liveEngine{Name: e.Name, Model: e.Model, Live: l, Ended: ended, Context: e.Context})
	}
	m.Busy = busy
	return m, busy
}

type liveMsg struct {
	V       int          `json:"v"`
	At      time.Time    `json:"at"`
	Busy    bool         `json:"busy"`
	Engines []liveEngine `json:"engines"`
}

type liveEngine struct {
	Name  string `json:"name"`
	Model string `json:"model,omitempty"`
	ai.Live
	Ended   *ai.Request `json:"ended,omitempty"` // the request that just ended, in the message that says so
	Context *ai.Context `json:"context,omitempty"`
}
