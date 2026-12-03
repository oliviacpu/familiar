package main

import (
	"encoding/json"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/oliviacpu/familiar/ai"
)

func ip(v int) *int      { return &v }
func i64(v int64) *int64 { return &v }

const qwen = "Qwen3.6-35B-A3B-UD-Q4_K_M"

// aiFront is the Mac's front with everything a front can say, in one of the
// states it goes through: idle, decode, off, model (another one loaded) and
// unloaded.
func aiFront(state string) ai.Engine {
	at := time.Date(2026, 11, 30, 15, 0, 0, 0, time.UTC)
	size := int64(22663387424)
	e := ai.Engine{Name: "front", Kind: ai.KindSwap, URL: "http://127.0.0.1:18441", State: ai.StateIdle, Backend: ai.BackendLlama,
		Version: "b9982", Model: qwen, Routed: true,
		Models: []ai.Model{{ID: qwen, Loaded: true, File: qwen + ".gguf", SizeBytes: &size, Context: ip(131072), Train: ip(262144), Quant: "Q4_K_M"},
			{ID: "gemma-4-26B", Default: true, SizeBytes: i64(17_000_000_000)}},
		Context: &ai.Context{Window: ip(131072), Used: ip(40632), Fill: f(31)},
		GPU:     &ai.GPU{Name: "Apple M5 Max GPU", Util: f(80)},
		Live:    &ai.Live{Phase: ai.PhaseIdle},
		Last:    &ai.Request{Source: ai.SourceFront, Model: qwen, Start: at, CacheHit: f(66.7), Prompt: ip(12000), Output: ip(300)},
		Recent:  []ai.Request{{Source: ai.SourceFront, Model: qwen, Start: at}},
		Totals:  &ai.Totals{Requests: i64(12), PromptTokens: i64(140000), OutputTokens: i64(9000)},
		Rates: &ai.Rates{Prefill: ai.Rate{Last: f(812.44), Mean10m: f(790), Mean: f(700), Source: ai.SourceFront, Model: qwen, At: &at},
			Decode: ai.Rate{Last: f(42.3), Mean10m: f(41), Source: ai.SourceFront, Model: qwen, At: &at}, TTFT: f(1.84)},
		History: []ai.Sample{{T: at, Decode: f(42)}},
	}
	switch state {
	case "decode":
		e.State, e.Busy = ai.StateBusy, true
		e.Live = &ai.Live{Phase: ai.PhaseDecode, Decode: f(42.4), Current: &ai.Request{Source: ai.SourceSampled, Model: qwen, Start: at}}
		e.Context = &ai.Context{Window: ip(131072), Used: ip(52000), Fill: f(39.7)}
	case "off":
		e = ai.Engine{Name: "front", Kind: ai.KindSwap, URL: e.URL, State: ai.StateOff, Note: "not answering", Rates: e.Rates, Last: e.Last}
	case "model":
		e.Model = "gemma-4-26B"
		e.Models[0].Loaded, e.Models[1].Loaded = false, true
		e.Context = &ai.Context{Window: ip(65536), Used: ip(100), Fill: f(0.2)}
		e.Rates.Decode.Model = "gemma-4-26B"
	case "unloaded":
		e.State, e.Model, e.Context, e.Totals = ai.StateUnloaded, "", nil, nil
		e.Models[0].Loaded = false
	}
	return e
}

func aiRouter(state string) *ai.Router {
	r := &ai.Router{URL: "http://127.0.0.1:11430", State: ai.StateIdle, Calls: i64(240), Fallbacks: 2, Errors: 1, TTFT: f(1.2),
		Hosts:     []ai.RouterHost{{Key: "mac", Origin: "http://localhost:11434"}, {Key: "rgb", Origin: "http://rgb.example.ts.net:11435", Down: true, Error: "connect ECONNREFUSED"}},
		HostsDown: 1}
	switch state {
	case "decode":
		r.State, r.Live = ai.StateBusy, 1
	case "off":
		r = &ai.Router{URL: r.URL, State: ai.StateOff, Fallbacks: 2, Errors: 1, Note: "not answering"}
	}
	return r
}

func aiSnap(state string, extra ...ai.Engine) *ai.Snapshot {
	return &ai.Snapshot{V: 1, At: time.Date(2026, 11, 30, 15, 0, 1, 0, time.UTC), Engines: append([]ai.Engine{aiFront(state)}, extra...),
		Router: aiRouter(state)}
}

func byID(ss []Sensor) map[string]Sensor {
	m := map[string]Sensor{}
	for _, s := range ss {
		m[s.UniqueID] = s
	}
	return m
}

var haID = regexp.MustCompile(`^ai_[a-z0-9_]+$`)

func TestAISensors(t *testing.T) {
	ss := aiSensors(aiSnap("idle"))
	got := byID(ss)
	if len(got) != len(ss) {
		t.Errorf("an id twice: %d sensors, %d ids", len(ss), len(got))
	}
	want := []string{"ai_front", "ai_front_busy", "ai_front_model", "ai_front_model_size", "ai_front_context", "ai_front_context_used",
		"ai_front_context_fill", "ai_front_prefill_speed", "ai_front_decode_speed", "ai_front_first_token", "ai_front_cache_hit",
		"ai_front_prompt_tokens", "ai_front_output_tokens", "ai_front_requests", "ai_front_detail",
		"ai_router", "ai_router_calls_live", "ai_router_hosts_down", "ai_router_calls", "ai_router_fallbacks", "ai_router_errors", "ai_router_first_token",
		"ai_router_detail"}
	for _, id := range want {
		if _, ok := got[id]; !ok {
			t.Errorf("missing %s", id)
		}
	}
	if len(got) != len(want) {
		t.Errorf("%d sensors, want %d", len(got), len(want))
	}
	for _, s := range ss {
		if !haID.MatchString(s.UniqueID) || s.Name == "" {
			t.Errorf("%+v", s)
		}
		if s.Type != "binary_sensor" && s.Icon == "" {
			t.Errorf("%s has no icon", s.UniqueID)
		}
	}
	type spec struct {
		name, typ, unit, class, stateClass string
		state                              any
	}
	for id, w := range map[string]spec{
		"ai_front":               {"Model front", "sensor", "", "", "", "idle"},
		"ai_front_busy":          {"Model front busy", "binary_sensor", "", "running", "", false},
		"ai_front_model":         {"Model front model", "sensor", "", "", "", qwen},
		"ai_front_model_size":    {"Model front model size", "sensor", "GB", "data_size", "measurement", 22.66},
		"ai_front_context":       {"Model front context", "sensor", "tokens", "", "measurement", 131072},
		"ai_front_context_used":  {"Model front context used", "sensor", "tokens", "", "measurement", 40632},
		"ai_front_context_fill":  {"Model front context fill", "sensor", "%", "", "measurement", 31.0},
		"ai_front_prefill_speed": {"Model front prefill speed", "sensor", "tok/s", "", "measurement", 812.4},
		"ai_front_decode_speed":  {"Model front decode speed", "sensor", "tok/s", "", "measurement", 42.3},
		"ai_front_first_token":   {"Model front first token", "sensor", "s", "duration", "measurement", 1.84},
		"ai_front_cache_hit":     {"Model front cache hit", "sensor", "%", "", "measurement", 66.7},
		"ai_front_prompt_tokens": {"Model front prompt tokens", "sensor", "tokens", "", "total_increasing", int64(140000)},
		"ai_front_output_tokens": {"Model front output tokens", "sensor", "tokens", "", "total_increasing", int64(9000)},
		"ai_front_requests":      {"Model front requests", "sensor", "requests", "", "total_increasing", int64(12)},
		"ai_router":              {"Router", "sensor", "", "", "", "idle"},
		"ai_router_calls_live":   {"Router calls in flight", "sensor", "calls", "", "measurement", 0},
		"ai_router_calls":        {"Router calls", "sensor", "calls", "", "total_increasing", int64(240)},
		"ai_router_fallbacks":    {"Router fallbacks", "sensor", "calls", "", "total_increasing", int64(2)},
		"ai_router_errors":       {"Router errors", "sensor", "calls", "", "total_increasing", int64(1)},
		"ai_router_hosts_down":   {"Router hosts down", "sensor", "", "", "measurement", 1},
		"ai_router_first_token":  {"Router first token", "sensor", "s", "duration", "measurement", 1.2},
		"ai_front_detail":        {"AI Model front detail", "sensor", "requests", "", "", 1},
		"ai_router_detail":       {"AI router detail", "sensor", "calls", "", "", 0},
	} {
		s := got[id]
		if (spec{s.Name, s.Type, s.Unit, s.DeviceClass, s.StateClass, s.State}) != w {
			t.Errorf("%s:\n got %+v\nwant %+v", id, spec{s.Name, s.Type, s.Unit, s.DeviceClass, s.StateClass, s.State}, w)
		}
	}
	st := got["ai_front"].Attributes
	if st["kind"] != "swap" || st["backend"] != "llama" || st["version"] != "b9982" || st["url"] != "127.0.0.1:18441" ||
		st["default_model"] != "gemma-4-26B" || st["paused"] != false {
		t.Errorf("status attributes: %v", st)
	}
	if ms := st["models"].([]map[string]any); len(ms) != 2 || ms[0]["size_gb"] != 22.66 || ms[0]["loaded"] != true {
		t.Errorf("models: %v", ms)
	}
	if a := got["ai_front_model"].Attributes; !reflect.DeepEqual(a, map[string]any{"quant": "Q4_K_M", "file": qwen + ".gguf", "context_train": 262144}) {
		t.Errorf("model attributes: %v", a)
	}
	if a := got["ai_front_decode_speed"].Attributes; a["mean_10m"] != 41.0 || a["source"] != "front" || a["model"] != qwen || a["at"] != "2026-11-30T15:00:00Z" {
		t.Errorf("speed attributes: %v", a)
	}
	if a := got["ai_router"].Attributes; !reflect.DeepEqual(a["down"], []string{"rgb"}) || a["error"] != "rgb: connect ECONNREFUSED" {
		t.Errorf("router attributes: %v", a)
	}
	// No lists of requests and no GPU figures in Home Assistant.
	all, _ := json.Marshal(ss)
	for _, bad := range []string{"Apple M5", "recent", "history", "\"live\"", "\"last\"", "gpu"} {
		if strings.Contains(strings.ToLower(string(all)), strings.ToLower(bad)) {
			t.Errorf("sensors carry %s", bad)
		}
	}
}

// Each kind gets only the sensors it can fill: Ollama says nothing live
// unless the router carries its calls; Hermes's llama.cpp with nothing
// loaded has a status and whether it's busy.
func TestAISensorsByKind(t *testing.T) {
	size := int64(5225388164)
	exp := time.Date(2026, 11, 30, 16, 0, 0, 0, time.UTC)
	ollama := ai.Engine{Name: "ollama", Kind: ai.KindOllama, URL: "http://127.0.0.1:11434", State: ai.StateIdle, Model: "qwen3:8b",
		Models:  []ai.Model{{ID: "qwen3:8b", Loaded: true, SizeBytes: &size, Context: ip(16384), Family: "qwen3", Params: "8.2B", Quant: "Q4_K_M", ExpiresAt: &exp}},
		Context: &ai.Context{Window: ip(16384)}}
	hermes := ai.Engine{Name: "hermes", Kind: ai.KindLlamaRouter, URL: "http://127.0.0.1:52846", State: ai.StateUnloaded,
		Models: []ai.Model{{ID: qwen, File: qwen + ".gguf"}}}
	gemma := ai.Engine{Name: "gemma", Kind: ai.KindLlama, URL: "http://127.0.0.1:8080", State: ai.StateIdle}
	ids := func(ss []Sensor) []string {
		var out []string
		for _, s := range ss {
			out = append(out, s.UniqueID)
		}
		return out
	}
	got := byID(aiSensors(&ai.Snapshot{Engines: []ai.Engine{ollama, hermes, gemma}}))
	// Every sensor its kind can fill, unknown until it has a value: a
	// llama-server keeps no count of requests, and Ollama says nothing live.
	llama := func(id string) []string {
		var out []string
		for _, s := range []string{"", "_detail", "_busy", "_model", "_model_size", "_context", "_context_used", "_context_fill", "_prefill_speed",
			"_decode_speed", "_first_token", "_cache_hit", "_prompt_tokens", "_output_tokens"} {
			out = append(out, id+s)
		}
		return out
	}
	want := append(append([]string{"ai_ollama", "ai_ollama_detail", "ai_ollama_model", "ai_ollama_model_size", "ai_ollama_context"}, llama("ai_hermes")...), llama("ai_gemma")...)
	if len(got) != len(want) {
		t.Errorf("got %v, want %v", ids(aiSensors(&ai.Snapshot{Engines: []ai.Engine{ollama, hermes, gemma}})), want)
	}
	for _, id := range want {
		if _, ok := got[id]; !ok {
			t.Errorf("missing %s", id)
		}
	}
	for _, id := range []string{"ai_hermes_model", "ai_hermes_context", "ai_hermes_decode_speed", "ai_gemma_prompt_tokens", "ai_gemma_cache_hit"} {
		if got[id].State != nil {
			t.Errorf("%s = %v, want unknown", id, got[id].State)
		}
	}
	if got["ai_hermes_busy"].State != false || got["ai_gemma"].State != "idle" {
		t.Errorf("states: %v %v", got["ai_hermes_busy"].State, got["ai_gemma"].State)
	}
	if a := got["ai_ollama_model"].Attributes; a["params"] != "8.2B" || a["family"] != "qwen3" || a["expires_at"] != "2026-11-30T16:00:00Z" {
		t.Errorf("ollama model attributes: %v", a)
	}
	if got["ai_ollama"].Name != "Ollama" || got["ai_hermes_busy"].Name != "Hermes llama.cpp busy" || got["ai_gemma"].Name != "llama.cpp (gemma)" {
		t.Errorf("names: %q %q %q", got["ai_ollama"].Name, got["ai_hermes_busy"].Name, got["ai_gemma"].Name)
	}
	if _, ok := got["ai_hermes"].Attributes["paused"]; ok {
		t.Error("only a front can be paused")
	}

	// With the router carrying its calls, Ollama is busy or not, and its calls' speeds show.
	ollama.Routed, ollama.Busy = true, true
	ollama.Rates = &ai.Rates{Decode: ai.Rate{Last: f(75), Source: ai.SourceRouter}, TTFT: f(1.8)}
	got = byID(aiSensors(&ai.Snapshot{Engines: []ai.Engine{ollama}}))
	if s, ok := got["ai_ollama_busy"]; !ok || s.State != true {
		t.Errorf("routed busy: %+v", s)
	}
	if s, ok := got["ai_ollama_decode_speed"]; !ok || s.State != 75.0 {
		t.Error("no decode speed from the router's calls")
	}
	if s, ok := got["ai_ollama_prefill_speed"]; !ok || s.State != nil {
		t.Errorf("a prefill speed nobody measured: %+v", s)
	}

	// Off: the status (and what's still known: its last requests); everything else unknown, never busy.
	got = byID(aiSensors(&ai.Snapshot{Engines: []ai.Engine{{Name: "gemma", Kind: ai.KindLlama, State: ai.StateOff, Note: "not answering"}}}))
	if len(got) != 14 || got["ai_gemma"].State != "off" || got["ai_gemma"].Attributes["error"] != "not answering" || got["ai_gemma_detail"].State != 0 {
		t.Errorf("off: %+v", got)
	}
	for id, s := range got {
		if id != "ai_gemma" && id != "ai_gemma_detail" && s.State != nil {
			t.Errorf("off: %s = %v", id, s.State)
		}
	}
	// Every engine has its requests in detail, Ollama and llama-server too.
	for _, e := range []string{"ollama", "hermes", "gemma"} {
		s := got["ai_"+e+"_detail"]
		if e != "gemma" {
			s = byID(aiSensors(&ai.Snapshot{Engines: []ai.Engine{ollama, hermes}}))["ai_"+e+"_detail"]
		}
		if s.AttrTopic != "ai" || !strings.Contains(s.AttrTemplate, "selectattr('name', 'eq', '"+e+"')") || s.Attributes != nil {
			t.Errorf("%s's detail: %+v", e, s)
		}
	}

	// A name that can't be an id, or the router's, gets no sensors; one engine's ids never take another's.
	got = byID(aiSensors(&ai.Snapshot{Engines: []ai.Engine{{Name: "Bad-Name", Kind: ai.KindLlama}, {Name: "router", Kind: ai.KindLlama},
		{Name: "front", Kind: ai.KindSwap, State: ai.StateIdle}, {Name: "front_busy", Kind: ai.KindSwap, State: ai.StateIdle}}}))
	if _, ok := got["ai_bad-name"]; ok || got["ai_front_busy"].Name != "Model front busy" {
		t.Errorf("clash: %+v", got)
	}
	if aiSensors(nil) != nil || len(aiSensors(&ai.Snapshot{})) != 0 {
		t.Error("sensors without engines")
	}
}

// Names and icons never change with the state: MQTT takes them only from
// discovery, which a change would send again.
func TestAISensorsKeepTheirNamesAndIcons(t *testing.T) {
	type look struct{ name, icon, typ, unit, class, stateClass string }
	first := map[string]look{}
	for _, st := range []string{"idle", "decode", "off", "model", "unloaded"} {
		for _, s := range aiSensors(aiSnap(st)) {
			l := look{s.Name, s.Icon, s.Type, s.Unit, s.DeviceClass, s.StateClass}
			if was, ok := first[s.UniqueID]; ok && was != l {
				t.Errorf("%s in %s: %+v, was %+v", s.UniqueID, st, l, was)
			}
			first[s.UniqueID] = l
		}
	}
}

func TestAIMenuLine(t *testing.T) {
	busy := aiFront("decode")
	if got := aiLine(&ai.Snapshot{Engines: []ai.Engine{aiFront("idle"), busy}}); got != "AI: Qwen3.6 decode 42 tok/s · 40% of 131K" {
		t.Errorf("decode: %q", got)
	}
	busy.Live = &ai.Live{Phase: ai.PhasePrefill, Prefill: f(812.4)}
	busy.Context.Fill = f(31)
	if got := aiLine(&ai.Snapshot{Engines: []ai.Engine{busy}}); got != "AI: Qwen3.6 prefill 812 tok/s · 31% of 131K" {
		t.Errorf("prefill: %q", got)
	}
	if got := aiLine(&ai.Snapshot{Engines: []ai.Engine{aiFront("unloaded"), aiFront("idle")}}); got != "AI: Qwen3.6" {
		t.Errorf("idle with a model loaded: %q", got)
	}
	if got := aiLine(&ai.Snapshot{Engines: []ai.Engine{aiFront("unloaded"), aiFront("off")}}); got != "AI: idle" {
		t.Errorf("nothing loaded: %q", got)
	}
	// Ollama loading for a routed call has no model yet: the call names it.
	ollama := ai.Engine{Name: "ollama", Kind: ai.KindOllama, State: ai.StateBusy, Live: &ai.Live{Phase: ai.PhasePrefill,
		Current: &ai.Request{Source: ai.SourceRouter, Model: "qwen3:8b"}}}
	if got := aiLine(&ai.Snapshot{Engines: []ai.Engine{ollama}}); got != "AI: qwen3 prefill" {
		t.Errorf("routed: %q", got)
	}
	if aiLine(nil) != "" || aiLine(&ai.Snapshot{Router: aiRouter("idle")}) != "" {
		t.Error("a line without engines")
	}
	for id, want := range map[string]string{qwen: "Qwen3.6", "qwen3.6:35b-mac": "qwen3.6", "inkling-2-mini:26b": "inkling-2-mini",
		"gemma-4-26B-it-Q4_K_M": "gemma-4", "qwen3:8b": "qwen3", "x": "x"} {
		if got := shortModel(id); got != want {
			t.Errorf("shortModel(%q) = %q, want %q", id, got, want)
		}
	}
	m := buildMenu("spellbook", Reading{CPU: 3, AI: &ai.Snapshot{Engines: []ai.Engine{aiFront("decode")}}}, activity{}, time.Time{}, nil, "C")
	if m.AI != "AI: Qwen3.6 decode 42 tok/s · 40% of 131K" {
		t.Errorf("menu: %+v", m)
	}
	if m = buildMenu("spellbook", Reading{CPU: 3}, activity{}, time.Time{}, nil, "C"); m.AI != "" {
		t.Errorf("no model servers: %q", m.AI)
	}
}

func TestLiveMessage(t *testing.T) {
	s := aiSnap("idle", ai.Engine{Name: "ollama", Kind: ai.KindOllama, State: ai.StateIdle})
	u := ai.LiveUpdate{Engine: "ollama", At: s.At, Live: ai.Live{Phase: ai.PhaseDecode, Note: "from the router"}}
	m, busy := liveMessage(s, &u)
	if !busy || !m.Busy || len(m.Engines) != 2 || m.Engines[1].Phase != ai.PhaseDecode || m.Engines[0].Phase != ai.PhaseIdle {
		t.Errorf("%+v", m)
	}
	out, _ := json.Marshal(m)
	if !strings.Contains(string(out), `"name":"ollama","phase":"decode","note":"from the router"`) {
		t.Errorf("%s", out)
	}
	u.Live = ai.Live{Phase: ai.PhaseIdle}
	if _, busy := liveMessage(s, &u); busy {
		t.Error("idle read as busy")
	}
	u.Ended = &ai.Request{Source: ai.SourceRouter, Model: "qwen3:8b", Output: ip(300)}
	m, _ = liveMessage(s, &u)
	if out, _ := json.Marshal(m); !strings.Contains(string(out), `"name":"ollama","phase":"idle","ended":{"source":"router","model":"qwen3:8b"`) ||
		strings.Count(string(out), `"ended"`) != 1 {
		t.Errorf("the request that ended: %s", out)
	}
}

func aiSessions(state string) *ai.Sessions {
	at := time.Date(2026, 11, 30, 15, 0, 1, 0, time.UTC)
	s := &ai.Sessions{V: 1, At: at, Harnesses: []ai.Harness{
		{Name: ai.HarnessHermes, Active: 2, Subagents: 1, Recent: 23, Session: "h1", Model: qwen,
			Context: &ai.Context{Window: ip(65536), Used: ip(38315), Fill: f(58.46)}},
		{Name: ai.HarnessOpenCode, Recent: 3},
		{Name: ai.HarnessClaudeLocal, Active: 1, Recent: 1, Session: "c1", Model: "bonsai-2.5-27b", Context: &ai.Context{Used: ip(28707)}},
	}, Sessions: []ai.Session{{Harness: ai.HarnessHermes, ID: "h1-sub", Subagent: true, Updated: at, Active: true, Status: ai.StatusWaiting},
		{Harness: ai.HarnessHermes, ID: "h1", Title: "Plan the release", Updated: at, Active: true, Status: ai.StatusGenerating},
		{Harness: ai.HarnessClaudeLocal, ID: "c0", Updated: at.Add(-time.Hour), Status: ai.StatusIdle}}}
	switch state {
	case "idle":
		s.Harnesses[0] = ai.Harness{Name: ai.HarnessHermes, Recent: 23}
	case "error":
		s.Harnesses[1].Error = "opencode.db: database is locked"
	}
	return s
}

// Each harness whose store is here gets its sessions sensor, its latest
// active session's context while it has one, and what its latest session
// (subagents apart) is doing; one whose store can't be read is unknown,
// with why.
func TestHarnessSensors(t *testing.T) {
	ss := harnessSensors(aiSessions("busy"))
	got := byID(ss)
	want := []string{"ai_harness_hermes_sessions", "ai_harness_hermes_context_used", "ai_harness_hermes_context_fill", "ai_harness_hermes_status",
		"ai_harness_hermes_detail",
		"ai_harness_opencode_sessions", "ai_harness_opencode_context_used", "ai_harness_opencode_context_fill", "ai_harness_opencode_status",
		"ai_harness_opencode_detail",
		"ai_harness_claude_local_sessions", "ai_harness_claude_local_context_used", "ai_harness_claude_local_context_fill", "ai_harness_claude_local_status",
		"ai_harness_claude_local_detail"}
	if len(got) != len(want) || len(ss) != len(want) {
		t.Errorf("%d sensors: %+v", len(ss), got)
	}
	for _, id := range want {
		if _, ok := got[id]; !ok {
			t.Errorf("missing %s", id)
		}
	}
	type spec struct {
		name, unit, stateClass, icon string
		state                        any
	}
	for id, w := range map[string]spec{
		"ai_harness_hermes_sessions":           {"Hermes sessions", "sessions", "measurement", "mdi:forum", 2},
		"ai_harness_hermes_context_used":       {"Hermes context used", "tokens", "measurement", "mdi:text-box", 38315},
		"ai_harness_hermes_context_fill":       {"Hermes context fill", "%", "measurement", "mdi:gauge", 58.5},
		"ai_harness_opencode_sessions":         {"OpenCode sessions", "sessions", "measurement", "mdi:forum", 0},
		"ai_harness_claude_local_sessions":     {"claude-local sessions", "sessions", "measurement", "mdi:forum", 1},
		"ai_harness_claude_local_context_used": {"claude-local context used", "tokens", "measurement", "mdi:text-box", 28707},
		"ai_harness_opencode_context_used":     {"OpenCode context used", "tokens", "measurement", "mdi:text-box", nil},
		"ai_harness_claude_local_context_fill": {"claude-local context fill", "%", "measurement", "mdi:gauge", nil},
		"ai_harness_hermes_status":             {"Hermes status", "", "", "mdi:forum-outline", "generating"},
		"ai_harness_opencode_status":           {"OpenCode status", "", "", "mdi:forum-outline", nil},
		"ai_harness_claude_local_status":       {"claude-local status", "", "", "mdi:forum-outline", "idle"},
		"ai_harness_hermes_detail":             {"AI Hermes sessions detail", "sessions", "", "mdi:format-list-bulleted", 2},
		"ai_harness_claude_local_detail":       {"AI claude-local sessions detail", "sessions", "", "mdi:format-list-bulleted", 1},
	} {
		s := got[id]
		if (spec{s.Name, s.Unit, s.StateClass, s.Icon, s.State}) != w || s.Type != "sensor" || !haID.MatchString(id) {
			t.Errorf("%s: %+v", id, s)
		}
	}
	if a := got["ai_harness_hermes_sessions"].Attributes; !reflect.DeepEqual(a, map[string]any{"sessions_24h": 23, "subagents_active": 1, "model": qwen}) {
		t.Errorf("attributes: %v", a)
	}
	if a := got["ai_harness_hermes_context_used"].Attributes; a["window"] != 65536 {
		t.Errorf("context attributes: %v", a)
	}
	if _, ok := got["ai_harness_claude_local_context_used"].Attributes["window"]; ok {
		t.Error("a window nobody set")
	}
	// The status is an enum with no attributes; the detail has the sessions.
	for _, h := range []string{"hermes", "opencode", "claude_local"} {
		st, d := got["ai_harness_"+h+"_status"], got["ai_harness_"+h+"_detail"]
		if !reflect.DeepEqual(st.Options, []string{"generating", "waiting", "tools", "idle", "stale"}) || st.Attributes != nil || st.AttrTopic != "" ||
			d.AttrTopic != "ai/sessions" || !strings.Contains(d.AttrTemplate, "selectattr('harness', 'eq', '"+h+"')") || d.Attributes != nil {
			t.Errorf("%s: status %+v, detail %+v", h, st, d)
		}
		if s, ok := st.State.(string); ok && !slices.Contains(st.Options, s) {
			t.Errorf("%s: status %q isn't an option", h, s)
		}
	}

	got = byID(harnessSensors(aiSessions("error")))
	if s := got["ai_harness_opencode_sessions"]; s.State != nil || s.Attributes["error"] != "opencode.db: database is locked" ||
		got["ai_harness_opencode_status"].State != nil || got["ai_harness_opencode_detail"].State != nil {
		t.Errorf("unreadable: %+v", s)
	}
	got = byID(harnessSensors(aiSessions("idle")))
	if s, ok := got["ai_harness_hermes_context_used"]; !ok || s.State != nil || got["ai_harness_hermes_sessions"].State != 0 {
		t.Errorf("idle: %+v", got)
	}
	if harnessSensors(nil) != nil || len(harnessSensors(&ai.Sessions{Harnesses: []ai.Harness{{Name: "other"}}})) != 0 {
		t.Error("sensors without harnesses")
	}

	// In the reading, after the engines', and with the same look whatever the state.
	r := Reading{CPU: 1, AI: aiSnap("idle"), AISessions: aiSessions("busy")}
	all := buildSensors(r, nil, withDefaults(Config{}))
	if last := all[len(all)-1]; last.UniqueID != "ai_harness_claude_local_detail" {
		t.Errorf("last sensor: %s", last.UniqueID)
	}
	type look struct{ name, icon, unit, stateClass, attrTopic, attrTemplate, options string }
	first := map[string]look{}
	for _, st := range []string{"busy", "idle", "error"} {
		for _, s := range harnessSensors(aiSessions(st)) {
			l := look{s.Name, s.Icon, s.Unit, s.StateClass, s.AttrTopic, s.AttrTemplate, strings.Join(s.Options, ",")}
			if was, ok := first[s.UniqueID]; ok && was != l {
				t.Errorf("%s in %s: %+v, was %+v", s.UniqueID, st, l, was)
			}
			first[s.UniqueID] = l
		}
	}
}
