package main

import (
	"context"
	"encoding/json"
	"maps"
	"os"
	"path"
	"path/filepath"
	"reflect"
	"regexp"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/oliviacpu/familiar/ai"
)

// jsonKeys are the JSON names of a struct type's fields.
func jsonKeys(v any) map[string]bool {
	keys := map[string]bool{}
	t := reflect.TypeOf(v)
	for i := 0; i < t.NumField(); i++ {
		name, _, _ := strings.Cut(t.Field(i).Tag.Get("json"), ",")
		if name != "" && name != "-" {
			keys[name] = true
		}
	}
	return keys
}

var (
	getKey   = regexp.MustCompile(`\.get\('([a-z_]+)'`)
	valueKey = regexp.MustCompile(`value_json\.([a-z_]+)`)
)

// recorderGlob is the recorder exclusion the README recommends.
const recorderGlob = "sensor.*_ai_*_detail*"

// fullAIReading has every kind of engine (a front, Ollama with the router
// carrying its calls, Hermes's llama.cpp, a llama-server), the router and
// all four harnesses.
func fullAIReading() Reading {
	r := testReading()
	r.AI = aiSnap("idle",
		ai.Engine{Name: "ollama", Kind: ai.KindOllama, URL: "http://127.0.0.1:11434", State: ai.StateIdle, Routed: true},
		ai.Engine{Name: "hermes", Kind: ai.KindLlamaRouter, URL: "http://127.0.0.1:52846", State: ai.StateUnloaded},
		ai.Engine{Name: "gemma", Kind: ai.KindLlama, URL: "http://127.0.0.1:8080", State: ai.StateIdle})
	r.AISessions = aiSessions("busy")
	r.AISessions.Harnesses = append(r.AISessions.Harnesses, ai.Harness{Name: ai.HarnessCodexLocal})
	return r
}

// The detail behind the AI sensors (each engine's requests, the router's
// calls, each harness's sessions) reaches Home Assistant as attributes read
// from the AI topics, through templates that pick at most 15 calls, 12
// sessions or 12 requests and a few fields, on sensors of their own: AI
// <what> detail, ai_..._detail, with no attributes in the state and no state
// class, and entity IDs that sensor.*_ai_*_detail* matches (with _2 after them too) and nothing else
// does, for the recorder to leave out. A harness's status is an enum with no
// attributes. Discovery only grows: a reading without them keeps every
// component and its attributes topic.
func TestAIAttributeTopics(t *testing.T) {
	b := newFakeBroker(t, "spellbook", fakePassword)
	m := testMQTT(t, b, fakePassword)
	a := &agent{cfg: withDefaults(Config{Name: "spellbook"}), transport: m, types: map[string]string{}, aiEvery: time.Hour}
	defer a.stopAI()
	r := fullAIReading()
	if _, err := a.report(context.Background(), r); err != nil {
		t.Fatal(err)
	}
	cmps := lastJSON(t, b, discoveryTopic)["components"].(map[string]any)
	state := lastJSON(t, b, stateTopic)
	attrs := state["attrs"].(map[string]any)
	comp := func(id string) map[string]any {
		t.Helper()
		c, ok := cmps[id].(map[string]any)
		if !ok {
			t.Fatalf("no component %s", id)
		}
		return c
	}
	want := map[string]struct{ entity, topic, has string }{
		"ai_front_detail":                {"sensor.macbook_ai_model_front_detail", "familiar/spellbook/ai", "selectattr('name', 'eq', 'front')"},
		"ai_ollama_detail":               {"sensor.macbook_ai_ollama_detail", "familiar/spellbook/ai", "selectattr('name', 'eq', 'ollama')"},
		"ai_hermes_detail":               {"sensor.macbook_ai_hermes_llama_cpp_detail", "familiar/spellbook/ai", "selectattr('name', 'eq', 'hermes')"},
		"ai_gemma_detail":                {"sensor.macbook_ai_llama_cpp_gemma_detail", "familiar/spellbook/ai", "selectattr('name', 'eq', 'gemma')"},
		"ai_router_detail":               {"sensor.macbook_ai_router_detail", "familiar/spellbook/ai/calls", "[:15]"},
		"ai_harness_hermes_detail":       {"sensor.macbook_ai_hermes_sessions_detail", "familiar/spellbook/ai/sessions", "selectattr('harness', 'eq', 'hermes')"},
		"ai_harness_opencode_detail":     {"sensor.macbook_ai_opencode_sessions_detail", "familiar/spellbook/ai/sessions", "selectattr('harness', 'eq', 'opencode')"},
		"ai_harness_claude_local_detail": {"sensor.macbook_ai_claude_local_sessions_detail", "familiar/spellbook/ai/sessions", "selectattr('harness', 'eq', 'claude_local')"},
		"ai_harness_codex_local_detail":  {"sensor.macbook_ai_codex_local_sessions_detail", "familiar/spellbook/ai/sessions", "selectattr('harness', 'eq', 'codex_local')"},
	}
	for id, w := range want {
		c := comp(id)
		tmpl, _ := c["json_attributes_template"].(string)
		if c["default_entity_id"] != w.entity || c["json_attributes_topic"] != w.topic || !strings.Contains(tmpl, w.has) || c["state_class"] != nil {
			t.Errorf("%s: %v", id, c)
		}
		if _, ok := attrs[id]; ok {
			t.Errorf("%s has attributes in the state too", id)
		}
	}
	if state["ai_harness_hermes_detail"] != 2.0 || state["ai_router_detail"] != 0.0 || state["ai_front_detail"] != 1.0 {
		t.Errorf("detail states: %v %v %v", state["ai_harness_hermes_detail"], state["ai_router_detail"], state["ai_front_detail"])
	}
	// The recorder can leave out exactly these.
	for id, c := range cmps {
		e, _ := c.(map[string]any)["default_entity_id"].(string)
		topic, _ := c.(map[string]any)["json_attributes_topic"].(string)
		_, detail := want[id]
		for _, e := range []string{e, e + "_2"} {
			matched, err := path.Match(recorderGlob, e)
			if err != nil {
				t.Fatal(err)
			}
			if matched != detail || (strings.HasPrefix(topic, "familiar/spellbook/ai") && !detail) {
				t.Errorf("%s (%s, %s): matched %v, detail %v", id, e, topic, matched, detail)
			}
		}
	}
	// A harness's status: an enum, its attributes nowhere.
	for _, h := range []string{"hermes", "opencode", "claude_local", "codex_local"} {
		id := "ai_harness_" + h + "_status"
		c := comp(id)
		if c["device_class"] != "enum" || !reflect.DeepEqual(c["options"], []any{"generating", "waiting", "tools", "idle", "stale"}) ||
			c["json_attributes_topic"] != nil || c["unit_of_measurement"] != nil || c["state_class"] != nil {
			t.Errorf("%s: %v", id, c)
		}
		if _, ok := attrs[id]; ok {
			t.Errorf("%s has attributes", id)
		}
	}
	if state["ai_harness_hermes_status"] != "generating" || state["ai_harness_claude_local_status"] != "idle" || state["ai_harness_opencode_status"] != nil {
		t.Errorf("status states: %v %v %v", state["ai_harness_hermes_status"], state["ai_harness_claude_local_status"], state["ai_harness_opencode_status"])
	}
	// The counters whose statistics matter, and the sessions sensor, keep their own attributes or none.
	for id, topic := range map[string]any{"ai_front_requests": nil, "ai_router_calls_live": nil, "ai_harness_hermes_sessions": stateTopic} {
		if c := comp(id); c["json_attributes_topic"] != topic {
			t.Errorf("%s: %v", id, c)
		}
	}
	// No sensor has both kinds of attributes, ever.
	for _, s := range buildSensors(r, nil, a.cfg) {
		if s.AttrTopic != "" && s.Attributes != nil {
			t.Errorf("%s has both", s.UniqueID)
		}
	}

	// Without the AI this time: every component stays, with its attributes topic.
	before := map[string]any{}
	maps.Copy(before, cmps)
	if _, err := a.report(context.Background(), testReading()); err != nil {
		t.Fatal(err)
	}
	cmps = lastJSON(t, b, discoveryTopic)["components"].(map[string]any)
	for id, c := range before {
		if !reflect.DeepEqual(cmps[id], c) {
			t.Errorf("%s: %v, was %v", id, cmps[id], c)
		}
	}
}

// Discovery only grows: every component the released Familiar (origin/main,
// testdata/released_discovery.txt) sends for the full AI reading is sent the
// same now, and what's new is the detail sensors and the harnesses' status.
//
// The file was made from origin/main at f32a654: `git archive origin/main`
// into a scratch folder, a test there that reports fullAIReading's reading
// (built there from its own aiSnap, aiSessions and testReading, which are the
// same) through testMQTT with agent.report, as below, and prints each
// component of the discovery it sent as its id, a tab and its JSON, sorted by
// id. Make it again the same way only from a released commit.
func TestDiscoveryOnlyGrows(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "released_discovery.txt"))
	if err != nil {
		t.Fatal(err)
	}
	released := map[string]any{}
	for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
		if strings.HasPrefix(line, "#") {
			continue
		}
		id, c, ok := strings.Cut(line, "\t")
		var v any
		if !ok || json.Unmarshal([]byte(c), &v) != nil {
			t.Fatalf("not a component: %q", line)
		}
		released[id] = v
	}
	if len(released) != 76 {
		t.Fatalf("%d released components", len(released))
	}
	b := newFakeBroker(t, "spellbook", fakePassword)
	m := testMQTT(t, b, fakePassword)
	a := &agent{cfg: withDefaults(Config{Name: "spellbook"}), transport: m, types: map[string]string{}, aiEvery: time.Hour}
	defer a.stopAI()
	if _, err := a.report(context.Background(), fullAIReading()); err != nil {
		t.Fatal(err)
	}
	cmps := lastJSON(t, b, discoveryTopic)["components"].(map[string]any)
	for id, c := range released {
		if !reflect.DeepEqual(cmps[id], c) {
			t.Errorf("%s changed:\n was %v\n now %v", id, c, cmps[id])
		}
	}
	var added []string
	for id := range cmps {
		if _, ok := released[id]; !ok {
			added = append(added, id)
		}
	}
	sort.Strings(added)
	want := []string{"ai_front_detail", "ai_gemma_detail", "ai_harness_claude_local_detail", "ai_harness_claude_local_status",
		"ai_harness_codex_local_detail", "ai_harness_codex_local_status", "ai_harness_hermes_detail", "ai_harness_hermes_status",
		"ai_harness_opencode_detail", "ai_harness_opencode_status", "ai_hermes_detail", "ai_ollama_detail", "ai_router_detail"}
	if !reflect.DeepEqual(added, want) {
		t.Errorf("new components: %v\nwant %v", added, want)
	}
}

// The templates are well formed, give a JSON object, keep to their limits,
// and read only fields the topics have.
func TestAIAttributeTemplates(t *testing.T) {
	sessionKeys, requestKeys := jsonKeys(ai.Session{}), jsonKeys(ai.Request{})
	callKeys := jsonKeys(ai.RouterCall{})
	for k := range jsonKeys(ai.CallUsage{}) {
		callKeys[k] = true
	}
	for _, c := range []struct {
		name, tmpl, out, limit string
		values, fields         map[string]bool
	}{
		{"calls", callsTemplate, "{'calls': ns.calls}", "[:15]", jsonKeys(ai.Calls{}), callKeys},
		{"sessions", harnessTemplate(ai.HarnessHermes), "{'sessions': ns.sessions}", "[:12]", jsonKeys(ai.Sessions{}), sessionKeys},
		{"requests", requestsTemplate("front"), "{'recent': ns.recent}", "[:12]", jsonKeys(ai.Snapshot{}), requestKeys},
	} {
		tm := c.tmpl
		for _, pair := range [][2]string{{"{%", "%}"}, {"{{", "}}"}, {"{%- for ", "{%- endfor -%}"}, {"(", ")"}, {"[", "]"}} {
			if strings.Count(tm, pair[0]) != strings.Count(tm, pair[1]) {
				t.Errorf("%s: %q and %q don't pair up", c.name, pair[0], pair[1])
			}
		}
		if !strings.HasSuffix(tm, "{{ "+c.out+" | tojson }}") || !strings.Contains(tm, c.limit) {
			t.Errorf("%s: doesn't end in an object of its list, or has no limit: %s", c.name, tm)
		}
		for _, k := range valueKey.FindAllStringSubmatch(tm, -1) {
			if !c.values[k[1]] {
				t.Errorf("%s reads value_json.%s, which the topic hasn't", c.name, k[1])
			}
		}
		n := 0
		for _, k := range getKey.FindAllStringSubmatch(tm, -1) {
			if k[1] == "usage" || k[1] == "recent" { // the call's usage, the engine's list
				continue
			}
			n++
			if !c.fields[k[1]] {
				t.Errorf("%s reads %s, which the topic's items haven't", c.name, k[1])
			}
		}
		if n < 10 {
			t.Errorf("%s reads only %d fields", c.name, n)
		}
	}
	if !strings.Contains(callsTemplate, "'live': loop.index <= (live | length)") || !strings.Contains(callsTemplate, "(value_json.recent or [])[:15 - (live | length)]") {
		t.Error("calls aren't marked live")
	}
}

// familiar/<id>/ai/calls goes out retained at QoS 1 when the collector says
// the calls changed: the newest of those given while one was going out, and
// nothing once reporting stops.
func TestAICallsTopic(t *testing.T) {
	const topic = "familiar/spellbook/ai/calls"
	b := newFakeBroker(t, "spellbook", fakePassword)
	m := testMQTT(t, b, fakePassword)
	<-m.settled
	a := &agent{cfg: withDefaults(Config{Name: "spellbook"}), transport: m, types: map[string]string{}}
	at := time.Date(2026, 12, 2, 12, 0, 0, 0, time.UTC)
	calls := func(n int) *ai.Calls {
		c := &ai.Calls{V: 1, At: at.Add(time.Duration(n) * time.Second), Live: []ai.RouterCall{}, Recent: []ai.RouterCall{}}
		for i := range n {
			c.Recent = append(c.Recent, ai.RouterCall{ID: int64(n - i), Start: at, Agent: "claude-cli", API: "anthropic", Host: "mac"})
		}
		return c
	}
	for n := 1; n <= 5; n++ {
		a.publishCalls(calls(n))
	}
	waitFor(t, "the newest calls", func() bool {
		ms := b.messages(topic)
		return len(ms) > 0 && strings.Contains(ms[len(ms)-1].Payload, `"at":"2026-12-02T12:00:05Z"`)
	})
	ms := b.messages(topic)
	for i, msg := range ms {
		var c ai.Calls
		if !msg.Retained || msg.QoS != 1 || json.Unmarshal([]byte(msg.Payload), &c) != nil || c.V != 1 || (i > 0 && !c.At.After(at)) {
			t.Errorf("message %d: %+v", i, msg)
		}
	}
	if len(ms) > 5 {
		t.Errorf("%d messages for 5 changes", len(ms))
	}
	a.stopAI()
	a.publishCalls(calls(6))
	time.Sleep(100 * time.Millisecond)
	if n := len(b.messages(topic)); n != len(ms) {
		t.Errorf("sent after stopping: %d, was %d", n, len(ms))
	}
	if _, ok := transport(newMobileApp("http://127.0.0.1:1", "fake-hook")).(topics); ok {
		t.Error("the webhook has topics")
	}
}

// The router's calls the broker didn't take go again with the next reading
// (the collector says nothing more once the router stops, so its last word,
// nothing in flight, would be lost), and only until it takes them. A send
// still waiting when reporting stops doesn't go.
func TestAICallsResent(t *testing.T) {
	ft := &flakyTopics{fails: 1}
	a := &agent{cfg: withDefaults(Config{Name: "spellbook"}), transport: ft, types: map[string]string{}, aiEvery: time.Hour}
	final := &ai.Calls{V: 1, At: time.Date(2026, 12, 2, 12, 0, 0, 0, time.UTC), Live: []ai.RouterCall{}, Recent: []ai.RouterCall{{ID: 7}}}
	a.publishCalls(final)
	waitFor(t, "the failed send", func() bool {
		ft.mu.Lock()
		defer ft.mu.Unlock()
		return ft.fails == 0
	})
	time.Sleep(20 * time.Millisecond)
	if n := ft.count(); n != 0 {
		t.Fatalf("%d sent through a failing broker", n)
	}
	if _, err := a.report(context.Background(), testReading()); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the calls again", func() bool { return ft.count() == 1 })
	for range 2 {
		if _, err := a.report(context.Background(), testReading()); err != nil {
			t.Fatal(err)
		}
	}
	time.Sleep(50 * time.Millisecond)
	if n := ft.count(); n != 1 {
		t.Errorf("sent %d, want once more and no more", n)
	}

	g := &gatedTopics{open: make(chan struct{})}
	a = &agent{cfg: withDefaults(Config{Name: "spellbook"}), transport: g, types: map[string]string{}}
	a.publishCalls(final)
	waitFor(t, "the first going out", func() bool {
		g.mu.Lock()
		defer g.mu.Unlock()
		return g.waiting == 1
	})
	a.publishCalls(&ai.Calls{V: 1, At: final.At.Add(time.Second)})
	a.stopAI()
	close(g.open)
	time.Sleep(50 * time.Millisecond)
	if n := g.count(); n != 1 {
		t.Errorf("sent %d, want only the one going out when it stopped", n)
	}
}

// gatedTopics is a transport whose broker takes nothing until it's opened,
// and keeps what it took.
type gatedTopics struct {
	flakyTopics
	open     chan struct{}
	payloads []string
	waiting  int
}

func (g *gatedTopics) publishTopic(ctx context.Context, sub string, payload []byte, retained bool, qos byte) error {
	g.mu.Lock()
	g.waiting++
	g.mu.Unlock()
	<-g.open
	g.mu.Lock()
	g.waiting--
	if sub == "ai/sessions" {
		g.payloads = append(g.payloads, string(payload))
	}
	g.mu.Unlock()
	return g.flakyTopics.publishTopic(ctx, sub, payload, retained, qos)
}

// The conversations go out with their turns, one message at a time, the
// newest: the changes and readings that come while one is going out make one
// message after it, never an older one after a newer, and never a send each
// waiting its turn. Nothing goes once reporting stops.
func TestAISessionsOneAtATime(t *testing.T) {
	g := &gatedTopics{open: make(chan struct{})}
	a := &agent{cfg: withDefaults(Config{Name: "spellbook"}), transport: g, types: map[string]string{}}
	at := aiSessions("busy").At
	sessions := func(n int) *ai.Sessions {
		s := aiSessions("busy")
		s.At = at.Add(time.Duration(n) * time.Second)
		s.Turns = []ai.Turn{{Harness: ai.HarnessHermes, Session: "h1", Start: s.At, Done: true, Finish: "stop"}}
		return s
	}
	a.publishSessions(sessions(1))
	waitFor(t, "the first going out", func() bool {
		g.mu.Lock()
		defer g.mu.Unlock()
		return g.waiting == 1
	})
	for n := 2; n <= 50; n++ {
		a.publishSessions(sessions(n))
		if n == 25 {
			a.publishSessions(sessions(3)) // a reading with an older copy
		}
	}
	time.Sleep(50 * time.Millisecond)
	g.mu.Lock()
	waiting := g.waiting
	g.mu.Unlock()
	if waiting != 1 {
		t.Errorf("%d sends waiting for the broker, want the one going out", waiting)
	}
	close(g.open)
	waitFor(t, "the newest", func() bool {
		g.mu.Lock()
		defer g.mu.Unlock()
		return len(g.payloads) > 0 && strings.Contains(g.payloads[len(g.payloads)-1], `"at":"2026-11-30T15:00:51Z"`)
	})
	time.Sleep(50 * time.Millisecond)
	g.mu.Lock()
	payloads, sent := append([]string{}, g.payloads...), append([]string{}, g.sent...)
	g.mu.Unlock()
	if len(payloads) != 2 || strings.Join(sent, " ") != "ai/sessions ai/turns ai/sessions ai/turns" {
		t.Errorf("sent %v for 51 copies, want the first and the newest", sent)
	}
	var last ai.Sessions
	if json.Unmarshal([]byte(payloads[len(payloads)-1]), &last) != nil || len(last.Sessions) != 3 {
		t.Errorf("the newest: %s", payloads[len(payloads)-1])
	}
	ids := []string{}
	for _, x := range last.Sessions {
		ids = append(ids, x.ID)
	}
	sort.Strings(ids)
	if strings.Join(ids, ",") != "c0,h1,h1-sub" {
		t.Errorf("sessions: %v", ids)
	}
	a.stopAI()
	a.publishSessions(sessions(60))
	time.Sleep(50 * time.Millisecond)
	if g.count() != len(sent) {
		t.Errorf("sent after stopping: %d", g.count())
	}
}

// callsTopics keeps what went to ai/calls.
type callsTopics struct {
	flakyTopics
	calls []string
}

func (c *callsTopics) publishTopic(ctx context.Context, sub string, payload []byte, retained bool, qos byte) error {
	c.mu.Lock()
	if sub == "ai/calls" {
		c.calls = append(c.calls, string(payload))
	}
	c.mu.Unlock()
	return c.flakyTopics.publishTopic(ctx, sub, payload, retained, qos)
}

// A send queued while older calls were newest sends the newest when it runs,
// once: a resend queued just before the collector's next calls can't put the
// older ones back on the retained topic.
func TestAICallsQueuedSendIsNewest(t *testing.T) {
	ct := &callsTopics{}
	a := &agent{cfg: withDefaults(Config{Name: "spellbook"}), transport: ct, types: map[string]string{}}
	older := &ai.Calls{V: 1, Live: []ai.RouterCall{{ID: 1}}}
	newer := &ai.Calls{V: 1, Live: []ai.RouterCall{}, Recent: []ai.RouterCall{{ID: 1}}}
	set := func(c *ai.Calls) {
		a.feed.mu.Lock()
		a.feed.callsNewest, a.feed.callsUnsent = c, true
		a.feed.mu.Unlock()
	}
	set(older)
	send := a.sendCalls(ct) // queued while the older calls were newest
	set(newer)              // the collector's next calls arrive before it runs
	send()
	send() // the broker took them: nothing more
	ct.mu.Lock()
	defer ct.mu.Unlock()
	if len(ct.calls) != 1 || !strings.Contains(ct.calls[0], `"live":[]`) {
		t.Errorf("sent %q, want the newer calls once", ct.calls)
	}
}
