package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math"
	"sort"
	"sync"
	"time"

	"github.com/oliviacpu/familiar/ai"
)

// activity is whether the machine is doing real work: its typical (median) CPU
// or GPU load over the last few readings is above a threshold. The median
// means one short spike doesn't count but most of the window does. Memory
// isn't used: apps keep memory even when the machine is idle.
type activity struct {
	Busy   bool
	CPUAvg float64  // median CPU load over the window
	GPUAvg *float64 // median GPU load, when there's a GPU reading
}

type busyTracker struct{ cpu, gpu []float64 }

func (b *busyTracker) add(cpu float64, gpu *float64, cfg Config) activity {
	b.cpu = lastN(append(b.cpu, cpu), cfg.BusySamples)
	if gpu != nil {
		b.gpu = lastN(append(b.gpu, *gpu), cfg.BusySamples)
	} else if len(b.gpu) > 0 {
		// No GPU reading this time: age out the oldest sample, so a GPU that
		// stops reporting can't hold Activity at Busy with an old median.
		b.gpu = b.gpu[1:]
	}
	a := activity{CPUAvg: round(median(b.cpu), 1)}
	a.Busy = a.CPUAvg >= cfg.BusyCPU
	if len(b.gpu) > 0 {
		g := round(median(b.gpu), 1)
		a.GPUAvg = &g
		a.Busy = a.Busy || g >= cfg.BusyGPU
	}
	return a
}

// buildSensors turns a reading into webhook sensors, leaving out anything this
// machine can't measure.
func buildSensors(r Reading, act *activity, cfg Config) []Sensor {
	pct := func(id, name, icon string, v float64) Sensor {
		return Sensor{UniqueID: id, Type: "sensor", Name: name, Icon: icon, State: round(v, 1), Unit: "%", StateClass: "measurement"}
	}
	temp := func(id, name string, v float64) Sensor {
		return Sensor{UniqueID: id, Type: "sensor", Name: name, State: round(v, 1), Unit: "°C", DeviceClass: "temperature", StateClass: "measurement"}
	}
	rate := func(id, name, icon string, v float64) Sensor {
		return Sensor{UniqueID: id, Type: "sensor", Name: name, Icon: icon, State: v, Unit: "Mbit/s", DeviceClass: "data_rate", StateClass: "measurement"}
	}
	size := func(id, name, icon string, v float64, unit string) Sensor {
		return Sensor{UniqueID: id, Type: "sensor", Name: name, Icon: icon, State: v, Unit: unit, DeviceClass: "data_size", StateClass: "measurement"}
	}
	out := []Sensor{
		pct("cpu", "CPU", "mdi:cpu-64-bit", r.CPU),
		pct("memory", "Memory", "mdi:memory", r.Memory),
		pct("disk", "Disk", "mdi:harddisk", r.Disk),
	}
	if a := driveAttributes(r.Health, r.DiskDrive); a != nil {
		out[2].Attributes = a
	}
	if r.MemoryUsed != nil {
		s := size("memory_used", "Memory used", "mdi:memory", round(*r.MemoryUsed, 2), "GiB")
		if r.MemoryTotal != nil {
			s.Attributes = map[string]any{"total_gib": round(*r.MemoryTotal, 2)}
		}
		out = append(out, s)
	}
	if r.MemoryPressure != nil {
		s := pct("memory_pressure", "Memory pressure", "mdi:gauge", *r.MemoryPressure)
		if r.PressureLevel != "" {
			s.Attributes = map[string]any{"level": r.PressureLevel}
		}
		out = append(out, s)
	}
	if r.SwapUsed != nil {
		out = append(out, size("swap_used", "Swap used", "mdi:swap-horizontal", round(*r.SwapUsed, 2), "GiB"))
	}
	for _, d := range r.Disks {
		s := pct(d.ID, d.Name, "mdi:harddisk", d.Used)
		s.Attributes = map[string]any{"path": d.Path, "size_gb": d.TotalGB, "free_gb": d.FreeGB}
		for k, v := range driveAttributes(r.Health, d.Drive) {
			s.Attributes[k] = v
		}
		out = append(out, s)
	}
	if len(r.Health) > 0 {
		status, problem := healthSummary(r.Health)
		out = append(out, Sensor{UniqueID: "drive_problem", Type: "binary_sensor", Name: "Drive problem", State: problem,
			DeviceClass: "problem", Icon: "mdi:harddisk", Attributes: map[string]any{"status": status, "disks": r.Health}})
	}
	if r.CPUTemp != nil {
		out = append(out, temp("cpu_temperature", "CPU temperature", *r.CPUTemp))
	}
	if r.GPU != nil {
		s := pct("gpu", "GPU", "mdi:expansion-card", *r.GPU)
		if r.GPUProcesses != nil {
			s.Attributes = map[string]any{"processes": r.GPUProcesses}
		}
		out = append(out, s)
	}
	if r.GPUMemory != nil {
		s := size("gpu_memory_used", "GPU memory used", "mdi:expansion-card", round(*r.GPUMemory, 0), "MiB")
		if r.GPUMemTotal != nil {
			s.Attributes = map[string]any{"total_mib": round(*r.GPUMemTotal, 0)}
		}
		out = append(out, s)
	}
	if r.GPUPower != nil {
		out = append(out, Sensor{UniqueID: "gpu_power", Type: "sensor", Name: "GPU power", State: round(*r.GPUPower, 1),
			Unit: "W", DeviceClass: "power", StateClass: "measurement"})
	}
	if r.GPUTemp != nil {
		out = append(out, temp("gpu_temperature", "GPU temperature", *r.GPUTemp))
	}
	if r.NetDown != nil && r.NetUp != nil {
		out = append(out, rate("network_down", "Network down", "mdi:download-network", *r.NetDown),
			rate("network_up", "Network up", "mdi:upload-network", *r.NetUp))
	}
	if !r.Boot.IsZero() {
		out = append(out, Sensor{UniqueID: "last_boot", Type: "sensor", Name: "Last boot", Icon: "mdi:restart",
			State: r.Boot.UTC().Format(time.RFC3339), DeviceClass: "timestamp", EntityCategory: "diagnostic"})
	}
	if r.Battery != nil {
		out = append(out, Sensor{UniqueID: "battery", Type: "sensor", Name: "Battery", State: round(*r.Battery, 0),
			Unit: "%", DeviceClass: "battery", StateClass: "measurement"})
	}
	if r.Charging != nil {
		out = append(out, Sensor{UniqueID: "charging", Type: "binary_sensor", Name: "Charging", State: *r.Charging, DeviceClass: "battery_charging"})
	}
	if act != nil {
		s := Sensor{UniqueID: "activity", Type: "sensor", Name: "Activity", State: "Idle", Icon: "mdi:sleep",
			Attributes: map[string]any{"cpu_typical": act.CPUAvg, "busy_cpu_percent": cfg.BusyCPU}}
		if act.Busy {
			s.State, s.Icon = "Busy", "mdi:run-fast"
		}
		if act.GPUAvg != nil {
			s.Attributes["gpu_typical"] = *act.GPUAvg
			s.Attributes["busy_gpu_percent"] = cfg.BusyGPU
		}
		out = append(out, s)
	}
	out = append(out, aiSensors(r.AI)...)
	return append(out, harnessSensors(r.AISessions)...)
}

// transport carries readings to Home Assistant: the mobile_app webhook
// (mobileApp, ha.go) or an MQTT broker with discovery (mqtt, mqtt.go).
type transport interface {
	// send delivers one reading. A sensor with only its UniqueID and Type and
	// a nil State has gone away, and shows as unknown.
	send(ctx context.Context, sensors []Sensor) error
	// knows is whether Home Assistant has been told about a sensor, so one
	// that goes away can be cleared.
	knows(id string) bool
	// close says goodbye, where there's a connection to end.
	close()
}

type agent struct {
	cfg       Config
	collector *collector
	transport transport
	updates   *updater      // nil when auto-update is off
	ai        *ai.Collector // the model servers, read in the background; nil with ai off
	busy      busyTracker
	types     map[string]string // sensors sent before, so a missing one can be cleared
	refresh   func()            // redraws the menu, where there is one; set before the loop starts

	// The AI topics (MQTT only): when familiar/<id>/ai last went out, at most
	// every aiEvery, with a timer for one held back, and whether one is going
	// out now; and the live topic's last message and whether it said busy.
	aiMu      sync.Mutex
	aiEvery   time.Duration
	aiSentAt  time.Time // when the last one that the broker took started
	aiSending bool
	aiTimer   *time.Timer
	aiErr     string
	aiStopped bool
	liveAt    time.Time
	liveBusy  bool
	liveErr   string
	sessErr   string
	feed      aiFeed // the topics that follow changes (ai_feed.go)

	// The last reading and how sending it went, for the menu. mu guards them:
	// the menu first reads them while the loop is already reporting.
	mu      sync.Mutex
	last    Reading
	lastAct activity
	sentAt  time.Time
	lastErr error
}

// newAgent reports through MQTT when there's a broker set, and otherwise
// through the mobile_app webhook.
func newAgent(cfg Config) *agent {
	a := &agent{cfg: cfg, collector: newCollector(cfg), types: map[string]string{}, aiEvery: 5 * time.Second}
	if cfg.aiOn() {
		ac, err := cfg.aiSetup()
		if err != nil {
			log.Printf("model servers: %v", err) // each part says what's done instead
		}
		ac.OnCalls, ac.OnSessions = a.publishCalls, a.publishSessions
		a.ai = ai.New(ac)
	}
	if cfg.MQTTURL != "" {
		m := newMQTT(cfg)
		m.connect()
		a.transport = m
	} else {
		a.transport = newMobileApp(cfg.URL, cfg.WebhookID)
	}
	if cfg.autoUpdate() {
		a.updates = newUpdater()
	}
	return a
}

// tick takes a reading and sends it. With prime > 0 it first takes a starting
// reading and waits, for when nothing has been read yet (setup). The model
// servers are read in the background (ai.Collector.Run); the tick only
// copies what was last read.
func (a *agent) tick(ctx context.Context, prime time.Duration) (int, error) {
	if prime > 0 {
		a.collector.Read(ctx)
		select {
		case <-time.After(prime):
		case <-ctx.Done():
			return 0, ctx.Err()
		}
	}
	r := a.collector.Read(ctx)
	if a.ai != nil {
		r.AI, r.AISessions = a.ai.Snapshot(), a.ai.Sessions()
	}
	return a.report(ctx, r)
}

// report sends a reading, and keeps it and how sending went for the menu.
func (a *agent) report(ctx context.Context, r Reading) (int, error) {
	act := a.busy.add(r.CPU, r.GPU, a.cfg)
	out := buildSensors(r, &act, a.cfg)
	present := map[string]bool{}
	for _, s := range out {
		present[s.UniqueID] = true
		a.types[s.UniqueID] = s.Type
	}
	// A reading that has gone away (say the GPU tool stopped answering) shows as unknown.
	for id, typ := range a.types {
		if !present[id] && a.transport.knows(id) {
			out = append(out, Sensor{UniqueID: id, Type: typ, State: nil})
		}
	}
	err := a.transport.send(ctx, out)
	a.mu.Lock()
	a.last, a.lastAct, a.lastErr = r, act, err
	if err == nil {
		a.sentAt = time.Now()
	}
	a.mu.Unlock()
	if r.AI != nil && err == nil {
		a.publishAI(ctx)
	}
	if r.AISessions != nil && err == nil {
		a.publishSessions(r.AISessions)
	}
	if err == nil {
		a.resendCalls()
	}
	return len(out), err
}

func (a *agent) menu() menuText {
	unit := tempUnit()
	snap := a.aiSnapshot()
	a.mu.Lock()
	defer a.mu.Unlock()
	r := a.last
	r.AI = snap
	return buildMenu(a.cfg.Name, r, a.lastAct, a.sentAt, a.lastErr, unit)
}

// aiSnapshot is what the model servers are doing now: the collector's
// latest, else the last reading's.
func (a *agent) aiSnapshot() *ai.Snapshot {
	if a.ai != nil {
		if s := a.ai.Snapshot(); s != nil {
			return s
		}
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.last.AI
}

// publishAI sends the model servers' snapshot to familiar/<id>/ai
// (retained, QoS 1), at most every aiEvery after one the broker took: one
// asked for sooner, or while one is going out, goes when that's up. It waits
// for the broker no longer than ctx allows (a reading's tick). Only the MQTT
// transport has topics.
func (a *agent) publishAI(ctx context.Context) {
	t, ok := a.transport.(topics)
	if !ok {
		return
	}
	a.aiMu.Lock()
	if a.aiStopped {
		a.aiMu.Unlock()
		return
	}
	if wait := a.aiEvery - time.Since(a.aiSentAt); a.aiSending || (!a.aiSentAt.IsZero() && wait > 0) {
		if a.aiSending {
			wait = a.aiEvery
		}
		if a.aiTimer == nil {
			a.aiTimer = time.AfterFunc(wait, func() {
				a.aiMu.Lock()
				a.aiTimer = nil
				a.aiMu.Unlock()
				a.publishAI(context.Background())
			})
		}
		a.aiMu.Unlock()
		return
	}
	s := a.aiSnapshot()
	if s == nil {
		a.aiMu.Unlock()
		return
	}
	a.aiSending = true
	a.aiMu.Unlock()
	started := time.Now()
	err := sendJSON(ctx, t, "ai", s, true, 1)
	a.aiMu.Lock()
	defer a.aiMu.Unlock()
	a.aiSending = false
	if err == nil { // one that failed holds nothing back: the next reading tries again
		a.aiSentAt = started
	}
	logOnce(&a.aiErr, "sending the model servers' snapshot", err)
}

// sendJSON publishes v as JSON, or nothing at all when it can't be JSON (a
// NaN somewhere): an empty retained message in its place would wipe the
// topic.
func sendJSON(ctx context.Context, t topics, sub string, v any, retained bool, qos byte) error {
	payload, err := json.Marshal(v)
	if err != nil {
		return fmt.Errorf("it can't be sent as JSON: %w", err)
	}
	return t.publishTopic(ctx, sub, payload, retained, qos)
}

// logOnce logs err unless it's the one last logged under last, and keeps it
// there; nil clears it. a.aiMu must be held.
func logOnce(last *string, what string, err error) {
	if err != nil && err.Error() != *last {
		log.Printf("%s: %v", what, err)
	}
	*last = ""
	if err != nil {
		*last = err.Error()
	}
}

// stopAI drops a snapshot held back for the topic, when reporting stops.
func (a *agent) stopAI() {
	a.feed.stop()
	a.aiMu.Lock()
	defer a.aiMu.Unlock()
	if a.aiTimer != nil {
		a.aiTimer.Stop()
		a.aiTimer = nil
	}
	a.aiStopped = true // and anything asked for after
}

// publishLive hears each sample while an engine is busy (ai.Collector.Run).
// It sends familiar/<id>/ai/live (QoS 0, not retained) at most once a
// second while any engine is busy, once more when none is, and whenever a
// request ends, with that request; and when a request ends, the snapshot,
// which by then has it. It never waits for the broker: it's called from the
// collector's reads.
func (a *agent) publishLive(u ai.LiveUpdate) {
	if u.Ended != nil || u.Answered {
		go a.publishAI(context.Background())
	}
	msg, busy := liveMessage(a.aiSnapshot(), &u)
	a.aiMu.Lock()
	send := u.Ended != nil || (busy && time.Since(a.liveAt) >= 900*time.Millisecond) || (!busy && a.liveBusy)
	if send {
		a.liveAt, a.liveBusy = time.Now(), busy
	}
	a.aiMu.Unlock()
	if !send {
		return
	}
	if t, ok := a.transport.(topics); ok {
		payload, err := json.Marshal(msg)
		if err != nil {
			a.aiMu.Lock()
			logOnce(&a.liveErr, "sending what the model servers are doing", fmt.Errorf("it can't be sent as JSON: %w", err))
			a.aiMu.Unlock()
		} else {
			go func() { _ = t.publishTopic(context.Background(), "ai/live", payload, false, 0) }()
		}
	}
	if a.refresh != nil {
		a.refresh()
	}
}

func median(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	if len(s)%2 == 1 {
		return s[len(s)/2]
	}
	return (s[len(s)/2-1] + s[len(s)/2]) / 2
}

func lastN(xs []float64, n int) []float64 {
	if len(xs) > n {
		return xs[len(xs)-n:]
	}
	return xs
}

func round(v float64, places int) float64 {
	p := math.Pow(10, float64(places))
	return math.Round(v*p) / p
}
