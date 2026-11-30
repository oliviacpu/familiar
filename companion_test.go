package main

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"
)

// The companion's menu, from the state message the reporter really sends
// through the fake broker, matches the reporter's own menu for that reading.
func TestCompanionReadsWhatTheReporterSends(t *testing.T) {
	b := newFakeBroker(t, "spellbook", fakePassword)
	m := testMQTT(t, b, fakePassword)
	cfg := withDefaults(Config{Name: "spellbook"})
	a := &agent{cfg: cfg, transport: m, types: map[string]string{}}
	charging := false
	r := testReading()
	r.GPU, r.GPUTemp, r.NetDown, r.NetUp = f(10), f(45), f(2.5), f(0.4)
	r.Battery, r.Charging = f(80), &charging
	if _, err := a.report(context.Background(), r); err != nil {
		t.Fatal(err)
	}
	ms := b.messages(stateTopic)
	if len(ms) == 0 {
		t.Fatal("no state message")
	}
	got, act, drives, err := parseState([]byte(ms[len(ms)-1].Payload))
	if err != nil {
		t.Fatal(err)
	}
	at := time.Date(2026, 11, 29, 11, 20, 0, 0, time.Local)
	for _, unit := range []string{"C", "F"} {
		want := buildMenu("spellbook", r, activity{}, at, nil, unit)
		have := buildMenu("spellbook", got, act, at, nil, unit)
		if have != want {
			t.Errorf("unit %s:\n have %+v\n want %+v", unit, have, want)
		}
	}
	if drives != "" {
		t.Errorf("healthy drives read as a problem: %q", drives)
	}
}

func TestCompanionParsesProblemsAndGaps(t *testing.T) {
	payload := `{"cpu": 3, "memory": 41.2, "disk": 55, "disk_e": 12, "disk_x": null, "gpu": null,
		"activity": "Busy", "drive_problem": "ON", "charging": "ON",
		"attrs": {"disk_e": {"path": "E:\\"}, "drive_problem": {"status": "Disk 2: 1 pending sector"}}}`
	r, act, drives, err := parseState([]byte(payload))
	if err != nil {
		t.Fatal(err)
	}
	if !act.Busy || drives != "Disk 2: 1 pending sector" || r.GPU != nil || r.Charging == nil || !*r.Charging {
		t.Errorf("busy %v, drives %q, gpu %v, charging %v", act.Busy, drives, r.GPU, r.Charging)
	}
	if len(r.Disks) != 1 || r.Disks[0].Label != "E:" || r.Disks[0].Used != 12 {
		t.Errorf("disks: %+v (a drive that went away should be left out)", r.Disks)
	}
	if _, _, _, err := parseState([]byte("not json")); err == nil {
		t.Error("garbage parsed")
	}
}

func TestCompanionSaysWhenTheReporterStops(t *testing.T) {
	now := time.Date(2026, 11, 29, 12, 0, 0, 0, time.Local)
	c := &companion{name: "rgb", password: "hunter2", stale: 90 * time.Second}
	if m := c.menu(now, "C"); m.Title != "rgb – waiting for a reading" || m.Problem != "" {
		t.Errorf("before any reading: %+v", m)
	}
	c.setErr(errors.New("dial: bad credentials hunter2"))
	if m := c.menu(now, "C"); m.Problem == "" || contains(m.Problem, "hunter2") {
		t.Errorf("broker error shown as %q", m.Problem)
	}
	c.setErr(nil)
	c.onState([]byte(`{"cpu": 5, "memory": 30, "disk": 40, "activity": "Idle"}`), now.Add(-30*time.Second))
	c.onAvailability("online")
	if m := c.menu(now, "C"); m.Problem != "" || m.CPU != "CPU 5%" {
		t.Errorf("fresh reading: %+v", m)
	}
	if m := c.menu(now.Add(2*time.Minute), "C"); m.Problem != "No reading since "+now.Add(-30*time.Second).Format("3:04 PM") {
		t.Errorf("stale reading: %q", m.Problem)
	}
	c.onAvailability("offline")
	if m := c.menu(now, "C"); m.Problem != "Not reporting: familiar is offline" {
		t.Errorf("offline: %q", m.Problem)
	}
}

func TestDriveLabel(t *testing.T) {
	for _, tc := range []struct{ path, id, want string }{
		{`D:\`, "disk_d", "D:"}, {"d:", "disk_d", "D:"}, {"/Volumes/Archive", "disk_archive", "Archive"},
		{"/srv/storage", "disk_srv_storage", "storage"}, {"", "disk_x", "x"},
	} {
		if got := driveLabel(tc.path, tc.id); got != tc.want {
			t.Errorf("driveLabel(%q, %q) = %q, want %q", tc.path, tc.id, got, tc.want)
		}
	}
}

func contains(s, sub string) bool {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}

// The companion's AI line, from the snapshot the reporter publishes, is the
// reporter's own; ai_ sensors in the state never read as drives.
func TestCompanionAILine(t *testing.T) {
	b := newFakeBroker(t, "spellbook", fakePassword)
	m := testMQTT(t, b, fakePassword)
	a := &agent{cfg: withDefaults(Config{Name: "spellbook"}), transport: m, types: map[string]string{}, aiEvery: time.Second}
	r := testReading()
	r.AI = aiSnap("decode")
	r.AI.At = time.Now()
	if _, err := a.report(context.Background(), r); err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	c := &companion{name: "spellbook", stale: 90 * time.Second}
	snaps := b.messages("familiar/spellbook/ai")
	state := b.messages(stateTopic)
	if len(snaps) != 1 || len(state) != 1 {
		t.Fatalf("%d snapshots, %d states", len(snaps), len(state))
	}
	c.onState([]byte(state[0].Payload), now)
	c.onAI([]byte(snaps[0].Payload), now)
	got := c.menu(now, "C")
	if want := a.menu().AI; got.AI != want || got.AI != "AI: Qwen3.6 decode 42 tok/s · 40% of 131K" {
		t.Errorf("companion %q, reporter %q", got.AI, want)
	}
	if len(c.r.Disks) != 1 || c.r.Disks[0].ID != "disk_d" {
		t.Errorf("disks from a state with ai_ sensors: %+v", c.r.Disks)
	}
	if m := c.menu(now.Add(2*time.Minute), "C"); m.AI != "" {
		t.Errorf("an old snapshot still shown: %q", m.AI)
	}
	c.onAI([]byte("not json"), now)
	if m := c.menu(now, "C"); m.AI != got.AI {
		t.Errorf("a bad snapshot replaced the good one: %q", m.AI)
	}
}

// A snapshot is as old as it says, not as old as its arrival: the retained
// one the broker hands over on subscribing can be hours old.
func TestCompanionLeavesOutAnOldSnapshot(t *testing.T) {
	now := time.Now()
	c := &companion{name: "spellbook", stale: 90 * time.Second}
	c.onState([]byte(`{"cpu": 5, "memory": 30, "disk": 40, "activity": "Idle"}`), now)
	old := aiSnap("decode")
	old.At = now.Add(-10 * time.Minute)
	payload, _ := json.Marshal(old)
	c.onAI(payload, now)
	if m := c.menu(now, "C"); m.AI != "" {
		t.Errorf("a 10-minute-old snapshot shown: %q", m.AI)
	}
	fresh := aiSnap("decode")
	fresh.At = now.Add(-time.Second)
	payload, _ = json.Marshal(fresh)
	c.onAI(payload, now)
	if m := c.menu(now, "C"); m.AI == "" {
		t.Error("a fresh snapshot left out")
	}
}
