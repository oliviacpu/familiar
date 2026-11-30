//go:build darwin || windows || linux

package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"log"
	"os"
	"os/signal"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"

	"fyne.io/systray"
	paho "github.com/eclipse/paho.mqtt.golang"

	"github.com/oliviacpu/familiar/ai"
)

// The tray companion: "familiar tray" shows the usual menu for a copy of
// familiar that runs where there is no tray, such as a Windows boot task in
// session 0, before anyone signs in. It reads what that copy publishes over
// MQTT (the retained state, availability and model servers' snapshot) and
// sends nothing, so the two never collide: its own client ID, its own log,
// no updates, no reporting.

// companion holds the latest reading the reporter published.
type companion struct {
	name, password string
	stale          time.Duration // no reading for this long reads as "not reporting"
	dashboard      string        // where the AI line goes

	mu       sync.Mutex
	r        Reading
	act      activity
	drives   string // Drive problem's status, when it's on
	received time.Time
	ai       *ai.Snapshot // the model servers, from familiar/<id>/ai
	aiAt     time.Time    // when the snapshot says it was taken
	online   string       // the reporter's availability: "online", "offline" or "" (not heard yet)
	connErr  error
}

func cmdTray() error {
	cfg, err := loadConfig()
	if err != nil {
		return err
	}
	cfg = withDefaults(cfg)
	if cfg.MQTTURL == "" {
		return errors.New("the tray companion reads what familiar sends over MQTT; set familiar up with --mqtt-url first")
	}
	if !trayHost() {
		return errors.New("there's no menu bar or tray here to show it in")
	}
	setupCompanionLogging()
	log.Printf("familiar %s tray companion, reading %s from %s", version, cfg.DeviceID, cfg.MQTTURL)

	c := &companion{name: cfg.Name, password: string(cfg.MQTTPassword), stale: 3 * cfg.interval(), dashboard: cfg.aiDashboard()}
	if c.name == "" {
		c.name = cfg.DeviceID
	}
	client := paho.NewClient(c.options(cfg))
	tok := client.Connect() // retries in the background until the broker answers
	go func() {
		if tok.Wait(); tok.Error() != nil {
			c.setErr(tok.Error())
		}
	}()
	defer client.Disconnect(250)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	return c.run(ctx)
}

func (c *companion) options(cfg Config) *paho.ClientOptions {
	suffix := make([]byte, 4)
	_, _ = rand.Read(suffix)
	state := "familiar/" + cfg.DeviceID + "/state"
	avail := "familiar/" + cfg.DeviceID + "/availability"
	aiTopic := "familiar/" + cfg.DeviceID + "/ai"
	return paho.NewClientOptions().
		AddBroker(cfg.MQTTURL).
		SetClientID("familiar-" + cfg.DeviceID + "-tray-" + hex.EncodeToString(suffix)).
		SetUsername(cfg.MQTTUser).
		SetPassword(string(cfg.MQTTPassword)).
		SetProtocolVersion(4).
		SetKeepAlive(30 * time.Second).
		SetConnectTimeout(10 * time.Second).
		SetConnectRetry(true).
		SetConnectRetryInterval(15 * time.Second).
		SetAutoReconnect(true).
		SetMaxReconnectInterval(time.Minute).
		SetCleanSession(true).
		SetOnConnectHandler(func(cl paho.Client) {
			c.setErr(nil)
			log.Printf("connected; following %s", state)
			subs := map[string]paho.MessageHandler{
				state:   func(_ paho.Client, m paho.Message) { c.onState(m.Payload(), time.Now()) },
				avail:   func(_ paho.Client, m paho.Message) { c.onAvailability(string(m.Payload())) },
				aiTopic: func(_ paho.Client, m paho.Message) { c.onAI(m.Payload(), time.Now()) },
			}
			for topic, handle := range subs {
				tok := cl.Subscribe(topic, 1, handle)
				go func(topic string) {
					if !tok.WaitTimeout(15*time.Second) || tok.Error() != nil {
						c.setErr(errors.New("no answer subscribing to " + topic))
						return
					}
					if st, ok := tok.(*paho.SubscribeToken); ok && st.Result()[topic] == 0x80 {
						c.setErr(errors.New("the broker refused " + topic))
					}
				}(topic)
			}
		}).
		SetConnectionLostHandler(func(_ paho.Client, err error) { c.setErr(err) })
}

func (c *companion) setErr(err error) {
	if err != nil {
		log.Printf("broker: %s", c.scrub(err.Error()))
	}
	c.mu.Lock()
	c.connErr = err
	c.mu.Unlock()
}

func (c *companion) scrub(s string) string {
	if c.password != "" {
		s = strings.ReplaceAll(s, c.password, "…")
	}
	return s
}

func (c *companion) onState(payload []byte, at time.Time) {
	r, act, drives, err := parseState(payload)
	if err != nil {
		log.Printf("unreadable state message: %v", err)
		return
	}
	c.mu.Lock()
	first := c.received.IsZero()
	c.r, c.act, c.drives, c.received = r, act, drives, at
	c.mu.Unlock()
	if first {
		log.Printf("first reading: CPU %.0f%%, memory %.0f%%", r.CPU, r.Memory)
	}
}

// onAI takes the model servers' snapshot the reporter publishes. It's as old
// as it says (its at), not as old as its arrival: the broker hands over the
// retained one on subscribing, however old it is.
func (c *companion) onAI(payload []byte, received time.Time) {
	var s ai.Snapshot
	if err := json.Unmarshal(payload, &s); err != nil {
		log.Printf("unreadable model servers' snapshot: %v", err)
		return
	}
	at := s.At
	if at.IsZero() {
		at = received
	}
	c.mu.Lock()
	c.ai, c.aiAt = &s, at
	c.mu.Unlock()
}

func (c *companion) onAvailability(s string) {
	c.mu.Lock()
	c.online = strings.TrimSpace(s)
	c.mu.Unlock()
}

// menu is what the reporter's own menu would say, plus whether it's reporting.
func (c *companion) menu(now time.Time, unit string) menuText {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.received.IsZero() {
		m := menuText{Title: c.name + " – waiting for a reading"}
		if c.connErr != nil {
			m.Problem = "Can't reach the broker: " + shorten(c.scrub(c.connErr.Error()), 50)
		}
		return m
	}
	r := c.r
	if c.stale <= 0 || now.Sub(c.aiAt) <= c.stale { // an old snapshot says nothing about now
		r.AI = c.ai
	}
	m := buildMenu(c.name, r, c.act, c.received, nil, unit)
	if c.drives != "" {
		m.Drives = "Drive problem: " + c.drives
	}
	switch {
	case c.online == "offline":
		m.Problem = "Not reporting: familiar is offline"
	case c.stale > 0 && now.Sub(c.received) > c.stale:
		m.Problem = "No reading since " + c.received.Format("3:04 PM")
	case c.connErr != nil:
		m.Problem = "Can't reach the broker: " + shorten(c.scrub(c.connErr.Error()), 50)
	}
	return m
}

func (c *companion) run(ctx context.Context) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	prepareTray(ctx)
	systray.Run(func() {
		hideDockIcon()
		systray.SetTemplateIcon(iconMenuBar, iconTray)
		systray.SetTooltip("Familiar")
		items := newMenuItems(ctx, c.dashboard)
		systray.AddSeparator()
		quit := systray.AddMenuItem("Hide this icon", "Familiar keeps reporting; the icon comes back at the next sign-in")
		items.show(c.menu(time.Now(), tempUnit()))
		go func() {
			tick := time.NewTicker(5 * time.Second)
			defer tick.Stop()
			for {
				select {
				case <-tick.C:
					items.show(c.menu(time.Now(), tempUnit()))
				case <-quit.ClickedCh:
					cancel()
				case <-ctx.Done():
					systray.Quit()
					return
				}
			}
		}()
	}, func() {})
	return nil
}

// parseState turns the reporter's state message (mqtt.send: each sensor's
// state under its ID, attributes under attrs) back into a Reading for
// buildMenu. drives is Drive problem's status when that sensor is on.
func parseState(payload []byte) (r Reading, act activity, drives string, err error) {
	var raw map[string]json.RawMessage
	if err = json.Unmarshal(payload, &raw); err != nil {
		return
	}
	var attrs map[string]map[string]any
	if a, ok := raw["attrs"]; ok {
		_ = json.Unmarshal(a, &attrs)
	}
	num := func(id string) *float64 {
		var v *float64
		if b, ok := raw[id]; ok {
			_ = json.Unmarshal(b, &v) // null and anything not a number stay nil
		}
		return v
	}
	text := func(id string) string {
		var s string
		if b, ok := raw[id]; ok {
			_ = json.Unmarshal(b, &s)
		}
		return s
	}
	val := func(p *float64) float64 {
		if p == nil {
			return 0
		}
		return *p
	}
	r.CPU, r.Memory, r.Disk = val(num("cpu")), val(num("memory")), val(num("disk"))
	r.CPUTemp, r.GPU, r.GPUTemp = num("cpu_temperature"), num("gpu"), num("gpu_temperature")
	r.NetDown, r.NetUp, r.Battery = num("network_down"), num("network_up"), num("battery")
	if s := text("charging"); s == "ON" || s == "OFF" {
		on := s == "ON"
		r.Charging = &on
	}
	var ids []string
	for id := range raw {
		if strings.HasPrefix(id, "disk_") {
			ids = append(ids, id)
		}
	}
	sort.Strings(ids)
	for _, id := range ids {
		used := num(id)
		if used == nil {
			continue // a drive that went away
		}
		path, _ := attrs[id]["path"].(string)
		r.Disks = append(r.Disks, DiskUse{ID: id, Label: driveLabel(path, id), Path: path, Used: *used})
	}
	act.Busy = text("activity") == "Busy"
	if text("drive_problem") == "ON" {
		drives, _ = attrs["drive_problem"]["status"].(string)
		if drives == "" {
			drives = "see Home Assistant"
		}
	}
	return
}

// driveLabel names a drive the way the reporter's menu does: D: on Windows,
// the volume's folder name elsewhere.
func driveLabel(path, id string) string {
	p := strings.TrimRight(path, `\/`)
	if len(p) == 2 && p[1] == ':' {
		return strings.ToUpper(p)
	}
	if p == "" {
		return strings.TrimPrefix(id, "disk_")
	}
	return filepath.Base(strings.ReplaceAll(p, `\`, "/"))
}

// setupCompanionLogging writes to familiar-tray.log beside the reporter's log,
// so the two processes never share a file.
func setupCompanionLogging() {
	dir, err := os.UserCacheDir()
	if err != nil {
		return
	}
	dir = filepath.Join(dir, "familiar")
	if os.MkdirAll(dir, 0o700) != nil {
		return
	}
	if f, err := os.OpenFile(filepath.Join(dir, "familiar-tray.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600); err == nil {
		log.SetOutput(f)
	}
}
