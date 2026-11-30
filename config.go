package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"log"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/oliviacpu/familiar/ai"
)

// Config is what familiar needs to report. It lives in the user's config
// directory, and every field can also come from a FAMILIAR_* variable, which
// is how a container is set up.
type Config struct {
	URL       string `json:"url,omitempty"`
	WebhookID string `json:"webhook_id,omitempty"`
	Name      string `json:"name,omitempty"` // shown at the top of the menu

	// MQTT, used instead of the webhook when MQTTURL is set (mqtt.go).
	MQTTURL      string `json:"mqtt_url,omitempty"`  // tcp://host:1883
	MQTTUser     string `json:"mqtt_user,omitempty"` // the device ID unless set
	MQTTPassword secret `json:"mqtt_password,omitempty"`
	// MQTTPasswordFile is read for the password at start, e.g. a container's secret file.
	MQTTPasswordFile string `json:"mqtt_password_file,omitempty"`
	// DeviceID names this computer in its MQTT topics. A slug of Name unless set.
	DeviceID string `json:"device_id,omitempty"`
	// EntityPrefix starts each entity ID (sensor.<prefix>_cpu). A slug of Name
	// unless set; set it to keep the entity IDs a computer already has.
	EntityPrefix string `json:"entity_prefix,omitempty"`

	IntervalSeconds int     `json:"interval_seconds,omitempty"`
	BusyCPU         float64 `json:"busy_cpu_percent,omitempty"`
	BusyGPU         float64 `json:"busy_gpu_percent,omitempty"`
	BusySamples     int     `json:"busy_samples,omitempty"`
	DiskPath        string  `json:"disk_path,omitempty"`
	// Disks lists the other drives to report. Empty: every local drive found.
	Disks []string `json:"disks,omitempty"`
	// AutoUpdate: install new releases by itself. On unless set to false.
	AutoUpdate *bool `json:"auto_update,omitempty"`

	// Local model servers (package ai). AI: report them, on unless false.
	// AIProbe: also look on the known loopback ports (Ollama, the fronts), on
	// unless false. AIEngines: servers to read besides those. AISessions: the
	// agent harnesses' conversations, on a Mac unless false.
	AI             *bool             `json:"ai,omitempty"`
	AIProbe        *bool             `json:"ai_probe,omitempty"`
	AIEngines      []ai.EngineConfig `json:"ai_engines,omitempty"`
	AISessions     *bool             `json:"ai_sessions,omitempty"`
	AIPollSeconds  int               `json:"ai_poll_seconds,omitempty"` // how often a busy engine is read
	AIDashboardURL string            `json:"ai_dashboard_url,omitempty"`

	aiEnginesErr string // FAMILIAR_AI_ENGINES couldn't be read
}

func (c Config) autoUpdate() bool { return c.AutoUpdate == nil || *c.AutoUpdate }
func (c Config) aiOn() bool       { return c.AI == nil || *c.AI }
func (c Config) aiProbe() bool    { return c.AIProbe == nil || *c.AIProbe }

// aiSessions is whether the harnesses' conversations are read: on the Mac,
// where they run, unless set to false.
func (c Config) aiSessions() bool {
	if c.AISessions != nil {
		return *c.AISessions
	}
	return runtime.GOOS == "darwin"
}

func (c Config) aiConfig() ai.Config {
	return ai.Config{Engines: c.AIEngines, Probe: c.aiProbe(), Poll: time.Duration(c.aiPoll()) * time.Second,
		Sessions: c.aiSessions(), Logf: log.Printf}
}

// aiPoll is how often, in seconds, a busy server is read: ai_poll_seconds,
// kept to 1 to 5 (validateAI warns when it isn't). Faster would slow the
// server; slower would miss short requests.
func (c Config) aiPoll() int {
	return min(max(c.AIPollSeconds, minAIPoll), maxAIPoll)
}

// secret is a password. Printing it (or a Config holding it, with %v or %+v)
// shows a placeholder; JSON still saves it.
type secret string

func (s secret) String() string {
	if s == "" {
		return ""
	}
	return "…"
}

const (
	defaultInterval    = 30
	defaultBusyCPU     = 25
	defaultBusyGPU     = 20
	defaultBusySamples = 4 // with a 30 s interval, busy means busy for the last two minutes
	defaultAIPoll      = 1
	minAIPoll          = 1
	maxAIPoll          = 5
)

func configPath() string {
	if p := os.Getenv("FAMILIAR_CONFIG"); p != "" {
		return p
	}
	dir, err := os.UserConfigDir()
	if err != nil {
		dir = "."
	}
	return filepath.Join(dir, "familiar", "config.json")
}

func loadConfig() (Config, error) {
	cfg, err := readConfigFile()
	if err != nil {
		return cfg, err
	}
	applyEnv(&cfg, os.Getenv)
	return cfg, readPasswordFile(&cfg)
}

// readConfigFile is the settings file alone, without FAMILIAR_* variables:
// what setup changes and saves again. No file is no settings.
func readConfigFile() (Config, error) {
	var cfg Config
	data, err := os.ReadFile(configPath())
	if err == nil {
		if err := json.Unmarshal(data, &cfg); err != nil {
			return cfg, fmt.Errorf("reading %s: %w", configPath(), err)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return cfg, err
	}
	return cfg, nil
}

// readPasswordFile takes the MQTT password from its file, when there is one.
// A file wins over a password set elsewhere: it's the deliberate choice in a
// container. Only its trailing line break is dropped.
func readPasswordFile(cfg *Config) error {
	if cfg.MQTTPasswordFile == "" {
		return nil
	}
	data, err := os.ReadFile(cfg.MQTTPasswordFile)
	if err != nil {
		return fmt.Errorf("reading the MQTT password file: %w", err)
	}
	cfg.MQTTPassword = secret(strings.TrimRight(string(data), "\r\n"))
	return nil
}

func applyEnv(cfg *Config, getenv func(string) string) {
	if v := getenv("FAMILIAR_URL"); v != "" {
		cfg.URL = trimURL(v)
	}
	if v := getenv("FAMILIAR_WEBHOOK_ID"); v != "" {
		cfg.WebhookID = v
	}
	if v := getenv("FAMILIAR_NAME"); v != "" {
		cfg.Name = v
	}
	if v := getenv("FAMILIAR_MQTT_URL"); v != "" {
		cfg.MQTTURL = strings.TrimSpace(v)
	}
	if v := getenv("FAMILIAR_MQTT_USER"); v != "" {
		cfg.MQTTUser = v
	}
	if v := getenv("FAMILIAR_MQTT_PASSWORD"); v != "" {
		cfg.MQTTPassword = secret(v)
	}
	if v := getenv("FAMILIAR_MQTT_PASSWORD_FILE"); v != "" {
		cfg.MQTTPasswordFile = v
	}
	if v := getenv("FAMILIAR_DEVICE_ID"); v != "" {
		cfg.DeviceID = v
	}
	if v := getenv("FAMILIAR_ENTITY_PREFIX"); v != "" {
		cfg.EntityPrefix = v
	}
	if v, err := strconv.Atoi(getenv("FAMILIAR_INTERVAL")); err == nil && v > 0 {
		cfg.IntervalSeconds = v
	}
	if v, err := strconv.ParseFloat(getenv("FAMILIAR_BUSY_CPU"), 64); err == nil && v > 0 {
		cfg.BusyCPU = v
	}
	if v, err := strconv.ParseFloat(getenv("FAMILIAR_BUSY_GPU"), 64); err == nil && v > 0 {
		cfg.BusyGPU = v
	}
	if v, err := strconv.Atoi(getenv("FAMILIAR_BUSY_SAMPLES")); err == nil && v > 0 {
		cfg.BusySamples = v
	}
	if v := getenv("FAMILIAR_DISK"); v != "" {
		cfg.DiskPath = v
	}
	if v := getenv("FAMILIAR_AUTO_UPDATE"); v != "" {
		cfg.AutoUpdate = envOn(v)
	}
	if v := getenv("FAMILIAR_DISKS"); v != "" {
		cfg.Disks = nil
		for _, p := range strings.Split(v, ",") {
			if p = strings.TrimSpace(p); p != "" {
				cfg.Disks = append(cfg.Disks, p)
			}
		}
	}
	if v := getenv("FAMILIAR_AI"); v != "" {
		cfg.AI = envOn(v)
	}
	if v := getenv("FAMILIAR_AI_PROBE"); v != "" {
		cfg.AIProbe = envOn(v)
	}
	if v := getenv("FAMILIAR_AI_SESSIONS"); v != "" {
		cfg.AISessions = envOn(v)
	}
	if v := getenv("FAMILIAR_AI_ENGINES"); v != "" {
		cfg.AIEngines, cfg.aiEnginesErr = parseAIEngines(v)
	}
	if v, err := strconv.Atoi(getenv("FAMILIAR_AI_POLL_SECONDS")); err == nil && v > 0 {
		cfg.AIPollSeconds = v
	}
	if v := getenv("FAMILIAR_AI_DASHBOARD_URL"); v != "" {
		cfg.AIDashboardURL = trimURL(v)
	}
}

func envOn(v string) *bool {
	v = strings.ToLower(strings.TrimSpace(v))
	on := v != "0" && v != "false" && v != "no" && v != "off"
	return &on
}

// parseAIEngines reads FAMILIAR_AI_ENGINES: name=kind@url, comma-separated,
// e.g. ollama=ollama@http://127.0.0.1:11434. The error leaves the entries out,
// in case one holds a password.
func parseAIEngines(v string) ([]ai.EngineConfig, string) {
	var out []ai.EngineConfig
	for _, item := range strings.Split(v, ",") {
		if item = strings.TrimSpace(item); item == "" {
			continue
		}
		name, rest, ok1 := strings.Cut(item, "=")
		kind, u, ok2 := strings.Cut(rest, "@")
		if !ok1 || !ok2 {
			return nil, "FAMILIAR_AI_ENGINES: each entry is name=kind@url, e.g. ollama=ollama@http://127.0.0.1:11434"
		}
		out = append(out, ai.EngineConfig{Name: strings.TrimSpace(name), Kind: strings.TrimSpace(kind), URL: strings.TrimSpace(u)})
	}
	return out, ""
}

func withDefaults(cfg Config) Config {
	if cfg.IntervalSeconds <= 0 {
		cfg.IntervalSeconds = defaultInterval
	}
	if cfg.BusyCPU <= 0 {
		cfg.BusyCPU = defaultBusyCPU
	}
	if cfg.BusyGPU <= 0 {
		cfg.BusyGPU = defaultBusyGPU
	}
	if cfg.BusySamples <= 0 {
		cfg.BusySamples = defaultBusySamples
	}
	if cfg.DiskPath == "" {
		cfg.DiskPath = defaultDisk(runtime.GOOS)
	}
	if cfg.Name == "" {
		cfg.Name, _ = os.Hostname()
	}
	if cfg.DeviceID == "" {
		cfg.DeviceID = nameSlug(cfg.Name)
	}
	if cfg.EntityPrefix = slug(cfg.EntityPrefix); cfg.EntityPrefix == "" {
		cfg.EntityPrefix = nameSlug(cfg.Name)
	}
	if cfg.MQTTUser == "" {
		cfg.MQTTUser = cfg.DeviceID // so a broker ACL can give each user the topics named after it
	}
	if cfg.AIPollSeconds == 0 {
		cfg.AIPollSeconds = defaultAIPoll
	}
	return cfg
}

// nameSlug is a computer's name as an ID: "Office PC" is office_pc. A name
// with nothing slug keeps (another script, say) becomes a hash of itself.
func nameSlug(name string) string {
	if s := slug(name); s != "" {
		return s
	}
	h := fnv.New32a()
	h.Write([]byte(name))
	return fmt.Sprintf("%08x", h.Sum32())
}

// defaultDisk is the volume people mean by "my disk". On macOS that's the data
// volume: "/" is the small sealed system volume.
func defaultDisk(goos string) string {
	switch goos {
	case "windows":
		return `C:\`
	case "darwin":
		return "/System/Volumes/Data"
	default:
		return "/"
	}
}

// validate checks what reporting needs. The model-server settings aren't
// checked here: a wrong one turns off only what it names (aiSetup), and
// everything else still reports.
func (c Config) validate() error {
	if c.MQTTURL != "" {
		if err := checkMQTTURL(c.MQTTURL); err != nil {
			return err
		}
		if !topicID.MatchString(c.DeviceID) {
			return fmt.Errorf("device_id %q may only have letters, digits, _ and -", c.DeviceID)
		}
		return nil
	}
	if c.URL == "" || c.WebhookID == "" {
		return fmt.Errorf("not set up yet: run familiar setup (settings file: %s)", configPath())
	}
	return nil
}

// validateAI checks the model-server settings, and says everything wrong
// with them, each with what's done instead. Its errors leave addresses out,
// in case one holds a password.
func (c Config) validateAI() error {
	engines := ai.CheckEngines(c.AIEngines)
	if engines != nil {
		engines = fmt.Errorf("%w (each wrong one is left out; the other servers are read)", engines)
	}
	if c.aiEnginesErr != "" {
		engines = errors.New(c.aiEnginesErr + " (none of them is read)")
	}
	var msgs []string
	for _, err := range []error{engines, c.checkPoll(), checkDashboard(c.AIDashboardURL)} {
		if err != nil {
			msgs = append(msgs, err.Error())
		}
	}
	if len(msgs) == 0 {
		return nil
	}
	return errors.New(strings.Join(msgs, "; "))
}

// checkPoll says when ai_poll_seconds is outside 1 to 5, and what's used
// instead. 0 is unset.
func (c Config) checkPoll() error {
	if p := c.AIPollSeconds; p != 0 && (p < minAIPoll || p > maxAIPoll) {
		return fmt.Errorf("ai_poll_seconds %d is outside %d to %d, so busy servers are read every %d s instead", p, minAIPoll, maxAIPoll, c.aiPoll())
	}
	return nil
}

func checkDashboard(raw string) error {
	if raw == "" {
		return nil
	}
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" || (u.Scheme != "http" && u.Scheme != "https") {
		return errors.New("ai_dashboard_url should look like http://monochrome:7788")
	}
	if u.User != nil {
		return errors.New("ai_dashboard_url must not hold a user or password")
	}
	return nil
}

// aiSetup is the collector's settings, and what's wrong with them to log,
// as it is: each part says what's done instead. A wrong engine never stops
// familiar: the collector leaves out each one that fails ai.CheckEngines
// (and a second of the same name or address), and reads the rest and the
// usual ports.
func (c Config) aiSetup() (ai.Config, error) {
	return c.aiConfig(), c.validateAI()
}

// aiDashboard is where the menu's AI line goes, or "" when it's unset or
// not an address.
func (c Config) aiDashboard() string {
	if checkDashboard(c.AIDashboardURL) != nil {
		return ""
	}
	return c.AIDashboardURL
}

// topicID is what Home Assistant allows in a discovery topic's ID.
var topicID = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)

// checkMQTTURL checks a broker address. Its errors leave the address out, in
// case it holds a password.
func checkMQTTURL(raw string) error {
	u, err := url.Parse(raw)
	if err != nil || u.Host == "" {
		return errors.New("mqtt_url should look like tcp://homeassistant.local:1883")
	}
	if u.User != nil {
		return errors.New("put the MQTT user and password in mqtt_user and mqtt_password, not in mqtt_url")
	}
	switch u.Scheme {
	case "tcp", "mqtt", "ssl", "tls", "mqtts":
		if u.Port() == "" {
			return errors.New("mqtt_url needs a port, e.g. tcp://homeassistant.local:1883 (8883 for ssl://)")
		}
	case "ws", "wss":
	default:
		return fmt.Errorf("mqtt_url: unknown scheme %q (tcp, ssl, ws or wss)", u.Scheme)
	}
	return nil
}

// userWarning is set when the MQTT user isn't the device ID. A broker whose
// ACL gives each user the topics named after it (familiar/%u/#) then refuses
// this computer's.
func (c Config) userWarning() string {
	if c.MQTTURL == "" || c.MQTTUser == c.DeviceID {
		return ""
	}
	return fmt.Sprintf("the MQTT user %q isn't the device ID %q; a broker that only lets each user write its own topics (familiar/<user>/…) will refuse this computer's", c.MQTTUser, c.DeviceID)
}

// destination is where readings go, for the log.
func (c Config) destination() string {
	if c.MQTTURL != "" {
		return c.MQTTURL
	}
	return c.URL
}

func (c Config) interval() time.Duration { return time.Duration(c.IntervalSeconds) * time.Second }

func saveConfig(cfg Config) error {
	path := configPath()
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	data, _ := json.MarshalIndent(cfg, "", "  ")
	// A new file, 0600 from the start (CreateTemp's mode), renamed over the
	// old one: the password and webhook ID are never in a file that others
	// can read, even for a moment.
	f, err := os.CreateTemp(filepath.Dir(path), ".config-*.json")
	if err != nil {
		return err
	}
	_, err = f.Write(append(data, '\n'))
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Rename(f.Name(), path)
	}
	if err != nil {
		os.Remove(f.Name())
	}
	return err
}

func trimURL(u string) string { return strings.TrimRight(strings.TrimSpace(u), "/") }
