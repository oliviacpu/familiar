package ai

import (
	"context"
	"encoding/json"
	"sort"
	"time"
)

type ollamaModel struct {
	Name          string   `json:"name"`
	Size          *float64 `json:"size"`
	SizeVRAM      *float64 `json:"size_vram"`
	ContextLength *float64 `json:"context_length"`
	ExpiresAt     string   `json:"expires_at"`
	Details       struct {
		Family            string `json:"family"`
		ParameterSize     string `json:"parameter_size"`
		QuantizationLevel string `json:"quantization_level"`
	} `json:"details"`
}

// ollamaState is what's kept between reads of Ollama.
type ollamaState struct {
	version   string
	versionAt time.Time
	tags      []ollamaModel
	tagsAt    time.Time
	expires   map[string]time.Time // each loaded model's expiry at the last read
	answered  time.Time            // when a read last found a call answered
}

// answeredFor is how long Ollama is read at the busy pace after a read finds
// a call answered, so a stream of calls is seen as it goes.
const answeredFor = 30 * time.Second

// refreshOllama reads Ollama: what's loaded (/api/ps) every time, its version
// and every model it has (/api/tags) once a minute. Ollama reports no speeds,
// and nothing while it works: each call it finishes moves the model's
// expires_at to that call's end plus its keep-alive. So an expiry later than
// the last read's is a call answered since, and so is a model loaded since
// the last read (Ollama loads one only to serve a call, and most of Home
// Assistant's find it unloaded). onLive hears it (Answered, to send the
// snapshot now), and Ollama is read at the busy pace for a while.
func (c *Collector) refreshOllama(ctx context.Context, e *engine, now time.Time, v *Engine) (time.Duration, error) {
	status, body, err := e.cl.get(ctx, "/api/ps", "")
	if err != nil {
		return c.idle, err
	}
	var ps struct {
		Models []ollamaModel `json:"models"`
	}
	if status != 200 || json.Unmarshal(body, &ps) != nil {
		return c.idle, errUnexpected
	}
	st := &e.ollama
	if st.version == "" || now.Sub(st.versionAt) >= slowEvery {
		if status, body, err := e.cl.get(ctx, "/api/version", ""); err == nil && status == 200 {
			var ver struct {
				Version string `json:"version"`
			}
			if json.Unmarshal(body, &ver) == nil {
				st.version = short(ver.Version)
			}
		}
		st.versionAt = now
	}
	if st.tags == nil || now.Sub(st.tagsAt) >= slowEvery {
		if status, body, err := e.cl.get(ctx, "/api/tags", ""); err == nil && status == 200 {
			var tags struct {
				Models []ollamaModel `json:"models"`
			}
			if json.Unmarshal(body, &tags) == nil {
				st.tags = tags.Models
				if st.tags == nil {
					st.tags = []ollamaModel{}
				}
			}
		}
		st.tagsAt = now
	}
	v.Version = st.version

	expires, answered := map[string]time.Time{}, false
	for _, m := range ps.Models {
		t, err := time.Parse(time.RFC3339Nano, m.ExpiresAt)
		if m.Name == "" || err != nil {
			continue
		}
		expires[m.Name] = t
		was, ok := st.expires[m.Name]
		if (ok && t.After(was.Add(500*time.Millisecond))) || (!ok && st.expires != nil) {
			answered = true
		}
	}
	st.expires = expires
	if answered {
		st.answered = now
		e.out = append(e.out, LiveUpdate{Engine: e.cfg.Name, At: now, Live: Live{Phase: PhaseIdle}, Answered: true})
	}

	loaded, onDisk := map[string]ollamaModel{}, map[string]*float64{}
	for _, m := range ps.Models {
		loaded[m.Name] = m
	}
	for _, m := range st.tags {
		onDisk[m.Name] = m.Size
	}
	seen := map[string]bool{}
	add := func(m ollamaModel) {
		if m.Name == "" || seen[m.Name] {
			return
		}
		seen[m.Name] = true
		// The size on disk, as for every other model; /api/ps's is the memory
		// it takes loaded, its context's cache included.
		size := m.Size
		if d, ok := onDisk[m.Name]; ok && d != nil {
			size = d
		}
		out := Model{ID: m.Name, SizeBytes: int64p(size), Family: short(m.Details.Family), Params: short(m.Details.ParameterSize),
			Quant: short(m.Details.QuantizationLevel)}
		if l, ok := loaded[m.Name]; ok {
			out.Loaded = true
			out.VRAMBytes = int64p(l.SizeVRAM)
			out.Context = intp(l.ContextLength)
			if t, err := time.Parse(time.RFC3339Nano, l.ExpiresAt); err == nil {
				out.ExpiresAt = &t
			}
		}
		v.Models = append(v.Models, out)
	}
	for _, m := range ps.Models {
		add(m)
	}
	for _, m := range st.tags {
		add(m)
	}
	sort.SliceStable(v.Models, func(i, j int) bool { return v.Models[i].Loaded && !v.Models[j].Loaded })

	v.State = StateUnloaded
	if len(v.Models) > 0 && v.Models[0].Loaded { // loaded ones sort first; /api/ps entries without a name were skipped
		v.State = StateIdle
		v.Model = v.Models[0].ID
		window := v.Models[0].Context
		if window == nil && e.cfg.Context > 0 {
			window = &e.cfg.Context
		}
		v.Context = contextOf(window, nil)
	}
	if !st.answered.IsZero() && now.Sub(st.answered) < answeredFor {
		return c.poll, nil
	}
	return c.idle, nil
}
