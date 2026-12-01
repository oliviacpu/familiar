//go:build darwin

package ai

import (
	"os"
	"path/filepath"
)

// sessionStorePaths is where Hermes, OpenCode, claude-local and codex-local keep their
// sessions on a Mac, and macOS's own sqlite3.
func sessionStorePaths() (sessionStores, bool) {
	home, err := os.UserHomeDir()
	if err != nil {
		return sessionStores{}, false
	}
	return sessionStores{
		sqlite:         "/usr/bin/sqlite3",
		hermesDB:       filepath.Join(home, ".hermes", "state.db"),
		hermesConfig:   filepath.Join(home, ".hermes", "config.yaml"),
		hermesWindows:  filepath.Join(home, ".hermes", "context_length_cache.yaml"),
		openCodeDB:     filepath.Join(home, ".local", "share", "opencode", "opencode.db"),
		openCodeConfig: filepath.Join(home, ".config", "opencode", "opencode.json"),
		claudeProjects: filepath.Join(home, ".claude-local", "projects"),
		claudeSettings: filepath.Join(home, ".claude-local", "settings.json"),
		codexHome:      filepath.Join(home, ".codex-local"),
	}, true
}
