//go:build !darwin

package ai

// sessionStorePaths: the harnesses' conversations are read on the Mac only.
func sessionStorePaths() (sessionStores, bool) { return sessionStores{}, false }
