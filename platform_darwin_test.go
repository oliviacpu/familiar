//go:build darwin

package main

import "testing"

// This Mac's own figures, read as any user can: pressure in 0–100 with the
// kernel's verdict named, and a plausible amount of swap.
func TestMacMemoryLive(t *testing.T) {
	pressure, level, swap := readPressureAndSwap()
	if pressure == nil || *pressure < 0 || *pressure > 100 {
		t.Errorf("memory pressure = %v", deref(pressure))
	}
	if level == "" {
		t.Error("no pressure level")
	}
	if swap == nil || *swap < 0 || *swap > 1024 {
		t.Errorf("swap used = %v GiB", deref(swap))
	}
	t.Logf("memory pressure %v%% (%s), swap used %v GiB", deref(pressure), level, deref(swap))
}
