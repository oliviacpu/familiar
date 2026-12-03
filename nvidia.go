//go:build windows || linux

package main

import (
	"context"
	"time"
)

// readNvidiaApps lists the processes on NVIDIA's GPUs (parseNvidiaApps), nil
// when nvidia-smi can't say. It gets a few seconds of its own, so a slow
// answer can't hold up the reading the GPU's load came in.
func readNvidiaApps(ctx context.Context, smi string) []GPUProcess {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	out, err := runQuiet(ctx, smi, nvidiaAppsQuery, nvidiaFormat)
	if err != nil {
		return nil
	}
	return parseNvidiaApps(out)
}
