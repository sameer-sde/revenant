package main

import (
	"context"
	"encoding/json"
	"log"
	"net/http"
	"sync"
	"time"
)

// Worker is one revenant_server, as the router sees it.
type Worker struct {
	URL string

	mu     sync.Mutex
	up     bool
	active int   // attempts running there now
	step   int64 // the engine's step count at the last check
}

func (w *Worker) set(up bool, why string) {
	w.mu.Lock()
	changed := w.up != up
	w.up = up
	w.mu.Unlock()
	if changed && up {
		log.Printf("worker %s is up", w.URL)
	} else if changed {
		log.Printf("worker %s is down: %s", w.URL, why)
	}
}

func (w *Worker) isUp() bool {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.up
}

func (w *Worker) release() {
	w.mu.Lock()
	w.active--
	w.mu.Unlock()
}

// check asks the worker how it is. This only decides who gets NEW attempts. An
// attempt that is already running watches its own connection.
func (w *Worker) check(ctx context.Context, client *http.Client) {
	ctx, cancel := context.WithTimeout(ctx, time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, w.URL+"/health", nil)
	if err != nil {
		w.set(false, err.Error())
		return
	}
	res, err := client.Do(req)
	if err != nil {
		w.set(false, err.Error())
		return
	}
	defer res.Body.Close()
	var h struct {
		Running int   `json:"running"`
		Step    int64 `json:"step"`
	}
	if err := json.NewDecoder(res.Body).Decode(&h); err != nil || res.StatusCode != http.StatusOK {
		w.set(false, "bad answer from /health")
		return
	}
	w.mu.Lock()
	// The web part can be fine while the engine is stuck. A worker that is down
	// must show that it moves before it gets work again. One that is up is left
	// alone, because reading a long prompt can take longer than one check.
	stuck := !w.up && h.Running > 0 && h.Step == w.step
	w.step = h.Step
	w.mu.Unlock()
	if !stuck {
		w.set(true, "")
	}
}

// watch checks the worker until ctx ends.
func (w *Worker) watch(ctx context.Context, client *http.Client, every time.Duration) {
	for {
		w.check(ctx, client)
		select {
		case <-ctx.Done():
			return
		case <-time.After(every):
		}
	}
}
