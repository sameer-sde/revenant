package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math/rand/v2"
	"net/http"
	"net/url"
	"strconv"
	"sync"
	"sync/atomic"
	"time"
)

// Job is a request in tokens. Workers take the same format.
type Job struct {
	Prompt    []int `json:"prompt"`
	MaxTokens int   `json:"max_tokens"`
	Stop      []int `json:"stop"`
	Delivered []int `json:"delivered"`

	// Names the request's cache copies. A client that may have to ask again, because
	// the router died, sends its own and keeps it. It need not be unique: copies are
	// only used if they were made for the same prompt and the same answer.
	Key string `json:"key,omitempty"`
	// Set by the router, never by the user. The worker sends copies of its cache here,
	// so that this worker can take over with a short replay.
	Backup string `json:"backup,omitempty"`
}

type Options struct {
	Silence     time.Duration // give up on a worker that shows no progress for this long
	Patience    time.Duration // how long a request may wait for any worker
	MaxLost     int           // give up on a request that lost this many workers
	HealthEvery time.Duration
	Copies      bool // keep copies of the cache on a second worker
}

// Router sends each request to a worker, and moves it to another one if that
// worker is lost, continuing after the last token it accepted.
type Router struct {
	workers []*Worker
	client  *http.Client
	opt     Options
	lastID  atomic.Int64
	name    string     // makes keys differ between routers, and after a restart
	picking sync.Mutex // choosing a worker and counting the attempt is one step
}

func NewRouter(urls []string, opt Options) *Router {
	// A new connection per attempt, so that a dead worker's connection is never reused.
	r := &Router{client: &http.Client{Transport: &http.Transport{DisableKeepAlives: true}}, opt: opt,
		name: strconv.FormatUint(rand.Uint64(), 36)}
	for _, u := range urls {
		r.workers = append(r.workers, &Worker{URL: u})
	}
	return r
}

// Watch keeps checking which workers are up, until ctx ends.
func (r *Router) Watch(ctx context.Context) {
	for _, w := range r.workers {
		go w.watch(ctx, r.client, r.opt.HealthEvery)
	}
}

var (
	errBusy    = errors.New("worker is full")
	errSilent  = errors.New("no progress")
	errGone    = errors.New("the user left")
	errNobody  = errors.New("no worker is available")
	errTooMany = errors.New("this request lost too many workers")
)

// rejected means the request itself is wrong. Another worker would say the same.
type rejected struct {
	status int
	body   []byte
}

func (e *rejected) Error() string { return fmt.Sprintf("rejected with status %d", e.status) }

// idlest returns the worker that is up and has the fewest attempts. It avoids
// `not` unless there is nobody else.
func (r *Router) idlest(not *Worker) *Worker {
	var best *Worker
	least := 0
	for _, w := range r.workers {
		w.mu.Lock()
		up, active := w.up, w.active
		w.mu.Unlock()
		if w == not {
			active += 1 << 20
		}
		if up && (best == nil || active < least) {
			best, least = w, active
		}
	}
	return best
}

// pick chooses the worker for an attempt, and counts it, in one step: two requests
// that arrive together must not both see the same worker as idle. The one that holds copies
// of the request's cache comes first, if it is up.
func (r *Router) pick(not, holder *Worker) *Worker {
	r.picking.Lock()
	defer r.picking.Unlock()
	best := holder
	if best == nil || !best.isUp() {
		best = r.idlest(not)
	}
	if best != nil {
		best.mu.Lock()
		best.active++
		best.mu.Unlock()
	}
	return best
}

// findCopies asks every worker for copies of a request, and returns the one whose
// copies reach furthest, or nil.
func (r *Router) findCopies(ctx context.Context, key string) *Worker {
	ctx, cancel := context.WithTimeout(ctx, time.Second)
	defer cancel()
	reach := make([]int, len(r.workers))
	var wg sync.WaitGroup
	for i, w := range r.workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			req, err := http.NewRequestWithContext(ctx, http.MethodGet, w.URL+"/copy?key="+url.QueryEscape(key), nil)
			if err != nil {
				return
			}
			res, err := r.client.Do(req)
			if err != nil {
				return
			}
			defer res.Body.Close()
			var have struct {
				Tokens int `json:"tokens"`
			}
			if json.NewDecoder(res.Body).Decode(&have) == nil {
				reach[i] = have.Tokens
			}
		}()
	}
	wg.Wait()
	var best *Worker
	most := 0
	for i, n := range reach {
		if n > most {
			best, most = r.workers[i], n
		}
	}
	return best
}

// Run gets the whole answer, from as many workers as it takes. emit is called
// once per new token, in order.
func (r *Router) Run(ctx context.Context, id int64, job Job, emit func(token int, done bool) error) error {
	// Never nil, because nil becomes null in JSON and a worker wants a list.
	accepted := append([]int{}, job.Delivered...)
	job.Stop = append([]int{}, job.Stop...)
	var last, holder *Worker // holder has copies of the cache
	if job.Key == "" {
		job.Key = fmt.Sprintf("%s-%d", r.name, id)
	}
	if len(accepted) > 0 {
		// The user started this answer with another router. Some worker may still
		// have copies.
		holder = r.findCopies(ctx, job.Key)
		log.Printf("request %d: goes on after token %d", id, len(accepted))
	}
	var lostAt time.Time
	lost := 0
	waitUntil := time.Now().Add(r.opt.Patience)

	for attempt := 1; ; attempt++ {
		w := r.pick(last, holder)
		for w == nil {
			if time.Now().After(waitUntil) {
				return errNobody
			}
			select {
			case <-ctx.Done():
				return errGone
			case <-time.After(50 * time.Millisecond):
			}
			w = r.pick(last, holder)
		}
		if attempt > 1 {
			log.Printf("request %d: attempt %d on %s, accepted through token %d", id, attempt, w.URL, len(accepted))
		}

		holder, job.Backup = nil, ""
		if b := r.idlest(w); r.opt.Copies && b != nil && b != w {
			holder, job.Backup = b, b.URL
		}
		job.Delivered = accepted
		err := r.attempt(ctx, w, job, func(token int, done bool) error {
			if !lostAt.IsZero() {
				log.Printf("request %d: continued after %d ms", id, time.Since(lostAt).Milliseconds())
				lostAt = time.Time{}
			}
			accepted = append(accepted, token)
			return emit(token, done)
		})
		w.release()

		var bad *rejected
		switch {
		case err == nil:
			return nil
		case ctx.Err() != nil || errors.Is(err, errGone):
			return errGone
		case errors.As(err, &bad):
			return err
		case errors.Is(err, errBusy):
			if time.Now().After(waitUntil) {
				return errBusy
			}
			time.Sleep(50 * time.Millisecond)
		default:
			log.Printf("request %d: lost %s after token %d: %v", id, w.URL, len(accepted), err)
			w.set(false, err.Error())
			lostAt = time.Now()
			waitUntil = lostAt.Add(r.opt.Patience)
			// A request that kills every worker it touches must not go on forever.
			if lost++; lost >= r.opt.MaxLost {
				return errTooMany
			}
		}
		last = w
	}
}

type line struct {
	Token *int  `json:"token"`
	Done  bool  `json:"done"`
	Step  int64 `json:"step"`
	err   error
}

// attempt runs the job on one worker until the answer ends or the worker is lost.
//
// This is the fence. Only this function's own reader can deliver lines, and it is
// tied to one connection. Once attempt returns, nobody listens to that connection,
// so a worker that wakes up later cannot reach the user. Closing it also tells the
// worker to stop, but nothing depends on that message arriving.
func (r *Router) attempt(ctx context.Context, w *Worker, job Job, emit func(int, bool) error) error {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	lines := make(chan line)
	go r.read(ctx, w, job, lines)

	silence := time.NewTimer(r.opt.Silence)
	defer silence.Stop()
	for {
		select {
		case l := <-lines:
			if l.err != nil {
				return l.err
			}
			if l.Token != nil {
				if err := emit(*l.Token, l.Done); err != nil {
					return errGone
				}
				if l.Done {
					return nil
				}
			}
			silence.Reset(r.opt.Silence)
		case <-silence.C:
			return errSilent
		case <-ctx.Done():
			return errGone
		}
	}
}

// read sends the job to a worker and passes on every complete line it answers.
func (r *Router) read(ctx context.Context, w *Worker, job Job, out chan<- line) {
	send := func(l line) bool {
		select {
		case out <- l:
			return l.err == nil
		case <-ctx.Done():
			return false
		}
	}
	body, err := json.Marshal(job)
	if err != nil {
		send(line{err: err})
		return
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, w.URL+"/generate", bytes.NewReader(body))
	if err != nil {
		send(line{err: err})
		return
	}
	res, err := r.client.Do(req)
	if err != nil {
		send(line{err: err})
		return
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		text, _ := io.ReadAll(io.LimitReader(res.Body, 1<<16))
		switch {
		case res.StatusCode == http.StatusServiceUnavailable:
			send(line{err: errBusy})
		case res.StatusCode < 500:
			send(line{err: &rejected{res.StatusCode, text}})
		default:
			send(line{err: fmt.Errorf("status %d", res.StatusCode)})
		}
		return
	}
	in := bufio.NewReader(res.Body)
	for {
		text, err := in.ReadBytes('\n')
		if err != nil {
			// The worker died. Half a line is thrown away: {"token": 12 may have been 123.
			send(line{err: fmt.Errorf("connection lost: %w", err)})
			return
		}
		var l line
		if err := json.Unmarshal(text, &l); err != nil {
			l = line{err: fmt.Errorf("bad line: %w", err)}
		}
		if !send(l) {
			return
		}
	}
}

func writeError(w http.ResponseWriter, status int, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(map[string]string{"error": message})
}

func (r *Router) generate(w http.ResponseWriter, req *http.Request) {
	job := Job{MaxTokens: 200, Stop: []int{}, Delivered: []int{}}
	if err := json.NewDecoder(http.MaxBytesReader(w, req.Body, 1<<20)).Decode(&job); err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	// Users need signs of life too, or they could not tell a frozen router from one that
	// is waiting for a worker.
	var mu sync.Mutex // guards started, wrote and w
	started, wrote := false, time.Now()
	out := http.NewResponseController(w)
	write := func(text string) error {
		if !started {
			started = true
			w.Header().Set("Content-Type", "application/x-ndjson")
		}
		wrote = time.Now()
		if _, err := io.WriteString(w, text); err != nil {
			return err
		}
		return out.Flush()
	}
	stop, stopped := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(stopped)
		for {
			select {
			case <-stop:
				return
			case <-time.After(500 * time.Millisecond):
				mu.Lock()
				if time.Since(wrote) > 900*time.Millisecond {
					write("{\"alive\":true}\n")
				}
				mu.Unlock()
			}
		}
	}()
	id := r.lastID.Add(1)
	err := r.Run(req.Context(), id, job, func(token int, done bool) error {
		end := "}\n"
		if done {
			end = ",\"done\":true}\n"
		}
		mu.Lock()
		defer mu.Unlock()
		return write(fmt.Sprintf("{\"token\":%d%s", token, end))
	})
	close(stop)
	<-stopped // from here on, nobody else writes
	var bad *rejected
	switch {
	case err == nil || errors.Is(err, errGone):
	case started: // too late for a status code
		json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
	case errors.As(err, &bad):
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(bad.status)
		w.Write(bad.body)
	default:
		writeError(w, http.StatusServiceUnavailable, err.Error())
	}
}

func (r *Router) health(w http.ResponseWriter, _ *http.Request) {
	type state struct {
		URL    string `json:"url"`
		Up     bool   `json:"up"`
		Active int    `json:"active"`
	}
	all := []state{}
	for _, x := range r.workers {
		x.mu.Lock()
		all = append(all, state{x.URL, x.up, x.active})
		x.mu.Unlock()
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]any{"workers": all})
}

func (r *Router) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /generate", r.generate)
	mux.HandleFunc("GET /health", r.health)
	return mux
}
