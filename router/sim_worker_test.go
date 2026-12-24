package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"sync"
	"time"
)

// A worker without a model, after Phantom (github.com/sameer-sde/phantom-kv).
//
// Its cache holds a tag for each token instead of numbers: who wrote it, for which
// position, and a hash of everything up to there. The next token is a hash of every tag
// that is read. So a cache that is wrong anywhere is noticed when it is read, by
// comparing hashes, and it also changes the answer. Nothing is rounded, so no tolerance
// is needed.
//
// It speaks the same protocol as engine/src/server.cpp and follows the same rules for
// copies as engine/src/copies.h, but it is a model of them, not the C++ code.

type tag struct {
	Writer string
	Pos    int
	Chain  uint64
}

func hash(parts ...uint64) uint64 {
	h := uint64(0x9e3779b97f4a7c15)
	for _, p := range parts {
		h = mix(h ^ (p + 0x9e3779b97f4a7c15 + (h << 6) + (h >> 2)))
	}
	return h
}

func chain(before uint64, token int) uint64 { return hash(before, uint64(token), 1) }

// readAll is the model: one value from every tag.
func readAll(cache []tag, words int) int {
	h := uint64(7)
	for _, t := range cache {
		h = hash(h, t.Chain)
	}
	return int(h % uint64(words))
}

// rightAnswer needs no cluster.
func rightAnswer(prompt []int, n, words int) []int {
	var cache []tag
	at := uint64(0)
	feed := func(token int) {
		at = chain(at, token)
		cache = append(cache, tag{Chain: at})
	}
	for _, t := range prompt {
		feed(t)
	}
	out := []int{}
	for len(out) < n {
		out = append(out, readAll(cache, words))
		feed(out[len(out)-1])
	}
	return out
}

const simCopyEvery = 8

type simCopy struct {
	Key    string
	Prompt uint64
	From   int
	Tokens []int
	Tags   []tag
}

type simCopies struct {
	parts   map[int]simCopy
	expires time.Time
}

type simRow struct {
	job    Job
	user   string
	cache  []tag
	chain  uint64 // of everything fed so far
	fed    int    // delivered tokens that are in the cache
	copied int
	lines  chan string
	gone   bool
}

type simWorker struct {
	*machine
	sim *simulation

	mu       sync.Mutex
	waiting  []*simRow
	running  []*simRow
	step     int
	copies   map[string]*simCopies
	sending  chan func()
	stuck    time.Time // the engine stands still until then, the web part does not
	attempts int
}

func startWorker(s *simulation, name string) *simWorker {
	w := &simWorker{machine: s.net.start(name), sim: s, copies: map[string]*simCopies{}, sending: make(chan func(), 10000)}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", w.health)
	mux.HandleFunc("POST /generate", w.generate)
	mux.HandleFunc("POST /copy", w.keepCopy)
	mux.HandleFunc("POST /copy/drop", w.dropCopy)
	mux.HandleFunc("GET /copy", w.haveCopy)
	s.serve(w.machine, mux)
	go w.engine()
	go func() {
		for {
			select {
			case send := <-w.sending:
				if w.gate() {
					send()
				}
			case <-w.dead:
				return
			}
		}
	}()
	return w
}

func (w *simWorker) health(res http.ResponseWriter, _ *http.Request) {
	if !w.gate() {
		return
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	fmt.Fprintf(res, "{\"running\":%d,\"step\":%d}\n", len(w.running), w.step)
}

func (w *simWorker) generate(res http.ResponseWriter, req *http.Request) {
	var job Job
	if !w.gate() || json.NewDecoder(req.Body).Decode(&job) != nil {
		return
	}
	if len(job.Delivered) >= job.MaxTokens {
		http.Error(res, "nothing left to do", http.StatusBadRequest)
		return
	}
	w.mu.Lock()
	w.attempts++
	row := &simRow{job: job, user: fmt.Sprintf("%s/%s#%d", job.Key, w.name, w.attempts), lines: make(chan string, 10000)}
	w.waiting = append(w.waiting, row)
	seen := w.step
	w.mu.Unlock()
	out := http.NewResponseController(res)
	res.WriteHeader(http.StatusOK)
	out.Flush()
	defer func() {
		w.mu.Lock()
		row.gone = true
		w.mu.Unlock()
	}()
	for {
		text, last := "", false
		select {
		case line, more := <-row.lines:
			if !more {
				return
			}
			text = line
		case <-time.After(500 * time.Millisecond):
			w.mu.Lock()
			if w.step != seen {
				text, seen = fmt.Sprintf("{\"step\":%d}\n", w.step), w.step
			}
			w.mu.Unlock()
		case <-req.Context().Done():
			last = true
		case <-w.dead:
			last = true
		}
		if !w.gate() || last {
			return
		}
		if text == "" {
			continue
		}
		if _, err := res.Write([]byte(text)); err != nil || out.Flush() != nil {
			return
		}
	}
}

func (w *simWorker) engine() {
	for {
		w.mu.Lock()
		n, idle, stuck := w.step, len(w.running)+len(w.waiting) == 0, w.stuck
		w.mu.Unlock()
		if wait := time.Until(stuck); wait > 0 {
			if !w.sleep(wait) {
				return
			}
			continue
		}
		if !w.sleep(time.Duration(20000+roll(30000, w.sim.seed, w.name, n)) * time.Microsecond) {
			return
		}
		if !idle {
			w.mu.Lock()
			w.oneStep()
			w.mu.Unlock()
		}
	}
}

func (w *simWorker) oneStep() {
	w.step++
	w.running = slices.DeleteFunc(w.running, func(r *simRow) bool {
		if r.gone {
			w.dropLater(r, 30)
		}
		return r.gone
	})
	if len(w.waiting) > 0 && len(w.running) < 15 {
		r := w.waiting[0]
		w.waiting = w.waiting[1:]
		if !r.gone {
			w.admit(r)
		}
	}
	for _, r := range slices.Clone(w.running) {
		// Feed the next delivered token, read the whole cache, and get the one after it.
		w.feed(r, r.job.Delivered[r.fed])
		r.fed++
		next := w.read(r)
		if r.fed < len(r.job.Delivered) {
			continue // replaying: the user has this one
		}
		w.deliver(r, next)
		w.copyNew(r)
	}
}

func (w *simWorker) feed(r *simRow, token int) {
	r.chain = chain(r.chain, token)
	r.cache = append(r.cache, tag{r.user, len(r.cache), r.chain})
}

// read checks every tag before using it.
func (w *simWorker) read(r *simRow) int {
	at := uint64(0)
	for i, t := range r.cache {
		if i < len(r.job.Prompt) {
			at = chain(at, r.job.Prompt[i])
		} else {
			at = chain(at, r.job.Delivered[i-len(r.job.Prompt)])
		}
		if t.Chain != at {
			w.sim.violation("wrong cache read", fmt.Sprintf("%s read at position %d what %s wrote for position %d", r.user, i, t.Writer, t.Pos))
			break
		}
	}
	return readAll(r.cache, w.sim.words)
}

func (w *simWorker) admit(r *simRow) {
	for _, t := range r.job.Prompt {
		w.feed(r, t)
	}
	w.running = append(w.running, r)
	if len(r.job.Delivered) == 0 {
		w.deliver(r, w.read(r))
		return
	}
	tags := w.take(r.job)
	for i, t := range tags {
		r.chain = chain(r.chain, r.job.Delivered[i])
		r.cache = append(r.cache, t)
	}
	r.fed = len(tags)
	if len(tags) > 0 {
		w.sim.count("restored from a copy")
	}
}

func (w *simWorker) deliver(r *simRow, token int) {
	r.job.Delivered = append(r.job.Delivered, token)
	if len(r.job.Delivered) < r.job.MaxTokens {
		r.lines <- fmt.Sprintf("{\"token\":%d}\n", token)
		return
	}
	r.lines <- fmt.Sprintf("{\"token\":%d,\"done\":true}\n", token)
	close(r.lines)
	w.running = slices.DeleteFunc(w.running, func(x *simRow) bool { return x == r })
	w.dropLater(r, 0)
}

func (w *simWorker) post(url, path string, body any) {
	data, _ := json.Marshal(body)
	w.sending <- func() {
		c := w.client()
		c.Timeout = 2 * time.Second
		if res, err := c.Post(url+path, "application/json", bytes.NewReader(data)); err == nil {
			res.Body.Close()
		}
	}
}

func (w *simWorker) copyNew(r *simRow) {
	if r.job.Backup == "" || r.fed-r.copied < simCopyEvery {
		return
	}
	p := len(r.job.Prompt)
	c := simCopy{r.job.Key, promptHash(r.job.Prompt), r.copied, slices.Clone(r.job.Delivered[r.copied:r.fed]), slices.Clone(r.cache[p+r.copied : p+r.fed])}
	r.copied = r.fed
	if w.sim.plant == "wrong copy" {
		c.Tags[len(c.Tags)-1] = c.Tags[0] // one entry is not what it should be
	}
	w.post(r.job.Backup, "/copy", c)
}

func (w *simWorker) dropLater(r *simRow, seconds int) {
	if r.job.Backup != "" {
		w.post(r.job.Backup, "/copy/drop", map[string]any{"key": r.job.Key, "after": seconds})
	}
}

func promptHash(prompt []int) uint64 {
	h := uint64(0)
	for _, t := range prompt {
		h = chain(h, t)
	}
	return h
}

func (w *simWorker) keepCopy(_ http.ResponseWriter, req *http.Request) {
	var c simCopy
	if !w.gate() || json.NewDecoder(req.Body).Decode(&c) != nil {
		return
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.clean()
	if w.copies[c.Key] == nil {
		w.copies[c.Key] = &simCopies{parts: map[int]simCopy{}}
	}
	w.copies[c.Key].expires = time.Time{}
	w.copies[c.Key].parts[c.From] = c
}

func (w *simWorker) dropCopy(_ http.ResponseWriter, req *http.Request) {
	var d struct {
		Key   string
		After int
	}
	if !w.gate() || json.NewDecoder(req.Body).Decode(&d) != nil {
		return
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	if c := w.copies[d.Key]; c != nil {
		c.expires = time.Now().Add(time.Duration(d.After) * time.Second)
	}
	w.clean()
}

func (w *simWorker) clean() {
	for key, c := range w.copies {
		if !c.expires.IsZero() && !c.expires.After(time.Now()) {
			delete(w.copies, key)
		}
	}
}

func (w *simWorker) haveCopy(res http.ResponseWriter, req *http.Request) {
	if !w.gate() {
		return
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.clean()
	at := 0
	if c := w.copies[req.URL.Query().Get("key")]; c != nil {
		for _, from := range sorted(c.parts) {
			if from > at {
				break
			}
			at = max(at, from+len(c.parts[from].Tokens))
		}
	}
	fmt.Fprintf(res, "{\"tokens\":%d}\n", at)
}

func sorted(parts map[int]simCopy) []int {
	var all []int
	for from := range parts {
		all = append(all, from)
	}
	slices.Sort(all)
	return all
}

// take is CopyStore::take.
func (w *simWorker) take(job Job) []tag {
	c := w.copies[job.Key]
	if c == nil {
		return nil
	}
	delete(w.copies, job.Key)
	var out []tag
	most, at := len(job.Delivered)-1, 0
	for _, from := range sorted(c.parts) {
		part := c.parts[from]
		end := min(from+len(part.Tokens), most)
		if from > at {
			break // a gap
		}
		if end <= at {
			continue
		}
		if part.Prompt != promptHash(job.Prompt) && w.sim.plant != "another question" {
			break
		}
		if !slices.Equal(part.Tokens[at-from:end-from], job.Delivered[at:end]) {
			break
		}
		out = append(out, part.Tags[at-from:end-from]...)
		at = end
	}
	return out
}
