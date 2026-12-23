package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// fake is a worker that answers 100, 101, 102... and can go wrong on purpose.
type fake struct {
	*httptest.Server
	calls    atomic.Int32
	generate func(call int, job Job, w http.ResponseWriter, r *http.Request)
}

func (f *fake) url() string { return f.Server.URL }

func newFake(t *testing.T, generate func(int, Job, http.ResponseWriter, *http.Request)) *fake {
	f := &fake{generate: generate}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) { fmt.Fprintln(w, `{"running":0,"step":1}`) })
	mux.HandleFunc("POST /generate", func(w http.ResponseWriter, r *http.Request) {
		var job Job
		if err := json.NewDecoder(r.Body).Decode(&job); err != nil {
			t.Error(err)
		}
		f.generate(int(f.calls.Add(1)), job, w, r)
	})
	f.Server = httptest.NewServer(mux)
	t.Cleanup(func() { f.CloseClientConnections(); f.Close() })
	return f
}

// answer sends tokens from where the job stands, up to (not including) `until`.
func answer(w http.ResponseWriter, job Job, until int) {
	for i := len(job.Delivered); i < until && i < job.MaxTokens; i++ {
		if i == job.MaxTokens-1 {
			fmt.Fprintf(w, "{\"token\":%d,\"done\":true}\n", 100+i)
		} else {
			fmt.Fprintf(w, "{\"token\":%d}\n", 100+i)
		}
		w.(http.Flusher).Flush()
	}
}

func good(_ int, job Job, w http.ResponseWriter, _ *http.Request) { answer(w, job, job.MaxTokens) }

func die() { panic(http.ErrAbortHandler) } // cuts the connection

func start(t *testing.T, workers ...*fake) (*Router, string) {
	var urls []string
	for _, w := range workers {
		urls = append(urls, w.url())
	}
	r := NewRouter(urls, Options{Silence: 300 * time.Millisecond, Patience: 2 * time.Second, MaxLost: 5, HealthEvery: 20 * time.Millisecond})
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	r.Watch(ctx)
	s := httptest.NewServer(r.Handler())
	t.Cleanup(s.Close)
	for _, w := range r.workers {
		for i := 0; !w.isUp(); i++ {
			if i > 200 {
				t.Fatal("worker did not come up")
			}
			time.Sleep(10 * time.Millisecond)
		}
	}
	return r, s.URL
}

func ask(t *testing.T, url string, job Job) (status int, tokens []int, done bool, problem string) {
	t.Helper()
	body, _ := json.Marshal(job)
	res, err := http.Post(url+"/generate", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	for in := bufio.NewScanner(res.Body); in.Scan(); {
		var l struct {
			Token *int
			Done  bool
			Error string
		}
		if err := json.Unmarshal(in.Bytes(), &l); err != nil {
			t.Fatalf("bad line %q", in.Text())
		}
		if l.Token != nil {
			tokens = append(tokens, *l.Token)
		}
		done, problem = done || l.Done, problem+l.Error
	}
	return res.StatusCode, tokens, done, problem
}

func expect(t *testing.T, url string, n int) {
	t.Helper()
	var want []int
	for i := 0; i < n; i++ {
		want = append(want, 100+i)
	}
	status, got, done, problem := ask(t, url, Job{Prompt: []int{1}, MaxTokens: n})
	if status != 200 || !done || problem != "" || !reflect.DeepEqual(got, want) {
		t.Fatalf("status %d, done %v, error %q, tokens %v", status, done, problem, got)
	}
}

func TestPlainAnswer(t *testing.T) {
	_, url := start(t, newFake(t, good))
	expect(t, url, 10)
}

func TestWorkersNeverGetNull(t *testing.T) {
	look := func(call int, job Job, w http.ResponseWriter, r *http.Request) {
		if job.Stop == nil || job.Delivered == nil {
			t.Error("a list arrived as null")
		}
		good(call, job, w, r)
	}
	_, url := start(t, newFake(t, look))
	expect(t, url, 3) // Job's empty lists are null here
}

func TestWorkerDiesInTheMiddle(t *testing.T) {
	bad := func(_ int, job Job, w http.ResponseWriter, _ *http.Request) {
		answer(w, job, len(job.Delivered)+4)
		die()
	}
	_, url := start(t, newFake(t, bad), newFake(t, bad), newFake(t, good))
	for i := 0; i < 5; i++ {
		expect(t, url, 12)
	}
}

func TestTheStandbyTakesOver(t *testing.T) {
	var jobs []Job
	var mu sync.Mutex
	note := func(job Job) {
		mu.Lock()
		jobs = append(jobs, job)
		mu.Unlock()
	}
	bad := func(_ int, job Job, w http.ResponseWriter, _ *http.Request) { note(job); answer(w, job, 4); die() }
	fine := func(call int, job Job, w http.ResponseWriter, r *http.Request) { note(job); good(call, job, w, r) }
	a, b, c := newFake(t, bad), newFake(t, fine), newFake(t, fine)
	r, url := start(t, a, b, c)
	r.opt.Copies = true
	// A user must not choose where a worker connects to.
	if _, got, _, _ := ask(t, url, Job{Prompt: []int{1}, MaxTokens: 9, Key: "mine", Backup: "http://evil"}); len(got) != 9 {
		t.Fatalf("tokens %v", got)
	}
	if len(jobs) != 2 || jobs[0].Backup != b.url() || b.calls.Load() != 1 {
		t.Fatalf("the worker with the copies should continue: %+v", jobs)
	}
	if jobs[0].Key != "mine" || jobs[1].Key != "mine" || jobs[1].Backup != c.url() {
		t.Fatalf("one key for the whole request, and a new standby after the move: %+v", jobs)
	}
}

func TestAnotherRouterGoesOn(t *testing.T) {
	have := func(tokens int, f *fake) *fake {
		inner := f.Server.Config.Handler
		f.Server.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodGet && r.URL.Path == "/copy" && r.URL.Query().Get("key") == "k 1&2" {
				fmt.Fprintf(w, "{\"tokens\":%d}\n", tokens)
				return
			}
			inner.ServeHTTP(w, r)
		})
		return f
	}
	a, b, c := newFake(t, good), have(64, newFake(t, good)), have(32, newFake(t, good))
	_, url := start(t, a, b, c)
	_, got, done, _ := ask(t, url, Job{Prompt: []int{1}, MaxTokens: 6, Key: "k 1&2", Delivered: []int{100, 101, 102}})
	if !done || !reflect.DeepEqual(got, []int{103, 104, 105}) || b.calls.Load() != 1 {
		t.Fatalf("tokens %v, and %d, %d, %d calls", got, a.calls.Load(), b.calls.Load(), c.calls.Load())
	}
}

func TestUsersSeeSignsOfLife(t *testing.T) {
	slow := func(call int, job Job, w http.ResponseWriter, r *http.Request) {
		for i := 0; i < 11; i++ { // 2.2 s without a token
			fmt.Fprintf(w, "{\"step\":%d}\n", i+1)
			w.(http.Flusher).Flush()
			time.Sleep(200 * time.Millisecond)
		}
		good(call, job, w, r)
	}
	_, url := start(t, newFake(t, slow))
	res, err := http.Post(url+"/generate", "application/json", strings.NewReader(`{"prompt":[1],"max_tokens":3}`))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	all, _ := io.ReadAll(res.Body)
	if n := strings.Count(string(all), "alive"); n < 1 || n > 4 || strings.Count(string(all), "token") != 3 {
		t.Fatalf("got %q", all)
	}
}

func TestHalfALineIsThrownAway(t *testing.T) {
	first := func(call int, job Job, w http.ResponseWriter, r *http.Request) {
		if call > 1 {
			good(call, job, w, r)
			return
		}
		answer(w, job, 3)
		io.WriteString(w, `{"token":10`) // was going to be 103
		w.(http.Flusher).Flush()
		die()
	}
	_, url := start(t, newFake(t, first))
	expect(t, url, 8)
}

func TestFrozenWorkerIsReplacedAndIgnoredWhenItWakesUp(t *testing.T) {
	woke := make(chan struct{})
	frozen := func(call int, job Job, w http.ResponseWriter, r *http.Request) {
		answer(w, job, 3)
		time.Sleep(600 * time.Millisecond) // twice the limit
		for i := 0; i < 50; i++ {
			fmt.Fprintln(w, `{"token":999}`)
			w.(http.Flusher).Flush()
		}
		close(woke)
	}
	slow := func(_ int, job Job, w http.ResponseWriter, _ *http.Request) {
		for i := len(job.Delivered); i < job.MaxTokens; i++ {
			answer(w, job, i+1)
			job.Delivered = append(job.Delivered, 100+i)
			time.Sleep(60 * time.Millisecond) // still busy when the other one wakes up
		}
	}
	a := newFake(t, frozen)
	_, url := start(t, a, newFake(t, slow))
	expect(t, url, 15)
	<-woke
	if a.calls.Load() != 1 {
		t.Fatal("the frozen worker should have been asked first, once")
	}
}

func TestSlowIsNotDead(t *testing.T) {
	waiting := func(call int, job Job, w http.ResponseWriter, r *http.Request) {
		for i := 0; i < 8; i++ { // 0.8 s without a token, but the engine moves
			fmt.Fprintf(w, "{\"step\":%d}\n", i+1)
			w.(http.Flusher).Flush()
			time.Sleep(100 * time.Millisecond)
		}
		good(call, job, w, r)
	}
	a, b := newFake(t, waiting), newFake(t, good)
	_, url := start(t, a, b)
	expect(t, url, 5)
	if a.calls.Load() != 1 || b.calls.Load() != 0 {
		t.Fatal("a worker that shows progress should keep its request")
	}
}

func TestARequestThatKillsWorkersStops(t *testing.T) {
	killer := func(int, Job, http.ResponseWriter, *http.Request) { die() }
	a, b := newFake(t, killer), newFake(t, killer)
	_, url := start(t, a, b)
	status, _, _, problem := ask(t, url, Job{Prompt: []int{1}, MaxTokens: 5})
	if status != 503 || !strings.Contains(problem, "too many") {
		t.Fatalf("status %d, error %q", status, problem)
	}
	if n := a.calls.Load() + b.calls.Load(); n != 5 {
		t.Fatalf("%d attempts, want 5", n)
	}
}

func TestBadRequestIsNotRetried(t *testing.T) {
	reject := func(_ int, _ Job, w http.ResponseWriter, _ *http.Request) { writeError(w, 400, "prompt is empty") }
	a, b := newFake(t, reject), newFake(t, reject)
	_, url := start(t, a, b)
	status, _, _, problem := ask(t, url, Job{MaxTokens: 5})
	if status != 400 || problem != "prompt is empty" || a.calls.Load()+b.calls.Load() != 1 {
		t.Fatalf("status %d, error %q, %d attempts", status, problem, a.calls.Load()+b.calls.Load())
	}
}

func TestFullWorkerIsNotDead(t *testing.T) {
	full := func(_ int, _ Job, w http.ResponseWriter, _ *http.Request) { writeError(w, 503, "full") }
	r, url := start(t, newFake(t, full), newFake(t, good))
	expect(t, url, 5)
	if !r.workers[0].isUp() {
		t.Fatal("a full worker should stay up")
	}
}

func TestUserLeaving(t *testing.T) {
	left := make(chan struct{})
	endless := func(_ int, job Job, w http.ResponseWriter, r *http.Request) {
		answer(w, job, 2)
		<-r.Context().Done()
		close(left)
	}
	_, url := start(t, newFake(t, endless))
	ctx, cancel := context.WithCancel(context.Background())
	req, _ := http.NewRequestWithContext(ctx, "POST", url+"/generate", strings.NewReader(`{"prompt":[1],"max_tokens":9}`))
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Read(make([]byte, 8))
	cancel()
	select {
	case <-left:
	case <-time.After(time.Second):
		t.Fatal("the worker should be told to stop")
	}
}

func TestWorkIsShared(t *testing.T) {
	hold := make(chan struct{})
	wait := func(call int, job Job, w http.ResponseWriter, r *http.Request) { <-hold; good(call, job, w, r) }
	a, b := newFake(t, wait), newFake(t, wait)
	_, url := start(t, a, b)
	finished := make(chan bool)
	for i := 0; i < 6; i++ {
		go func() { ask(t, url, Job{Prompt: []int{1}, MaxTokens: 2}); finished <- true }()
	}
	time.Sleep(150 * time.Millisecond)
	if a.calls.Load() != 3 || b.calls.Load() != 3 {
		t.Errorf("%d and %d requests, want 3 and 3", a.calls.Load(), b.calls.Load())
	}
	close(hold)
	for i := 0; i < 6; i++ {
		<-finished
	}
}

// Choosing a worker and counting the request must be one step. Otherwise two users
// who arrive together can both be sent to the worker that looked idle.
func TestPickingAtTheSameTime(t *testing.T) {
	for round := 0; round < 200; round++ {
		r := &Router{workers: []*Worker{{up: true}, {up: true}}}
		var ready, done sync.WaitGroup
		begin := make(chan struct{})
		for i := 0; i < 16; i++ {
			ready.Add(1)
			done.Add(1)
			go func() {
				defer done.Done()
				ready.Done()
				<-begin
				r.pick(nil, nil)
			}()
		}
		ready.Wait()
		close(begin)
		done.Wait()
		if a, b := r.workers[0].active, r.workers[1].active; a != 8 || b != 8 {
			t.Fatalf("round %d: %d and %d requests, want 8 and 8", round, a, b)
		}
	}
}
