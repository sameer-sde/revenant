package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"io"
	"log"
	"net/http"
	"os"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

// Thousands of crashes, simulated. The router is the real one, with its real HTTP code.
// The network, the clock, the workers and the users are not.
//
//	go test -run TestSimulation                          200 seeds
//	SIM_SEEDS=20000 go test -run TestSimulation -v       more
//	SIM_FIRST=1234 SIM_SEEDS=1 SIM_TRACE=1 go test -run TestSimulation -v    one again

type simulation struct {
	seed  int
	plant string // a bug to put into the workers, see plant_bugs.py
	words int    // size of the vocabulary: with few words, wrong answers look right more often
	net   *network
	begin time.Time

	mu         sync.Mutex
	events     []string
	violations map[string][]string // kind -> what happened
	counts     map[string]int
}

func (s *simulation) event(format string, args ...any) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.events = append(s.events, fmt.Sprintf("%11.6f  ", time.Since(s.begin).Seconds())+fmt.Sprintf(format, args...))
}

func (s *simulation) violation(kind, what string) {
	s.event("VIOLATION %s: %s", kind, what)
	s.mu.Lock()
	defer s.mu.Unlock()
	s.violations[kind] = append(s.violations[kind], what)
}

func (s *simulation) count(what string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.counts[what]++
}

func (s *simulation) serve(m *machine, h http.Handler) {
	server := &http.Server{Handler: h, ErrorLog: log.New(io.Discard, "", 0)}
	go server.Serve(m)
	go func() {
		<-m.dead
		server.Close()
	}()
}

func (s *simulation) startRouter(name string, workers []string) *machine {
	m := s.net.start(name)
	r := NewRouter(workers, Options{Silence: 5 * time.Second, Patience: 30 * time.Second, MaxLost: 5,
		HealthEvery: 500 * time.Millisecond, Copies: true})
	r.client = m.client()
	ctx, cancel := context.WithCancel(context.Background())
	r.Watch(ctx)
	go func() {
		<-m.dead
		cancel()
	}()
	s.serve(m, r.Handler())
	return m
}

var errRefused = errors.New("refused")

// ask is router/client.py: it asks again with what it has until the answer is whole.
func (s *simulation) ask(name string, routers []string, job Job) ([]int, error) {
	m := s.net.start(name)
	defer m.kill()
	got := []int{}
	lastSign := time.Now()
	for attempt := 0; ; attempt++ {
		if attempt > 0 {
			s.count("asked again")
		}
		job.Delivered = got
		done, err := s.askOnce(m, routers[attempt%len(routers)], job, &lastSign, func(token int) { got = append(got, token) })
		if done || errors.Is(err, errRefused) {
			return got, err
		}
		if time.Since(lastSign) > 30*time.Second {
			return got, fmt.Errorf("gave up: %v", err)
		}
		time.Sleep(200 * time.Millisecond)
	}
}

func (s *simulation) askOnce(m *machine, router string, job Job, lastSign *time.Time, emit func(int)) (bool, error) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	silence := time.AfterFunc(5*time.Second, cancel)
	defer silence.Stop()
	body, _ := json.Marshal(job)
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, router+"/generate", bytes.NewReader(body))
	res, err := m.client().Do(req)
	if err != nil {
		return false, err
	}
	defer res.Body.Close()
	if res.StatusCode != 200 {
		text, _ := io.ReadAll(res.Body)
		if res.StatusCode != 503 {
			return false, fmt.Errorf("%w: %d %s", errRefused, res.StatusCode, text)
		}
		return false, fmt.Errorf("503 %s", text)
	}
	in := bufio.NewReader(res.Body)
	for {
		text, err := in.ReadBytes('\n')
		if err != nil {
			return false, err // half a line is thrown away
		}
		silence.Reset(5 * time.Second)
		*lastSign = time.Now()
		var l struct {
			Token *int
			Done  bool
			Error string
		}
		if err := json.Unmarshal(text, &l); err != nil {
			return false, err
		}
		if l.Error != "" {
			return false, fmt.Errorf("%w: %s", errRefused, l.Error)
		}
		if l.Token != nil {
			emit(*l.Token)
			if l.Done {
				return true, nil
			}
		}
	}
}

// difference says how an answer went wrong, as its reader would see it.
func difference(got, want []int) string {
	i := 0
	for i < len(got) && i < len(want) && got[i] == want[i] {
		i++
	}
	same := func(a, b []int) bool { n := min(len(a), len(b)); return n > 0 && slices.Equal(a[:n], b[:n]) }
	switch {
	case i == len(want) && i == len(got):
		return ""
	case i+1 <= len(want) && same(got[i:], want[i+1:]):
		return "a word is missing"
	case i == len(want), i > 0 && same(got[i:], want[i-1:]):
		return "a word came twice"
	case i == len(got):
		return "the answer stops early"
	}
	return "other words"
}

func (s *simulation) run() {
	s.begin = time.Now()
	pick := func(n int, parts ...any) int { return roll(n, append([]any{s.seed}, parts...)...) }
	ms := func(low, high int, parts ...any) time.Duration {
		return time.Duration(low*1000+pick((high-low)*1000, parts...)) * time.Microsecond
	}
	// With one word every answer looks right, and only the tags can tell.
	s.words = []int{1, 2, 3, 1000, 1000, 1000}[pick(6, "words")]
	sameKey := []int{8, 2}[pick(2, "keys")] // how rare it is that a user has another one's key
	workers, routers := []string{}, []string{}
	var mu sync.Mutex
	state := map[string]*simWorker{}
	for i := range 2 + pick(3, "workers") {
		name := fmt.Sprintf("w%d", i)
		workers = append(workers, "http://"+name+":80")
		state[name] = startWorker(s, name)
	}
	for i := range 1 + pick(2, "routers") {
		name := fmt.Sprintf("r%d", i)
		routers = append(routers, "http://"+name+":80")
		s.startRouter(name, workers)
	}
	over := make(chan struct{})
	gone := []*machine{}
	restart := func(name string, after time.Duration, vanish bool, again func()) {
		if m := s.net.get(name); m != nil {
			if vanish {
				m.vanish()
				mu.Lock()
				gone = append(gone, m)
				mu.Unlock()
				s.event("%s loses power, back in %v", name, after)
			} else {
				m.kill()
				s.event("kill -9 %s, back in %v", name, after)
			}
			go func() {
				select {
				case <-time.After(after):
					again()
				case <-over:
				}
			}()
		}
	}
	loseWorker := func(name string, after time.Duration, vanish bool) {
		restart(name, after, vanish, func() {
			mu.Lock()
			defer mu.Unlock()
			state[name] = startWorker(s, name)
		})
	}
	loseRouter := func(name string, after time.Duration) {
		restart(name, after, false, func() { s.startRouter(name, workers) })
	}

	// What goes wrong, and when. At most 4 times, because the router gives up on a
	// request that lost 5 workers.
	for i := range 1 + pick(4, "faults") {
		go func() {
			select {
			case <-time.After(ms(100, 9000, "when", i)):
			case <-over:
				return
			}
			worker := fmt.Sprintf("w%d", pick(len(workers), "worker", i))
			router := fmt.Sprintf("r%d", pick(len(routers), "router", i))
			kinds := []string{"kill", "freeze", "stuck", "router", "both", "cut", "power"}
			kind := kinds[pick(len(kinds), "kind", i)]
			s.count(kind)
			switch kind {
			case "kill":
				loseWorker(worker, ms(100, 8000, "back", i), false)
			case "power":
				loseWorker(worker, ms(100, 8000, "back", i), true)
			case "freeze":
				if m := s.net.get(worker); m != nil {
					d := ms(300, 12000, "long", i)
					s.event("%s freezes for %v", worker, d)
					m.freeze(d)
				}
			case "stuck":
				d := ms(300, 12000, "long", i)
				s.event("the engine of %s is stuck for %v", worker, d)
				mu.Lock()
				w := state[worker]
				mu.Unlock()
				w.mu.Lock()
				w.stuck = time.Now().Add(d)
				w.mu.Unlock()
			case "router":
				loseRouter(router, ms(100, 3000, "back", i))
			case "both":
				loseRouter(router, ms(100, 3000, "back", i))
				time.Sleep(100 * time.Microsecond)
				loseWorker(worker, ms(100, 8000, "back worker", i), false)
			case "cut":
				if m := s.net.get(router); m != nil {
					s.event("connections between %s and %s break", router, worker)
					m.cut(worker)
				}
			}
		}()
	}

	var users sync.WaitGroup
	for i := range 3 + pick(6, "users") {
		users.Add(1)
		go func() {
			defer users.Done()
			time.Sleep(ms(0, 4000, "arrives", i))
			job := Job{MaxTokens: 5 + pick(90, "tokens", i), Stop: []int{}, Key: fmt.Sprintf("user%d", i)}
			for p := range 1 + pick(12, "prompt", i) {
				job.Prompt = append(job.Prompt, pick(s.words, "prompt", i, p))
			}
			// A client may choose any key, so two of them may choose the same.
			if pick(sameKey, "same key", i) == 0 {
				job.Key = "user0"
			}
			first := pick(len(routers), "first", i)
			mine := append(append([]string{}, routers[first:]...), routers[:first]...)
			s.event("user%d asks, %d prompt tokens, wants %d", i, len(job.Prompt), job.MaxTokens)
			got, err := s.ask(fmt.Sprintf("user%d", i), mine, job)
			want := rightAnswer(job.Prompt, job.MaxTokens, s.words)
			s.count("answers")
			if err != nil {
				s.violation("no whole answer", fmt.Sprintf("user%d after %d of %d tokens: %v", i, len(got), len(want), err))
			}
			if wrong := difference(got, want); wrong != "" && (err == nil || wrong != "the answer stops early") {
				s.violation(wrong, fmt.Sprintf("user%d got %v instead of %v", i, got, want))
			}
			s.event("user%d has %d tokens", i, len(got))
		}()
	}
	finished := make(chan struct{})
	go func() { users.Wait(); close(finished) }()
	select {
	case <-finished:
	case <-time.After(10 * time.Minute):
		s.violation("never finished", "a user still waits after 10 minutes")
	}
	close(over)
	s.net.mu.Lock()
	var all []*machine
	for _, m := range s.net.up {
		all = append(all, m)
	}
	s.net.mu.Unlock()
	for _, m := range all {
		m.kill()
	}
	mu.Lock()
	for _, m := range gone {
		m.cut("")
	}
	mu.Unlock()
	<-finished
	time.Sleep(time.Minute) // everything that is left over runs out
}

func simulate(t *testing.T, seed int) *simulation {
	s := &simulation{seed: seed, plant: os.Getenv("SIM_PLANT"), net: &network{seed: seed, up: map[string]*machine{}}, violations: map[string][]string{}, counts: map[string]int{}}
	synctest.Test(t, func(*testing.T) { s.run() })
	return s
}

// fingerprint is the same if everything happened at the same time in the same way.
func (s *simulation) fingerprint() uint64 {
	h := fnv.New64a()
	events := slices.Clone(s.events)
	slices.Sort(events)
	io.WriteString(h, strings.Join(events, "\n"))
	return h.Sum64()
}

func number(name string, otherwise int) int {
	if n, err := strconv.Atoi(os.Getenv(name)); err == nil {
		return n
	}
	return otherwise
}

func TestSimulation(t *testing.T) {
	log.SetOutput(io.Discard)
	defer log.SetOutput(os.Stderr)
	first, seeds := number("SIM_FIRST", 0), number("SIM_SEEDS", 200)
	begin := time.Now()
	next := make(chan int)
	go func() {
		for i := range seeds {
			next <- first + i
		}
		close(next)
	}()
	var mu sync.Mutex
	var wg sync.WaitGroup
	total, kinds, example, failed := map[string]int{}, map[string]int{}, map[string]string{}, []int{}
	for range runtime.GOMAXPROCS(0) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for seed := range next {
				s := simulate(t, seed)
				mu.Lock()
				for k, n := range s.counts {
					total[k] += n
				}
				if len(s.violations) > 0 {
					failed = append(failed, seed)
				}
				for k, all := range s.violations {
					kinds[k]++
					if example[k] == "" {
						example[k] = fmt.Sprintf("seed %d: %s", seed, all[0])
					}
				}
				if os.Getenv("SIM_TRACE") != "" {
					fmt.Printf("seed %d\n%s\n", seed, strings.Join(s.events, "\n"))
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	slices.Sort(failed)
	fmt.Printf("simulated %d seeds in %.1f s: %v\n", seeds, time.Since(begin).Seconds(), total)
	fmt.Printf("failing seeds: %d %v\n", len(failed), failed[:min(len(failed), 10)])
	for k, n := range kinds {
		fmt.Printf("  %s, in %d seeds. %s\n", k, n, example[k][:min(len(example[k]), 300)])
	}
	if len(failed) > 0 {
		t.Fail()
	}
}

func TestSimulationReplays(t *testing.T) {
	log.SetOutput(io.Discard)
	defer log.SetOutput(os.Stderr)
	for seed := range number("SIM_SEEDS", 60) {
		// When two things are ready in the very same instant, Go picks one at random. That is
		// rare here, but it does happen, so a few tries are allowed.
		a, b := simulate(t, seed), simulate(t, seed)
		for range 5 {
			if a.fingerprint() == b.fingerprint() {
				break
			}
			b = simulate(t, seed)
		}
		if a.fingerprint() != b.fingerprint() {
			t.Errorf("seed %d went differently the second time:\n%s\n\n%s", seed, strings.Join(a.events, "\n"), strings.Join(b.events, "\n"))
		}
	}
}
