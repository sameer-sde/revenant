package main

import (
	"context"
	"encoding/binary"
	"errors"
	"hash/fnv"
	"net"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// A network inside one process, on a fake clock. The router's real HTTP code runs over
// it. Machines can be killed (every connection breaks, even in the middle of a line),
// frozen, or cut off from each other.

// roll gives a number below n that depends only on the seed and on what it is for. So
// one event more or less does not change all the others, as it would with one shared
// source of random numbers.
func roll(n int, parts ...any) int {
	h := fnv.New64a()
	for _, p := range parts {
		switch p := p.(type) {
		case int:
			binary.Write(h, binary.LittleEndian, int64(p))
		case int64:
			binary.Write(h, binary.LittleEndian, p)
		case string:
			h.Write([]byte(p))
			h.Write([]byte{0})
		default:
			panic("roll takes numbers and strings")
		}
	}
	return int(mix(h.Sum64()) % uint64(n))
}

func mix(x uint64) uint64 {
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}

var errCut = errors.New("connection reset")

// machine is one process with an address. A restart makes a new one with the same name.
type machine struct {
	net  *network
	name string
	dead chan struct{}

	mu     sync.Mutex
	thawed chan struct{} // closed unless frozen
	conns  map[*conn]bool
	accept chan net.Conn
}

type network struct {
	seed int

	mu sync.Mutex
	up map[string]*machine
}

func (n *network) start(name string) *machine {
	m := &machine{net: n, name: name, dead: make(chan struct{}), thawed: make(chan struct{}),
		conns: map[*conn]bool{}, accept: make(chan net.Conn, 1000)}
	close(m.thawed)
	n.mu.Lock()
	defer n.mu.Unlock()
	n.up[name] = m
	return m
}

func (n *network) get(name string) *machine {
	n.mu.Lock()
	defer n.mu.Unlock()
	return n.up[name]
}

func (m *machine) isDead() bool {
	select {
	case <-m.dead:
		return true
	default:
		return false
	}
}

// kill is kill -9: nothing is said, nothing is finished.
func (m *machine) kill() {
	if m.stop() {
		m.cut("")
	}
}

// vanish is a power cut: nobody is told, so connections to it just stay silent.
func (m *machine) vanish() { m.stop() }

func (m *machine) stop() bool {
	m.net.mu.Lock()
	if m.net.up[m.name] == m {
		delete(m.net.up, m.name)
	}
	m.net.mu.Unlock()
	if m.isDead() {
		return false
	}
	close(m.dead)
	return true
}

// cut breaks the connections with another machine, or with everyone.
func (m *machine) cut(other string) {
	m.mu.Lock()
	var all []*conn
	for c := range m.conns {
		if other == "" || c.other == other {
			all = append(all, c)
		}
	}
	m.mu.Unlock()
	// Not all in the same instant: which request moves first has to come from the seed,
	// not from the order in which Go happens to run things.
	slices.SortFunc(all, func(a, b *conn) int { return strings.Compare(a.id, b.id) })
	for i, c := range all {
		time.AfterFunc(time.Duration(i*7+1)*time.Microsecond, func() {
			c.reset()
			c.peer.reset()
		})
	}
}

func (m *machine) freeze(d time.Duration) {
	m.mu.Lock()
	defer m.mu.Unlock()
	select {
	case <-m.thawed:
	default:
		return // already frozen
	}
	thawed := make(chan struct{})
	m.thawed = thawed
	time.AfterFunc(d, func() { close(thawed) })
}

// gate waits while the machine is frozen. It returns false if the machine is dead.
func (m *machine) gate() bool {
	m.mu.Lock()
	thawed := m.thawed
	m.mu.Unlock()
	select {
	case <-thawed:
	case <-m.dead:
	}
	return !m.isDead()
}

// sleep returns false if the machine died meanwhile.
func (m *machine) sleep(d time.Duration) bool {
	select {
	case <-time.After(d):
		return m.gate()
	case <-m.dead:
		return false
	}
}

// Accept, Close and Addr make a machine a net.Listener.
func (m *machine) Accept() (net.Conn, error) {
	select {
	case c := <-m.accept:
		return c, nil
	case <-m.dead:
		return nil, net.ErrClosed
	}
}
func (m *machine) Close() error   { return nil }
func (m *machine) Addr() net.Addr { return &net.TCPAddr{} }

func (m *machine) client() *http.Client {
	return &http.Client{Transport: &http.Transport{DisableKeepAlives: true, DialContext: m.dial}}
}

func (m *machine) dial(ctx context.Context, _, address string) (net.Conn, error) {
	name, _, _ := net.SplitHostPort(address)
	id := m.name + ">" + name + ":" + strconv.FormatInt(time.Now().UnixNano(), 10)
	time.Sleep(time.Duration(50+roll(500, m.net.seed, id)) * time.Microsecond)
	to := m.net.get(name)
	if to == nil || m.isDead() {
		return nil, errors.New("connection refused")
	}
	here, there := connect(m, to, id)
	select {
	case to.accept <- there:
		return here, nil
	case <-ctx.Done():
		here.reset()
		there.reset()
		return nil, ctx.Err()
	}
}

// conn is one end of a connection. What is written arrives a little later, sometimes in
// two pieces, and a reset loses what is still on its way.
type conn struct {
	net.Conn // where this end reads
	on       *machine
	other    string
	peer     *conn
	id       string

	out   net.Conn // where this end's bytes come out, read by the peer
	queue chan []byte
	mu    sync.Mutex
	ended bool // no more writes
	broke chan struct{}
	once  sync.Once
}

func connect(a, b *machine, id string) (*conn, *conn) {
	aWrites, bReads := net.Pipe()
	bWrites, aReads := net.Pipe()
	x := &conn{Conn: aReads, on: a, other: b.name, id: id + "a", out: aWrites, queue: make(chan []byte, 10000), broke: make(chan struct{})}
	y := &conn{Conn: bReads, on: b, other: a.name, id: id + "b", out: bWrites, queue: make(chan []byte, 10000), broke: make(chan struct{})}
	x.peer, y.peer = y, x
	for _, c := range []*conn{x, y} {
		c.on.mu.Lock()
		c.on.conns[c] = true
		c.on.mu.Unlock()
		go c.carry()
		if c.on.isDead() {
			c.reset()
			c.peer.reset()
		}
	}
	return x, y
}

// carry brings the written bytes to the other end.
func (c *conn) carry() {
	defer c.out.Close()
	wait := func(us int) bool {
		select {
		case <-time.After(time.Duration(us) * time.Microsecond):
			return true
		case <-c.broke:
			return false
		}
	}
	for i := 0; ; i++ {
		var b []byte
		select {
		case b = <-c.queue:
		case <-c.broke:
			return
		}
		if b == nil {
			return // closed, and everything has arrived
		}
		if !wait(50 + roll(2000, c.on.net.seed, c.id, i)) {
			return
		}
		if at := roll(len(b)*4, c.on.net.seed, c.id, i, "split"); at > 0 && at < len(b) {
			if _, err := c.out.Write(b[:at]); err != nil || !wait(roll(3000, c.on.net.seed, c.id, i, "rest")) {
				return
			}
			b = b[at:]
		}
		if _, err := c.out.Write(b); err != nil {
			return
		}
	}
}

func (c *conn) Write(b []byte) (int, error) {
	if c.on.isDead() {
		return 0, errCut // a dead process sends nothing, not even the end of its answer
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.ended {
		return 0, errCut
	}
	select {
	case <-c.broke:
		return 0, errCut
	case <-c.peer.broke:
		return 0, errCut
	case c.queue <- append([]byte{}, b...):
		return len(b), nil
	}
}

func (c *conn) forget() {
	c.on.mu.Lock()
	delete(c.on.conns, c)
	c.on.mu.Unlock()
}

// Close lets what was written arrive first.
func (c *conn) Close() error {
	if c.on.isDead() {
		return nil // a dead process closes nothing, its connections are being reset
	}
	c.mu.Lock()
	if !c.ended {
		c.ended = true
		select {
		case c.queue <- nil:
		default:
		}
	}
	c.mu.Unlock()
	c.forget()
	return c.Conn.Close()
}

func (c *conn) reset() {
	c.once.Do(func() { close(c.broke) })
	c.Conn.Close()
	c.out.Close()
	c.forget()
}

func (c *conn) SetDeadline(t time.Time) error      { return c.Conn.SetReadDeadline(t) }
func (c *conn) SetWriteDeadline(t time.Time) error { return nil }
