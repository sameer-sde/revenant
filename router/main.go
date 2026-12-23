// The router stands between users and workers. If a worker is lost in the middle
// of an answer, another one continues it.
//
//	router --workers http://127.0.0.1:8081,http://127.0.0.1:8082
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"strings"
	"time"
)

func main() {
	workers := flag.String("workers", "", "worker addresses, separated by commas")
	listen := flag.String("listen", "127.0.0.1:8080", "address to listen on")
	silence := flag.Duration("silence", 5*time.Second, "give up on a worker that shows no progress for this long")
	patience := flag.Duration("patience", 30*time.Second, "how long a request may wait for any worker")
	copies := flag.Bool("copies", true, "keep copies of the cache on a second worker, for shorter pauses")
	flag.Parse()
	if *workers == "" {
		log.Fatal("--workers is required")
	}
	// Workers show a sign of life every half second. With a limit near that, healthy
	// ones are given up on, their work moves, and the extra load causes more of the same.
	if *silence < 2*time.Second {
		log.Fatal("--silence must be at least 2s")
	}
	r := NewRouter(strings.Split(*workers, ","), Options{
		Silence: *silence, Patience: *patience, MaxLost: 5, HealthEvery: 500 * time.Millisecond, Copies: *copies})
	r.Watch(context.Background())
	l, err := net.Listen("tcp", *listen)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("listening on http://%s\n", l.Addr())
	log.Fatal(http.Serve(l, r.Handler()))
}
