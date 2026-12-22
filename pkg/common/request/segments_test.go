/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package request

import (
	"bytes"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"reflect"
	"strings"
	"testing"
)

func TestSegmentsReader(t *testing.T) {
	segs := [][]byte{[]byte("head"), nil, []byte("-payload-"), {}, []byte("tail")}
	want := bytes.Join(segs, nil)
	if got := SegmentsLen(segs); got != int64(len(want)) {
		t.Fatalf("SegmentsLen = %d, want %d", got, len(want))
	}

	for _, chunk := range []int{1, 3, 7, 64} {
		r := NewSegmentsReader(segs)
		var out bytes.Buffer
		buf := make([]byte, chunk)
		for {
			n, err := r.Read(buf)
			out.Write(buf[:n])
			if errors.Is(err, io.EOF) {
				break
			}
			if err != nil {
				t.Fatalf("chunk %d: unexpected read error: %v", chunk, err)
			}
		}
		if err := r.Close(); err != nil {
			t.Fatalf("chunk %d: Close: %v", chunk, err)
		}
		if !bytes.Equal(want, out.Bytes()) {
			t.Errorf("chunk %d: got %q, want %q", chunk, out.Bytes(), want)
		}
	}

	n, err := NewSegmentsReader(nil).Read(make([]byte, 4))
	if n != 0 || !errors.Is(err, io.EOF) {
		t.Fatalf("empty reader: got (%d, %v), want (0, io.EOF)", n, err)
	}
}

func TestSetSegmentedBody(t *testing.T) {
	nopBytesReaderType := reflect.TypeOf(io.NopCloser(bytes.NewReader(nil)))

	t.Run("multiple_segments_stream_and_replay", func(t *testing.T) {
		req, err := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		head, payload, tail := []byte(`{"messages":`), []byte(`["hi"]`), []byte(`}`)
		want := `{"messages":["hi"]}`

		n := SetSegmentedBody(req, [][]byte{head, nil, payload, {}, tail})
		if n != int64(len(want)) || req.ContentLength != n {
			t.Fatalf("length = %d, ContentLength = %d, want %d", n, req.ContentLength, len(want))
		}
		body, err := io.ReadAll(req.Body)
		if err != nil {
			t.Fatalf("ReadAll: %v", err)
		}
		if string(body) != want {
			t.Fatalf("body = %q, want %q", body, want)
		}
		if req.GetBody == nil {
			t.Fatal("GetBody must be set")
		}
		for i := range 2 {
			rc, err := req.GetBody()
			if err != nil {
				t.Fatalf("replay %d GetBody: %v", i, err)
			}
			replay, err := io.ReadAll(rc)
			if err != nil {
				t.Fatalf("replay %d ReadAll: %v", i, err)
			}
			if string(replay) != want {
				t.Errorf("replay %d = %q, want %q", i, replay, want)
			}
		}
	})

	t.Run("single_non_empty_segment_uses_bytes_reader", func(t *testing.T) {
		req, err := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		single := []byte(`{"model":"m"}`)

		n := SetSegmentedBody(req, [][]byte{nil, single, {}})
		if n != int64(len(single)) || req.ContentLength != n {
			t.Fatalf("length = %d, ContentLength = %d, want %d", n, req.ContentLength, len(single))
		}
		if got := reflect.TypeOf(req.Body); got != nopBytesReaderType {
			t.Fatalf("Body type = %v, want %v so HTTP/1.1 keeps headers and body together", got, nopBytesReaderType)
		}
		body, err := io.ReadAll(req.Body)
		if err != nil {
			t.Fatalf("ReadAll: %v", err)
		}
		if !bytes.Equal(body, single) {
			t.Fatalf("body = %q, want %q", body, single)
		}
		for i := range 2 {
			rc, err := req.GetBody()
			if err != nil {
				t.Fatalf("replay %d GetBody: %v", i, err)
			}
			if got := reflect.TypeOf(rc); got != nopBytesReaderType {
				t.Fatalf("replay %d type = %v, want %v", i, got, nopBytesReaderType)
			}
			replay, err := io.ReadAll(rc)
			if err != nil {
				t.Fatalf("replay %d ReadAll: %v", i, err)
			}
			if !bytes.Equal(replay, single) {
				t.Errorf("replay %d = %q, want %q", i, replay, single)
			}
		}
	})

	t.Run("empty_segments_install_no_body", func(t *testing.T) {
		req, err := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		n := SetSegmentedBody(req, [][]byte{nil, {}})
		if n != 0 || req.ContentLength != 0 {
			t.Fatalf("length = %d, ContentLength = %d, want 0", n, req.ContentLength)
		}
		if req.Body != http.NoBody {
			t.Fatalf("Body = %T, want http.NoBody", req.Body)
		}
		rc, err := req.GetBody()
		if err != nil {
			t.Fatalf("GetBody: %v", err)
		}
		if rc != http.NoBody {
			t.Fatalf("GetBody() = %T, want http.NoBody", rc)
		}
	})
}

func TestJoinSegments(t *testing.T) {
	if got := JoinSegments(nil); got != nil {
		t.Fatalf("JoinSegments(nil) = %v, want nil", got)
	}
	if got := JoinSegments([][]byte{nil, {}}); got != nil {
		t.Fatalf("JoinSegments(empty) = %v, want nil", got)
	}

	single := []byte("single-segment")
	gotSingle := JoinSegments([][]byte{nil, single, {}})
	if !bytes.Equal(gotSingle, single) {
		t.Fatalf("JoinSegments(single) = %q, want %q", gotSingle, single)
	}
	if &gotSingle[0] != &single[0] {
		t.Error("JoinSegments must return a single non-empty segment without copying")
	}

	gotMulti := JoinSegments([][]byte{[]byte("ab"), nil, []byte("cd"), []byte("ef")})
	if string(gotMulti) != "abcdef" {
		t.Fatalf("JoinSegments(multi) = %q, want %q", gotMulti, "abcdef")
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func TestSegmentedBody(t *testing.T) {
	t.Run("single_segment_zero_copy_and_zero_alloc", func(t *testing.T) {
		req, err := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		single := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`)
		SetSegmentedBody(req, [][]byte{nil, single, {}})

		segs, ok := SegmentedBody(req)
		if !ok {
			t.Fatal("SegmentedBody returned ok=false, want true")
		}
		if len(segs) != 1 || &segs[0][0] != &single[0] || len(segs[0]) != len(single) {
			t.Fatalf("SegmentedBody returned %v, want exact alias of single segment", segs)
		}

		allocs := testing.AllocsPerRun(50, func() {
			s, ok := SegmentedBody(req)
			if !ok || len(s) != 1 {
				t.Fatalf("SegmentedBody = (%d, %v)", len(s), ok)
			}
		})
		if allocs != 0 {
			t.Errorf("SegmentedBody single-segment allocs = %v, want 0", allocs)
		}
	})

	t.Run("multi_segment_filters_empty_and_zero_alloc", func(t *testing.T) {
		req, err := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		a, b, c := []byte(`{"a":`), []byte(`1`), []byte(`}`)
		SetSegmentedBody(req, [][]byte{nil, a, {}, b, c})

		segs, ok := SegmentedBody(req)
		if !ok {
			t.Fatal("SegmentedBody returned ok=false, want true")
		}
		if len(segs) != 3 || &segs[0][0] != &a[0] || &segs[1][0] != &b[0] || &segs[2][0] != &c[0] {
			t.Fatalf("SegmentedBody did not preserve exact non-empty segment slices")
		}

		allocs := testing.AllocsPerRun(50, func() {
			s, ok := SegmentedBody(req)
			if !ok || len(s) != 3 {
				t.Fatalf("SegmentedBody = (%d, %v)", len(s), ok)
			}
		})
		if allocs != 0 {
			t.Errorf("SegmentedBody multi-segment allocs = %v, want 0", allocs)
		}
	})

	t.Run("empty_segments", func(t *testing.T) {
		req, err := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
		if err != nil {
			t.Fatalf("NewRequest: %v", err)
		}
		SetSegmentedBody(req, [][]byte{nil, {}})

		segs, ok := SegmentedBody(req)
		if !ok || len(segs) != 0 {
			t.Fatalf("SegmentedBody(empty) = (%v, %v), want (nil, true)", segs, ok)
		}
	})

	t.Run("survives_reverse_proxy_body_wrapping", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			segs [][]byte
		}{
			{name: "single", segs: [][]byte{[]byte(`{"model":"m"}`)}},
			{name: "multi", segs: [][]byte{[]byte(`{"model":`), []byte(`"m"}`)}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				req, err := http.NewRequest(http.MethodPost, "http://example.invalid/v1/chat/completions", nil)
				if err != nil {
					t.Fatalf("NewRequest: %v", err)
				}
				SetSegmentedBody(req, tc.segs)

				var gotSegs [][]byte
				var gotOK bool
				rp := &httputil.ReverseProxy{
					Rewrite: func(*httputil.ProxyRequest) {},
					Transport: roundTripFunc(func(out *http.Request) (*http.Response, error) {
						gotSegs, gotOK = SegmentedBody(out)
						return &http.Response{
							StatusCode: http.StatusOK,
							Header:     make(http.Header),
							Body:       http.NoBody,
						}, nil
					}),
				}
				rp.ServeHTTP(httptest.NewRecorder(), req)

				if !gotOK || len(gotSegs) != len(tc.segs) {
					t.Fatalf("through ReverseProxy: got (%d, %v), want (%d, true)", len(gotSegs), gotOK, len(tc.segs))
				}
				for i := range tc.segs {
					if &gotSegs[i][0] != &tc.segs[i][0] {
						t.Errorf("segment %d copied across ReverseProxy", i)
					}
				}
			})
		}
	})

	t.Run("rejects_read_or_replaced_or_plain_bodies", func(t *testing.T) {
		plain := httptest.NewRequest(http.MethodPost, "http://example.invalid/", strings.NewReader(`{"model":"m"}`))
		if _, ok := SegmentedBody(plain); ok {
			t.Error("plain request should not report SegmentedBody")
		}
		if _, ok := SegmentedBody(nil); ok {
			t.Error("nil request should not report SegmentedBody")
		}

		// Partially read single-segment body.
		req, _ := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
		SetSegmentedBody(req, [][]byte{[]byte("hello")})
		var one [1]byte
		_, _ = req.Body.Read(one[:])
		if _, ok := SegmentedBody(req); ok {
			t.Error("partially read single-segment body should return ok=false")
		}

		// Partially read multi-segment body.
		reqMulti, _ := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
		SetSegmentedBody(reqMulti, [][]byte{[]byte("he"), []byte("llo")})
		_, _ = reqMulti.Body.Read(one[:])
		if _, ok := SegmentedBody(reqMulti); ok {
			t.Error("partially read multi-segment body should return ok=false")
		}

		// Replaced Body and GetBody with same ContentLength.
		reqReplaced, _ := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
		SetSegmentedBody(reqReplaced, [][]byte{[]byte("hello")})
		reqReplaced.Body = io.NopCloser(strings.NewReader("world"))
		reqReplaced.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(strings.NewReader("world")), nil }
		if _, ok := SegmentedBody(reqReplaced); ok {
			t.Error("replaced Body+GetBody should return ok=false")
		}

		// Replaced ContentLength.
		reqCL, _ := http.NewRequest(http.MethodPost, "http://example.invalid/", nil)
		SetSegmentedBody(reqCL, [][]byte{[]byte("hello")})
		reqCL.ContentLength = 99
		if _, ok := SegmentedBody(reqCL); ok {
			t.Error("changed ContentLength should return ok=false")
		}
	})

	t.Run("standalone_segments_reader", func(t *testing.T) {
		a, b := []byte("ab"), []byte("cd")
		req, _ := http.NewRequest(http.MethodPost, "http://example.invalid/", NewSegmentsReader([][]byte{a, nil, b}))
		req.ContentLength = 4
		segs, ok := SegmentedBody(req)
		if !ok || len(segs) != 2 || &segs[0][0] != &a[0] || &segs[1][0] != &b[0] {
			t.Fatalf("standalone NewSegmentsReader = (%v, %v), want exact non-empty segments", segs, ok)
		}
	})
}
