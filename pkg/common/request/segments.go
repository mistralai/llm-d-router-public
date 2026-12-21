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
	"context"
	"io"
	"net/http"
	"reflect"
)

type segmentedBodyCtxKey struct{}

// segmentedBody stores the read-only non-empty byte segments installed by
// SetSegmentedBody on req's context. Storing it on the context keeps the
// standard io.NopCloser(bytes.NewReader(...)) wrapper on req.Body so net/http
// keeps its HTTP/1.1 combined header+body write optimization, and lets the
// metadata survive httputil.ReverseProxy wrapping req.Body in noopCloseReader.
type segmentedBody struct {
	single      [1][]byte // backs segs for single-segment bodies without an extra slice alloc
	segs        [][]byte
	length      int64
	body        io.ReadCloser
	singleRead  *bytes.Reader
	multiRead   *segmentsReader
	getBodyFunc uintptr
}

func (sb *segmentedBody) getSingleBody() (io.ReadCloser, error) {
	return io.NopCloser(bytes.NewReader(sb.single[0])), nil
}

func (sb *segmentedBody) getMultiBody() (io.ReadCloser, error) {
	return NewSegmentsReader(sb.segs), nil
}

func (sb *segmentedBody) getNoBody() (io.ReadCloser, error) {
	return http.NoBody, nil
}

func (sb *segmentedBody) unread() bool {
	if sb.singleRead != nil {
		return int64(sb.singleRead.Len()) == sb.length
	}
	if sb.multiRead != nil {
		return sb.multiRead.idx == 0 && sb.multiRead.off == 0
	}
	return true
}

var (
	sentinelSegmentedBody segmentedBody
	segmentedNoBodyPC     = reflect.ValueOf(sentinelSegmentedBody.getNoBody).Pointer()
	segmentedSingleBodyPC = reflect.ValueOf(sentinelSegmentedBody.getSingleBody).Pointer()
	segmentedMultiBodyPC  = reflect.ValueOf(sentinelSegmentedBody.getMultiBody).Pointer()
)

// SetSegmentedBody installs the concatenation of segments as the body of req
// and returns its total length. Multiple non-empty segments are streamed in
// order without joining them, so large slices can be shared across requests.
// When only one segment is non-empty, it wraps that slice in bytes.NewReader so
// HTTP/1.1 keeps headers and body in one write instead of flushing headers
// early. It sets ContentLength and GetBody so the HTTP/2 transport can replay
// the body after a GOAWAY. http.NewRequest sets GetBody only for standard
// readers such as bytes.Reader. Empty segments add nothing.
//
// Callers must own req exclusively and must not mutate the underlying slices
// while req is in flight.
func SetSegmentedBody(req *http.Request, segments [][]byte) int64 {
	var total int64
	var nonEmpty int
	var single []byte
	for _, s := range segments {
		if len(s) == 0 {
			continue
		}
		total += int64(len(s))
		nonEmpty++
		single = s
	}
	sb := &segmentedBody{length: total}
	if total == 0 {
		req.Body = http.NoBody
		req.GetBody = sb.getNoBody
		req.ContentLength = 0
		sb.body = http.NoBody
		sb.getBodyFunc = segmentedNoBodyPC
		*req = *req.WithContext(context.WithValue(req.Context(), segmentedBodyCtxKey{}, sb))
		return 0
	}
	if nonEmpty == 1 {
		br := bytes.NewReader(single)
		rc := io.NopCloser(br)
		sb.single[0] = single
		sb.segs = sb.single[:]
		sb.body = rc
		sb.singleRead = br
		req.Body = rc
		req.GetBody = sb.getSingleBody
		req.ContentLength = total
		sb.getBodyFunc = segmentedSingleBodyPC
		*req = *req.WithContext(context.WithValue(req.Context(), segmentedBodyCtxKey{}, sb))
		return total
	}
	segs := segments
	if nonEmpty != len(segments) {
		segs = make([][]byte, 0, nonEmpty)
		for _, s := range segments {
			if len(s) > 0 {
				segs = append(segs, s)
			}
		}
	}
	sr := &segmentsReader{segs: segs}
	sb.segs = segs
	sb.body = sr
	sb.multiRead = sr
	req.Body = sr
	req.GetBody = sb.getMultiBody
	req.ContentLength = total
	sb.getBodyFunc = segmentedMultiBodyPC
	*req = *req.WithContext(context.WithValue(req.Context(), segmentedBodyCtxKey{}, sb))
	return total
}

// SegmentedBody returns the read-only non-empty byte segments backing req's
// body when req was populated by SetSegmentedBody (or carries an unread
// NewSegmentsReader) and its body has not been read or replaced. Callers must
// not mutate the returned slices or their elements.
func SegmentedBody(req *http.Request) ([][]byte, bool) {
	if req == nil || req.Body == nil {
		return nil, false
	}
	if sb, ok := req.Context().Value(segmentedBodyCtxKey{}).(*segmentedBody); ok && sb != nil {
		if req.ContentLength != sb.length || !sb.unread() {
			return nil, false
		}
		if req.Body == sb.body {
			return sb.segs, true
		}
		// httputil.ReverseProxy wraps req.Body in an unexported noopCloseReader
		// while preserving req.GetBody, ContentLength, and Context.
		if req.GetBody != nil && reflect.ValueOf(req.GetBody).Pointer() == sb.getBodyFunc {
			return sb.segs, true
		}
		return nil, false
	}
	if sr, ok := req.Body.(*segmentsReader); ok && sr.idx == 0 && sr.off == 0 && req.ContentLength == SegmentsLen(sr.segs) {
		return nonEmptySegments(sr.segs), true
	}
	return nil, false
}

func nonEmptySegments(segments [][]byte) [][]byte {
	nonEmpty := 0
	for _, s := range segments {
		if len(s) > 0 {
			nonEmpty++
		}
	}
	if nonEmpty == len(segments) {
		return segments
	}
	if nonEmpty == 0 {
		return nil
	}
	out := make([][]byte, 0, nonEmpty)
	for _, s := range segments {
		if len(s) > 0 {
			out = append(out, s)
		}
	}
	return out
}

// SegmentsLen returns the total length of segments.
func SegmentsLen(segments [][]byte) int64 {
	var total int64
	for _, s := range segments {
		total += int64(len(s))
	}
	return total
}

// JoinSegments returns segments concatenated into one byte slice. It returns
// nil when every segment is empty, and returns the single non-empty segment
// without copying.
func JoinSegments(segments [][]byte) []byte {
	var nonEmpty int
	var single []byte
	for _, s := range segments {
		if len(s) == 0 {
			continue
		}
		nonEmpty++
		single = s
	}
	if nonEmpty == 0 {
		return nil
	}
	if nonEmpty == 1 {
		return single
	}
	return bytes.Join(segments, nil)
}

// NewSegmentsReader returns a reader over the concatenation of segments. It
// does not copy the segments. Close has no effect.
func NewSegmentsReader(segments [][]byte) io.ReadCloser {
	return &segmentsReader{segs: segments}
}

type segmentsReader struct {
	segs [][]byte
	idx  int
	off  int
}

func (r *segmentsReader) Read(p []byte) (int, error) {
	total := 0
	for len(p) > 0 {
		for r.idx < len(r.segs) && r.off >= len(r.segs[r.idx]) {
			r.idx++
			r.off = 0
		}
		if r.idx >= len(r.segs) {
			if total > 0 {
				return total, nil
			}
			return 0, io.EOF
		}
		n := copy(p, r.segs[r.idx][r.off:])
		r.off += n
		total += n
		p = p[n:]
	}
	return total, nil
}

func (r *segmentsReader) Close() error { return nil }
