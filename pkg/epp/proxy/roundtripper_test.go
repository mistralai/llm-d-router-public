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

package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"maps"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/iotest"
	"testing/synctest"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/baggage"
	"go.opentelemetry.io/otel/propagation"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/grpc/codes"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/grpcframe"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/routing"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	"github.com/llm-d/llm-d-router/pkg/epp/engine"
	"github.com/llm-d/llm-d-router/pkg/epp/flowcontrol/eviction"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkfc "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/flowcontrol"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/passthrough"
	"github.com/llm-d/llm-d-router/pkg/epp/metadata"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

const (
	chatPath   = "/v1/chat/completions"
	grpcPath   = "/test.Inference/Generate"
	opaquePath = "/opaque"
	wsPath     = "/ws"
	trustToken = "process-token"
)

var chatBody = []byte(`{"model":"client-model","messages":[{"role":"user","content":"hi"}]}`)

// director routes every call to pod and records what the session reports.
type director struct {
	pod       *fwkdl.EndpointMetadata
	answer    int
	err       error
	incoming  string
	target    string
	set       map[string]string
	drop      string
	waitQueue bool
	evictions *eviction.EvictionRegistry
	mutate    func(reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody)

	mu              sync.Mutex
	trusted         bool
	headers         map[string]string
	rawBody         []byte
	requestSize     int
	onRequestHook   func()
	item            *fwkfc.EvictionItem
	queueDone       bool
	ends            int
	cause           fwkrh.TerminationCause
	grpcStatus      string
	usage           fwkrequest.Usage
	streamedEvents  int
	streamErrStatus int
	responseSize    int
	firstTokenAt    time.Time
	completedAt     time.Time
	traceID         string
	baggage         string
}

func (d *director) HandleRequest(ctx context.Context, reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	d.mu.Lock()
	d.trusted = reqCtx.TrustedCaller
	d.headers = maps.Clone(reqCtx.Request.Headers)
	d.rawBody = reqCtx.Request.RawBody
	d.requestSize = reqCtx.RequestSize
	hook := d.onRequestHook
	d.traceID = trace.SpanContextFromContext(ctx).TraceID().String()
	d.baggage = baggage.FromContext(ctx).Member("tenant").Value()
	d.mu.Unlock()
	if hook != nil {
		hook()
	}
	if d.mutate != nil {
		d.mutate(reqCtx, body)
	}
	if d.waitQueue {
		<-ctx.Done()
		d.mu.Lock()
		d.queueDone = true
		d.mu.Unlock()
		return reqCtx, errcommon.Error{
			Code:    errcommon.ServiceUnavailable,
			Msg:     "queue wait cancelled",
			Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonContextCancelled)},
		}
	}
	if d.err != nil {
		return reqCtx, d.err
	}
	reqCtx.TargetPod = d.pod
	reqCtx.TargetEndpoint = net.JoinHostPort(d.pod.Address, d.pod.Port)
	reqCtx.AnswerStatus = d.answer
	reqCtx.IncomingModelName = d.incoming
	reqCtx.TargetModelName = d.target
	reqCtx.FlowControlAdmitted = true
	reqCtx.FlowControlQueueDuration = 7 * time.Millisecond
	for k, v := range d.set {
		reqCtx.Request.Headers[k] = v
	}
	delete(reqCtx.Request.Headers, d.drop)
	if d.evictions != nil {
		ch := make(chan struct{})
		d.evictions.Register(reqCtx.Request.ID, ch)
		d.mu.Lock()
		d.item = &fwkfc.EvictionItem{RequestID: reqCtx.Request.ID, EvictCh: ch}
		d.mu.Unlock()
	}
	return reqCtx, nil
}

func (d *director) HandleResponseHeader(_ context.Context, reqCtx *requestcontrol.RequestContext) *requestcontrol.RequestContext {
	return reqCtx
}

func (d *director) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext {
	if endOfStream {
		d.mu.Lock()
		d.ends++
		d.cause = reqCtx.TerminationCause
		d.grpcStatus = reqCtx.ResponseGRPCStatus
		d.usage = reqCtx.Usage
		d.streamedEvents = reqCtx.StreamedEvents
		d.streamErrStatus = reqCtx.ResponseStreamErrorStatus
		d.responseSize = reqCtx.ResponseSize
		d.firstTokenAt = reqCtx.FirstTokenTimestamp
		d.completedAt = reqCtx.ResponseCompleteTimestamp
		d.mu.Unlock()
	}
	return reqCtx
}

func (d *director) GetRandomEndpoint() *fwkdl.EndpointMetadata {
	return d.pod
}

// ended returns the number of end-of-response calls and the last termination cause.
func (d *director) ended() (int, fwkrh.TerminationCause) {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.ends, d.cause
}

func (d *director) evict(t *testing.T) {
	t.Helper()
	d.mu.Lock()
	item := d.item
	d.mu.Unlock()
	require.NotNil(t, item, "the request was not scheduled")
	evictor := eviction.NewImmediateResponseEvictor()
	evictor.SetRegistry(d.evictions)
	require.NoError(t, evictor.Evict(t.Context(), item))
}

type modelsResponder struct{}

func (modelsResponder) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "models", Name: "models"}
}

func (modelsResponder) Respond(_ context.Context, line *fwkrh.RequestLine, _ []fwkdl.Endpoint) (*fwkrh.LocalResponse, error) {
	if line.Path != "/v1/models" {
		return nil, nil //nolint:nilnil
	}
	return &fwkrh.LocalResponse{Headers: map[string]string{"content-type": "application/json"}, Body: []byte(`{"data":[]}`)}, nil
}

func newRegistry(t *testing.T) *parsing.ParserRegistry {
	t.Helper()
	r := parsing.NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser(), passthrough.NewPassthroughParser()}, logr.Discard())
	methods, err := reqcommon.NewGRPCMethodAllowlist([]string{grpcPath})
	require.NoError(t, err)
	r.SetGRPCMethodAllowlist(methods)
	paths, err := reqcommon.NewHTTPPathAllowlist([]string{opaquePath, wsPath})
	require.NoError(t, err)
	r.SetHTTPPathAllowlist(paths)
	return r
}

func newEngine(t *testing.T, d *director, cfg engine.Config) *engine.Engine {
	t.Helper()
	deps := engine.Dependencies{
		Config:         cfg,
		Director:       d,
		ParserRegistry: newRegistry(t),
		Responders:     []fwkrh.Responder{modelsResponder{}},
	}
	if d.evictions != nil {
		deps.EvictionLookup = d.evictions
	}
	return engine.NewWithDependencies(deps)
}

func podEndpoint(t *testing.T, addr string) *fwkdl.EndpointMetadata {
	t.Helper()
	host, port, err := net.SplitHostPort(addr)
	require.NoError(t, err)
	return &fwkdl.EndpointMetadata{Address: host, Port: port}
}

func newH2CServer(t *testing.T, h http.Handler) *httptest.Server {
	t.Helper()
	srv := httptest.NewUnstartedServer(h)
	srv.Config.Protocols = new(http.Protocols)
	srv.Config.Protocols.SetHTTP1(true)
	srv.Config.Protocols.SetUnencryptedHTTP2(true)
	srv.Start()
	t.Cleanup(srv.Close)
	return srv
}

func h2cTransport(t *testing.T) *http.Transport {
	t.Helper()
	tr := &http.Transport{Protocols: new(http.Protocols)}
	tr.Protocols.SetUnencryptedHTTP2(true)
	t.Cleanup(tr.CloseIdleConnections)
	return tr
}

func newRequest(ctx context.Context, t *testing.T, method, path string, body []byte) *http.Request {
	t.Helper()
	var r io.Reader
	if body != nil {
		r = bytes.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, "http://epp.local"+path, r)
	require.NoError(t, err)
	req.Header.Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
	return req
}

func newGRPCRequest(ctx context.Context, t *testing.T) *http.Request {
	t.Helper()
	req := newRequest(ctx, t, http.MethodPost, grpcPath, []byte{0, 0, 0, 0, 1, 'x'})
	req.Header.Set(reqcommon.HeaderContentType, grpcframe.MediaType)
	req.Header.Set("TE", "trailers")
	return req
}

// countingTransport fails every call and counts them.
type countingTransport struct{ calls atomic.Int32 }

func (c *countingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	c.calls.Add(1)
	if req.Body != nil {
		_ = req.Body.Close()
	}
	return nil, errors.New("pod transport must not be called")
}

func TestRoundTrip_LocalReplies(t *testing.T) {
	t.Parallel()
	saturated := errcommon.Error{
		Code:    errcommon.ResourceExhausted,
		Msg:     "saturated",
		Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonSaturated)},
	}
	noEndpoints := errcommon.Error{
		Code:    errcommon.ServiceUnavailable,
		Msg:     "no endpoints",
		Headers: map[string]string{errcommon.RequestDroppedReasonHeaderKey: string(errcommon.RequestDroppedReasonNoEndpoints)},
	}
	tests := []struct {
		name        string
		grpc        bool
		models      bool
		answer      int
		err         error
		wantStatus  int
		wantGRPC    codes.Code
		wantDropped errcommon.RequestDroppedReason
		wantBody    string
	}{
		{name: "models_get_http", models: true, wantStatus: http.StatusOK, wantBody: `{"data":[]}`},
		{name: "gate_miss_http", answer: http.StatusNoContent, wantStatus: http.StatusNoContent},
		{name: "unclaimed_http", answer: http.StatusPreconditionFailed, wantStatus: http.StatusPreconditionFailed},
		{name: "gate_miss_grpc", grpc: true, answer: http.StatusNoContent, wantStatus: http.StatusOK, wantGRPC: codes.FailedPrecondition},
		{name: "unclaimed_grpc", grpc: true, answer: http.StatusPreconditionFailed, wantStatus: http.StatusOK, wantGRPC: codes.FailedPrecondition},
		{name: "saturated_http", err: saturated, wantStatus: http.StatusTooManyRequests, wantDropped: errcommon.RequestDroppedReasonSaturated},
		{name: "saturated_grpc", grpc: true, err: saturated, wantStatus: http.StatusOK, wantGRPC: codes.ResourceExhausted, wantDropped: errcommon.RequestDroppedReasonSaturated},
		{name: "no_endpoints_http", err: noEndpoints, wantStatus: http.StatusServiceUnavailable, wantDropped: errcommon.RequestDroppedReasonNoEndpoints},
		{name: "no_endpoints_grpc", grpc: true, err: noEndpoints, wantStatus: http.StatusOK, wantGRPC: codes.Unavailable, wantDropped: errcommon.RequestDroppedReasonNoEndpoints},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}, answer: tc.answer, err: tc.err}
			pods := &countingTransport{}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: pods})

			var req *http.Request
			switch {
			case tc.grpc:
				req = newGRPCRequest(t.Context(), t)
			case tc.models:
				req = newRequest(t.Context(), t, http.MethodGet, "/v1/models", nil)
			default:
				req = newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
			}
			resp, err := rt.RoundTrip(req)
			require.NoError(t, err)
			body, err := io.ReadAll(resp.Body)
			require.NoError(t, err)
			require.NoError(t, resp.Body.Close())

			assert.Equal(t, tc.wantStatus, resp.StatusCode)
			assert.Same(t, req, resp.Request)
			assert.Zero(t, pods.calls.Load())
			assert.Equal(t, string(tc.wantDropped), resp.Header.Get(errcommon.RequestDroppedReasonHeaderKey))
			if tc.grpc {
				assert.Equal(t, grpcframe.MediaType, resp.Header.Get(reqcommon.HeaderContentType))
				assert.Equal(t, strconv.Itoa(int(tc.wantGRPC)), resp.Header.Get(grpcframe.HeaderStatus))
				assert.Empty(t, body)
				return
			}
			assert.Empty(t, resp.Header.Get(grpcframe.HeaderStatus))
			if tc.wantBody != "" {
				assert.Equal(t, tc.wantBody, string(body))
			}
		})
	}
}

func TestRoundTrip_DialError(t *testing.T) {
	t.Parallel()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	require.NoError(t, err)
	addr := ln.Addr().String()
	require.NoError(t, ln.Close())

	tests := []struct {
		name string
		grpc bool
	}{
		{name: "http_returns_error"},
		{name: "grpc_returns_unavailable", grpc: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := &director{pod: podEndpoint(t, addr)}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})
			req := newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
			if tc.grpc {
				req = newGRPCRequest(t.Context(), t)
			}
			resp, err := rt.RoundTrip(req)
			if resp != nil {
				require.NoError(t, resp.Body.Close())
			}

			ends, cause := d.ended()
			assert.Equal(t, 1, ends)
			assert.Equal(t, fwkrh.TerminationCauseError, cause)
			if !tc.grpc {
				var opErr *net.OpError
				require.ErrorAs(t, err, &opErr)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, http.StatusOK, resp.StatusCode)
			assert.Equal(t, strconv.Itoa(int(codes.Unavailable)), resp.Header.Get(grpcframe.HeaderStatus))
			assert.Same(t, req, resp.Request)
		})
	}
}

func TestRoundTrip_HeaderConversionAndMutations(t *testing.T) {
	t.Parallel()
	var got http.Header
	var gotHost string
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.Header.Clone()
		gotHost = r.Host
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set(routing.FailedStageHeader, "prefill")
		w.Header().Set(reqcommon.HeaderContentType, reqcommon.ContentTypeJSON)
		_, _ = io.WriteString(w, `{"model":"m","choices":[]}`)
	}))
	t.Cleanup(pod.Close)

	d := &director{
		pod:  podEndpoint(t, pod.Listener.Addr().String()),
		set:  map[string]string{"x-added": "by-plugin"},
		drop: "x-drop",
	}
	rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})
	req := newRequest(t.Context(), t, http.MethodPost, chatPath+"?api-version=1", chatBody)
	req.Header.Add("X-Repeated", "first")
	req.Header.Add("X-Repeated", "last")
	req.Header.Set("X-Drop", "client")
	req.Header.Set("X-Keep", "client")

	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	_, err = io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())

	d.mu.Lock()
	seen := d.headers
	d.mu.Unlock()
	assert.Equal(t, "last", seen["x-repeated"])
	assert.Equal(t, strconv.Itoa(len(chatBody)), seen["content-length"])
	assert.Equal(t, http.MethodPost, seen[":method"])
	assert.Equal(t, chatPath+"?api-version=1", seen[":path"])
	assert.NotContains(t, seen, "X-Keep")

	assert.Equal(t, "by-plugin", got.Get("X-Added"))
	assert.Empty(t, got.Values("X-Drop"))
	assert.Equal(t, []string{"client"}, got.Values("X-Keep"))
	assert.Empty(t, got.Get(metadata.DestinationEndpointKey))
	assert.Equal(t, pod.Listener.Addr().String(), gotHost)

	assert.Empty(t, resp.Header.Get(routing.FailedStageHeader))
	assert.Equal(t, "7", resp.Header.Get(metadata.FlowQueueDurationHeaderKey))
	assert.Same(t, req, resp.Request)
}

func TestRoundTrip_CallerTrust(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name        string
		header      string
		token       string
		wantTrusted bool
	}{
		{name: "signed", header: trustToken, token: trustToken, wantTrusted: true},
		{name: "unsigned", token: trustToken},
		{name: "wrong_token", header: "forged", token: trustToken},
		{name: "no_token_configured", header: trustToken},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var forwarded []string
			pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				forwarded = r.Header.Values(reqcommon.TrustedCallerAuthHeaderKey)
				_, _ = io.WriteString(w, `{}`)
			}))
			t.Cleanup(pod.Close)
			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{TrustToken: tc.token})
			req := newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
			if tc.header != "" {
				req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, tc.header)
			}

			resp, err := rt.RoundTrip(req)
			require.NoError(t, err)
			_, _ = io.ReadAll(resp.Body)
			require.NoError(t, resp.Body.Close())

			d.mu.Lock()
			assert.Equal(t, tc.wantTrusted, d.trusted)
			d.mu.Unlock()
			assert.Empty(t, forwarded)
		})
	}
}

func TestRoundTrip_HeaderTimeoutCoversQueueWait(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}, waitQueue: true}
		pods := &countingTransport{}
		const timeout = 30 * time.Second
		rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: pods, HeaderTimeout: timeout})

		start := time.Now()
		resp, err := rt.RoundTrip(newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)) //nolint:bodyclose // a timeout returns no response

		require.ErrorIs(t, err, ErrResponseHeaderTimeout)
		assert.Nil(t, resp)
		assert.Equal(t, timeout, time.Since(start))
		assert.Zero(t, pods.calls.Load())
		d.mu.Lock()
		assert.True(t, d.queueDone)
		d.mu.Unlock()
	})
}

func TestRoundTrip_HeaderTimeoutCoversStalledUpload(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
		pods := &countingTransport{}
		const timeout = 30 * time.Second
		eng := newEngine(t, d, engine.Config{RequestBodyMemoryLimit: 1 << 20})
		rt := NewRoundTripper(eng, Config{PodTransport: pods, HeaderTimeout: timeout})
		pr, pw := io.Pipe()
		req := newRequest(t.Context(), t, http.MethodPost, chatPath, nil)
		req.Body, req.ContentLength = pr, -1
		go func() { _, _ = pw.Write(chatBody[:10]) }()

		start := time.Now()
		resp, err := rt.RoundTrip(req) //nolint:bodyclose // a timeout returns no response

		require.ErrorIs(t, err, ErrResponseHeaderTimeout)
		assert.Nil(t, resp)
		assert.Equal(t, timeout, time.Since(start))
		assert.Zero(t, pods.calls.Load())
		synctest.Wait()
		assert.Zero(t, eng.RequestBodyBudget().UsedBytes(), "the stalled read releases its reservation")
		_, err = pw.Write([]byte("x"))
		require.ErrorIs(t, err, io.ErrClosedPipe, "the request body is closed")
		assert.Zero(t, eng.RequestBodyBudget().UsedBytes())
	})
}

// blockingTransport holds every call until its context ends.
type blockingTransport struct{}

func (blockingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	<-req.Context().Done()
	return nil, req.Context().Err()
}

func TestRoundTrip_HeaderTimeoutWaitingOnPod(t *testing.T) {
	t.Parallel()
	synctest.Test(t, func(t *testing.T) {
		d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
		const timeout = 30 * time.Second
		rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: blockingTransport{}, HeaderTimeout: timeout})

		start := time.Now()
		resp, err := rt.RoundTrip(newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)) //nolint:bodyclose // a timeout returns no response

		require.ErrorIs(t, err, ErrResponseHeaderTimeout)
		assert.Nil(t, resp)
		assert.Equal(t, timeout, time.Since(start))
		ends, cause := d.ended()
		assert.Equal(t, 1, ends)
		assert.Equal(t, fwkrh.TerminationCauseError, cause, "a hung pod is not a client disconnect")
	})
}

// TestRoundTrip_TraceHeaders sets the global propagator, so it does not run in parallel.
func TestRoundTrip_TraceHeaders(t *testing.T) {
	prev := otel.GetTextMapPropagator()
	otel.SetTextMapPropagator(propagation.NewCompositeTextMapPropagator(propagation.TraceContext{}, propagation.Baggage{}))
	t.Cleanup(func() { otel.SetTextMapPropagator(prev) })

	const wireTraceID, stepTraceID = "4bf92f3577b34da6a3ce929d0e0e4736", "0af7651916cd43dd8448eb211c80319c"
	stepSpan := trace.NewSpanContext(trace.SpanContextConfig{
		TraceID:    trace.TraceID{0x0a, 0xf7, 0x65, 0x19, 0x16, 0xcd, 0x43, 0xdd, 0x84, 0x48, 0xeb, 0x21, 0x1c, 0x80, 0x31, 0x9c},
		SpanID:     trace.SpanID{1},
		TraceFlags: trace.FlagsSampled,
	})
	tests := []struct {
		name        string
		ctxSpan     bool
		wantTraceID string
	}{
		{name: "wire_headers", wantTraceID: wireTraceID},
		{name: "context_span_wins", ctxSpan: true, wantTraceID: stepTraceID},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				_, _ = io.WriteString(w, `{}`)
			}))
			t.Cleanup(pod.Close)
			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{})
			ctx := t.Context()
			if tc.ctxSpan {
				ctx = trace.ContextWithSpanContext(ctx, stepSpan)
			}
			req := newRequest(ctx, t, http.MethodPost, chatPath, chatBody)
			req.Header.Set("Traceparent", "00-"+wireTraceID+"-00f067aa0cc902b7-01")
			req.Header.Set("Baggage", "tenant=acme")

			resp, err := rt.RoundTrip(req)
			require.NoError(t, err)
			_, _ = io.ReadAll(resp.Body)
			require.NoError(t, resp.Body.Close())

			d.mu.Lock()
			defer d.mu.Unlock()
			assert.Equal(t, tc.wantTraceID, d.traceID)
			assert.Equal(t, "acme", d.baggage)
		})
	}
}

func TestRoundTrip_RequestBodyLimits(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name          string
		cfg           engine.Config
		unknownLength bool
		wantStatus    int
	}{
		{name: "declared_length_over_size_limit", cfg: engine.Config{MaxRequestBodySize: 16}, wantStatus: http.StatusRequestEntityTooLarge},
		{name: "unknown_length_over_size_limit", cfg: engine.Config{MaxRequestBodySize: 16}, unknownLength: true, wantStatus: http.StatusRequestEntityTooLarge},
		{name: "declared_length_over_budget", cfg: engine.Config{MaxRequestBodySize: 1 << 10, RequestBodyMemoryLimit: 16}, wantStatus: http.StatusTooManyRequests},
		{name: "unknown_length_over_budget", cfg: engine.Config{MaxRequestBodySize: 1 << 10, RequestBodyMemoryLimit: 16}, unknownLength: true, wantStatus: http.StatusTooManyRequests},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			d := &director{pod: &fwkdl.EndpointMetadata{Address: "10.0.0.1", Port: "8000"}}
			pods := &countingTransport{}
			eng := newEngine(t, d, tc.cfg)
			rt := NewRoundTripper(eng, Config{PodTransport: pods})
			req := newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
			if tc.unknownLength {
				// One byte per read, so the budget holds a partial reservation at the rejection.
				req.Body = io.NopCloser(iotest.OneByteReader(bytes.NewReader(chatBody)))
				req.ContentLength, req.GetBody = -1, nil
			}

			resp, err := rt.RoundTrip(req)
			require.NoError(t, err)
			require.NoError(t, resp.Body.Close())

			assert.Equal(t, tc.wantStatus, resp.StatusCode)
			assert.Zero(t, pods.calls.Load())
			if budget := eng.RequestBodyBudget(); budget != nil {
				assert.Zero(t, budget.UsedBytes())
			}
		})
	}
}

func TestRoundTrip_EvictionBeforeResponseHeaders(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		grpc bool
	}{
		{name: "http_429"},
		{name: "grpc_resource_exhausted", grpc: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			arrived := make(chan struct{})
			podCancelled := make(chan struct{})
			pod := newH2CServer(t, http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				close(arrived)
				<-r.Context().Done()
				close(podCancelled)
			}))
			d := &director{pod: podEndpoint(t, pod.Listener.Addr().String()), evictions: eviction.NewEvictionRegistry()}
			rt := NewRoundTripper(newEngine(t, d, engine.Config{}), Config{PodTransport: h2cTransport(t)})
			req := newRequest(t.Context(), t, http.MethodPost, chatPath, chatBody)
			if tc.grpc {
				req = newGRPCRequest(t.Context(), t)
			}

			type result struct {
				resp *http.Response
				err  error
			}
			done := make(chan result, 1)
			go func() {
				resp, err := rt.RoundTrip(req) //nolint:bodyclose // closed after the result is received
				done <- result{resp, err}
			}()
			<-arrived
			d.evict(t)
			res := <-done
			<-podCancelled

			require.NoError(t, res.err)
			require.NoError(t, res.resp.Body.Close())
			assert.Equal(t, string(errcommon.RequestDroppedReasonEvicted), res.resp.Header.Get(errcommon.RequestDroppedReasonHeaderKey))
			if tc.grpc {
				assert.Equal(t, http.StatusOK, res.resp.StatusCode)
				assert.Equal(t, strconv.Itoa(int(codes.ResourceExhausted)), res.resp.Header.Get(grpcframe.HeaderStatus))
			} else {
				assert.Equal(t, http.StatusTooManyRequests, res.resp.StatusCode)
			}
			_, cause := d.ended()
			assert.Equal(t, fwkrh.TerminationCauseEvicted, cause)
		})
	}
}

func TestReadBody_BufferCapacity(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name          string
		size          int
		maxBodySize   int
		unknownLength bool
		wantCap       int
	}{
		{name: "declared_length", size: 3 << 20, wantCap: 3 << 20},
		{name: "unknown_length_fills_buffer", size: 2 << 20, unknownLength: true, wantCap: 2 << 20},
		{name: "unknown_length_at_size_limit", size: 3 << 20, maxBodySize: 3 << 20, unknownLength: true, wantCap: 3<<20 + 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			eng := engine.NewWithDependencies(engine.Dependencies{Config: engine.Config{MaxRequestBodySize: tc.maxBodySize}})
			data := make([]byte, tc.size)
			for i := range data {
				data[i] = byte(i % 251)
			}
			req := &http.Request{Body: io.NopCloser(bytes.NewReader(data)), ContentLength: int64(tc.size)}
			if tc.unknownLength {
				req.ContentLength = -1
			}

			r := readBody(t.Context(), eng, req)
			require.NoError(t, r.engineErr)
			require.NoError(t, r.readErr)

			assert.Len(t, r.body, tc.size)
			assert.True(t, bytes.Equal(data, r.body), "body contents differ")
			assert.Equal(t, tc.wantCap, cap(r.body))
		})
	}
}

func TestReadBody_DeclaredLengthOverSizeLimit(t *testing.T) {
	t.Parallel()
	const limit = 2 << 20
	eng := engine.NewWithDependencies(engine.Dependencies{Config: engine.Config{MaxRequestBodySize: limit}})
	req := &http.Request{Body: io.NopCloser(bytes.NewReader(bytes.Repeat([]byte("x"), 3<<20))), ContentLength: 3 << 20}

	r := readBody(t.Context(), eng, req)
	var engineErr errcommon.Error
	require.ErrorAs(t, r.engineErr, &engineErr)
	assert.Equal(t, errcommon.PayloadTooLarge, engineErr.Code)
	assert.Equal(t, limit+1, cap(r.body))
}

func TestReadBody_ZeroContentLength(t *testing.T) {
	t.Parallel()
	const limit = 64 << 10
	eng := engine.NewWithDependencies(engine.Dependencies{Config: engine.Config{MaxRequestBodySize: limit}})

	t.Run("nil_and_no_body", func(t *testing.T) {
		for _, body := range []io.ReadCloser{nil, http.NoBody} {
			r := readBody(t.Context(), eng, &http.Request{Body: body, ContentLength: 0})
			require.NoError(t, r.engineErr)
			require.NoError(t, r.readErr)
			assert.Empty(t, r.body)
			assert.Zero(t, cap(r.body))
		}
	})

	t.Run("empty_reader", func(t *testing.T) {
		r := readBody(t.Context(), eng, &http.Request{Body: io.NopCloser(bytes.NewReader(nil)), ContentLength: 0})
		require.NoError(t, r.engineErr)
		require.NoError(t, r.readErr)
		assert.Empty(t, r.body)
		assert.Zero(t, cap(r.body))
	})

	t.Run("non_empty_over_limit_caps_buffer", func(t *testing.T) {
		payload := bytes.Repeat([]byte("a"), limit+1024)
		r := readBody(t.Context(), eng, &http.Request{Body: io.NopCloser(bytes.NewReader(payload)), ContentLength: 0})
		var engineErr errcommon.Error
		require.ErrorAs(t, r.engineErr, &engineErr)
		assert.Equal(t, errcommon.PayloadTooLarge, engineErr.Code)
		assert.LessOrEqual(t, cap(r.body), limit+1)
	})
}

// TestReadBody_SingleJumpAndSpoofedContentLength measures heap allocations, so
// it does not run in parallel.
func TestReadBody_SingleJumpAndSpoofedContentLength(t *testing.T) {
	const declared = 64 << 20
	eng := engine.NewWithDependencies(engine.Dependencies{
		Config: engine.Config{
			MaxRequestBodySize:     128 << 20,
			RequestBodyMemoryLimit: 256 << 20,
		},
	})

	t.Run("honest_64mib_single_jump", func(t *testing.T) {
		data := make([]byte, declared)
		data[0] = 'A'
		data[maxPrealloc] = 'M'
		data[declared-1] = 'Z'

		res := testing.Benchmark(func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				req := &http.Request{Body: io.NopCloser(bytes.NewReader(data)), ContentLength: declared}
				r := readBody(b.Context(), eng, req)
				if r.engineErr != nil || r.readErr != nil {
					b.Fatalf("readBody error: %v %v", r.engineErr, r.readErr)
				}
				if len(r.body) != declared || cap(r.body) != declared {
					b.Fatalf("len=%d cap=%d, want %d", len(r.body), cap(r.body), declared)
				}
				if r.body[0] != 'A' || r.body[maxPrealloc] != 'M' || r.body[declared-1] != 'Z' {
					b.Fatal("body contents corrupted")
				}
				eng.RequestBodyBudget().Release(r.reserved)
			}
		})
		allocBytes := res.AllocedBytesPerOp()
		// 1 MiB initial prealloc + 64 MiB single jump (~65 MiB), not ~127 MiB from doubling.
		assert.LessOrEqual(t, allocBytes, int64(66<<20), "honest 64 MiB body should allocate ~65 MiB, got %d", allocBytes)
		assert.Zero(t, eng.RequestBodyBudget().UsedBytes())
	})

	t.Run("spoofed_64mib_with_10_bytes", func(t *testing.T) {
		data := []byte("0123456789")
		res := testing.Benchmark(func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				req := &http.Request{Body: io.NopCloser(bytes.NewReader(data)), ContentLength: declared}
				r := readBody(b.Context(), eng, req)
				if r.engineErr != nil || r.readErr != nil || len(r.body) != len(data) {
					b.Fatalf("readBody: %v %v len=%d", r.engineErr, r.readErr, len(r.body))
				}
				if cap(r.body) > maxPrealloc {
					b.Fatalf("cap=%d exceeds maxPrealloc=%d", cap(r.body), maxPrealloc)
				}
				eng.RequestBodyBudget().Release(r.reserved)
			}
		})
		assert.LessOrEqual(t, res.AllocedBytesPerOp(), int64(maxPrealloc+4096))
		assert.Zero(t, eng.RequestBodyBudget().UsedBytes())
	})

	t.Run("spoofed_64mib_with_exact_max_prealloc", func(t *testing.T) {
		data := bytes.Repeat([]byte("x"), maxPrealloc)
		req := &http.Request{Body: io.NopCloser(bytes.NewReader(data)), ContentLength: declared}
		r := readBody(t.Context(), eng, req)
		require.NoError(t, r.engineErr)
		require.NoError(t, r.readErr)
		assert.Len(t, r.body, maxPrealloc)
		assert.Equal(t, maxPrealloc, cap(r.body))
		eng.RequestBodyBudget().Release(r.reserved)
	})
}

func TestIsInMemoryBody(t *testing.T) {
	t.Parallel()
	pr, pw := io.Pipe()
	t.Cleanup(func() {
		_ = pr.Close()
		_ = pw.Close()
	})
	tests := []struct {
		name string
		body io.Reader
		want bool
	}{
		{name: "nil", body: nil, want: true},
		{name: "no_body", body: http.NoBody, want: true},
		{name: "bytes_reader", body: bytes.NewReader(chatBody), want: true},
		{name: "bytes_buffer", body: bytes.NewBuffer(chatBody), want: true},
		{name: "strings_reader", body: strings.NewReader("hi"), want: true},
		{name: "nopcloser_bytes_reader", body: io.NopCloser(bytes.NewReader(chatBody)), want: true},
		{name: "nopcloser_bytes_buffer", body: io.NopCloser(bytes.NewBuffer(chatBody)), want: true},
		{name: "nopcloser_strings_reader", body: io.NopCloser(strings.NewReader("hi")), want: true},
		{name: "pipe_reader", body: pr, want: false},
		{name: "nopcloser_one_byte_reader", body: io.NopCloser(iotest.OneByteReader(bytes.NewReader(chatBody))), want: false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			assert.Equal(t, tc.want, isInMemoryBody(tc.body))
		})
	}
}

func TestLowerHeaderKey(t *testing.T) {
	canonical := []string{
		"Content-Type", "Content-Length", "Content-Encoding",
		"Accept", "Accept-Encoding", "Authorization", "User-Agent", "Host",
		"Connection", "Upgrade", "Te", "Date", "Server", "Cache-Control",
		"Transfer-Encoding", "Retry-After",
		"X-Request-Id", "X-Forwarded-For", "X-Forwarded-Proto", "X-Forwarded-Host",
		"X-B3-Traceid", "X-B3-Spanid", "X-B3-Parentspanid", "X-B3-Sampled", "X-B3-Flags",
		"Traceparent", "Tracestate", "Baggage",
		"Grpc-Status", "Grpc-Message", "Grpc-Encoding",
		"X-Llm-D-Trusted-Caller-Auth", "X-Llm-D-Trusted-Routing-Auth",
		"X-Llm-D-Epp-Profile", "X-Llm-D-Disagg-Revision",
		"X-Llm-D-Revision-Decision-Id", "X-Llm-D-Peer-Topology",
		"X-Llm-D-Unsanitized-Body", "X-Llm-D-Inference-Objective",
		"X-Llm-D-Inference-Fairness-Id", "X-Llm-D-User-Id",
		"X-Llm-D-Inference-Ttl", "X-Llm-D-Model-Name-Rewrite",
		"X-Llm-D-Slo-Ttft-Ms", "X-Llm-D-Slo-Tpot-Ms",
		"X-Llm-D-Flow-Queue-Duration-Ms", "X-Llm-D-Prefiller-Host-Port",
		"X-Llm-D-Encoder-Hosts-Ports", "X-Llm-D-Kv-Cache-Prefill-P2p-Host-Port",
		"X-Llm-D-Kv-Cache-Source-P2p-Host-Port", "X-Llm-D-Prefiller-Data-Parallel-Rank",
		"X-Llm-D-Pin-Host-Port", "X-Llm-D-Failed-Stage", "X-Llm-D-Request-Dropped-Reason",
	}
	for _, k := range canonical {
		assert.Equal(t, http.CanonicalHeaderKey(k), k, "key %q must be canonical", k)
		assert.Equal(t, strings.ToLower(k), lowerHeaderKey(k))
	}
	allocs := testing.AllocsPerRun(100, func() {
		for _, k := range canonical {
			_ = lowerHeaderKey(k)
		}
	})
	assert.Zero(t, allocs, "canonical headers must not allocate on lowercasing")
	assert.Equal(t, "x-custom-header", lowerHeaderKey("X-Custom-Header"))
	assert.Equal(t, "already-lower", lowerHeaderKey("already-lower"))
}

func BenchmarkReadBody(b *testing.B) {
	for _, tc := range []struct {
		name          string
		size          int
		unknownLength bool
	}{
		{name: "declared_16mib", size: 16 << 20},
		{name: "declared_64mib", size: 64 << 20},
		{name: "unknown_64mib", size: 64 << 20, unknownLength: true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			eng := engine.NewWithDependencies(engine.Dependencies{Config: engine.Config{MaxRequestBodySize: 128 << 20, RequestBodyMemoryLimit: 256 << 20}})
			data := bytes.Repeat([]byte("x"), tc.size)
			b.ReportAllocs()
			for b.Loop() {
				req := &http.Request{Body: io.NopCloser(bytes.NewReader(data)), ContentLength: int64(tc.size)}
				if tc.unknownLength {
					req.ContentLength = -1
				}
				r := readBody(b.Context(), eng, req)
				if r.engineErr != nil || r.readErr != nil || len(r.body) != tc.size {
					b.Fatalf("readBody: %v %v %d", r.engineErr, r.readErr, len(r.body))
				}
				eng.RequestBodyBudget().Release(r.reserved)
			}
		})
	}
}

func TestRoundTrip_SingleSegmentZeroCopyAndNoDuplicateBudget(t *testing.T) {
	t.Parallel()
	var gotBody []byte
	var gotCL int64
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotCL = r.ContentLength
		var err error
		gotBody, err = io.ReadAll(r.Body)
		require.NoError(t, err)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[]}`))
	}))
	defer pod.Close()

	// Set RequestBodyMemoryLimit smaller than payload to prove single-segment
	// bodies do not take a duplicate budget reservation.
	payload := append(append([]byte(`{"model":"m","messages":[{"role":"user","content":"`), bytes.Repeat([]byte("a"), 8192)...), []byte(`"}]}`)...)
	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	eng := newEngine(t, d, engine.Config{
		MaxRequestBodySize:     len(payload) + 1024,
		RequestBodyMemoryLimit: 128,
	})
	var budgetDuringHandle int64 = -1
	d.onRequestHook = func() {
		budgetDuringHandle = eng.RequestBodyBudget().UsedBytes()
	}

	rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport})
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://gateway"+chatPath, nil)
	require.NoError(t, err)
	reqcommon.SetSegmentedBody(req, [][]byte{payload})

	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	_, err = io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())

	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, int64(len(payload)), gotCL)
	require.Equal(t, payload, gotBody)
	require.Equal(t, int64(0), budgetDuringHandle, "single-segment body must not reserve duplicate body budget")
	require.Equal(t, int64(0), eng.RequestBodyBudget().UsedBytes())
	d.mu.Lock()
	raw := d.rawBody
	d.mu.Unlock()
	require.Len(t, raw, len(payload))
	require.Same(t, &payload[0], &raw[0], "single-segment body must alias caller slice with zero copy")
}

func TestRoundTrip_SegmentedBodyEnforcesMaxRequestBodySize(t *testing.T) {
	t.Parallel()
	d := &director{pod: &fwkdl.EndpointMetadata{Address: "127.0.0.1", Port: "8080"}}
	eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 32})
	rt := NewRoundTripper(eng, Config{})

	for _, tc := range []struct {
		name string
		segs [][]byte
	}{
		{name: "single_segment", segs: [][]byte{chatBody}},
		{name: "multi_segment", segs: [][]byte{chatBody[:16], chatBody[16:]}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://gateway"+chatPath, nil)
			require.NoError(t, err)
			reqcommon.SetSegmentedBody(req, tc.segs)

			resp, err := rt.RoundTrip(req)
			require.NoError(t, err)
			_ = resp.Body.Close()
			require.Equal(t, http.StatusRequestEntityTooLarge, resp.StatusCode)
		})
	}
}

func TestRoundTrip_MultiSegmentJoinsUnderBudgetAndReplaysSegments(t *testing.T) {
	t.Parallel()
	var gotBody []byte
	var gotCL int64
	var budgetAtUpstream int64 = -1
	var eng *engine.Engine
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		budgetAtUpstream = eng.RequestBodyBudget().UsedBytes()
		gotCL = r.ContentLength
		var err error
		gotBody, err = io.ReadAll(r.Body)
		require.NoError(t, err)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[]}`))
	}))
	defer pod.Close()

	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	eng = newEngine(t, d, engine.Config{
		MaxRequestBodySize:     1 << 20,
		RequestBodyMemoryLimit: 1 << 20,
	})
	var budgetDuringHandle int64 = -1
	d.onRequestHook = func() {
		budgetDuringHandle = eng.RequestBodyBudget().UsedBytes()
	}

	rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport})
	segs := [][]byte{
		[]byte(`{"model":"client-model",`),
		[]byte(`"messages":[{"role":"user","content":"hi"}]}`),
	}
	req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://gateway"+chatPath, nil)
	require.NoError(t, err)
	total := reqcommon.SetSegmentedBody(req, segs)

	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	_, err = io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())

	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, total, gotCL)
	require.Equal(t, chatBody, gotBody)
	require.Equal(t, total, budgetDuringHandle, "joined multi-segment body must reserve budget during parse")
	require.Equal(t, int64(0), budgetAtUpstream, "joined copy must be released before upstream send when GetBody replays segments")
	require.Equal(t, int64(0), eng.RequestBodyBudget().UsedBytes())
}

func TestRoundTrip_ParsedRequestZeroJoinMultiSegment(t *testing.T) {
	t.Parallel()
	var gotBody []byte
	var gotCL int64
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotCL = r.ContentLength
		var err error
		gotBody, err = io.ReadAll(r.Body)
		require.NoError(t, err)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[]}`))
	}))
	defer pod.Close()

	d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
	eng := newEngine(t, d, engine.Config{
		MaxRequestBodySize: 1 << 20,
		// Smaller than the multi-segment body: proves parsed reuse neither joins
		// segments nor reserves duplicate body budget.
		RequestBodyMemoryLimit: 16,
	})
	var budgetDuringHandle int64 = -1
	var rawBodyDuringHandle []byte
	d.onRequestHook = func() {
		budgetDuringHandle = eng.RequestBodyBudget().UsedBytes()
		rawBodyDuringHandle = d.rawBody
	}

	const trustToken = "in-process-trust"
	rt := NewRoundTripper(eng, Config{
		PodTransport: pod.Client().Transport,
		TrustToken:   trustToken,
	})

	parsedMap := map[string]any{
		"model":    "client-model",
		"messages": json.RawMessage(`[{"role":"user","content":"hi"}]`),
	}
	segs := [][]byte{
		[]byte(`{"model":"client-model",`),
		[]byte(`"messages":[{"role":"user","content":"hi"}]}`),
	}
	total := reqcommon.SegmentsLen(segs)
	ctx := reqcommon.WithParsedRequestBody(t.Context(), &reqcommon.ParsedRequestBody{
		Payload:  parsedMap,
		WireSize: total,
	})
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, nil)
	require.NoError(t, err)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)
	reqcommon.SetSegmentedBody(req, segs)

	resp, err := rt.RoundTrip(req)
	require.NoError(t, err)
	_, err = io.ReadAll(resp.Body)
	require.NoError(t, err)
	require.NoError(t, resp.Body.Close())

	require.Equal(t, http.StatusOK, resp.StatusCode)
	require.Equal(t, total, gotCL)
	require.Equal(t, chatBody, gotBody)
	require.Equal(t, int64(0), budgetDuringHandle, "parsed reuse must not reserve body budget")
	require.Nil(t, rawBodyDuringHandle, "parsed reuse must not join multi-segment body into RawBody")
	require.Equal(t, int64(0), eng.RequestBodyBudget().UsedBytes())
}

func TestRoundTrip_ParsedRequestFallbackAndSizeLimit(t *testing.T) {
	t.Parallel()
	var gotBody []byte
	pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var err error
		gotBody, err = io.ReadAll(r.Body)
		require.NoError(t, err)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[]}`))
	}))
	defer pod.Close()

	const trustToken = "in-process-trust"
	parsedMap := map[string]any{
		"model":    "client-model",
		"messages": json.RawMessage(`[{"role":"user","content":"hi"}]`),
	}

	t.Run("untrusted_falls_back_to_OnRequestBody", func(t *testing.T) {
		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 20})
		rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport, TrustToken: trustToken})

		ctx := reqcommon.WithParsedRequestBody(t.Context(), &reqcommon.ParsedRequestBody{
			Payload:  parsedMap,
			WireSize: int64(len(chatBody)),
		})
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, nil)
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		reqcommon.SetSegmentedBody(req, [][]byte{chatBody})

		resp, err := rt.RoundTrip(req)
		require.NoError(t, err)
		_, _ = io.ReadAll(resp.Body)
		_ = resp.Body.Close()

		require.Equal(t, http.StatusOK, resp.StatusCode)
		require.Equal(t, chatBody, gotBody)
		require.NotNil(t, d.rawBody, "untrusted caller must fall back to OnRequestBody")
	})

	t.Run("oversized_parsed_request_returns_413", func(t *testing.T) {
		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		eng := newEngine(t, d, engine.Config{MaxRequestBodySize: len(chatBody) - 1})
		rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport, TrustToken: trustToken})

		ctx := reqcommon.WithParsedRequestBody(t.Context(), &reqcommon.ParsedRequestBody{
			Payload:  parsedMap,
			WireSize: int64(len(chatBody)),
		})
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, nil)
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)
		reqcommon.SetSegmentedBody(req, [][]byte{chatBody})

		resp, err := rt.RoundTrip(req)
		require.NoError(t, err)
		_ = resp.Body.Close()
		require.Equal(t, http.StatusRequestEntityTooLarge, resp.StatusCode)
	})

	t.Run("mutated_parsed_request_forwards_new_body_without_mutating_caller_map", func(t *testing.T) {
		var mutatedGotBody []byte
		var mutatedGotCL int64
		mutPod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mutatedGotCL = r.ContentLength
			var err error
			mutatedGotBody, err = io.ReadAll(r.Body)
			require.NoError(t, err)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"choices":[]}`))
		}))
		defer mutPod.Close()

		d := &director{
			pod: podEndpoint(t, mutPod.Listener.Addr().String()),
			mutate: func(reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) {
				body.MutatePayloadMap(func(m fwkrequest.PayloadMap) {
					m["model"] = "rewritten-model"
				})
				raw, err := body.WirePayload().(fwkrequest.Marshaler).Marshal()
				require.NoError(t, err)
				reqCtx.Request.RawBody = raw
				reqCtx.RequestSize = len(raw)
			},
		}
		eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 20})
		rt := NewRoundTripper(eng, Config{PodTransport: mutPod.Client().Transport, TrustToken: trustToken})

		sharedMap := map[string]any{
			"model":    "client-model",
			"messages": json.RawMessage(`[{"role":"user","content":"hi"}]`),
		}
		ctx := reqcommon.WithParsedRequestBody(t.Context(), &reqcommon.ParsedRequestBody{
			Payload:  sharedMap,
			WireSize: int64(len(chatBody)),
		})
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, nil)
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)
		reqcommon.SetSegmentedBody(req, [][]byte{chatBody})

		resp, err := rt.RoundTrip(req)
		require.NoError(t, err)
		_, _ = io.ReadAll(resp.Body)
		_ = resp.Body.Close()

		require.Equal(t, http.StatusOK, resp.StatusCode)
		require.Equal(t, int64(len(mutatedGotBody)), mutatedGotCL)
		var wire map[string]any
		require.NoError(t, json.Unmarshal(mutatedGotBody, &wire))
		require.Equal(t, "rewritten-model", wire["model"])
		require.Equal(t, "client-model", sharedMap["model"], "caller map must remain unchanged")
	})
}

func TestRoundTripper_SSEResponseObserver(t *testing.T) {
	t.Run("prompt_token_parity_reverse_proxy_with_unterminated_tail", func(t *testing.T) {
		// Final usage line has no trailing newline so usage.NewResponseWriter buffers
		// it until Close() triggers obs.Flush(), then finalize() flushes to client.
		stream := "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
			`data: {"id":"1","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":20,"total_tokens":120,"prompt_tokens_details":{"cached_tokens":35}}}`

		pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, stream)
		}))
		defer pod.Close()

		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 20})
		rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport, TrustToken: trustToken})

		obs := reqcommon.NewSSEResponseObserver()
		ctx := reqcommon.WithSSEResponseObserver(t.Context(), obs)
		targetURL, err := url.Parse("http://gateway")
		require.NoError(t, err)
		rp := httputil.NewSingleHostReverseProxy(targetURL)
		rp.Transport = rt

		rec := httptest.NewRecorder()
		prefillCached := 90
		rw, finalize := usage.NewResponseWriter(rec, usage.Options{
			CachedTokens: &prefillCached,
			SSEObserver:  obs,
		}, true)

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, bytes.NewReader(chatBody))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)

		rp.ServeHTTP(rw, req)
		require.NoError(t, finalize())

		require.Contains(t, rec.Body.String(), `"cached_tokens":90`)
		d.mu.Lock()
		defer d.mu.Unlock()
		require.Equal(t, 1, d.ends)
		require.Equal(t, 2, d.streamedEvents)
		require.Equal(t, 100, d.usage.PromptTokens)
		require.Equal(t, 20, d.usage.CompletionTokens)
		require.Equal(t, 120, d.usage.TotalTokens)
		require.NotNil(t, d.usage.PromptTokenDetails)
		require.Equal(t, 35, d.usage.PromptTokenDetails.CachedTokens, "EPP must observe pre-rewrite worker cached tokens")
		require.Equal(t, len(stream), d.responseSize)
		require.False(t, d.firstTokenAt.IsZero())
		require.False(t, d.completedAt.IsZero())
	})

	t.Run("force_stream_scanner_breaks_on_done_and_drains_on_close", func(t *testing.T) {
		stream := "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n" +
			"data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":8,\"total_tokens\":48}}\n\n" +
			"data: [DONE]\n\n"

		pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)
			// Write [DONE] and trailing newline in separate flushes so scanner stops
			// before EOF and Close() drains the trailing whitespace.
			idx := strings.Index(stream, "[DONE]\n") + len("[DONE]\n")
			_, _ = io.WriteString(w, stream[:idx])
			if flusher != nil {
				flusher.Flush()
			}
			_, _ = io.WriteString(w, stream[idx:])
		}))
		defer pod.Close()

		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 20})
		rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport, TrustToken: trustToken})

		obs := reqcommon.NewSSEResponseObserver()
		ctx := reqcommon.WithSSEResponseObserver(t.Context(), obs)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, bytes.NewReader(chatBody))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)

		resp, err := rt.RoundTrip(req)
		require.NoError(t, err)
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			payload, ok := reqcommon.SSEDataPayload(scanner.Bytes())
			if !ok {
				continue
			}
			payload = bytes.TrimSpace(payload)
			if len(payload) == 0 {
				continue
			}
			if reqcommon.SSEIsDone(payload) {
				break
			}
			obs.RecordDataEvent()
			var frame map[string]any
			require.NoError(t, json.Unmarshal(payload, &frame))
			if block, ok := frame["usage"].(map[string]any); ok {
				obs.RecordUsageBlock(block, "", "")
			}
		}
		require.NoError(t, resp.Body.Close())

		d.mu.Lock()
		defer d.mu.Unlock()
		require.Equal(t, 1, d.ends)
		require.Empty(t, d.cause, "natural completion leaves TerminationCause empty")
		require.Equal(t, 2, d.streamedEvents)
		require.Equal(t, 40, d.usage.PromptTokens)
		require.Equal(t, 8, d.usage.CompletionTokens)
		require.Equal(t, 48, d.usage.TotalTokens)
	})

	t.Run("force_stream_early_close_on_mid_stream_error_syncs_status", func(t *testing.T) {
		pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			flusher, _ := w.(http.Flusher)
			_, _ = io.WriteString(w, "data: {\"error\":{\"code\":503,\"message\":\"overloaded\"}}\n\n")
			if flusher != nil {
				flusher.Flush()
			}
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
		}))
		defer pod.Close()

		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 20})
		rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport, TrustToken: trustToken})

		obs := reqcommon.NewSSEResponseObserver()
		ctx := reqcommon.WithSSEResponseObserver(t.Context(), obs)
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://gateway"+chatPath, bytes.NewReader(chatBody))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)

		resp, err := rt.RoundTrip(req)
		require.NoError(t, err)
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			payload, ok := reqcommon.SSEDataPayload(scanner.Bytes())
			if !ok {
				continue
			}
			obs.RecordDataEvent()
			if status := reqcommon.SSEPayloadErrorStatus(payload); status != 0 {
				obs.RecordStreamError(status)
				break
			}
		}
		require.NoError(t, resp.Body.Close())

		d.mu.Lock()
		defer d.mu.Unlock()
		require.Equal(t, 1, d.ends)
		require.Equal(t, 503, d.streamErrStatus)
		require.Equal(t, 1, d.streamedEvents)
	})

	t.Run("normal_streaming_decode_without_observer_keeps_epp_parsing", func(t *testing.T) {
		stream := "data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
			"data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":77,\"completion_tokens\":11,\"total_tokens\":88,\"prompt_tokens_details\":{\"cached_tokens\":22}}}\n\n" +
			"data: [DONE]\n\n"

		pod := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, stream)
		}))
		defer pod.Close()

		d := &director{pod: podEndpoint(t, pod.Listener.Addr().String())}
		eng := newEngine(t, d, engine.Config{MaxRequestBodySize: 1 << 20})
		rt := NewRoundTripper(eng, Config{PodTransport: pod.Client().Transport, TrustToken: trustToken})

		req, err := http.NewRequestWithContext(t.Context(), http.MethodPost, "http://gateway"+chatPath, bytes.NewReader(chatBody))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(reqcommon.TrustedCallerAuthHeaderKey, trustToken)

		resp, err := rt.RoundTrip(req)
		require.NoError(t, err)
		_, err = io.ReadAll(resp.Body)
		require.NoError(t, err)
		require.NoError(t, resp.Body.Close())

		d.mu.Lock()
		defer d.mu.Unlock()
		require.Equal(t, 1, d.ends)
		require.Equal(t, 2, d.streamedEvents)
		require.Equal(t, 77, d.usage.PromptTokens)
		require.Equal(t, 11, d.usage.CompletionTokens)
		require.Equal(t, 88, d.usage.TotalTokens)
		require.NotNil(t, d.usage.PromptTokenDetails)
		require.Equal(t, 22, d.usage.PromptTokenDetails.CachedTokens)
	})
}
