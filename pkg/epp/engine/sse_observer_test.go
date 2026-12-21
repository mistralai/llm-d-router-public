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

package engine

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/require"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/common/usage"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/sglanghttp"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

type countingResponseParser struct {
	fwkrh.Parser
	parseResponseCalls atomic.Int64
}

func (p *countingResponseParser) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "counting-custom-parser", Name: "counting"}
}

func (p *countingResponseParser) ParseResponse(ctx context.Context, responseBytes []byte, headers map[string]string, endOfStream bool) (*fwkrh.ParsedResponse, error) {
	p.parseResponseCalls.Add(1)
	return p.Parser.ParseResponse(ctx, responseBytes, headers, endOfStream)
}

type responseRecordingDirector struct {
	noopDirector
	pod           *fwkdl.EndpointMetadata
	bodyCalls     int
	endOfStreamOK bool
	finalUsage    int
	finalEvents   int
	finalErrCode  int
	finalCause    fwkrh.TerminationCause
}

func (d *responseRecordingDirector) HandleResponseBody(_ context.Context, reqCtx *requestcontrol.RequestContext, endOfStream bool) *requestcontrol.RequestContext {
	d.bodyCalls++
	if endOfStream {
		d.endOfStreamOK = true
		d.finalUsage = reqCtx.Usage.PromptTokens
		d.finalEvents = reqCtx.StreamedEvents
		d.finalErrCode = reqCtx.ResponseStreamErrorStatus
		d.finalCause = reqCtx.TerminationCause
	}
	return reqCtx
}

func newTestSSEParserRegistry(t *testing.T, parser fwkrh.Parser) *parsing.ParserRegistry {
	t.Helper()
	return parsing.NewParserRegistry([]fwkrh.Parser{parser}, logr.Discard())
}

func TestSession_SSEResponseObserver_Parity(t *testing.T) {
	cases := []struct {
		name   string
		path   string
		parser fwkrh.Parser
		chunks []string
	}{
		{
			name:   "openai_chat_completions",
			path:   "/v1/chat/completions",
			parser: openai.NewOpenAIParser(),
			chunks: []string{
				"data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"hel\"}}]}\n\n",
				"data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
				"data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":25,\"total_tokens\":125,\"prompt_tokens_details\":{\"cached_tokens\":60}}}\n\n",
				"data: [DONE]\n\n",
			},
		},
		{
			name:   "openai_explicit_zero_cached_tokens",
			path:   "/v1/chat/completions",
			parser: openai.NewOpenAIParser(),
			chunks: []string{
				"data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":50,\"completion_tokens\":10,\"total_tokens\":60,\"prompt_tokens_details\":{\"cached_tokens\":0}}}\n\n",
				"data: [DONE]\n\n",
			},
		},
		{
			name:   "openai_responses",
			path:   "/v1/responses",
			parser: openai.NewOpenAIParser(),
			chunks: []string{
				"data: {\"type\":\"response.in_progress\",\"response\":{\"usage\":{\"input_tokens\":5}}}\n\n",
				"data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n",
				"data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":80,\"output_tokens\":15,\"total_tokens\":95,\"input_tokens_details\":{\"cached_tokens\":30}}}}\n\n",
			},
		},
		{
			name:   "anthropic_messages",
			path:   "/v1/messages",
			parser: anthropic.NewAnthropicParser(),
			chunks: []string{
				"data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":12,\"cache_read_input_tokens\":40,\"cache_creation_input_tokens\":8,\"output_tokens\":1}}}\n\n",
				"data: {\"type\":\"content_block_delta\",\"delta\":{\"text\":\"ok\"}}\n\n",
				"data: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":19}}\n\n",
			},
		},
		{
			name:   "vllm_generate",
			path:   reqcommon.PathVLLMGenerate,
			parser: vllmhttp.NewVllmHTTPParser(),
			chunks: []string{
				"data: {\"text\":\"hi\"}\n\n",
				"data: {\"usage\":{\"prompt_tokens\":33,\"completion_tokens\":7,\"total_tokens\":40}}\n\n",
				"data: [DONE]\n\n",
			},
		},
		{
			name:   "mid_stream_error_with_eof",
			path:   "/v1/chat/completions",
			parser: openai.NewOpenAIParser(),
			chunks: []string{
				"data: {\"id\":\"1\",\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",
				"data: {\"error\":{\"code\":503,\"message\":\"overloaded\"}}\n\n",
				"data: [DONE]\n\n",
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			run := func(withObserver bool) (*Session, *responseRecordingDirector, ResponseHeaderAction) {
				dir := &responseRecordingDirector{}
				reg := newTestSSEParserRegistry(t, tc.parser)
				ctx := context.Background()
				var obs *reqcommon.SSEResponseObserver
				var rec *httptest.ResponseRecorder
				var rw http.ResponseWriter
				var finalize func() error
				if withObserver {
					obs = reqcommon.NewSSEResponseObserver()
					ctx = reqcommon.WithSSEResponseObserver(ctx, obs)
					rec = httptest.NewRecorder()
					rw, finalize = usage.NewResponseWriter(rec, usage.Options{SSEObserver: obs}, true)
				}

				sess := NewSession(ctx, SessionDeps{
					Director:       dir,
					ParserRegistry: reg,
				})
				_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
					Method:        http.MethodPost,
					Path:          tc.path,
					Headers:       map[string]string{":method": http.MethodPost, ":path": tc.path, "content-type": "application/json"},
					HasBody:       true,
					TrustedCaller: true,
				})
				require.NoError(t, err)

				action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
					StatusCode: http.StatusOK,
					Headers: map[string]string{
						":status":      "200",
						"content-type": "text/event-stream",
					},
				})
				for _, ch := range tc.chunks {
					out, _ := sess.OnResponseBodyChunk(ctx, []byte(ch), false)
					if withObserver {
						_, writeErr := rw.Write(out)
						require.NoError(t, writeErr)
					}
				}
				if withObserver {
					eofAt := time.Now().Add(-5 * time.Millisecond)
					sess.OnResponseBodyCompleteAt(ctx, eofAt)
					require.Equal(t, eofAt, sess.ResponseCompleteTimestamp)
					require.NoError(t, finalize())
				} else {
					sess.OnResponseBodyChunk(ctx, nil, true)
				}
				sess.Close(ctx)
				return sess, dir, action
			}

			base, baseDir, baseAction := run(false)
			dedup, dedupDir, dedupAction := run(true)

			require.False(t, baseAction.FinishOnClose)
			require.True(t, dedupAction.FinishOnClose)
			require.Equal(t, base.Usage, dedup.Usage)
			require.Equal(t, base.StreamedEvents, dedup.StreamedEvents)
			require.Equal(t, base.ResponseStreamErrorStatus, dedup.ResponseStreamErrorStatus)
			require.Equal(t, base.responseStatusCode, dedup.responseStatusCode)
			require.Equal(t, base.ResponseSize, dedup.ResponseSize)
			require.False(t, dedup.FirstTokenTimestamp.IsZero())
			require.True(t, dedupDir.endOfStreamOK)
			require.Equal(t, baseDir.finalUsage, dedupDir.finalUsage)
			require.Equal(t, baseDir.finalEvents, dedupDir.finalEvents)
			require.Equal(t, baseDir.finalErrCode, dedupDir.finalErrCode)
		})
	}
}

func TestSession_SSEResponseObserver_EarlyCloseSyncsError(t *testing.T) {
	obs := reqcommon.NewSSEResponseObserver()
	ctx := reqcommon.WithSSEResponseObserver(context.Background(), obs)
	dir := &responseRecordingDirector{}

	sess := NewSession(ctx, SessionDeps{
		Director:       dir,
		ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser()),
	})
	_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
		Method:        http.MethodPost,
		Path:          "/v1/chat/completions",
		Headers:       map[string]string{":method": http.MethodPost, ":path": "/v1/chat/completions", "content-type": "application/json"},
		HasBody:       true,
		TrustedCaller: true,
	})
	require.NoError(t, err)
	sess.TargetPod = &fwkdl.EndpointMetadata{}

	action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
		StatusCode: http.StatusOK,
		Headers:    map[string]string{":status": "200", "content-type": "text/event-stream"},
	})
	require.True(t, action.FinishOnClose)

	// Simulate force-stream receiving a mid-stream error frame and closing before EOF.
	sess.OnResponseBodyChunk(ctx, []byte("data: {\"error\":{\"code\":503,\"message\":\"overloaded\"}}\n\n"), false)
	obs.RecordDataEvent()
	obs.RecordStreamError(503)

	sess.Close(ctx)
	require.Equal(t, 1, sess.StreamedEvents)
	require.Equal(t, 503, sess.ResponseStreamErrorStatus)
	require.NotEmpty(t, sess.responseStatusCode)
	require.True(t, dir.endOfStreamOK)
	require.Equal(t, 503, dir.finalErrCode)
	require.Equal(t, fwkrh.TerminationCauseError, dir.finalCause)
}

func TestSession_SSEResponseObserver_Guards(t *testing.T) {
	t.Run("custom_parser_falls_back_to_epp_parsing", func(t *testing.T) {
		custom := &countingResponseParser{Parser: openai.NewOpenAIParser()}
		obs := reqcommon.NewSSEResponseObserver()
		ctx := reqcommon.WithSSEResponseObserver(context.Background(), obs)
		sess := NewSession(ctx, SessionDeps{
			Director:       &noopDirector{},
			ParserRegistry: newTestSSEParserRegistry(t, custom),
		})
		_, err := sess.OnRequestHeaders(ctx, RequestHeadersInput{
			Method:        http.MethodPost,
			Path:          "/v1/chat/completions",
			Headers:       map[string]string{":method": http.MethodPost, ":path": "/v1/chat/completions"},
			HasBody:       true,
			TrustedCaller: true,
		})
		require.NoError(t, err)
		action := sess.OnResponseHeaders(ctx, ResponseHeadersInput{
			StatusCode: http.StatusOK,
			Headers:    map[string]string{":status": "200", "content-type": "text/event-stream"},
		})
		require.False(t, action.FinishOnClose)
		sess.OnResponseBodyChunk(ctx, []byte("data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2,\"total_tokens\":9}}\n\n"), false)
		sess.OnResponseBodyChunk(ctx, nil, true)
		require.Greater(t, custom.parseResponseCalls.Load(), int64(0))
		require.Equal(t, 7, sess.Usage.PromptTokens)
	})

	guardCases := []struct {
		name      string
		setup     func(t *testing.T) (context.Context, *Session, ResponseHeadersInput)
		wantOptIn bool
	}{
		{
			name: "untrusted_caller",
			setup: func(t *testing.T) (context.Context, *Session, ResponseHeadersInput) {
				ctx := reqcommon.WithSSEResponseObserver(context.Background(), reqcommon.NewSSEResponseObserver())
				s := NewSession(ctx, SessionDeps{Director: &noopDirector{}, ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser())})
				_, err := s.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: "/v1/chat/completions", HasBody: true, TrustedCaller: false})
				require.NoError(t, err)
				return ctx, s, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", "content-type": "text/event-stream"}}
			},
		},
		{
			name: "tool_calling_telemetry_enabled",
			setup: func(t *testing.T) (context.Context, *Session, ResponseHeadersInput) {
				ctx := reqcommon.WithSSEResponseObserver(context.Background(), reqcommon.NewSSEResponseObserver())
				s := NewSession(ctx, SessionDeps{Director: &noopDirector{}, ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser()), ToolCallingTelemetryEnabled: true})
				_, err := s.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: "/v1/chat/completions", HasBody: true, TrustedCaller: true})
				require.NoError(t, err)
				return ctx, s, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", "content-type": "text/event-stream"}}
			},
		},
		{
			name: "model_name_rewrite_active",
			setup: func(t *testing.T) (context.Context, *Session, ResponseHeadersInput) {
				ctx := reqcommon.WithSSEResponseObserver(context.Background(), reqcommon.NewSSEResponseObserver())
				s := NewSession(ctx, SessionDeps{Director: &noopDirector{}, ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser())})
				_, err := s.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: "/v1/chat/completions", HasBody: true, TrustedCaller: true})
				require.NoError(t, err)
				s.IncomingModelName = "alias-model"
				s.TargetModelName = "real-model"
				return ctx, s, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", "content-type": "text/event-stream"}}
			},
		},
		{
			name: "stream_usage_requested",
			setup: func(t *testing.T) (context.Context, *Session, ResponseHeadersInput) {
				ctx := reqcommon.WithSSEResponseObserver(context.Background(), reqcommon.NewSSEResponseObserver())
				s := NewSession(ctx, SessionDeps{Director: &noopDirector{}, ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser())})
				_, err := s.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: "/v1/chat/completions", HasBody: true, TrustedCaller: true})
				require.NoError(t, err)
				s.StreamUsageRequested = true
				return ctx, s, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", "content-type": "text/event-stream"}}
			},
		},
		{
			name: "non_2xx_status",
			setup: func(t *testing.T) (context.Context, *Session, ResponseHeadersInput) {
				ctx := reqcommon.WithSSEResponseObserver(context.Background(), reqcommon.NewSSEResponseObserver())
				s := NewSession(ctx, SessionDeps{Director: &noopDirector{}, ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser())})
				_, err := s.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: "/v1/chat/completions", HasBody: true, TrustedCaller: true})
				require.NoError(t, err)
				return ctx, s, ResponseHeadersInput{StatusCode: http.StatusInternalServerError, Headers: map[string]string{":status": "500", "content-type": "text/event-stream"}}
			},
		},
		{
			name: "non_sse_response",
			setup: func(t *testing.T) (context.Context, *Session, ResponseHeadersInput) {
				ctx := reqcommon.WithSSEResponseObserver(context.Background(), reqcommon.NewSSEResponseObserver())
				s := NewSession(ctx, SessionDeps{Director: &noopDirector{}, ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser())})
				_, err := s.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: "/v1/chat/completions", HasBody: true, TrustedCaller: true})
				require.NoError(t, err)
				return ctx, s, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", "content-type": "application/json"}}
			},
		},
		{
			name: "batch_prefill_observer_set",
			setup: func(t *testing.T) (context.Context, *Session, ResponseHeadersInput) {
				ctx := reqcommon.WithSSEResponseObserver(context.Background(), reqcommon.NewSSEResponseObserver())
				s := NewSession(ctx, SessionDeps{Director: &noopDirector{}, ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser())})
				_, err := s.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: "/v1/chat/completions", HasBody: true, TrustedCaller: true})
				require.NoError(t, err)
				s.ObserveBatchPrefill = func([]byte) bool { return false }
				return ctx, s, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", "content-type": "text/event-stream"}}
			},
		},
		{
			name: "sglanghttp_parser",
			setup: func(t *testing.T) (context.Context, *Session, ResponseHeadersInput) {
				ctx := reqcommon.WithSSEResponseObserver(context.Background(), reqcommon.NewSSEResponseObserver())
				s := NewSession(ctx, SessionDeps{Director: &noopDirector{}, ParserRegistry: newTestSSEParserRegistry(t, sglanghttp.NewSGLangHTTPParser())})
				_, err := s.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: "/generate", HasBody: true, TrustedCaller: true})
				require.NoError(t, err)
				return ctx, s, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", "content-type": "text/event-stream"}}
			},
		},
		{
			name: "no_observer_in_context",
			setup: func(t *testing.T) (context.Context, *Session, ResponseHeadersInput) {
				ctx := context.Background()
				s := NewSession(ctx, SessionDeps{Director: &noopDirector{}, ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser())})
				_, err := s.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: "/v1/chat/completions", HasBody: true, TrustedCaller: true})
				require.NoError(t, err)
				return ctx, s, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", "content-type": "text/event-stream"}}
			},
		},
		{
			name: "valid_trusted_openai_stream_opts_in",
			setup: func(t *testing.T) (context.Context, *Session, ResponseHeadersInput) {
				ctx := reqcommon.WithSSEResponseObserver(context.Background(), reqcommon.NewSSEResponseObserver())
				s := NewSession(ctx, SessionDeps{Director: &noopDirector{}, ParserRegistry: newTestSSEParserRegistry(t, openai.NewOpenAIParser())})
				_, err := s.OnRequestHeaders(ctx, RequestHeadersInput{Method: http.MethodPost, Path: "/v1/chat/completions", HasBody: true, TrustedCaller: true})
				require.NoError(t, err)
				return ctx, s, ResponseHeadersInput{StatusCode: http.StatusOK, Headers: map[string]string{":status": "200", "content-type": "text/event-stream"}}
			},
			wantOptIn: true,
		},
	}

	for _, tc := range guardCases {
		t.Run(tc.name, func(t *testing.T) {
			ctx, s, in := tc.setup(t)
			defer s.Close(ctx)
			action := s.OnResponseHeaders(ctx, in)
			require.Equal(t, tc.wantOptIn, action.FinishOnClose)
			require.Equal(t, tc.wantOptIn, s.sseObserver != nil)
		})
	}
}
