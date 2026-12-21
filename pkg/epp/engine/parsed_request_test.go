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
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"runtime"
	"strconv"
	"sync"
	"testing"

	"github.com/go-logr/logr"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	reqdataprodprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	mmproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/multimodal"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/forwardtokens"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/outlenbucket"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout"
	rendezvousfilter "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/rendezvous"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol/parsing"
)

type stubNamedPlugin struct {
	typedName fwkplugin.TypedName
}

func (p stubNamedPlugin) TypedName() fwkplugin.TypedName { return p.typedName }

type stubTokenizerPlugin struct {
	typedName fwkplugin.TypedName
	backend   string
}

func (p stubTokenizerPlugin) TypedName() fwkplugin.TypedName { return p.typedName }
func (p stubTokenizerPlugin) Backend() string                { return p.backend }

type customTestParser struct {
	*openai.OpenAIParser
}

func (p customTestParser) TypedName() fwkplugin.TypedName {
	return fwkplugin.TypedName{Type: "custom-parser", Name: "custom"}
}

type capturingDirector struct {
	noopDirector
	mu          sync.Mutex
	pod         *fwkdl.EndpointMetadata
	target      string
	captured    *fwkrequest.InferenceRequestBody
	capturedLen int
	mutate      func(reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody)
	plugins     []fwkplugin.Plugin
}

func (d *capturingDirector) Plugins() []fwkplugin.Plugin { return d.plugins }

func (d *capturingDirector) HandleRequest(_ context.Context, reqCtx *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) (*requestcontrol.RequestContext, error) {
	d.mu.Lock()
	d.captured = body
	d.capturedLen = reqCtx.RequestSize
	d.mu.Unlock()
	reqCtx.IncomingModelName = body.Model
	reqCtx.TargetModelName = body.Model
	reqCtx.TargetPod = d.pod
	reqCtx.TargetEndpoint = d.target
	reqCtx.SchedulingRequest = &fwksched.InferenceRequest{
		RequestID:   reqCtx.Request.ID,
		TargetModel: body.Model,
		Headers:     reqCtx.Request.Headers,
		Body:        body,
	}
	if d.mutate != nil {
		d.mutate(reqCtx, body)
		if body.Mutated {
			if m, ok := body.WirePayload().(fwkrequest.Marshaler); ok {
				raw, err := m.Marshal()
				if err != nil {
					return reqCtx, err
				}
				reqCtx.Request.RawBody = raw
				reqCtx.RequestSize = len(raw)
			}
		}
	}
	return reqCtx, nil
}

func newParsedTestRegistry(parsers ...fwkrh.Parser) *parsing.ParserRegistry {
	return parsing.NewParserRegistry(parsers, logr.Discard())
}

func openParsedTestSession(t *testing.T, eng *Engine, path string, trusted bool, extraHeaders map[string]string) *Session {
	t.Helper()
	headers := map[string]string{
		":method":      http.MethodPost,
		":path":        path,
		"content-type": "application/json",
		"x-request-id": "req-1",
	}
	for k, v := range extraHeaders {
		headers[k] = v
	}
	sess := eng.NewSession(t.Context())
	action, err := sess.OnRequestHeaders(t.Context(), RequestHeadersInput{
		Method:        http.MethodPost,
		Path:          path,
		Headers:       headers,
		HasBody:       true,
		TrustedCaller: trusted,
	})
	require.NoError(t, err)
	require.True(t, action.NeedBody)
	return sess
}

func TestOnParsedRequest_ParityWithOnRequestBody(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name string
		path string
		raw  string
	}{
		{
			name: "openai_chat_completions",
			path: "/v1/chat/completions",
			raw:  `{"model":"llama","stream":true,"max_completion_tokens":128,"truncate_prompt_tokens":4096,"cache_salt":"tenant-a","messages":[{"role":"user","content":"hello world"}]}`,
		},
		{
			name: "openai_completions_non_stream",
			path: "/v1/completions",
			raw:  `{"model":"llama","stream":false,"max_tokens":64,"cache_salt":"tenant-b","prompt":"hello"}`,
		},
		{
			name: "openai_responses_truncation_disabled",
			path: "/v1/responses",
			raw:  `{"model":"llama","stream":true,"max_output_tokens":256,"truncation":"disabled","input":"hello"}`,
		},
		{
			name: "openai_responses_truncation_auto",
			path: "/v1/responses",
			raw:  `{"model":"llama","truncation":"auto","input":"hello"}`,
		},
		{
			name: "openai_responses_truncation_null",
			path: "/v1/responses",
			raw:  `{"model":"llama","truncation":null,"input":"hello"}`,
		},
		{
			name: "anthropic_messages",
			path: "/v1/messages",
			raw:  `{"model":"claude","stream":true,"max_tokens":512,"cache_salt":"tenant-c","messages":[{"role":"user","content":"hi"}]}`,
		},
	}

	reg := newParsedTestRegistry(openai.NewOpenAIParser(), anthropic.NewAnthropicParser())
	pod := &fwkdl.EndpointMetadata{Address: "10.0.0.7", Port: "8000"}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			// Decode using Coordinator's exact inspected-field set so all
			// uninspected keys stay json.RawMessage.
			decoded, err := reqcommon.DecodeRequestBody([]byte(tc.raw), map[string]struct{}{
				reqcommon.FieldModel:  {},
				reqcommon.FieldStream: {},
				reqcommon.FieldPrompt: {},
			})
			require.NoError(t, err)

			rawDir := &capturingDirector{pod: pod, target: "10.0.0.7:8000"}
			rawEng := NewWithDependencies(Dependencies{Director: rawDir, ParserRegistry: reg})
			rawSess := openParsedTestSession(t, rawEng, tc.path, true, nil)
			defer rawSess.Close(t.Context())
			rawDec, err := rawSess.OnRequestBody(t.Context(), []byte(tc.raw), nil)
			require.NoError(t, err)

			parsedDir := &capturingDirector{pod: pod, target: "10.0.0.7:8000"}
			parsedEng := NewWithDependencies(Dependencies{Director: parsedDir, ParserRegistry: reg})
			parsedSess := openParsedTestSession(t, parsedEng, tc.path, true, nil)
			defer parsedSess.Close(t.Context())
			require.True(t, parsedSess.CanUseParsedRequest(t.Context(), decoded))
			parsedDec, err := parsedSess.OnParsedRequest(t.Context(), decoded, int64(len(tc.raw)), nil)
			require.NoError(t, err)

			assert.Equal(t, rawDec.Kind, parsedDec.Kind)
			assert.Equal(t, rawDec.Targets, parsedDec.Targets)
			assert.Equal(t, rawDec.SkipResponseProcessing, parsedDec.SkipResponseProcessing)
			assert.Nil(t, parsedDec.MutatedBody)
			assert.Nil(t, rawDec.MutatedBody)
			assert.Equal(t, strconv.Itoa(len(tc.raw)), parsedDec.HeaderMutations.Set["Content-Length"])
			assert.Equal(t, rawDec.HeaderMutations.Set["Content-Length"], parsedDec.HeaderMutations.Set["Content-Length"])
			assert.Equal(t, rawSess.ModelServerStreaming, parsedSess.ModelServerStreaming)

			require.NotNil(t, rawDir.captured)
			require.NotNil(t, parsedDir.captured)
			assert.Equal(t, rawDir.captured.Model, parsedDir.captured.Model)
			assert.Equal(t, rawDir.captured.Stream, parsedDir.captured.Stream)
			assert.Equal(t, rawDir.captured.MaxOutputTokens, parsedDir.captured.MaxOutputTokens)
			assert.Equal(t, rawDir.captured.TruncatePromptTokens, parsedDir.captured.TruncatePromptTokens)
			assert.Equal(t, tokenizer.CacheSaltFromBody(rawDir.captured), tokenizer.CacheSaltFromBody(parsedDir.captured))
		})
	}
}

func TestOnParsedRequest_DoesNotMutateCallerMap(t *testing.T) {
	t.Parallel()
	reg := newParsedTestRegistry(openai.NewOpenAIParser())
	pod := &fwkdl.EndpointMetadata{Address: "10.0.0.8", Port: "8000"}

	sharedKV := map[string]any{"remote_prefiller": "p1"}
	sharedBody := map[string]any{
		reqcommon.FieldModel:            "client-model",
		reqcommon.FieldStream:           true,
		"messages":                      json.RawMessage(`[{"role":"user","content":"large-payload"}]`),
		reqcommon.FieldKVTransferParams: sharedKV,
	}

	dir := &capturingDirector{
		pod:    pod,
		target: "10.0.0.8:8000",
		mutate: func(_ *requestcontrol.RequestContext, body *fwkrequest.InferenceRequestBody) {
			body.MutatePayloadMap(func(m fwkrequest.PayloadMap) {
				m[reqcommon.FieldModel] = "rewritten-model"
				m["priority"] = -5
				m["injected_key"] = "yes"
				if kv, ok := m[reqcommon.FieldKVTransferParams].(map[string]any); ok {
					kv[reqcommon.FieldRemoteKVSource] = "p2p-peer"
				}
			})
		},
	}
	eng := NewWithDependencies(Dependencies{Director: dir, ParserRegistry: reg})

	// Run concurrently under -race against the same sharedBody map.
	const workers = 16
	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			sess := openParsedTestSession(t, eng, "/v1/chat/completions", true, nil)
			defer sess.Close(t.Context())
			dec, err := sess.OnParsedRequest(t.Context(), sharedBody, 128, nil)
			require.NoError(t, err)
			require.NotNil(t, dec.MutatedBody)

			var wire map[string]any
			require.NoError(t, json.Unmarshal(dec.MutatedBody, &wire))
			assert.Equal(t, "rewritten-model", wire[reqcommon.FieldModel])
			assert.Equal(t, "yes", wire["injected_key"])
			kv, ok := wire[reqcommon.FieldKVTransferParams].(map[string]any)
			require.True(t, ok)
			assert.Equal(t, "p2p-peer", kv[reqcommon.FieldRemoteKVSource])
			assert.Equal(t, strconv.Itoa(len(dec.MutatedBody)), dec.HeaderMutations.Set["Content-Length"])
		}()
	}
	wg.Wait()

	assert.Equal(t, "client-model", sharedBody[reqcommon.FieldModel])
	assert.NotContains(t, sharedBody, "priority")
	assert.NotContains(t, sharedBody, "injected_key")
	assert.NotContains(t, sharedKV, reqcommon.FieldRemoteKVSource)
	assert.Equal(t, "p1", sharedKV["remote_prefiller"])
}

func TestCanUseParsedRequest_FallbackPaths(t *testing.T) {
	t.Parallel()

	validChat := map[string]any{
		"model":    "m",
		"messages": json.RawMessage(`[{"role":"user","content":"hi"}]`),
	}
	validCompletions := map[string]any{
		"model":  "m",
		"prompt": "hello",
	}

	openAIReg := newParsedTestRegistry(openai.NewOpenAIParser(), anthropic.NewAnthropicParser())
	customReg := newParsedTestRegistry(customTestParser{OpenAIParser: openai.NewOpenAIParser()})

	t.Run("untrusted_caller_falls_back", func(t *testing.T) {
		eng := NewWithDependencies(Dependencies{Director: &noopDirector{}, ParserRegistry: openAIReg})
		sess := openParsedTestSession(t, eng, "/v1/chat/completions", false, nil)
		defer sess.Close(t.Context())
		assert.False(t, sess.CanUseParsedRequest(t.Context(), validChat))
	})

	t.Run("passthrough_unsanitized_body_header_falls_back", func(t *testing.T) {
		eng := NewWithDependencies(Dependencies{Director: &noopDirector{}, ParserRegistry: openAIReg})
		sess := openParsedTestSession(t, eng, "/v1/chat/completions", true, map[string]string{
			reqcommon.UnsanitizedBodyHeaderKey: "true",
		})
		defer sess.Close(t.Context())
		assert.False(t, sess.CanUseParsedRequest(t.Context(), validChat))
	})

	t.Run("tool_calling_telemetry_falls_back", func(t *testing.T) {
		eng := NewWithDependencies(Dependencies{
			Config:         Config{EnableToolCallingTelemetry: true},
			Director:       &noopDirector{},
			ParserRegistry: openAIReg,
		})
		sess := openParsedTestSession(t, eng, "/v1/chat/completions", true, nil)
		defer sess.Close(t.Context())
		assert.False(t, sess.CanUseParsedRequest(t.Context(), validChat))
	})

	t.Run("custom_parser_falls_back", func(t *testing.T) {
		eng := NewWithDependencies(Dependencies{Director: &noopDirector{}, ParserRegistry: customReg})
		sess := openParsedTestSession(t, eng, "/v1/chat/completions", true, nil)
		defer sess.Close(t.Context())
		assert.False(t, sess.CanUseParsedRequest(t.Context(), validChat))
	})

	for _, path := range []string{
		"/v1/chat/completions/render",
		"/v1/completions/render",
		"/v1/messages/count_tokens",
		"/v1/messages/render",
		"/v1/embeddings",
		"/v1/images/generations",
	} {
		t.Run("unsupported_path_"+path, func(t *testing.T) {
			eng := NewWithDependencies(Dependencies{Director: &noopDirector{}, ParserRegistry: openAIReg})
			sess := openParsedTestSession(t, eng, path, true, nil)
			defer sess.Close(t.Context())
			assert.False(t, sess.CanUseParsedRequest(t.Context(), validChat))
		})
	}

	for _, pluginType := range []string{
		outlenbucket.PluginType,
		forwardtokens.PluginType,
		mmproducer.ProducerType,
		reqdataprodprefix.ApproxPrefixCachePluginType,
		reqdataprodprefix.MultiClusterPluginType,
		rendezvousfilter.MultiClusterFilterType,
		disaggregatedsetrollout.PluginType,
	} {
		t.Run("active_decoded_body_plugin_"+pluginType, func(t *testing.T) {
			eng := NewWithDependencies(Dependencies{
				Director:       &noopDirector{},
				ParserRegistry: openAIReg,
				PluginHandle: stubHandlePlugins{plugins: map[string]fwkplugin.Plugin{
					pluginType: stubNamedPlugin{typedName: fwkplugin.TypedName{Type: pluginType, Name: pluginType}},
				}},
			})
			sess := openParsedTestSession(t, eng, "/v1/chat/completions", true, nil)
			defer sess.Close(t.Context())
			assert.False(t, sess.CanUseParsedRequest(t.Context(), validChat))
		})
	}

	t.Run("token_producer_backends", func(t *testing.T) {
		for _, backend := range []string{tokenizer.BackendEstimate, tokenizer.BackendPassthrough} {
			eng := NewWithDependencies(Dependencies{
				Director:       &noopDirector{},
				ParserRegistry: openAIReg,
				PluginHandle: stubHandlePlugins{plugins: map[string]fwkplugin.Plugin{
					"tok": stubTokenizerPlugin{
						typedName: fwkplugin.TypedName{Type: tokenizer.PluginType, Name: "tok"},
						backend:   backend,
					},
				}},
			})
			sess := openParsedTestSession(t, eng, "/v1/chat/completions", true, nil)
			ctxWithTokens := reqcommon.WithPreTokenizedPrompt(t.Context(), &reqcommon.PromptTokens{TokenIDs: []uint32{1, 2}})
			assert.False(t, sess.CanUseParsedRequest(ctxWithTokens, validChat), "backend=%s must fall back", backend)
			sess.Close(t.Context())
		}

		vllmEng := NewWithDependencies(Dependencies{
			Director:       &noopDirector{},
			ParserRegistry: openAIReg,
			PluginHandle: stubHandlePlugins{plugins: map[string]fwkplugin.Plugin{
				"tok": stubTokenizerPlugin{
					typedName: fwkplugin.TypedName{Type: tokenizer.PluginType, Name: "tok"},
					backend:   tokenizer.BackendVLLM,
				},
			}},
		})
		sess := openParsedTestSession(t, vllmEng, "/v1/chat/completions", true, nil)
		defer sess.Close(t.Context())
		assert.False(t, sess.CanUseParsedRequest(t.Context(), validChat), "vllm without pre-tokenized context must fall back")
		ctxWithTokens := reqcommon.WithPreTokenizedPrompt(t.Context(), &reqcommon.PromptTokens{TokenIDs: []uint32{1, 2}})
		assert.True(t, sess.CanUseParsedRequest(ctxWithTokens, validChat), "vllm with pre-tokenized context must allow parsed reuse")
	})

	t.Run("in_flight_load_producer_edge_cases", func(t *testing.T) {
		eng := NewWithDependencies(Dependencies{
			Director:       &noopDirector{},
			ParserRegistry: openAIReg,
			PluginHandle: stubHandlePlugins{plugins: map[string]fwkplugin.Plugin{
				"ifl": stubNamedPlugin{typedName: fwkplugin.TypedName{Type: inflightload.InFlightLoadProducerType, Name: "ifl"}},
			}},
		})
		chatSess := openParsedTestSession(t, eng, "/v1/chat/completions", true, nil)
		defer chatSess.Close(t.Context())
		assert.True(t, chatSess.CanUseParsedRequest(t.Context(), validChat))
		assert.False(t, chatSess.CanUseParsedRequest(t.Context(), map[string]any{
			"model":      "m",
			"messages":   json.RawMessage(`[{"role":"user","content":"hi"}]`),
			"modalities": json.RawMessage(`["text","audio"]`),
		}))

		compSess := openParsedTestSession(t, eng, "/v1/completions", true, nil)
		defer compSess.Close(t.Context())
		assert.True(t, compSess.CanUseParsedRequest(t.Context(), validCompletions))
		assert.False(t, compSess.CanUseParsedRequest(t.Context(), map[string]any{
			"model":  "m",
			"prompt": json.RawMessage(`["a","b"]`),
		}))
		assert.False(t, compSess.CanUseParsedRequest(t.Context(), map[string]any{
			"model":         "m",
			"prompt":        "hello",
			"prompt_embeds": json.RawMessage(`"abc"`),
		}))
	})

	t.Run("malformed_envelopes_fall_back", func(t *testing.T) {
		eng := NewWithDependencies(Dependencies{Director: &noopDirector{}, ParserRegistry: openAIReg})
		chatSess := openParsedTestSession(t, eng, "/v1/chat/completions", true, nil)
		defer chatSess.Close(t.Context())
		assert.False(t, chatSess.CanUseParsedRequest(t.Context(), map[string]any{"model": "m"}))
		assert.False(t, chatSess.CanUseParsedRequest(t.Context(), map[string]any{"model": "m", "messages": json.RawMessage(`[]`)}))
		assert.False(t, chatSess.CanUseParsedRequest(t.Context(), map[string]any{
			"model":    "m",
			"messages": json.RawMessage(`[{"role":"user","content":"hi"}]`),
			"stream":   "yes",
		}))
		assert.False(t, chatSess.CanUseParsedRequest(t.Context(), map[string]any{
			"model":      "m",
			"messages":   json.RawMessage(`[{"role":"user","content":"hi"}]`),
			"cache_salt": json.RawMessage(`123`),
		}))

		compSess := openParsedTestSession(t, eng, "/v1/completions", true, nil)
		defer compSess.Close(t.Context())
		assert.False(t, compSess.CanUseParsedRequest(t.Context(), map[string]any{
			"model":  "m",
			"stream": true,
			"prompt": json.RawMessage(`["a","b"]`),
		}))
	})
}

func TestOnRequestBody_EnvelopeFastPath_64MiBZeroCopy(t *testing.T) {
	// Not parallel so runtime.ReadMemStats TotalAlloc measures only this test.
	const payloadSize = 64 << 20
	prefix := []byte(`{"model":"llama-3-8b","stream":true,"max_completion_tokens":128,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,`)
	suffix := []byte(`"}}]}]}`)
	raw := make([]byte, 0, len(prefix)+payloadSize+len(suffix))
	raw = append(raw, prefix...)
	raw = append(raw, bytes.Repeat([]byte("A"), payloadSize)...)
	raw = append(raw, suffix...)

	reg := newParsedTestRegistry(openai.NewOpenAIParser())
	pod := &fwkdl.EndpointMetadata{Address: "10.0.0.9", Port: "8000"}
	dir := &capturingDirector{pod: pod, target: "10.0.0.9:8000"}
	eng := NewWithDependencies(Dependencies{Director: dir, ParserRegistry: reg})

	// Warmup + functional check (untrusted caller, exercising OnRequestBody fast path).
	sess := openParsedTestSession(t, eng, "/v1/chat/completions", false, nil)
	dec, err := sess.OnRequestBody(t.Context(), raw, nil)
	require.NoError(t, err)
	sess.Close(t.Context())

	require.Nil(t, dec.MutatedBody)
	assert.Equal(t, strconv.Itoa(len(raw)), dec.HeaderMutations.Set["Content-Length"])
	require.NotNil(t, dir.captured)
	assert.Nil(t, dir.captured.ChatCompletions, "envelope fast path must skip typed ChatCompletions struct decode")
	assert.True(t, sameSlice(raw, dir.captured.RawBody), "RawBody must alias inbound wire bytes")
	assert.Equal(t, "llama-3-8b", dir.captured.Model)
	assert.True(t, dir.captured.Stream)
	require.NotNil(t, dir.captured.MaxOutputTokens)
	assert.Equal(t, int64(128), *dir.captured.MaxOutputTokens)

	payloadMap, ok := dir.captured.Payload.(fwkrequest.PayloadMap)
	require.True(t, ok)
	msgsRaw, ok := payloadMap["messages"].(json.RawMessage)
	require.True(t, ok)
	assert.Greater(t, len(msgsRaw), payloadSize)

	// Measure heap allocations for a single 64 MiB Session.OnRequestBody call.
	sess2 := openParsedTestSession(t, eng, "/v1/chat/completions", false, nil)
	defer sess2.Close(t.Context())
	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	dec2, err := sess2.OnRequestBody(t.Context(), raw, nil)
	runtime.ReadMemStats(&after)
	require.NoError(t, err)
	require.Nil(t, dec2.MutatedBody)

	allocBytes := after.TotalAlloc - before.TotalAlloc
	assert.Less(t, allocBytes, uint64(1<<20), "64 MiB envelope fast path allocated %d bytes (expected << 1 MiB, not a 64 MiB copy)", allocBytes)
}

func TestOnRequestBody_EnvelopeFastPath_SanitizationStripAndReject(t *testing.T) {
	t.Parallel()

	reg := newParsedTestRegistry(openai.NewOpenAIParser(), anthropic.NewAnthropicParser())

	endpoints := []struct {
		name      string
		path      string
		body      string
		keepField string
	}{
		{
			name:      "chat_completions",
			path:      "/v1/chat/completions",
			body:      `{"model":"llama-3-8b","messages":[{"role":"user","content":"hello"}],"kv_transfer_params":{"do_remote_prefill":true},"prompt_token_ids":[1,2,3]}`,
			keepField: "messages",
		},
		{
			name:      "completions_string",
			path:      "/v1/completions",
			body:      `{"model":"llama-3-8b","prompt":"hello world","kv_transfer_params":{"do_remote_prefill":true},"prompt_token_ids":[1,2,3]}`,
			keepField: "prompt",
		},
		{
			name:      "responses",
			path:      "/v1/responses",
			body:      `{"model":"llama-3-8b","input":"hello","kv_transfer_params":{"do_remote_prefill":true},"prompt_token_ids":[1,2,3]}`,
			keepField: "input",
		},
		{
			name:      "anthropic_messages",
			path:      "/v1/messages",
			body:      `{"model":"claude","messages":[{"role":"user","content":"hello"}],"kv_transfer_params":{"do_remote_prefill":true},"prompt_token_ids":[1,2,3]}`,
			keepField: "messages",
		},
	}

	callers := []struct {
		name         string
		trusted      bool
		extraHeaders map[string]string
	}{
		{name: "untrusted", trusted: false},
		{
			name:         "trusted_passthrough_unsanitized",
			trusted:      true,
			extraHeaders: map[string]string{reqcommon.UnsanitizedBodyHeaderKey: "true"},
		},
	}

	for _, ep := range endpoints {
		for _, caller := range callers {
			t.Run("strip_"+ep.name+"_"+caller.name, func(t *testing.T) {
				t.Parallel()
				dir := newTrustedCallerTestDirector(t, reqcommon.BodyFieldsSanitizationPolicyStrip, nil)
				eng := NewWithDependencies(Dependencies{Director: dir, ParserRegistry: reg})
				sess := openParsedTestSession(t, eng, ep.path, caller.trusted, caller.extraHeaders)
				defer sess.Close(t.Context())

				dec, err := sess.OnRequestBody(t.Context(), []byte(ep.body), nil)
				require.NoError(t, err)
				require.NotNil(t, dec.MutatedBody, "stripping kv_transfer_params must produce MutatedBody")
				assert.Equal(t, strconv.Itoa(len(dec.MutatedBody)), dec.HeaderMutations.Set["Content-Length"])

				var wire map[string]any
				require.NoError(t, json.Unmarshal(dec.MutatedBody, &wire))
				assert.NotContains(t, wire, reqcommon.FieldKVTransferParams)
				assert.NotContains(t, wire, reqcommon.FieldPromptTokenIDs)
				assert.Contains(t, wire, ep.keepField)
			})

			t.Run("reject_"+ep.name+"_"+caller.name, func(t *testing.T) {
				t.Parallel()
				dir := newTrustedCallerTestDirector(t, reqcommon.BodyFieldsSanitizationPolicyReject, nil)
				eng := NewWithDependencies(Dependencies{Director: dir, ParserRegistry: reg})
				sess := openParsedTestSession(t, eng, ep.path, caller.trusted, caller.extraHeaders)
				defer sess.Close(t.Context())

				_, err := sess.OnRequestBody(t.Context(), []byte(ep.body), nil)
				require.Error(t, err)
				var commonErr errcommon.Error
				require.ErrorAs(t, err, &commonErr)
				assert.Equal(t, errcommon.BadRequest, commonErr.Code)
			})
		}
	}
}

func TestOnRequestBody_EnvelopeFastPath_InvalidBodiesFallbackParity(t *testing.T) {
	t.Parallel()

	openAIParser := openai.NewOpenAIParser()
	anthropicParser := anthropic.NewAnthropicParser()
	reg := newParsedTestRegistry(openAIParser, anthropicParser)
	pod := &fwkdl.EndpointMetadata{Address: "10.0.0.11", Port: "8000"}

	cases := []struct {
		name   string
		path   string
		parser fwkrh.Parser
		body   string
	}{
		{
			name:   "chat_malformed_json",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m","messages":[{`,
		},
		{
			name:   "chat_empty_messages",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m","messages":[]}`,
		},
		{
			name:   "chat_missing_messages",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m"}`,
		},
		{
			name:   "chat_non_object_message_element",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m","messages":["not-an-object"]}`,
		},
		{
			name:   "chat_second_message_non_object",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m","messages":[{"role":"user","content":"hi"},42]}`,
		},
		{
			name:   "chat_invalid_tools_type",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":"bad"}`,
		},
		{
			name:   "chat_invalid_stream_type",
			path:   "/v1/chat/completions",
			parser: openAIParser,
			body:   `{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":"yes"}`,
		},
		{
			name:   "completions_empty_prompt",
			path:   "/v1/completions",
			parser: openAIParser,
			body:   `{"model":"m","prompt":""}`,
		},
		{
			name:   "completions_case_variant_prompt_only",
			path:   "/v1/completions",
			parser: openAIParser,
			body:   `{"model":"m","Prompt":"hello"}`,
		},
		{
			name:   "responses_missing_input",
			path:   "/v1/responses",
			parser: openAIParser,
			body:   `{"model":"m"}`,
		},
		{
			name:   "messages_empty_messages",
			path:   "/v1/messages",
			parser: anthropicParser,
			body:   `{"model":"claude","messages":[]}`,
		},
		{
			name:   "messages_non_object_element",
			path:   "/v1/messages",
			parser: anthropicParser,
			body:   `{"model":"claude","messages":["bad"]}`,
		},
		{
			name:   "messages_invalid_system",
			path:   "/v1/messages",
			parser: anthropicParser,
			body:   `{"model":"claude","system":123,"messages":[{"role":"user","content":"hi"}]}`,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			headers := map[string]string{
				":method":      http.MethodPost,
				":path":        tc.path,
				"content-type": "application/json",
			}
			_, directErr := tc.parser.ParseRequest(t.Context(), []byte(tc.body), headers)
			require.Error(t, directErr)

			dir := &capturingDirector{pod: pod, target: "10.0.0.11:8000"}
			eng := NewWithDependencies(Dependencies{Director: dir, ParserRegistry: reg})
			sess := openParsedTestSession(t, eng, tc.path, false, nil)
			defer sess.Close(t.Context())

			_, sessErr := sess.OnRequestBody(t.Context(), []byte(tc.body), nil)
			require.Error(t, sessErr)
			var commonErr errcommon.Error
			require.ErrorAs(t, sessErr, &commonErr)
			assert.Equal(t, errcommon.BadRequest, commonErr.Code)
			assert.Equal(t, directErr.Error(), commonErr.Msg)
		})
	}
}

func TestOnRequestBody_EnvelopeFastPath_PluginAndTelemetryFallback(t *testing.T) {
	t.Parallel()

	reg := newParsedTestRegistry(openai.NewOpenAIParser())
	pod := &fwkdl.EndpointMetadata{Address: "10.0.0.12", Port: "8000"}
	raw := []byte(`{"model":"llama-3-8b","stream":true,"messages":[{"role":"user","content":"hi"}]}`)

	t.Run("default_uses_envelope_fast_path", func(t *testing.T) {
		t.Parallel()
		dir := &capturingDirector{pod: pod, target: "10.0.0.12:8000"}
		eng := NewWithDependencies(Dependencies{Director: dir, ParserRegistry: reg})
		sess := openParsedTestSession(t, eng, "/v1/chat/completions", false, nil)
		defer sess.Close(t.Context())

		_, err := sess.OnRequestBody(t.Context(), raw, nil)
		require.NoError(t, err)
		require.NotNil(t, dir.captured)
		assert.Nil(t, dir.captured.ChatCompletions)
	})

	t.Run("tool_calling_telemetry_falls_back_to_parser", func(t *testing.T) {
		t.Parallel()
		dir := &capturingDirector{pod: pod, target: "10.0.0.12:8000"}
		eng := NewWithDependencies(Dependencies{
			Config:         Config{EnableToolCallingTelemetry: true},
			Director:       dir,
			ParserRegistry: reg,
		})
		sess := openParsedTestSession(t, eng, "/v1/chat/completions", false, nil)
		defer sess.Close(t.Context())

		_, err := sess.OnRequestBody(t.Context(), raw, nil)
		require.NoError(t, err)
		require.NotNil(t, dir.captured)
		assert.NotNil(t, dir.captured.ChatCompletions)
	})

	for _, pluginType := range []string{
		outlenbucket.PluginType,
		reqdataprodprefix.ApproxPrefixCachePluginType,
	} {
		t.Run("struct_reading_plugin_"+pluginType+"_falls_back_to_parser", func(t *testing.T) {
			t.Parallel()
			dir := &capturingDirector{pod: pod, target: "10.0.0.12:8000"}
			eng := NewWithDependencies(Dependencies{
				Director:       dir,
				ParserRegistry: reg,
				PluginHandle: stubHandlePlugins{plugins: map[string]fwkplugin.Plugin{
					pluginType: stubNamedPlugin{typedName: fwkplugin.TypedName{Type: pluginType, Name: pluginType}},
				}},
			})
			sess := openParsedTestSession(t, eng, "/v1/chat/completions", false, nil)
			defer sess.Close(t.Context())

			_, err := sess.OnRequestBody(t.Context(), raw, nil)
			require.NoError(t, err)
			require.NotNil(t, dir.captured)
			assert.NotNil(t, dir.captured.ChatCompletions)
		})
	}
}
