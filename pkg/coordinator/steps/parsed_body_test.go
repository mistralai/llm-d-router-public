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

package steps

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/go-logr/logr"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	"github.com/llm-d/llm-d-router/pkg/coordinator/config"
	"github.com/llm-d/llm-d-router/pkg/coordinator/gateway"
	"github.com/llm-d/llm-d-router/pkg/coordinator/pipeline"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestInProcessStepsAttachParsedRequestBody(t *testing.T) {
	t.Parallel()

	body := map[string]any{
		reqcommon.FieldModel:  "test-model",
		reqcommon.FieldStream: false,
		"messages":            json.RawMessage(`[{"role":"user","content":"hello"}]`),
	}

	t.Run("decode_in_process_attaches_parsed_body", func(t *testing.T) {
		var gotParsed *reqcommon.ParsedRequestBody
		var gotSegs [][]byte
		rt := roundTripFunc(func(r *http.Request) (*http.Response, error) {
			gotParsed = reqcommon.ParsedRequestBodyFromContext(r.Context())
			gotSegs, _ = reqcommon.SegmentedBody(r)
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"choices":[]}`)),
				Request:    r,
			}, nil
		})
		gwClient := gateway.NewWithRoundTripper(rt, "http://epp.local")
		reqCtx := &pipeline.RequestContext{
			OriginalPath: "/v1/chat/completions",
			RequestID:    "req-1",
			Body:         body,
		}
		proxyReq, err := newDecodeProxyRequest(t.Context(), logr.Discard(), "decode", reqCtx, gwClient, body, nil)
		if err != nil {
			t.Fatalf("newDecodeProxyRequest: %v", err)
		}
		w := httptest.NewRecorder()
		out := serveDecode(logr.Discard(), gwClient.Transport(), w, proxyReq, "decode", nil)
		if out.TransportErr != nil || out.Status != http.StatusOK {
			t.Fatalf("serveDecode status=%d err=%v", out.Status, out.TransportErr)
		}
		if gotParsed == nil || gotParsed.Payload["model"] != "test-model" {
			t.Fatalf("gotParsed = %+v, want Payload with model=test-model", gotParsed)
		}
		if len(gotSegs) == 0 || gotParsed.WireSize != reqcommon.SegmentsLen(gotSegs) {
			t.Fatalf("gotParsed.WireSize = %d, segments len = %d", gotParsed.WireSize, reqcommon.SegmentsLen(gotSegs))
		}
	})

	t.Run("postToGateway_in_process_vs_remote", func(t *testing.T) {
		segs, err := reqcommon.MarshalRequestBodySegments(body)
		if err != nil {
			t.Fatalf("MarshalRequestBodySegments: %v", err)
		}
		var gotInProcess *reqcommon.ParsedRequestBody
		inProcClient := gateway.NewWithRoundTripper(roundTripFunc(func(r *http.Request) (*http.Response, error) {
			gotInProcess = reqcommon.ParsedRequestBodyFromContext(r.Context())
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{}`)),
				Request:    r,
			}, nil
		}), "http://epp.local")
		resp, err := postToGateway(t.Context(), logr.Discard(), inProcClient, gatewayRequest{
			logMsg:     "test",
			step:       "prefill",
			upstream:   "prefill",
			path:       "/v1/chat/completions",
			body:       segs,
			parsedBody: body,
			headers:    map[string]string{},
		})
		if err != nil {
			t.Fatalf("postToGateway in-process: %v", err)
		}
		_ = resp.Body.Close()
		if gotInProcess == nil || gotInProcess.Payload["model"] != "test-model" {
			t.Fatalf("in-process ParsedRequestBody = %+v, want model=test-model", gotInProcess)
		}

		var gotRemote *reqcommon.ParsedRequestBody
		remoteServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotRemote = reqcommon.ParsedRequestBodyFromContext(r.Context())
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{}`))
		}))
		defer remoteServer.Close()
		remoteClient := gateway.New(config.GatewayConfig{Address: remoteServer.URL})
		resp, err = postToGateway(context.Background(), logr.Discard(), remoteClient, gatewayRequest{
			logMsg:     "test",
			step:       "prefill",
			upstream:   "prefill",
			path:       "/v1/chat/completions",
			body:       segs,
			parsedBody: body,
			headers:    map[string]string{},
		})
		if err != nil {
			t.Fatalf("postToGateway remote: %v", err)
		}
		_ = resp.Body.Close()
		if gotRemote != nil {
			t.Fatalf("remote ParsedRequestBody = %+v, want nil", gotRemote)
		}
	})
}
