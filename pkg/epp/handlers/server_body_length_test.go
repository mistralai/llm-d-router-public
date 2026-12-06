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

package handlers

import (
	"context"
	"strconv"
	"strings"
	"testing"

	extProcPb "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	envoyTypePb "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/go-logr/logr"
	"github.com/go-logr/logr/funcr"
	"github.com/stretchr/testify/require"
	"sigs.k8s.io/controller-runtime/pkg/log"
	crmetrics "sigs.k8s.io/controller-runtime/pkg/metrics"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
)

func TestProcessRejectsBodyLengthMismatch(t *testing.T) {
	metrics.Register()
	// The director answers 412 so a request that passes the length check is
	// distinguishable from one the check rejects with 503.
	directorErr := errcommon.Error{Code: errcommon.PreconditionFailed, Msg: "reached director"}
	head := `{"model":"m","prompt":"` + strings.Repeat("a", 64)
	tail := strings.Repeat("b", 64) + `"}`
	received := strconv.Itoa(len(head) + len(tail))
	fullLength := "200"

	tests := []struct {
		name         string
		headers      map[string]string
		chunks       []string
		disabled     bool
		wantStatus   envoyTypePb.StatusCode
		wantMismatch float64
	}{
		{
			name:       "body matches Content-Length",
			headers:    map[string]string{"content-length": received},
			chunks:     []string{head, tail},
			wantStatus: envoyTypePb.StatusCode_PreconditionFailed,
		},
		{
			name:         "middle of the body missing",
			headers:      map[string]string{"content-length": fullLength},
			chunks:       []string{head, tail},
			wantStatus:   envoyTypePb.StatusCode_ServiceUnavailable,
			wantMismatch: 1,
		},
		{
			name:         "middle of the body missing, check disabled",
			headers:      map[string]string{"content-length": fullLength},
			chunks:       []string{head, tail},
			disabled:     true,
			wantStatus:   envoyTypePb.StatusCode_PreconditionFailed,
			wantMismatch: 1,
		},
		{
			name:       "no Content-Length",
			headers:    map[string]string{},
			chunks:     []string{head, tail},
			wantStatus: envoyTypePb.StatusCode_PreconditionFailed,
		},
		{
			name:       "chunked body",
			headers:    map[string]string{"content-length": fullLength, "transfer-encoding": "chunked"},
			chunks:     []string{head, tail},
			wantStatus: envoyTypePb.StatusCode_PreconditionFailed,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var errorLines, mismatchLines []string
			capture := funcr.New(func(prefix, args string) {
				if strings.Contains(args, `"error"=`) {
					errorLines = append(errorLines, prefix+" "+args)
				}
				if strings.Contains(args, "bytes but Content-Length is") {
					mismatchLines = append(mismatchLines, prefix+" "+args)
				}
			}, funcr.Options{})

			headers := map[string]string{":path": "/v1/completions", "x-request-id": "req-body-length"}
			for k, v := range tt.headers {
				headers[k] = v
			}
			reqs := []*extProcPb.ProcessingRequest{newRequestHeaders(headers)}
			for i, chunk := range tt.chunks {
				reqs = append(reqs, &extProcPb.ProcessingRequest{
					Request: &extProcPb.ProcessingRequest_RequestBody{
						RequestBody: &extProcPb.HttpBody{Body: []byte(chunk), EndOfStream: i == len(tt.chunks)-1},
					},
				})
			}
			srv := &replayProcessServer{ctx: log.IntoContext(context.Background(), capture), reqs: reqs}
			registry := NewParserRegistry([]fwkrh.Parser{openai.NewOpenAIParser()}, logr.Discard())
			before := bodyLengthMismatches(t)

			server := NewStreamingServer(nil, &rejectingDirector{err: directorErr}, registry, 0)
			server.SetDisableBodyLengthCheck(tt.disabled)
			require.NoError(t, server.Process(srv))

			require.Len(t, srv.sentResponses, 1)
			require.Equal(t, tt.wantStatus, srv.sentResponses[0].GetImmediateResponse().GetStatus().GetCode())
			require.Equal(t, tt.wantMismatch, bodyLengthMismatches(t)-before)
			require.Len(t, errorLines, 1)
			if tt.wantMismatch > 0 {
				require.Len(t, mismatchLines, 1)
				require.Contains(t, mismatchLines[0], "request body has "+received+" bytes but Content-Length is "+fullLength)
			} else {
				require.Empty(t, mismatchLines)
			}
		})
	}
}

func bodyLengthMismatches(t *testing.T) float64 {
	t.Helper()
	families, err := crmetrics.Registry.Gather()
	require.NoError(t, err)
	for _, family := range families {
		if family.GetName() == "llm_d_epp_request_body_length_mismatch_total" {
			return family.GetMetric()[0].GetCounter().GetValue()
		}
	}
	t.Fatal("llm_d_epp_request_body_length_mismatch_total is not registered")
	return 0
}
