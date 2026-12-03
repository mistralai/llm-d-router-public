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

package tokenizer

import (
	"context"
	"errors"
	"net/http"
	"testing"

	"github.com/llm-d/llm-d-router/pkg/kvcache/tokenization"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/test/utils"
)

// vllmContextLengthBody is the body vLLM's serving API returns when the prompt
// plus max_tokens exceeds max_model_len.
const vllmContextLengthBody = `{"error":{"message":"This model's maximum context length is 1048576 tokens. ` +
	`However, you requested 256000 output tokens and your prompt contains at least 792577 input tokens, ` +
	`for a total of at least 1048577 tokens. Please reduce the length of the input prompt or the number ` +
	`of requested output tokens.","type":"BadRequestError","param":"input_tokens","code":400}}`

func TestProduce_ContextLengthRejection(t *testing.T) {
	chatBody := func() *fwkrh.InferenceRequestBody {
		return &fwkrh.InferenceRequestBody{
			ChatCompletions: &fwkrh.ChatCompletionsRequest{
				Messages: []fwkrh.Message{{Role: "user", Content: fwkrh.Content{Raw: "hi"}}},
			},
			Payload: fwkrh.PayloadMap{},
		}
	}
	tests := []struct {
		name       string
		body       *fwkrh.InferenceRequestBody
		renderErr  error
		reject     bool
		wantReject bool
	}{
		{
			name:       "chat context-length 400 is returned as vLLM's response",
			body:       chatBody(),
			renderErr:  &renderStatusError{StatusCode: http.StatusBadRequest, Body: vllmContextLengthBody},
			reject:     true,
			wantReject: true,
		},
		{
			name:      "disabled on prefill-only plugins",
			body:      chatBody(),
			renderErr: &renderStatusError{StatusCode: http.StatusBadRequest, Body: vllmContextLengthBody},
		},
		{
			name: "other 400s fall back to the existing path",
			body: chatBody(),
			renderErr: &renderStatusError{StatusCode: http.StatusBadRequest,
				Body: `{"error":{"message":"Unknown role: robot","type":"BadRequestError","code":400}}`},
			reject: true,
		},
		{
			name:      "truncated body falls back to the existing path",
			body:      chatBody(),
			renderErr: &renderStatusError{StatusCode: http.StatusBadRequest, Body: vllmContextLengthBody[:200]},
			reject:    true,
		},
		{
			name:      "render timeouts fall back to the existing path",
			body:      chatBody(),
			renderErr: context.DeadlineExceeded,
			reject:    true,
		},
		{
			name: "responses requests fall back to the existing path",
			body: &fwkrh.InferenceRequestBody{
				Responses: &fwkrh.ResponsesRequest{Input: "hi"},
				Payload:   fwkrh.PayloadMap{},
			},
			renderErr: &renderStatusError{StatusCode: http.StatusBadRequest, Body: vllmContextLengthBody},
			reject:    true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			render := func(fwkrh.RequestPayload) ([]uint32, *tokenization.MultiModalFeatures, error) {
				return nil, nil, tt.renderErr
			}
			p := newTestPlugin(&mockTokenizer{renderChatFunc: render, renderResponsesFunc: render})
			p.rejectContextLength = tt.reject
			req := &scheduling.InferenceRequest{Body: tt.body}

			err := p.Produce(context.Background(), req, nil)
			require.Error(t, err)
			assert.Nil(t, req.Body.TokenizedRequest)
			var e errcommon.Error
			if !tt.wantReject {
				assert.False(t, errors.As(err, &e), "unexpected rejection: %v", err)
				return
			}
			require.ErrorAs(t, err, &e)
			assert.Equal(t, errcommon.BadRequest, e.Code)
			assert.Contains(t, e.Msg, "maximum context length is 1048576 tokens")
			assert.JSONEq(t, vllmContextLengthBody, string(e.Body))
		})
	}
}

func TestNewPlugin_RejectContextLengthOnlyWhenNotPrefillOnly(t *testing.T) {
	for _, prefillOnly := range []bool{false, true} {
		p, err := NewPlugin(utils.NewTestContext(t), "tokenizer", &tokenizerPluginConfig{
			ModelName: "model",
			VLLM:      &vllmConfig{URL: "http://localhost:8000", PrefillOnly: prefillOnly},
		})
		require.NoError(t, err)
		assert.Equal(t, !prefillOnly, p.rejectContextLength, "prefillOnly=%v", prefillOnly)
	}
}
