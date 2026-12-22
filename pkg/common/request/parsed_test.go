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
	"context"
	"testing"
)

func TestParsedRequestBodyContext(t *testing.T) {
	if got := ParsedRequestBodyFromContext(nil); got != nil { //nolint:staticcheck // testing nil context guard
		t.Fatalf("nil context returned %v, want nil", got)
	}
	base := context.Background()
	if got := ParsedRequestBodyFromContext(base); got != nil {
		t.Fatalf("empty context returned %v, want nil", got)
	}
	if got := WithParsedRequestBody(base, nil); got != base {
		t.Fatalf("clearing unset context allocated a new context")
	}
	if got := WithParsedRequestBody(base, &ParsedRequestBody{}); got != base {
		t.Fatalf("setting nil Payload on unset context allocated a new context")
	}

	parsed := &ParsedRequestBody{
		Payload:  map[string]any{"model": "m"},
		WireSize: 13,
	}
	ctx := WithParsedRequestBody(base, parsed)
	if got := ParsedRequestBodyFromContext(ctx); got != parsed {
		t.Fatalf("ParsedRequestBodyFromContext = %v, want %v", got, parsed)
	}

	cleared := WithParsedRequestBody(ctx, nil)
	if got := ParsedRequestBodyFromContext(cleared); got != nil {
		t.Fatalf("cleared context returned %v, want nil", got)
	}
	clearedEmpty := WithParsedRequestBody(ctx, &ParsedRequestBody{})
	if got := ParsedRequestBodyFromContext(clearedEmpty); got != nil {
		t.Fatalf("cleared-with-empty context returned %v, want nil", got)
	}
}
