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

import "context"

// ParsedRequestBody carries an already-decoded top-level JSON request object
// across an in-process boundary (such as Coordinator to an embedded EPP) so
// downstream consumers can skip a second full JSON parse of large prompt or
// multimodal payloads.
//
// Callers must treat Payload and its values as read-only because multiple
// pipeline steps may share one map; consumers must clone before mutating.
type ParsedRequestBody struct {
	// Payload holds the top-level JSON request fields. Uninspected fields may
	// remain zero-copy json.RawMessage slices pointing into the inbound buffer.
	Payload map[string]any
	// WireSize is the serialized byte length of the request body on the wire
	// when known, or 0 when derived from the request body itself.
	WireSize int64
}

type parsedRequestBodyKey struct{}

// WithParsedRequestBody returns a context carrying parsed for downstream
// in-process consumers. Passing nil or a value with a nil Payload clears any
// inherited ParsedRequestBody (returning ctx unchanged when none is present).
func WithParsedRequestBody(ctx context.Context, parsed *ParsedRequestBody) context.Context {
	if parsed == nil || parsed.Payload == nil {
		if ParsedRequestBodyFromContext(ctx) == nil {
			return ctx
		}
		return context.WithValue(ctx, parsedRequestBodyKey{}, (*ParsedRequestBody)(nil))
	}
	return context.WithValue(ctx, parsedRequestBodyKey{}, parsed)
}

// ParsedRequestBodyFromContext returns the ParsedRequestBody stored on ctx,
// or nil when none is present or its Payload is nil.
func ParsedRequestBodyFromContext(ctx context.Context) *ParsedRequestBody {
	if ctx == nil {
		return nil
	}
	parsed, _ := ctx.Value(parsedRequestBodyKey{}).(*ParsedRequestBody)
	if parsed == nil || parsed.Payload == nil {
		return nil
	}
	return parsed
}
