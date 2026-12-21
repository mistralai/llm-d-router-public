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
	"encoding/json"
	"strings"
	"sync"
	"sync/atomic"
)

// SSEUsage holds token usage counts observed while scanning an SSE response
// stream. HasCachedTokens distinguishes an explicit cached_tokens or
// cache_read_input_tokens field (including 0, which records a cache miss) from
// an absent details object.
type SSEUsage struct {
	PromptTokens     int
	CompletionTokens int
	TotalTokens      int
	CachedTokens     int
	HasCachedTokens  bool
}

// SSEResponseSnapshot is a point-in-time view of an SSEResponseObserver.
type SSEResponseSnapshot struct {
	Usage             SSEUsage
	HasUsage          bool
	StreamedEvents    int
	StreamErrorStatus int
}

type sseDisjointInput struct {
	uncached      int
	cacheRead     int
	cacheCreation int
	hasCacheRead  bool
}

// SSEResponseObserver shares SSE response-stream observations between an
// in-process caller that already parses SSE (such as Coordinator's
// prompt_token_parity response writer or force-stream scanner) and
// engine.Session, so the stream is scanned once instead of twice.
type SSEResponseObserver struct {
	mu                sync.Mutex
	usage             SSEUsage
	hasUsage          bool
	disjoint          sseDisjointInput
	streamedEvents    int
	streamErrorStatus int
	flush             func()

	hasError atomic.Bool
}

type sseResponseObserverKey struct{}

// NewSSEResponseObserver returns a fresh SSEResponseObserver for one outbound
// streaming worker call.
func NewSSEResponseObserver() *SSEResponseObserver {
	return &SSEResponseObserver{}
}

// WithSSEResponseObserver attaches obs to ctx for an in-process streaming call
// whose caller already scans the SSE response. A nil observer returns ctx
// unchanged.
func WithSSEResponseObserver(ctx context.Context, obs *SSEResponseObserver) context.Context {
	if obs == nil {
		return ctx
	}
	return context.WithValue(ctx, sseResponseObserverKey{}, obs)
}

// SSEResponseObserverFromContext returns the SSEResponseObserver attached by
// WithSSEResponseObserver, or nil if none is present.
func SSEResponseObserverFromContext(ctx context.Context) *SSEResponseObserver {
	if ctx == nil {
		return nil
	}
	obs, _ := ctx.Value(sseResponseObserverKey{}).(*SSEResponseObserver)
	return obs
}

// SetFlush registers a callback that observes any buffered unterminated SSE
// tail before the consumer snapshots the observer at end-of-stream.
func (o *SSEResponseObserver) SetFlush(fn func()) {
	if o == nil {
		return
	}
	o.mu.Lock()
	o.flush = fn
	o.mu.Unlock()
}

// Flush runs the registered tail-observation callback, if any.
func (o *SSEResponseObserver) Flush() {
	if o == nil {
		return
	}
	o.mu.Lock()
	fn := o.flush
	o.mu.Unlock()
	if fn != nil {
		fn()
	}
}

// HasStreamError reports whether a mid-stream SSE error status has already been
// observed.
func (o *SSEResponseObserver) HasStreamError() bool {
	return o != nil && o.hasError.Load()
}

// RecordDataEvent increments the count of observed SSE data events (excluding
// the [DONE] terminator).
func (o *SSEResponseObserver) RecordDataEvent() {
	if o == nil {
		return
	}
	o.mu.Lock()
	o.streamedEvents++
	o.mu.Unlock()
}

// RecordStreamError records the HTTP status code of the first mid-stream SSE
// error event observed in the stream.
func (o *SSEResponseObserver) RecordStreamError(status int) {
	if o == nil || status == 0 {
		return
	}
	o.mu.Lock()
	if o.streamErrorStatus == 0 {
		o.streamErrorStatus = status
		o.hasError.Store(true)
	}
	o.mu.Unlock()
}

// ObserveNonUsageChunk counts non-[DONE] SSE data events and checks for a
// mid-stream error frame in a chunk of newline-terminated SSE lines that carry
// no usage block.
func (o *SSEResponseObserver) ObserveNonUsageChunk(chunk []byte) {
	if o == nil || len(chunk) == 0 {
		return
	}
	events := 0
	for rest := chunk; len(rest) > 0; {
		line, next, _ := bytes.Cut(rest, []byte{'\n'})
		rest = next
		if payload, ok := SSEDataPayload(bytes.TrimSuffix(line, []byte{'\r'})); ok && !SSEIsDone(payload) {
			events++
		}
	}
	var errStatus int
	if !o.hasError.Load() {
		errStatus = SSEChunkErrorStatus(chunk)
	}
	if events == 0 && errStatus == 0 {
		return
	}
	o.mu.Lock()
	o.streamedEvents += events
	if o.streamErrorStatus == 0 && errStatus != 0 {
		o.streamErrorStatus = errStatus
		o.hasError.Store(true)
	}
	o.mu.Unlock()
}

// RecordUsageBlock merges a decoded usage object observed on one SSE frame into
// the accumulated usage. wrapper names the enclosing object ("response" for
// Responses API events, "message" for Anthropic message_start, or "" for
// top-level usage); eventType is the frame's top-level "type" field, if any.
func (o *SSEResponseObserver) RecordUsageBlock(block map[string]any, wrapper, eventType string) {
	if o == nil || block == nil {
		return
	}
	if wrapper == FieldResponse && !isResponsesTerminalEvent(eventType) {
		return
	}
	if wrapper == "" && strings.HasPrefix(eventType, "speech.audio.") && eventType != "speech.audio.done" {
		return
	}

	o.mu.Lock()
	defer o.mu.Unlock()

	if wrapper == FieldMessage || eventType == MessageEventStart || eventType == MessageEventDelta {
		o.mergeAnthropicUsageLocked(block, eventType)
		return
	}
	src := openaiUsageFromBlock(block)
	mergeSSEUsage(&o.usage, src)
	o.hasUsage = true
}

// Snapshot returns a consistent copy of the observations recorded so far.
func (o *SSEResponseObserver) Snapshot() SSEResponseSnapshot {
	if o == nil {
		return SSEResponseSnapshot{}
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	return SSEResponseSnapshot{
		Usage:             o.usage,
		HasUsage:          o.hasUsage,
		StreamedEvents:    o.streamedEvents,
		StreamErrorStatus: o.streamErrorStatus,
	}
}

func (o *SSEResponseObserver) mergeAnthropicUsageLocked(block map[string]any, eventType string) {
	if n, ok := usageCount(block[FieldInputTokens]); ok && n > 0 {
		o.disjoint.uncached = n
	}
	if n, ok := usageCount(block[FieldCacheReadInputTokens]); ok {
		o.disjoint.hasCacheRead = true
		if n > 0 {
			o.disjoint.cacheRead = n
		}
	}
	if n, ok := usageCount(block[FieldCacheCreationInputTokens]); ok && n > 0 {
		o.disjoint.cacheCreation = n
	}
	if eventType == MessageEventDelta {
		if n, ok := usageCount(block[FieldOutputTokens]); ok && n > 0 {
			o.usage.CompletionTokens = n
		}
	}
	if prompt := o.disjoint.uncached + o.disjoint.cacheRead + o.disjoint.cacheCreation; prompt > 0 {
		o.usage.PromptTokens = prompt
	}
	if o.disjoint.hasCacheRead && (o.disjoint.cacheRead != 0 || !o.usage.HasCachedTokens) {
		o.usage.HasCachedTokens = true
		o.usage.CachedTokens = o.disjoint.cacheRead
	}
	o.usage.TotalTokens = o.usage.PromptTokens + o.usage.CompletionTokens
	o.hasUsage = true
}

func openaiUsageFromBlock(fields map[string]any) SSEUsage {
	var u SSEUsage
	for _, key := range []string{FieldPromptTokens, FieldInputTokens} {
		if v, ok := fields[key]; ok && v != nil {
			u.PromptTokens, _ = usageCount(v)
			break
		}
	}
	for _, key := range []string{FieldCompletionTokens, FieldOutputTokens} {
		if v, ok := fields[key]; ok && v != nil {
			u.CompletionTokens, _ = usageCount(v)
			break
		}
	}
	for _, detailsKey := range []string{FieldPromptTokensDetails, FieldInputTokensDetails} {
		if details, ok := fields[detailsKey].(map[string]any); ok {
			if rawCached, ok := details[FieldCachedTokens]; ok {
				u.CachedTokens, _ = usageCount(rawCached)
				u.HasCachedTokens = true
			}
		}
	}
	if v, ok := fields[FieldTotalTokens]; ok && v != nil {
		u.TotalTokens, _ = usageCount(v)
	}
	return u
}

func mergeSSEUsage(dst *SSEUsage, src SSEUsage) {
	if src.PromptTokens != 0 {
		dst.PromptTokens = src.PromptTokens
	}
	if src.CompletionTokens != 0 {
		dst.CompletionTokens = src.CompletionTokens
	}
	if src.HasCachedTokens && (src.CachedTokens != 0 || !dst.HasCachedTokens) {
		dst.HasCachedTokens = true
		dst.CachedTokens = src.CachedTokens
	}
	if src.PromptTokens != 0 && src.CompletionTokens != 0 && src.TotalTokens != 0 {
		dst.TotalTokens = src.TotalTokens
		return
	}
	dst.TotalTokens = dst.PromptTokens + dst.CompletionTokens
}

func isResponsesTerminalEvent(eventType string) bool {
	switch eventType {
	case "response.completed", "response.incomplete", "response.failed":
		return true
	default:
		return false
	}
}

func usageCount(value any) (int, bool) {
	if s, ok := value.(string); ok {
		value = json.Number(s)
	}
	n, err := NonNegativeInt(value)
	return n, err == nil
}
