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
	"errors"
	"maps"
	"strings"
	"time"

	"github.com/google/uuid"
	"k8s.io/utils/ptr"

	errcommon "github.com/llm-d/llm-d-router/pkg/common/error"
	"github.com/llm-d/llm-d-router/pkg/common/observability/tracing"
	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkplugin "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/plugin"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	reqdataprodprefix "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/approximateprefix"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/inflightload"
	mmproducer "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/multimodal"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/dataproducer/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/forwardtokens"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/anthropic"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	parserutil "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/util"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/requestheader/outlenbucket"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/screener/disaggregatedsetrollout"
	rendezvousfilter "github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/scheduling/filter/rendezvous"
	"github.com/llm-d/llm-d-router/pkg/epp/metrics"
	"github.com/llm-d/llm-d-router/pkg/epp/requestcontrol"
)

// parsedRequestPluginReqs records active plugin constraints on envelope-only
// parsed request reuse (Session.OnParsedRequest). Computed once per Engine.
type parsedRequestPluginReqs struct {
	// disabled is true when an active plugin unconditionally reads decoded
	// protocol structs (ChatCompletions, Messages, Responses, Completions).
	disabled bool
	// vllmTokenProducer is true when token-producer is active with the vllm
	// backend; parsed reuse is then allowed only when ctx carries a rendered
	// PromptTokens from an upstream in-process render step.
	vllmTokenProducer bool
	// inFlightLoad is true when in-flight-load-producer is active; parsed reuse
	// falls back for requests carrying fields it reads from typed structs
	// (modalities on chat completions, multi-prompt completions, prompt_embeds).
	inFlightLoad bool
}

type pluginLister interface {
	Plugins() []fwkplugin.Plugin
}

type tokenizerBackendReporter interface {
	Backend() string
}

// resolveParsedRequestPluginReqs inspects all plugins reachable through handle
// and director to determine whether envelope-only parsed request reuse is safe.
func resolveParsedRequestPluginReqs(handle fwkplugin.HandlePlugins, director Director) parsedRequestPluginReqs {
	var reqs parsedRequestPluginReqs
	classify := func(p fwkplugin.Plugin) {
		if p == nil {
			return
		}
		switch p.TypedName().Type {
		case outlenbucket.PluginType,
			forwardtokens.PluginType,
			mmproducer.ProducerType,
			reqdataprodprefix.ApproxPrefixCachePluginType,
			reqdataprodprefix.MultiClusterPluginType,
			rendezvousfilter.MultiClusterFilterType,
			disaggregatedsetrollout.PluginType:
			reqs.disabled = true
		case tokenizer.PluginType:
			if br, ok := p.(tokenizerBackendReporter); ok && br.Backend() == tokenizer.BackendVLLM {
				reqs.vllmTokenProducer = true
			} else {
				reqs.disabled = true
			}
		case inflightload.InFlightLoadProducerType:
			reqs.inFlightLoad = true
		}
	}
	if handle != nil {
		for _, p := range handle.GetAllPlugins() {
			classify(p)
		}
		for _, p := range handle.GetAllPluginsWithNames() {
			classify(p)
		}
	}
	if lister, ok := director.(pluginLister); ok {
		for _, p := range lister.Plugins() {
			classify(p)
		}
	}
	return reqs
}

// CanUseParsedRequest reports whether s can route bodyMap via OnParsedRequest
// without re-parsing the serialized JSON wire bytes.
//
// Reuse is enabled only for trusted callers without an unsanitized-body marker,
// when tool-calling telemetry is off, the active parser is a supported built-in
// JSON parser on an eligible API path, no active plugin requires decoded typed
// protocol structs that are unavailable, and the envelope fields validate
// cleanly. Callers must fall back to OnRequestBody whenever this returns false.
func (s *Session) CanUseParsedRequest(ctx context.Context, bodyMap map[string]any) bool {
	_, _, ok := s.parsedRequestTarget(ctx, bodyMap)
	return ok
}

// OnParsedRequest routes a request whose top-level JSON envelope was already
// decoded by a trusted in-process caller (such as Coordinator), skipping a
// second full JSON parse of large prompt or multimodal payloads.
//
// bodyMap is shallow-cloned before invoking the Director so request-phase
// mutations never modify the caller's shared map. When unmutated, the returned
// RoutingDecision has MutatedBody == nil so the caller can forward its original
// body segments with zero copy. Callers should check CanUseParsedRequest first
// and fall back to OnRequestBody when ineligible.
func (s *Session) OnParsedRequest(ctx context.Context, bodyMap map[string]any, bodyLen int64, reqMetadata map[string]any) (RoutingDecision, error) {
	ctx = s.activeContext(ctx)

	if s.Request == nil {
		s.Request = &requestcontrol.Request{}
	}
	if s.Request.ID == "" {
		s.Request.ID = uuid.NewString()
	}
	s.Request.Metadata = reqMetadata
	s.Request.RawBody = nil
	s.RequestSize = int(bodyLen)
	s.bodyReceived = true

	before := time.Now()
	parser, apiType, ok := s.parsedRequestTarget(ctx, bodyMap)
	if !ok {
		err := errcommon.Error{Code: errcommon.BadRequest, Msg: "request is not eligible for parsed body reuse"}
		s.RecordError(err)
		return RoutingDecision{}, err
	}

	parsedBody, ok := buildParsedInferenceBody(apiType, bodyMap)
	metrics.RecordPluginProcessingLatency(fwkrh.RequestParsingExtensionPoint, parser.TypedName().Type, parser.TypedName().Name, time.Since(before))
	if !ok {
		err := errcommon.Error{Code: errcommon.BadRequest, Msg: "invalid parsed request envelope"}
		s.RecordError(err)
		return RoutingDecision{}, err
	}

	s.SkipResponseProcessing = false
	updated, err := s.deps.Director.HandleRequest(ctx, &s.RequestContext, parsedBody)
	s.apply(updated)
	tracing.AttributeRequest(ctx, s.span)
	if err != nil {
		s.RecordError(err)
		return RoutingDecision{}, err
	}

	var mutatedBody []byte
	if len(s.Request.RawBody) > 0 {
		mutatedBody = s.Request.RawBody
	}
	return s.completeRequestBody(ctx, mutatedBody, false, false, nil), nil
}

// parsedRequestTarget validates all preconditions for OnParsedRequest and
// returns the resolved parser and API type when eligible.
func (s *Session) parsedRequestTarget(ctx context.Context, bodyMap map[string]any) (fwkrh.Parser, reqcommon.APIType, bool) {
	if bodyMap == nil || s.Request == nil {
		return nil, 0, false
	}
	if !s.TrustedCaller || hasUnsanitizedBodyHeader(s.Request.Headers) {
		return nil, 0, false
	}
	if s.deps.ToolCallingTelemetryEnabled {
		return nil, 0, false
	}
	reqs := s.deps.parsedRequestReqs
	if reqs.disabled {
		return nil, 0, false
	}
	if reqs.vllmTokenProducer && reqcommon.PreTokenizedPromptFromContext(ctx) == nil {
		return nil, 0, false
	}

	parser, err := s.getOrResolveParser()
	if err != nil || parser == nil {
		return nil, 0, false
	}
	apiType, supported := parsedRequestAPIType(parser, fwkrequest.GetRequestPath(s.Request.Headers))
	if !supported {
		return nil, 0, false
	}
	if !eligibleParsedEnvelope(apiType, bodyMap, reqs) {
		return nil, 0, false
	}
	return parser, apiType, true
}

func hasUnsanitizedBodyHeader(headers map[string]string) bool {
	if headers == nil {
		return false
	}
	for k, v := range headers {
		if strings.EqualFold(k, reqcommon.UnsanitizedBodyHeaderKey) && strings.EqualFold(strings.TrimSpace(v), "true") {
			return true
		}
	}
	return false
}

// parsedRequestAPIType returns the API type when parser is a supported built-in
// JSON parser and path is an eligible inference endpoint. Render endpoints,
// count_tokens, multipart/binary endpoints, embeddings, conversations,
// decisions, and custom Parser plugins return false so they fall back to
// OnRequestBody.
func parsedRequestAPIType(parser fwkrh.Parser, path string) (reqcommon.APIType, bool) {
	switch parser.(type) {
	case *openai.OpenAIParser:
		switch {
		case fwkrequest.MatchPathSuffix(path, "/chat/completions"):
			return reqcommon.APITypeChatCompletions, true
		case fwkrequest.MatchPathSuffix(path, "/completions"):
			return reqcommon.APITypeCompletions, true
		case fwkrequest.MatchPathSuffix(path, "/responses"):
			return reqcommon.APITypeResponses, true
		default:
			return 0, false
		}
	case *anthropic.AnthropicParser:
		if fwkrequest.MatchPathSuffix(path, "/messages") {
			return reqcommon.APITypeMessages, true
		}
		return 0, false
	default:
		return 0, false
	}
}

// eligibleParsedEnvelope verifies lightweight O(1) envelope invariants that the
// built-in parsers enforce so malformed or edge-case requests fall back to
// OnRequestBody for identical error messages and plugin behavior.
func eligibleParsedEnvelope(apiType reqcommon.APIType, bodyMap map[string]any, reqs parsedRequestPluginReqs) bool {
	stream, err := reqcommon.StreamRequested(bodyMap)
	if err != nil {
		return false
	}
	if val, present := reqcommon.FieldValue(bodyMap, reqcommon.FieldCacheSalt); present {
		if _, ok := val.(string); !ok {
			return false
		}
	}
	if val, present := reqcommon.FieldValue(bodyMap, reqcommon.FieldModel); present {
		if _, ok := val.(string); !ok {
			return false
		}
	}
	switch apiType {
	case reqcommon.APITypeChatCompletions:
		if !hasNonEmptyJSONArray(bodyMap["messages"]) {
			return false
		}
		if reqs.inFlightLoad {
			if _, present := reqcommon.FieldValue(bodyMap, "modalities"); present {
				return false
			}
		}
	case reqcommon.APITypeMessages:
		if !hasNonEmptyJSONArray(bodyMap["messages"]) {
			return false
		}
	case reqcommon.APITypeResponses:
		if !hasNonNullJSONValue(bodyMap[reqcommon.FieldInput]) {
			return false
		}
	case reqcommon.APITypeCompletions:
		prompt, ok := bodyMap[reqcommon.FieldPrompt]
		if !ok || !hasNonNullJSONValue(prompt) {
			return false
		}
		if _, hasEmbeds := bodyMap[reqcommon.FieldPromptEmbeds]; hasEmbeds {
			return false
		}
		if (stream || reqs.inFlightLoad) && isJSONArrayValue(prompt) {
			// Streamed multi-prompt completions need ObserveBatchPrefill, and
			// in-flight-load-producer reads Completions.Prompt element counts.
			return false
		}
	default:
		return false
	}
	return true
}

// buildParsedInferenceBody constructs an InferenceRequestBody with a
// shallow-cloned PayloadMap and all routing-envelope fields populated to match
// the corresponding built-in parser.
func buildParsedInferenceBody(apiType reqcommon.APIType, bodyMap map[string]any) (*fwkrequest.InferenceRequestBody, bool) {
	return buildParsedInferenceBodyWithPayload(apiType, cloneParsedPayload(bodyMap), nil)
}

func buildParsedInferenceBodyWithPayload(apiType reqcommon.APIType, payload fwkrequest.PayloadMap, rawBody []byte) (*fwkrequest.InferenceRequestBody, bool) {
	stream, err := reqcommon.StreamRequested(payload)
	if err != nil {
		return nil, false
	}
	body := &fwkrequest.InferenceRequestBody{
		Payload: payload,
		RawBody: rawBody,
		Stream:  stream,
	}
	if val, present := reqcommon.FieldValue(payload, reqcommon.FieldModel); present {
		if model, ok := val.(string); ok {
			body.Model = model
		}
	}
	if _, present := reqcommon.FieldValue(payload, reqcommon.FieldTruncatePromptTokens); present {
		body.TruncatePromptTokens = true
	} else if apiType == reqcommon.APITypeResponses && hasParsedResponsesTruncation(payload) {
		body.TruncatePromptTokens = true
	}
	if n, ok := reqcommon.OutputTokenLimit(payload, apiType); ok {
		body.MaxOutputTokens = ptr.To(int64(n))
	}
	return body, true
}

var (
	errIneligibleEnvelope = errors.New("ineligible envelope")

	chatEnvelopeRawFields        = []string{reqcommon.FieldPrompt}
	completionsEnvelopeRawFields = []string{reqcommon.FieldPrompt}
	responsesEnvelopeRawFields   = []string{reqcommon.FieldInput, reqcommon.FieldInstructions}
	messagesEnvelopeRawFields    = []string{"system"}
)

func envelopeRawFieldsForAPI(apiType reqcommon.APIType) []string {
	switch apiType {
	case reqcommon.APITypeChatCompletions:
		return chatEnvelopeRawFields
	case reqcommon.APITypeCompletions:
		return completionsEnvelopeRawFields
	case reqcommon.APITypeResponses:
		return responsesEnvelopeRawFields
	case reqcommon.APITypeMessages:
		return messagesEnvelopeRawFields
	default:
		return nil
	}
}

// tryParseEnvelope attempts the single-pass zero-copy envelope fast path for
// Session.onRequestBody when no active plugin or telemetry mode requires
// decoded typed protocol structs. It keeps large prompt and multimodal payloads
// as zero-copy json.RawMessage slices into rawBody while enforcing the same
// structural invariants as the built-in parsers. Any parse error, type
// mismatch, or ineligible field returns (nil, false) so the caller falls back
// to parser.ParseRequest for identical error messages and edge-case semantics.
func (s *Session) tryParseEnvelope(ctx context.Context, parser fwkrh.Parser, rawBody []byte) (*fwkrh.ParseResult, bool) {
	if parser == nil || s.Request == nil || s.deps.ToolCallingTelemetryEnabled {
		return nil, false
	}
	reqs := s.deps.parsedRequestReqs
	if reqs.disabled {
		return nil, false
	}
	if reqs.vllmTokenProducer && reqcommon.PreTokenizedPromptFromContext(ctx) == nil {
		return nil, false
	}
	apiType, supported := parsedRequestAPIType(parser, fwkrequest.GetRequestPath(s.Request.Headers))
	if !supported {
		return nil, false
	}

	before := time.Now()
	bodyMap, err := parserutil.UnmarshalEnvelope(rawBody, envelopeRawFieldsForAPI(apiType)...)
	if err != nil {
		return nil, false
	}
	if !eligibleRawEnvelope(apiType, bodyMap, reqs) {
		return nil, false
	}
	parsedBody, ok := buildParsedInferenceBodyWithPayload(apiType, fwkrequest.PayloadMap(bodyMap), rawBody)
	if !ok {
		return nil, false
	}
	metrics.RecordPluginProcessingLatency(fwkrh.RequestParsingExtensionPoint, parser.TypedName().Type, parser.TypedName().Name, time.Since(before))
	return &fwkrh.ParseResult{
		Body:          parsedBody,
		JSONValidated: true,
	}, true
}

// eligibleRawEnvelope extends eligibleParsedEnvelope with zero-allocation
// structural checks matching the built-in OpenAI and Anthropic parsers on raw
// JSON bytes returned by parserutil.UnmarshalEnvelope.
func eligibleRawEnvelope(apiType reqcommon.APIType, bodyMap map[string]any, reqs parsedRequestPluginReqs) bool {
	if !eligibleParsedEnvelope(apiType, bodyMap, reqs) {
		return false
	}
	switch apiType {
	case reqcommon.APITypeChatCompletions:
		if !validJSONObjectArray(bodyMap["messages"], false) {
			return false
		}
		if !validOptionalJSONArray(bodyMap["tools"]) ||
			!validOptionalJSONArray(bodyMap["documents"]) ||
			!validOptionalJSONStringArray(bodyMap["modalities"]) ||
			!validOptionalString(bodyMap["chat_template"]) ||
			!validOptionalBool(bodyMap["return_assistant_tokens_mask"]) ||
			!validOptionalBool(bodyMap["continue_final_message"]) ||
			!validOptionalBool(bodyMap["add_generation_prompt"]) ||
			!validOptionalJSONObject(bodyMap["chat_template_kwargs"]) {
			return false
		}
	case reqcommon.APITypeMessages:
		if !validJSONObjectArray(bodyMap["messages"], false) {
			return false
		}
		if !validOptionalAnthropicSystem(bodyMap["system"]) {
			return false
		}
		if !isNullOrAbsent(bodyMap["tools"]) && !validJSONObjectArray(bodyMap["tools"], true) {
			return false
		}
	case reqcommon.APITypeResponses:
		if !validOptionalString(bodyMap["previous_response_id"]) {
			return false
		}
		if hasCaseVariantKey(bodyMap, reqcommon.FieldInput) ||
			hasCaseVariantKey(bodyMap, reqcommon.FieldCacheSalt) ||
			hasCaseVariantKey(bodyMap, "previous_response_id") {
			return false
		}
	case reqcommon.APITypeCompletions:
		if !validNonEmptyJSONStringRaw(bodyMap[reqcommon.FieldPrompt]) {
			return false
		}
		if hasCaseVariantKey(bodyMap, reqcommon.FieldPrompt) ||
			hasCaseVariantKey(bodyMap, reqcommon.FieldCacheSalt) {
			return false
		}
	default:
		return false
	}
	return true
}

func isNullOrAbsent(v any) bool {
	if v == nil {
		return true
	}
	if raw, ok := v.(json.RawMessage); ok {
		return bytes.Equal(bytes.TrimSpace(raw), []byte("null"))
	}
	return false
}

func validOptionalString(v any) bool {
	if isNullOrAbsent(v) {
		return true
	}
	_, ok := v.(string)
	return ok
}

func validOptionalBool(v any) bool {
	if isNullOrAbsent(v) {
		return true
	}
	_, ok := v.(bool)
	return ok
}

func validOptionalJSONArray(v any) bool {
	if isNullOrAbsent(v) {
		return true
	}
	raw, ok := v.(json.RawMessage)
	if !ok {
		return false
	}
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) >= 2 && trimmed[0] == '[' && trimmed[len(trimmed)-1] == ']'
}

func validOptionalJSONObject(v any) bool {
	if isNullOrAbsent(v) {
		return true
	}
	raw, ok := v.(json.RawMessage)
	if !ok {
		return false
	}
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) >= 2 && trimmed[0] == '{' && trimmed[len(trimmed)-1] == '}'
}

func validOptionalJSONStringArray(v any) bool {
	if isNullOrAbsent(v) {
		return true
	}
	raw, ok := v.(json.RawMessage)
	if !ok {
		return false
	}
	valid, err := reqcommon.VisitJSONArrayElements(raw, func(elem json.RawMessage) error {
		trimmed := bytes.TrimSpace(elem)
		if len(trimmed) < 2 || trimmed[0] != '"' {
			return errIneligibleEnvelope
		}
		return nil
	})
	return valid && err == nil
}

func validJSONObjectArray(v any, allowEmpty bool) bool {
	raw, ok := v.(json.RawMessage)
	if !ok {
		return false
	}
	count := 0
	valid, err := reqcommon.VisitJSONArrayElements(raw, func(elem json.RawMessage) error {
		trimmed := bytes.TrimSpace(elem)
		if len(trimmed) == 0 || trimmed[0] != '{' {
			return errIneligibleEnvelope
		}
		count++
		return nil
	})
	return valid && err == nil && (allowEmpty || count > 0)
}

func validOptionalAnthropicSystem(v any) bool {
	if isNullOrAbsent(v) {
		return true
	}
	raw, ok := v.(json.RawMessage)
	if !ok {
		return false
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return false
	}
	if trimmed[0] == '"' {
		return len(trimmed) >= 2 && trimmed[len(trimmed)-1] == '"'
	}
	if trimmed[0] == '[' {
		return validJSONObjectArray(raw, true)
	}
	return false
}

func validNonEmptyJSONStringRaw(v any) bool {
	raw, ok := v.(json.RawMessage)
	if !ok {
		return false
	}
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) > 2 && trimmed[0] == '"' && trimmed[len(trimmed)-1] == '"'
}

func hasCaseVariantKey(bodyMap map[string]any, exact string) bool {
	for k := range bodyMap {
		if k != exact && strings.EqualFold(k, exact) {
			return true
		}
	}
	return false
}

// cloneParsedPayload shallow-clones bodyMap (plus kv_transfer_params when
// already decoded as map[string]any, because plugins such as p2p-source and
// selective-kv edit that sub-map in place) while keeping large json.RawMessage
// fields as zero-copy slices.
func cloneParsedPayload(bodyMap map[string]any) fwkrequest.PayloadMap {
	cloned := make(fwkrequest.PayloadMap, len(bodyMap))
	maps.Copy(cloned, bodyMap)
	if kv, ok := cloned[reqcommon.FieldKVTransferParams].(map[string]any); ok {
		cloned[reqcommon.FieldKVTransferParams] = maps.Clone(kv)
	}
	return cloned
}

// hasParsedResponsesTruncation matches OpenAIParser's Responses truncation rule:
// any present "truncation" key (including explicit JSON null) other than
// "disabled" counts as automatic truncation.
func hasParsedResponsesTruncation(payload fwkrequest.PayloadMap) bool {
	if _, present := payload["truncation"]; !present {
		return false
	}
	val, nonNull := reqcommon.FieldValue(payload, "truncation")
	if !nonNull {
		return true
	}
	s, ok := val.(string)
	return !ok || s != "disabled"
}

func hasNonNullJSONValue(v any) bool {
	if v == nil {
		return false
	}
	if raw, ok := v.(json.RawMessage); ok {
		trimmed := bytes.TrimSpace(raw)
		return len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null"))
	}
	return true
}

func isJSONArrayValue(v any) bool {
	switch val := v.(type) {
	case []any, []string, []int, []uint32:
		return true
	case json.RawMessage:
		trimmed := bytes.TrimSpace(val)
		return len(trimmed) > 0 && trimmed[0] == '['
	default:
		return false
	}
}

func hasNonEmptyJSONArray(v any) bool {
	switch val := v.(type) {
	case []any:
		return len(val) > 0
	case json.RawMessage:
		trimmed := bytes.TrimSpace(val)
		if len(trimmed) < 2 || trimmed[0] != '[' || trimmed[len(trimmed)-1] != ']' {
			return false
		}
		return len(bytes.TrimSpace(trimmed[1:len(trimmed)-1])) > 0
	default:
		return false
	}
}
