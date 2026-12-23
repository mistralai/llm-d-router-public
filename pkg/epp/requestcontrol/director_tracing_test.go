package requestcontrol

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"k8s.io/apimachinery/pkg/types"

	reqcommon "github.com/llm-d/llm-d-router/pkg/common/request"
	fwkdl "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/datalayer"
	fwksched "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/scheduling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/handlers"
)

func installDirectorSpanRecorder(t *testing.T) *tracetest.SpanRecorder {
	t.Helper()
	recorder := tracetest.NewSpanRecorder()
	previous := otel.GetTracerProvider()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	otel.SetTracerProvider(provider)
	t.Cleanup(func() {
		otel.SetTracerProvider(previous)
		_ = provider.Shutdown(context.Background())
	})
	return recorder
}

func newTracingTestRequest(t *testing.T) (*handlers.RequestContext, *fwkdl.EndpointMetadata, []fwkdl.Endpoint, *fwksched.SchedulingResult) {
	t.Helper()
	meta := &fwkdl.EndpointMetadata{
		ID:          types.NamespacedName{Name: "pod-1", Namespace: "default"},
		Address:     "10.0.0.1",
		Port:        "8000",
		MetricsHost: "10.0.0.1:8000",
	}
	ep := fwkdl.NewEndpoint(meta, nil)
	schedEp := fwksched.NewEndpoint(meta, nil, nil)
	schedResult := &fwksched.SchedulingResult{
		PrimaryProfileName: "default",
		ProfileResults: map[string]*fwksched.ProfileRunResult{
			"default": {TargetEndpoints: []fwksched.Endpoint{schedEp}},
		},
	}
	parser := openai.NewOpenAIParser()
	rawBody := []byte(`{"model":"test-model","prompt":"hello"}`)
	headers := map[string]string{
		reqcommon.RequestIDHeaderKey: "req-trace-1",
		":path":                      "/v1/completions",
	}
	reqCtx := &handlers.RequestContext{
		Request: &handlers.Request{
			ID:      "epp-req-trace-1",
			Headers: headers,
			RawBody: rawBody,
		},
		Parser: parser,
	}
	return reqCtx, meta, []fwkdl.Endpoint{ep}, schedResult
}

func TestDirectorHandleRequestEmitsStageSpans(t *testing.T) {
	t.Run("success emits admission, data_producers, and prepare_request under request_orchestration", func(t *testing.T) {
		recorder := installDirectorSpanRecorder(t)
		reqCtx, _, endpoints, schedResult := newTracingTestRequest(t)
		parseResult, err := reqCtx.Parser.ParseRequest(context.Background(), reqCtx.Request.RawBody, reqCtx.Request.Headers)
		require.NoError(t, err)

		ds := &mockDatastore{pods: endpoints}
		director := NewDirectorWithConfig(
			ds,
			&mockScheduler{scheduleResults: schedResult},
			&mockAdmissionController{},
			NewCachedEndpointCandidates(context.Background(), NewDatastoreEndpointCandidates(ds), time.Minute),
			NewConfig(),
		)

		_, err = director.HandleRequest(context.Background(), reqCtx, parseResult.Body)
		require.NoError(t, err)

		byName := make(map[string]sdktrace.ReadOnlySpan)
		for _, s := range recorder.Ended() {
			byName[s.Name()] = s
		}

		root, ok := byName["request_orchestration"]
		require.True(t, ok)
		for _, stage := range []string{"epp.admission", "epp.data_producers", "epp.prepare_request"} {
			span, exists := byName[stage]
			require.True(t, exists, "missing span %s", stage)
			require.Equal(t, root.SpanContext().SpanID(), span.Parent().SpanID(), "span %s parent mismatch", stage)
			require.Equal(t, codes.Unset, span.Status().Code)
		}
	})

	t.Run("admission error marks epp.admission failed and skips later stages", func(t *testing.T) {
		recorder := installDirectorSpanRecorder(t)
		reqCtx, _, endpoints, schedResult := newTracingTestRequest(t)
		parseResult, err := reqCtx.Parser.ParseRequest(context.Background(), reqCtx.Request.RawBody, reqCtx.Request.Headers)
		require.NoError(t, err)

		ds := &mockDatastore{pods: endpoints}
		director := NewDirectorWithConfig(
			ds,
			&mockScheduler{scheduleResults: schedResult},
			&mockAdmissionController{admitErr: errors.New("queue full")},
			NewCachedEndpointCandidates(context.Background(), NewDatastoreEndpointCandidates(ds), time.Minute),
			NewConfig(),
		)

		_, err = director.HandleRequest(context.Background(), reqCtx, parseResult.Body)
		require.Error(t, err)

		byName := make(map[string]sdktrace.ReadOnlySpan)
		for _, s := range recorder.Ended() {
			byName[s.Name()] = s
		}

		admitSpan, ok := byName["epp.admission"]
		require.True(t, ok)
		require.Equal(t, codes.Error, admitSpan.Status().Code)
		_, hasDP := byName["epp.data_producers"]
		require.False(t, hasDP)
		_, hasPrep := byName["epp.prepare_request"]
		require.False(t, hasPrep)
	})

	t.Run("pre-request plugin error marks epp.prepare_request failed", func(t *testing.T) {
		recorder := installDirectorSpanRecorder(t)
		reqCtx, _, endpoints, schedResult := newTracingTestRequest(t)
		parseResult, err := reqCtx.Parser.ParseRequest(context.Background(), reqCtx.Request.RawBody, reqCtx.Request.Headers)
		require.NoError(t, err)

		ds := &mockDatastore{pods: endpoints}
		director := NewDirectorWithConfig(
			ds,
			&mockScheduler{scheduleResults: schedResult},
			&mockAdmissionController{},
			NewCachedEndpointCandidates(context.Background(), NewDatastoreEndpointCandidates(ds), time.Minute),
			NewConfig().WithPreRequestPlugins(&mockPreRequestPlugin{
				name: "failing-pre-req",
				err:  errors.New("pre-request boom"),
			}),
		)

		_, err = director.HandleRequest(context.Background(), reqCtx, parseResult.Body)
		require.Error(t, err)

		byName := make(map[string]sdktrace.ReadOnlySpan)
		for _, s := range recorder.Ended() {
			byName[s.Name()] = s
		}

		prepSpan, ok := byName["epp.prepare_request"]
		require.True(t, ok)
		require.Equal(t, codes.Error, prepSpan.Status().Code)
	})
}
