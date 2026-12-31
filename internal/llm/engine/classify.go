package engine

import (
	"context"
	"time"

	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/llm/engine/interruptclassify"
)

type InterruptAction = interruptclassify.InterruptAction

const (
	InterruptCancel = interruptclassify.InterruptCancel
	InterruptSteer  = interruptclassify.InterruptSteer
)

type InterruptActivity = interruptclassify.InterruptActivity

func Classify(ctx context.Context, provider core.Provider, prompt string, timeout time.Duration) (string, error) {
	return interruptclassify.Classify(ctx, provider, prompt, timeout)
}

func ClassifyInterruptImmediate(msg string) (InterruptAction, bool) {
	return interruptclassify.ClassifyInterruptImmediate(msg)
}

func ClassifyInterrupt(ctx context.Context, fastProvider core.Provider, msg string, activity InterruptActivity) InterruptAction {
	return interruptclassify.ClassifyInterrupt(ctx, fastProvider, msg, activity)
}
