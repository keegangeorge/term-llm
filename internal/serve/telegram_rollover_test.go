package serve

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	tgbotapi "github.com/go-telegram-bot-api/telegram-bot-api/v5"
	"github.com/term-llm/term-llm/internal/llm/core"
	"github.com/term-llm/term-llm/internal/testutil/must"
)

type telegramWindowBot struct {
	fakeBotSender
	visible map[int]string
	failID  int
}

func (b *telegramWindowBot) Send(c tgbotapi.Chattable) (tgbotapi.Message, error) {
	if e, ok := c.(tgbotapi.EditMessageTextConfig); ok {
		if e.Text == b.visible[e.MessageID] {
			return tgbotapi.Message{}, errors.New("Bad Request: message is not modified")
		}
		if e.MessageID == b.failID {
			return tgbotapi.Message{}, errors.New("edit rejected")
		}
	}
	msg, err := b.fakeBotSender.Send(c)
	if err == nil {
		switch v := c.(type) {
		case tgbotapi.MessageConfig:
			b.visible[msg.MessageID] = v.Text
		case tgbotapi.EditMessageTextConfig:
			b.visible[v.MessageID] = v.Text
		}
	}
	return msg, err
}

func TestTelegramRolloverReplacesDiscardedAttempt(t *testing.T) {
	first := strings.Repeat("界", telegramMaxMessageLen)
	for _, tc := range []struct {
		name, prefix, answer string
		tick, reload         bool
	}{
		{"short", "", "FINAL", false, false},
		{"longer", first + "prior", strings.Repeat("新", telegramMaxMessageLen*3) + "FINAL", true, false},
		{"boundary", first, "", false, false},
		{"identical middle chunk", "", first + strings.Repeat("D", telegramMaxMessageLen) + "FINAL", false, false},
		{"reload", first + "prior", "FINAL", false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			bot := &telegramWindowBot{visible: map[int]string{5: "unrelated"}}
			bot.nextID = 10
			p := newTelegramPresentation(bot, 1, 2, nil, time.Nanosecond)
			a := newTelegramEventAccumulator(nil)
			a.Apply(core.Event{Type: core.EventTextDelta, Text: tc.prefix, ProviderTurnIndexSet: true})
			a.Apply(core.Event{Type: core.EventTextDelta, Text: strings.Repeat("D", 2*telegramMaxMessageLen+10), ProviderTurnIndexSet: true, ProviderTurnIndex: 1})
			p.renderTick(a.Text(), "", "")
			a.Apply(core.Event{Type: core.EventAttemptDiscard, ProviderTurnIndexSet: true, ProviderTurnIndex: 1})
			if tc.reload {
				saved := &telegramContinuation{Text: a.Text()}
				p.checkpoint(saved)
				data, err := json.Marshal(saved)
				must.NoErr(t, err)
				var restored telegramContinuation
				must.NoErr(t, json.Unmarshal(data, &restored))
				p = newTelegramPresentation(bot, 1, restored.MessageID, &restored, time.Nanosecond)
				a = newTelegramEventAccumulator(&restored)
			}
			a.Apply(core.Event{Type: core.EventTextDelta, Text: tc.answer, ProviderTurnIndexSet: true, ProviderTurnIndex: 1})
			if tc.tick {
				p.renderTick(a.Text(), "", "")
			}
			must.NoErr(t, p.finalizeText(t.Context(), a.Text(), false))
			if bot.visible[5] != "unrelated" {
				t.Fatal("edited unrelated message")
			}
			var got strings.Builder
			for id := 2; id < bot.nextID; id++ {
				if text := bot.visible[id]; id != 5 && text != "(draft discarded)" {
					got.WriteString(text)
				}
			}
			if got.String() != tc.prefix+tc.answer {
				t.Fatalf("visible answer length %d, want %d", got.Len(), len(tc.prefix+tc.answer))
			}
		})
	}
}

func TestTelegramRolloverFailedRetractionRetriesWithoutLosingAnswer(t *testing.T) {
	bot := &telegramWindowBot{visible: map[int]string{}}
	bot.nextID = 10
	p := newTelegramPresentation(bot, 1, 2, nil, time.Nanosecond)
	p.renderTick(strings.Repeat("D", telegramMaxMessageLen+10), "", "")
	bot.failID = 2
	if err := p.finalizeText(t.Context(), "FINAL", false); err == nil {
		t.Fatal("failed replacement edit reported success")
	}
	bot.failID = 11
	if err := p.finalizeText(t.Context(), "FINAL", false); err == nil || bot.visible[2] != "FINAL" {
		t.Fatalf("answer=%q, err=%v", bot.visible[2], err)
	}
	bot.failID = 0
	must.NoErr(t, p.finalizeText(t.Context(), "FINAL", false))
	if bot.visible[11] != "(draft discarded)" {
		t.Fatal("stale draft survived retry")
	}
}
