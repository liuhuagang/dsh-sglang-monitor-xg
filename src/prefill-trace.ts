/**
 * PrefillTrace: host-side store joining DSH session model calls (fed by
 * `session/created` + `session/event`) with the engine prefill events
 * detected by the sampler every tick (any supported engine — SGLang /
 * Strata / Basalt), and producing session attribution.
 *
 * The join is approximate — no supported engine exposes per-request identity
 * (see logic.attributePrefills for the candidate rule):
 *   - a DSH call is a candidate for a prefill event when it started within
 *     [event.ts − 3min, event.ts + 3s] and was still in flight then
 *     (or closed within a 5s grace)
 *   - exactly one candidate → 'exact'; several → 'ambiguous'; none →
 *     'external' (traffic from outside DSH, e.g. eval jobs)
 *
 * In-memory only: after a DSH/plugin restart the ledger is empty and events
 * are 'external' until new calls start.
 *
 * @module dsh-engine-monitor-xg/prefill-trace
 */

import {
  attributePrefills,
  ledgerApplyEvent,
  ledgerFinalizeOpen,
  ledgerPruneStale,
  newCallLedger,
  type PrefillAttribution,
} from './logic.ts'
import type { PrefillEvent, SamplePoint } from './types.ts'

/** One in-flight DSH session model call (for the UI / tool). */
export type InFlightInfo = {
  sessionId: string
  title: string | null
  provider: string | null
  model: string | null
  /** step/start time, ms */
  startedAt: number
  /** DSH-side first-token time, ms (null = not arrived yet) */
  firstTokenAt: number | null
  /** how long the call has been running, ms */
  waitingMs: number
}

/** Attribution report (REST / tool shape). */
export type PrefillReport = {
  ts: number
  /** last `window` prefill events, most recent first */
  events: PrefillAttribution[]
  inFlight: InFlightInfo[]
}

type LedgerEvent = { time: number; type: string; data: unknown }

export class PrefillTrace {
  private readonly ledger = newCallLedger()
  private readonly events: PrefillEvent[] = []
  private readonly eventCap = 400

  /** Bulk replay of one session's own events (session/created). */
  replaySession(sessionId: string, events: readonly LedgerEvent[]): void {
    let lastTime = 0
    for (const ev of events) {
      ledgerApplyEvent(this.ledger, sessionId, ev)
      lastTime = Math.max(lastTime, ev.time)
    }
    if (lastTime > 0) ledgerFinalizeOpen(this.ledger, sessionId, lastTime)
  }

  /** One live session event (session/event). */
  applyEvent(sessionId: string, event: LedgerEvent): void {
    ledgerApplyEvent(this.ledger, sessionId, event)
  }

  /** Record the new prefill events of a sampler tick + prune stale calls. */
  recordPoint(point: SamplePoint): void {
    for (const s of point.servers) {
      if (s.prefillEvent !== null) {
        this.events.push(s.prefillEvent)
        if (this.events.length > this.eventCap) {
          this.events.splice(0, this.events.length - this.eventCap)
        }
      }
    }
    ledgerPruneStale(this.ledger, Date.now())
  }

  /** Attribution report: last `window` events (most recent first) + in-flight calls. */
  report(window: number): PrefillReport {
    const n = Math.max(1, Math.min(window, this.eventCap))
    const slice = this.events.slice(-n).reverse()
    const now = Date.now()
    const inFlight: InFlightInfo[] = []
    for (const c of this.ledger.calls.values()) {
      if (c.closedAt !== null) continue
      inFlight.push({
        sessionId: c.sessionId,
        title: this.ledger.titles.get(c.sessionId) ?? null,
        provider: c.provider,
        model: c.model,
        startedAt: c.startedAt,
        firstTokenAt: c.firstTokenAt,
        waitingMs: Math.max(0, now - c.startedAt),
      })
    }
    inFlight.sort((a, b) => b.startedAt - a.startedAt)
    return { ts: now, events: attributePrefills(slice, this.ledger), inFlight }
  }
}
