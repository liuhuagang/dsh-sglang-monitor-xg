/**
 * JSONL ledger: persists every sample point (all backend candidates) to
 * `~/.dsh/dsh-engine-monitor/` (or `$DSH_HOME/dsh-engine-monitor/`), one
 * JSON object per line, rotated daily. Disk failures only warn — the ledger
 * must never take the sampler down (the exporter 兜底 lesson applies to any
 * host-side persistence).
 *
 * 历史：2026-12-06 前身为 dsh-sglang-monitor-xg，落盘目录
 * ~/.dsh/dsh-sglang-monitor/sglang-*.jsonl 保留不迁移（历史数据仍可查）。
 *
 * @module dsh-engine-monitor-xg/ledger
 */

import { appendFile, mkdir } from 'node:fs/promises'
import { homedir } from 'node:os'
import { join } from 'node:path'
import type { SamplePoint } from './types.ts'

export function dataDir(): string {
  const base = process.env.DSH_HOME || join(homedir(), '.dsh')
  return join(base, 'dsh-engine-monitor')
}

function dayStamp(ts: number): string {
  const d = new Date(ts)
  const pad = (n: number): string => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`
}

export class Ledger {
  private dir: string
  private ready: Promise<unknown> | null = null
  private disabled = false

  constructor(dir: string = dataDir()) {
    this.dir = dir
  }

  private ensureReady(): Promise<unknown> {
    if (this.ready === null) {
      this.ready = mkdir(this.dir, { recursive: true }).catch(error => {
        this.disabled = true
        console.warn(`[dsh-engine-monitor-xg] ledger dir unavailable (${this.dir}): ${String(error)}`)
      })
    }
    return this.ready
  }

  private async append(row: SamplePoint): Promise<void> {
    if (this.disabled) return
    try {
      await this.ensureReady()
      const file = join(this.dir, `engine-${dayStamp(Date.now())}.jsonl`)
      await appendFile(file, `${JSON.stringify(row)}\n`, { encoding: 'utf8', flag: 'a' })
    } catch (error) {
      console.warn(`[dsh-engine-monitor-xg] ledger append failed: ${String(error)}`)
    }
  }

  recordPoint(point: SamplePoint): void {
    void this.append(point)
  }
}
