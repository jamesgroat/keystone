import { fmtBytes, fmtInt, fmtLatency, num } from "@/lib/format"
import type {
  AccelerationStatus,
  AiPortStatus,
  ChannelInfo,
  DetectorInfo,
  InferenceHealth,
  FeedEvent,
  KeystoneStatus,
  PairedCamera,
  PlateRead,
  VisionLocalStatus,
  WorkerStatus,
} from "@/lib/types"

/** Semantic status tone shared by badges, dots and card accents. */
export type Tone = "ok" | "info" | "warn" | "error" | "off"

export interface Chip {
  label: string
  tone?: Tone | "neutral"
  title?: string
}

export interface Row {
  label: string
  value: string
  title?: string
}

export interface Stat {
  label: string
  value: string
  tone?: Tone
}

export interface ServiceView {
  id: ServiceId
  title: string
  port?: string
  tone: Tone
  state: string
  headline?: string
  headlineSub?: string
  headlineMono?: boolean
  chips: Chip[]
  rows: Row[]
  stats?: Stat[]
  progress?: { label: string; detail: string; pct: number }
  people?: { name: string; refs: number }[]
  rejections?: Chip[]
  disabledHint?: string
  notice?: string
  noticeLabel?: string
  error?: string
  /** Heading for `error`: "Last error" (may predate a recovery) or the failing model. */
  errorLabel?: string
  raw: unknown
}

export type ServiceId =
  | "control"
  | "aiport"
  | "vision"
  | "search"
  | "faces"
  | "lpr"
  | "stt"
  | "enhance"

export const FACE_REJECT_HINTS: Record<string, string> = {
  blurry: "Sharpness below faces.min_sharpness (Laplacian variance of the native-resolution face crop)",
  small: "Face box smaller than faces.min_face_px (source pixels)",
  low_score: "Face detector confidence below faces.min_det_score",
  profile: "Head turn exceeded faces.max_yaw (near-profile angle)",
  yaw: "Head turn exceeded faces.max_yaw (near-profile angle)",
}

const AUDIO_LABELS: Record<string, string> = {
  alrmspeak: "Speech",
  speak: "Speech",
  speech: "Speech",
  alrmbark: "Dog bark",
  bark: "Dog bark",
  alrmsiren: "Siren",
  siren: "Siren",
  alrmsmoke: "Smoke alarm",
  smoke: "Smoke alarm",
  alrmcmonx: "CO alarm",
  cmonx: "CO alarm",
  alrmbabycry: "Baby cry",
  babycry: "Baby cry",
  alrmglassbreak: "Glass break",
  glassbreak: "Glass break",
  alrmcaralarm: "Car alarm",
  caralarm: "Car alarm",
  alrmcarhorn: "Car horn",
  carhorn: "Car horn",
  alrmburglar: "Burglar alarm",
  burglar: "Burglar alarm",
}

const SAFE_THUMB_RE = /^data:image\/(?:jpeg|png|webp);base64,[A-Za-z0-9+/=]+$/
const MAX_THUMB_CHARS = 20_000

export function safeThumb(raw: unknown): string | null {
  return typeof raw === "string" && raw.length <= MAX_THUMB_CHARS && SAFE_THUMB_RE.test(raw)
    ? raw
    : null
}

export function audioLabel(raw: unknown): string {
  const key = String(raw ?? "").trim()
  if (!key) return "Audio"
  return AUDIO_LABELS[key.toLowerCase()] ?? key
}

function obj<T extends object>(value: unknown): T {
  return (value && typeof value === "object" && !Array.isArray(value) ? value : {}) as T
}

function str(value: unknown): string {
  return value == null ? "" : String(value).trim()
}

/** "yolox_s (autolane/yolox-s-alpr@7233…, Apache-2.0)" → ["yolox_s", full]. */
export function shortModel(raw: unknown): [string, string] {
  const s = str(raw)
  const idx = s.indexOf(" (")
  return idx > 0 ? [s.slice(0, idx).trim(), s] : [s, s]
}

/** "OpenVINOExecutionProvider(GPU)" → "OpenVINO · GPU". */
export function providerLabel(raw: unknown): string {
  const s = str(raw)
  if (!s) return "—"
  if (s.toLowerCase() === "unloaded") return "Unloaded"
  if (s === "CoreAI") return "Core AI"
  const m = /^([A-Za-z]+?)(?:ExecutionProvider)?(?:\((.+)\))?$/.exec(s)
  if (!m) return s
  const base = m[1] === "CPU" ? "CPU" : m[1].replace(/^Openvino$/i, "OpenVINO")
  return m[2] ? `${base} · ${m[2].toUpperCase()}` : base
}

export function providerIsHardware(raw: unknown): boolean {
  const s = str(raw).toLowerCase()
  if (!s || s === "unloaded" || s === "coreai" || s.startsWith("cpu")) return false
  if (s.startsWith("openvino")) return /\((?:gpu|npu)(?:[._][\w.]+)?\)$/.test(s)
  return !s.includes("(cpu)")
}

// ---------------------------------------------------------------------------
// Acceleration
// ---------------------------------------------------------------------------

export interface AccelView {
  label: string
  detail: string
  hardware: boolean
  /** Set when the GPU was lost: suspended, or lost with automatic restart off. */
  warning?: string
  /** Informational: recent automatic restarts after GPU losses. */
  note?: string
  precision?: string
  devices: string[]
  videoDecode?: string
  fallbacks: { model: string; requestedProvider: string; reason: string }[]
  diagnostics?: string[]
  models: { key: string; label: string; provider: string; hardware: boolean; loaded: boolean }[]
}

const MODEL_LABELS: Record<string, string> = {
  embeddingsVision: "CLIP vision",
  embeddingsText: "CLIP text",
  aiportDetector: "AI Port detector",
  faceDetector: "Face detector",
  faceRecognizer: "Face recognizer",
  lprDetector: "Plate detector",
  lprOcr: "Plate OCR",
  faceEnhancer: "Face enhancer",
  sttEncoder: "Whisper encoder",
  sttDecoder: "Whisper decoder",
  visionCaptioner: "Caption model",
}

/** Providers only used when selected explicitly (acceleration.provider), as shown by providerLabel. */
const GPU_PROVIDERS = ["CUDA", "MIGraphX"]

const COREML_UNITS: Record<string, string> = {
  CPUAndNeuralEngine: "ANE",
  ALL: "ALL",
  CPUAndGPU: "GPU",
  CPUOnly: "CPU",
}

function accelerationHardware(status: KeystoneStatus, accel: AccelerationStatus) {
  const accelerators = accel.openvinoDevices?.filter(({ id }) => /^(?:GPU|NPU)(?:\.|$)/i.test(id)) ?? []
  const openvinoGpuCount = accelerators.filter(({ id }) => /^GPU(?:\.|$)/i.test(id)).length
  const intelRenderCount = (accel.hardware?.renderNodes ?? []).filter((node) => node.vendor === "Intel").length
  const suppressIntelRenderNodes = openvinoGpuCount > 0 && openvinoGpuCount >= intelRenderCount
  const devices = new Set(accelerators.map(({ name }) => name))
  for (const node of accel.hardware?.renderNodes ?? []) {
    if (node.vendor === "Intel" && suppressIntelRenderNodes) continue
    devices.add([node.vendor, node.deviceId].filter(Boolean).join(" ") || node.path)
  }
  for (const path of accel.hardware?.gpuDeviceFiles ?? []) {
    const vendor = path === "/dev/kfd" ? "AMD" : "NVIDIA"
    if (!accel.hardware?.renderNodes.some((node) => node.vendor === vendor)) devices.add(vendor)
  }
  const video = accel.hardware?.videoDecode
  let videoDecode
  if (video?.ready) {
    const backend = video.backend === "vaapi" ? "VA-API" : "VideoToolbox"
    const active = status.aiport?.pairedCameras?.filter((cam) => cam.hwaccelBackend === video.backend).length ?? 0
    videoDecode = active > 0 ? `${backend} · active on ${active} ${active === 1 ? "camera" : "cameras"}` : `${backend} · available`
  } else if (video) {
    videoDecode = accel.enabled === false || accel.ffmpegHwaccel === "none" ? "Software · hardware decode disabled" : "Software"
  }
  return {
    devices: [...devices],
    videoDecode,
    fallbacks: Object.entries(accel.fallbacks ?? {}).map(([model, fallback]) => ({
      model,
      requestedProvider: providerLabel(fallback.requestedProvider),
      reason: fallback.reason,
    })),
    diagnostics: accel.diagnostics,
  }
}

export function detectAcceleration(status: KeystoneStatus): AccelView {
  const view = { ...detectAccelerationBase(status), ...accelerationHardware(status, status.acceleration ?? {}) }
  const wd = obj<NonNullable<NonNullable<KeystoneStatus["acceleration"]>["gpuWatchdog"]>>(
    status.acceleration?.gpuWatchdog,
  )
  const restarts = num(wd.recentRestarts)
  const window = num(wd.windowMinutes, 30)
  if (wd.suspended) {
    // The suspension lasts for this process; the rolling recentRestarts count ages out.
    const lost = num(wd.suspendedAfterRestarts) || restarts
    return {
      ...view,
      label: "CPU · GPU suspended",
      detail: "Running on CPU",
      hardware: false,
      warning: `The GPU was lost ${lost} times within ${window} min, so every model is running on the CPU. Restart Keystone to try the GPU again.`,
    }
  }
  if (num(wd.lossDetectedAt) > 0 && !wd.restartOnLoss) {
    return {
      ...view,
      warning: `The GPU was lost${wd.lossModel ? ` (first seen in ${wd.lossModel})` : ""} and GPU models will keep failing. Automatic restart is off (acceleration.restart_on_gpu_loss); restart Keystone to recover.`,
    }
  }
  if (restarts > 0) {
    return {
      ...view,
      note: `Restarted ${restarts} time${restarts === 1 ? "" : "s"} in the last ${window} min to recover a lost GPU.`,
    }
  }
  return view
}

function detectAccelerationBase(status: KeystoneStatus): Omit<AccelView, "devices" | "videoDecode" | "fallbacks" | "diagnostics"> {
  const accel = obj<NonNullable<KeystoneStatus["acceleration"]>>(status.acceleration)
  const emb = obj<NonNullable<KeystoneStatus["embeddings"]>>(status.embeddings)
  const coremlCpuOnly = accel.coremlComputeUnits === "CPUOnly"
  const models = Object.entries(obj<Record<string, string>>(accel.activeProviders)).map(([key, provider]) => {
    const label = providerLabel(provider)
    const target = /^OpenVINO · ((?:GPU|NPU)(?:[._][\w.]+)?)$/.exec(label)?.[1].split("_")[0]
    const verified = !target || !accel.openvinoDevices || accel.openvinoDevices.some(({ id }) =>
      id === target || id.split(".")[0] === target,
    )
    return {
      key,
      label: MODEL_LABELS[key] ?? key,
      provider: label,
      hardware: verified && providerIsHardware(provider) && !(label === "CoreML" && coremlCpuOnly),
      loaded: str(provider).toLowerCase() !== "unloaded",
    }
  })
  if (accel.enabled === false) {
    return { models, label: "CPU", detail: "Hardware acceleration disabled", hardware: false }
  }
  for (const gpu of GPU_PROVIDERS) {
    const gpuCount = models.filter((m) => m.provider === gpu).length
    if (gpuCount) {
      const loadedCount = models.filter((m) => m.loaded).length
      const label = models.some((m) => m.provider === "CPU") ? `${gpu} + CPU` : `${gpu} · GPU`
      return { models, label, detail: `${gpu}ExecutionProvider on ${gpuCount}/${loadedCount} loaded models`, hardware: true }
    }
    if (str(accel.provider).toLowerCase() === gpu.toLowerCase()) {
      if (models.some((m) => m.provider === "CPU")) {
        return { models, label: "CPU", detail: "CPUExecutionProvider", hardware: false }
      }
      return { models, label: "Idle", detail: `No ${gpu} sessions loaded`, hardware: false }
    }
  }
  const coremlActive = models.some((m) => m.provider === "CoreML")
  const openvinoModels = models.filter((m) => m.provider.startsWith("OpenVINO"))
  const openvinoActive = openvinoModels.find((m) => m.hardware) ?? openvinoModels[0]
  const precision = str(coremlActive ? accel.coremlModelFormat : accel.precision) || undefined
  const base = { models, precision }

  if (Object.keys(accel).length) {
    const active = str(accel.label || accel.active)
    const backend = str(accel.backend || accel.provider || accel.executionProvider)
    const lb = backend.toLowerCase()
    const device = str(accel.device || accel.openvinoDevice)
    if (active) {
      const pretty = /^openvino$/i.test(backend) ? "OpenVINO" : backend
      const where = device ? ` on ${device.toUpperCase()}` : ""
      return { ...base, label: active, detail: pretty ? `${pretty}${where}` : active, hardware: !active.toUpperCase().startsWith("CPU") }
    }
    if (coremlActive || (!accel.activeProviders && lb.includes("coreml"))) {
      const units = str(accel.coremlComputeUnits)
      const target = COREML_UNITS[units]
      return {
        ...base,
        label: target ? `CoreML · ${target}` : "CoreML",
        detail: units ? `CoreML (${units})` : "CoreML",
        hardware: !coremlCpuOnly,
      }
    }
    if (openvinoActive) {
      const label = openvinoActive.provider
      const target = label.split(" · ")[1]
      let detail = "OpenVINO execution device unverified"
      if (target?.startsWith("AUTO")) detail = `OpenVINO automatic device selection (${target})`
      if (target === "CPU" || openvinoActive.hardware) detail = `OpenVINO on ${target}`
      return { ...base, label, detail, hardware: openvinoActive.hardware, precision: target === "CPU" ? undefined : precision }
    }
    if (!accel.activeProviders && (lb.includes("openvino") || accel.openvino)) {
      const d = (device || "AUTO").toUpperCase()
      return { ...base, label: `OpenVINO · ${d}`, detail: `OpenVINO on ${d}`, hardware: providerIsHardware(`OpenVINO(${d})`) }
    }
    if (models.some((m) => m.provider === "Core AI")) {
      return { ...base, label: "Core AI", detail: "CLIP vision encoder with GPU preference", hardware: false }
    }
    if (lb.includes("cuda")) return { ...base, label: "CUDA · GPU", detail: backend, hardware: true }
    if (lb.includes("tensorrt")) return { ...base, label: "TensorRT · GPU", detail: backend, hardware: true }
    if (accel.device && device.toUpperCase() !== "CPU") {
      return { ...base, label: `${backend || "Accelerated"} · ${device.toUpperCase()}`, detail: `${backend} (${device})`, hardware: true }
    }
    return { ...base, label: "CPU", detail: backend || "CPUExecutionProvider", hardware: false }
  }

  const prov = str(emb.provider)
  const dev = str(emb.device || emb.openvinoDevice)
  const lp = prov.toLowerCase()
  if (lp.includes("openvino")) {
    const d = (dev || "GPU").toUpperCase()
    return { ...base, label: `OpenVINO · ${d}`, detail: `${prov} (${d})`, hardware: providerIsHardware(`OpenVINO(${d})`) }
  }
  if (lp.includes("cuda")) return { ...base, label: "CUDA · GPU", detail: prov, hardware: true }
  if (lp.includes("coreml")) return { ...base, label: "CoreML", detail: prov, hardware: true }
  if (lp.includes("tensorrt")) return { ...base, label: "TensorRT · GPU", detail: prov, hardware: true }
  return { ...base, label: "CPU", detail: prov || "CPUExecutionProvider", hardware: false }
}

// ---------------------------------------------------------------------------
// Activity feed
// ---------------------------------------------------------------------------

export type Category = "detection" | "caption" | "face" | "lpr" | "audio" | "package"
export const CATEGORIES: { key: "all" | Category; label: string }[] = [
  { key: "all", label: "All" },
  { key: "detection", label: "Detections" },
  { key: "caption", label: "Captions" },
  { key: "face", label: "Faces" },
  { key: "lpr", label: "Plates" },
  { key: "audio", label: "Audio" },
  { key: "package", label: "Packages" },
]

export interface FeedItem extends FeedEvent {
  cameraName: string
  categories: Category[]
  key: string
}

export type KindTone = Category

export function itemKind(item: FeedEvent): { label: string; tone: KindTone } {
  const k = str(item.kind || item.type).toLowerCase()
  if (k === "detection") return { label: "Detection", tone: "detection" }
  if (k === "stt" || k === "speechtotext") return { label: "Speech", tone: "audio" }
  if (k === "audio") return { label: "Audio", tone: "audio" }
  if (k === "enhance") return { label: "Enhance", tone: "face" }
  if (k === "face") return { label: "Face", tone: "face" }
  if (k === "lpr") return { label: "Plate", tone: "lpr" }
  if (k === "package") return { label: "Package", tone: "package" }
  if (str(item.subtype).toLowerCase() === "on_demand") return { label: "Summary", tone: "caption" }
  return { label: "Caption", tone: "caption" }
}

export function platesOf(item: FeedEvent): PlateRead[] {
  const pl = item.plates
  if (Array.isArray(pl)) return pl
  if (pl && Array.isArray(pl.plates)) return pl.plates
  return []
}

export function itemCategories(item: FeedEvent): Category[] {
  const cats: Category[] = []
  const add = (c: Category) => {
    if (!cats.includes(c)) cats.push(c)
  }
  const k = str(item.kind || item.type).toLowerCase()
  if (k === "detection") add("detection")
  if (!k || ["caption", "recognizekeyframes", "describeimage", "on_demand"].includes(k)) add("caption")
  if (k === "face" || k === "enhance") add("face")
  if (k === "lpr") add("lpr")
  if (k === "stt" || k === "speechtotext" || k === "audio") add("audio")
  if (k === "package") add("package")

  const f = item.faces
  if (
    f &&
    (num(f.detections) > 0 ||
      num(f.qualityFaces) > 0 ||
      (Array.isArray(f.matches) && f.matches.length > 0) ||
      (f.rejectedReasons && Object.keys(f.rejectedReasons).length > 0))
  ) {
    add("face")
  }
  for (const id of Array.isArray(item.identities) ? item.identities : []) {
    const src = str(id?.source).toLowerCase()
    const idKind = str(id?.kind).toLowerCase()
    if (src === "lpr" || idKind === "vehicle") add("lpr")
    else if (src === "face" || src === "propagated") add("face")
  }
  if (platesOf(item).length) add("lpr")
  if (item.transcript || item.audioType || item.audioAlarm) add("audio")
  const tags = Array.isArray(item.tags) ? item.tags.map((t) => String(t).toLowerCase()) : []
  if (tags.some((t) => ["package", "parcel", "delivery", "box", "cardboard"].includes(t)) || item.packageCount) {
    add("package")
  }
  if (!cats.length) cats.push("caption")
  return cats
}

export function resolveCameraName(
  camId: string,
  explicitName: unknown,
  cameras: KeystoneStatus["cameras"],
): string {
  const exp = str(explicitName)
  if (exp && exp !== camId) return exp
  if (camId && cameras && typeof cameras === "object") {
    const pick = (v: unknown) =>
      typeof v === "string" ? v.trim() : v && typeof v === "object" ? str((v as { name?: string }).name) : ""
    const direct = pick(cameras[camId])
    if (direct) return direct
    const norm = (s: string) => s.replace(/[:-]/g, "").trim().toUpperCase()
    const target = norm(camId)
    for (const [k, v] of Object.entries(cameras)) {
      if (norm(k) === target) {
        const name = pick(v)
        if (name) return name
      }
    }
  }
  return camId || "Unknown camera"
}

/** Normalize stored history, recent activity, and embedded snapshots for display. */
export function toFeedItem(raw: FeedEvent, cameras: KeystoneStatus["cameras"], index: number): FeedItem {
  const camId = str(raw.cameraId)
  const kind = itemKind(raw).label
  const evId = str(raw.eventId)
  const key = raw.historyId != null
    ? String(raw.historyId)
    : `${num(raw.timestamp)}|${camId}|${kind}|${evId || index}|${str(raw.audioType)}`
  const item = {
    ...raw,
    key,
    cameraName: resolveCameraName(camId, raw.cameraName, cameras),
    categories: itemCategories(raw),
  }
  const thumb = safeThumb(item.thumbnail)
  if (thumb) item.thumbnail = thumb
  else delete item.thumbnail
  return item
}

/** Merge the activity ring buffer with recent caption events, newest first, de-duplicated. */
export function mergeFeed(
  events: FeedEvent[] | undefined,
  activity: FeedEvent[] | undefined,
  cameras: KeystoneStatus["cameras"],
): FeedItem[] {
  const out: FeedItem[] = []
  const seen = new Set<string>()
  const add = (raw: FeedEvent, index: number) => {
    if (!raw || typeof raw !== "object") return
    const item = toFeedItem(raw, cameras, index)
    if (seen.has(item.key)) return
    seen.add(item.key)
    out.push(item)
  }
  ;(activity ?? []).forEach(add)
  ;(events ?? []).forEach((e, i) => add(e, i + 10_000))
  out.sort((a, b) => num(b.timestamp) - num(a.timestamp))
  return out
}

export function countCategories(feed: FeedItem[]): Record<"all" | Category, number> {
  const counts = { all: feed.length, detection: 0, caption: 0, face: 0, lpr: 0, audio: 0, package: 0 }
  for (const item of feed) for (const c of item.categories) counts[c] += 1
  return counts
}

export function matchesSearch(item: FeedItem, query: string): boolean {
  const q = query.trim().toLowerCase()
  if (!q) return true
  const parts: unknown[] = [
    item.cameraName,
    item.cameraId,
    item.description,
    item.transcript,
    item.audioType && audioLabel(item.audioType),
    item.audioAlarm && audioLabel(item.audioAlarm),
    itemKind(item).label,
    ...(Array.isArray(item.tags) ? item.tags : []),
    ...(Array.isArray(item.identities)
      ? item.identities.map((i) => `${i?.name ?? ""} ${i?.plate ?? ""} ${i?.source ?? ""}`)
      : []),
    ...platesOf(item).map((p) => p?.plate || p?.text || ""),
  ]
  return parts.filter(Boolean).join(" ").toLowerCase().includes(q)
}

export function uniquePlates(item: FeedEvent): { plate: string; confidence: number }[] {
  const seen = new Set<string>()
  const out: { plate: string; confidence: number }[] = []
  for (const p of platesOf(item)) {
    const plate = str(p?.plate || p?.text)
    if (!plate || seen.has(plate)) continue
    seen.add(plate)
    out.push({ plate, confidence: num(p?.confidence) })
  }
  return out
}

export function audioChip(item: FeedEvent): string | null {
  const aType = str(item.audioType || item.audioAlarm)
  if (!aType) return null
  const conf = num(item.audioConfidence)
  const extra =
    conf > 0 ? ` · ${Math.round(conf * 100)}%` : item.leveldB != null ? ` · ${num(item.leveldB)} dB` : ""
  return `${audioLabel(aType)}${extra}`
}

// ---------------------------------------------------------------------------
// Services
// ---------------------------------------------------------------------------

export function collectFaceRejections(status: KeystoneStatus, feed: FeedItem[]): Record<string, number> {
  const direct = obj<Record<string, number>>(status.faces?.rejectedReasons)
  if (Object.values(direct).some((v) => num(v) > 0)) {
    return Object.fromEntries(
      Object.entries(direct)
        .filter(([, v]) => num(v) > 0)
        .map(([k, v]) => [k, Math.trunc(num(v))]),
    )
  }
  const agg: Record<string, number> = {}
  for (const item of feed) {
    for (const [k, v] of Object.entries(obj<Record<string, number>>(item.faces?.rejectedReasons))) {
      if (num(v) > 0) agg[k] = (agg[k] ?? 0) + Math.trunc(num(v))
    }
  }
  return agg
}

export function captionLatencies(worker: WorkerStatus, events: FeedEvent[]): { avg: number; last: number } {
  const avg = Math.trunc(num(worker.avgLatencyMs))
  const last = Math.trunc(num(worker.lastLatencyMs))
  if (avg > 0 || last > 0) return { avg, last }
  const capMs = events
    .filter(
      (e) =>
        !["speechtotext", "stt", "audio"].includes(str(e?.type || e?.kind).toLowerCase()) &&
        !e?.captionSkipped &&
        num(e?.elapsedMs) > 0,
    )
    .map((e) => num(e.elapsedMs))
  if (!capMs.length) return { avg: 0, last: 0 }
  return { avg: Math.round(capMs.reduce((a, b) => a + b, 0) / capMs.length), last: Math.trunc(capMs[0]) }
}

function errorText(value: unknown): string | undefined {
  const s = str(value)
  return s || undefined
}

function packageDetector(ap: AiPortStatus): DetectorInfo {
  return obj<DetectorInfo>(ap.packageDetector ?? ap.packageDetection ?? ap.packages)
}

export function totalPackages(ap: AiPortStatus): number {
  const pkg = packageDetector(ap)
  const paired = Array.isArray(ap.pairedCameras) ? ap.pairedCameras : []
  const fallback = paired.reduce((a, c) => a + num(c?.packagesDetected), 0)
  return num(ap.totalPackages, num(pkg.totalPackages, num(pkg.detections ?? pkg.eventsEmitted, fallback)))
}

export function totalPlates(ap: AiPortStatus): number {
  const paired = Array.isArray(ap.pairedCameras) ? ap.pairedCameras : []
  return num(ap.totalPlates, paired.reduce((a, c) => a + num(c?.platesRecognized), 0))
}

function execLabel(provider: string, device: string): string {
  const lp = provider.toLowerCase()
  if (lp.includes("openvino")) return `OpenVINO ${device || /\((\w+)\)/.exec(provider)?.[1] || "GPU"}`.trim()
  if (lp.includes("cuda")) return "CUDA"
  if (lp.includes("coreml")) return "CoreML"
  if (lp.includes("tensorrt")) return "TensorRT"
  if (lp.startsWith("cpu")) return "CPU"
  return provider || "Ready"
}

/** Consecutive failed jobs after which captions count as failing (matches model health). */
export const JOB_FAILING_AFTER = 3

/**
 * Caption jobs failed in a row. Older runtimes only report lifetime totals, so fall back to
 * "failures and no success at all" there.
 */
export function captionFailureStreak(worker: WorkerStatus): number {
  if (worker.captionConsecutiveFailed !== undefined) {
    return Math.max(0, Math.trunc(num(worker.captionConsecutiveFailed)))
  }
  return num(worker.completed) === 0 ? Math.trunc(num(worker.failed)) : 0
}

function isPre74Protect(version: string | undefined): boolean {
  const match = (version ?? "").trim().match(/^(\d+)\.(\d+)/)
  if (!match) return false
  const major = Number(match[1])
  const minor = Number(match[2])
  return major < 7 || (major === 7 && minor < 4)
}

export function deriveServices(
  status: KeystoneStatus,
  events: FeedEvent[],
  feed: FeedItem[],
): ServiceView[] {
  const ctrl = obj<NonNullable<KeystoneStatus["control"]>>(status.control)
  const srch = obj<NonNullable<KeystoneStatus["search"]>>(status.search)
  const wrk = obj<WorkerStatus>(status.worker)
  const vis = obj<NonNullable<KeystoneStatus["vision"]>>(status.vision)
  const emb = obj<NonNullable<KeystoneStatus["embeddings"]>>(status.embeddings)
  const ap = obj<AiPortStatus>(status.aiport)
  const fc = obj<NonNullable<KeystoneStatus["faces"]>>(status.faces)
  const lpr = obj<NonNullable<KeystoneStatus["lpr"]>>(status.lpr)
  const stt = obj<NonNullable<KeystoneStatus["stt"]>>(status.stt)
  const enh = obj<NonNullable<KeystoneStatus["enhance"]>>(status.enhance)

  // Protect control channel (:7442)
  const ctrlEnabled = ctrl.enabled !== false
  const commands = obj<Record<string, number>>(ctrl.commands)
  const cmdTotal = Object.values(commands).reduce((a, b) => a + num(b), 0)
  const cmdTip = Object.entries(commands)
    .sort((a, b) => num(b[1]) - num(a[1]))
    .slice(0, 6)
    .map(([k, v]) => `${k}: ${fmtInt(v)}`)
    .join(", ")
  const control: ServiceView = {
    id: "control",
    title: "Protect control",
    port: ":7442",
    ...(!ctrlEnabled
      ? { tone: "off" as const, state: "Off" }
      : ctrl.connected
        ? { tone: "ok" as const, state: "Online" }
        : ctrl.lastError
          ? { tone: "error" as const, state: "Error" }
          : { tone: "warn" as const, state: "Waiting" }),
    headline: ctrlEnabled ? str(ctrl.consoleName) || str(status.controllerHost) || "Pending adoption" : undefined,
    headlineSub: ctrlEnabled && ctrl.adopted ? "Adopted" : undefined,
    chips: [],
    rows: ctrlEnabled
      ? [
          { label: "Port", value: "7442", title: "UCP4 control channel (WSS)" },
          { label: "Protect", value: str(ctrl.protectVersion) || "pending" },
          { label: "UCP4 commands", value: fmtInt(cmdTotal), title: cmdTip },
          { label: "Controller", value: str(status.controllerHost) || "—" },
        ]
      : [],
    disabledHint: ctrlEnabled ? undefined : "device.enabled: true",
    error: ctrlEnabled ? errorText(ctrl.lastError) : undefined,
    raw: status.control ?? {},
  }

  // Virtual AI Port X
  const paired = Array.isArray(ap.pairedCameras) ? ap.pairedCameras : []
  const pkg = packageDetector(ap)
  const pkgTotal = totalPackages(ap)
  const apChips: Chip[] = []
  if (ap.audioVadEnabled) {
    const ready = Boolean(ap.audioVad?.ready)
    apChips.push({ label: "Silero VAD", tone: ready ? "ok" : "neutral", title: `Voice activity detection (${ready ? "ready" : "standby"})` })
  }
  const yam = ap.audioClassifier ?? ap.yamnet
  if (yam && yam.enabled !== false) {
    const ready = yam.ready !== false
    apChips.push({ label: "YAMNet", tone: ready ? "info" : "neutral", title: `Smart audio classifier (${ready ? "ready" : "loads on first audio"})` })
  }
  if (Object.keys(pkg).length && pkg.enabled !== false) {
    const model = str(pkg.model) || "D-FINE"
    const label = /d-?fine/i.test(model) ? "D-FINE packages" : `${shortModel(model)[0]} packages`
    const ready = pkg.ready !== false
    apChips.push({ label, tone: ready ? "info" : "neutral", title: `${model} (${ready ? "ready" : "loads on demand"})` })
  }
  const apStats: Stat[] = [
    { label: "Smart", value: fmtInt(ap.totalSmartEvents) },
    { label: "Audio", value: fmtInt(ap.totalAudioEvents) },
    { label: "Faces", value: fmtInt(ap.totalFaces) },
    { label: "Plates", value: fmtInt(totalPlates(ap)) },
  ]
  if (pkgTotal > 0 || pkg.enabled) apStats.push({ label: "Packages", value: fmtInt(pkgTotal) })
  const aiport: ServiceView = {
    id: "aiport",
    title: "Virtual AI Port",
    ...(!ap.enabled
      ? { tone: "off" as const, state: "Off" }
      : ap.connected
        ? { tone: "ok" as const, state: "Online" }
        : ap.lastError
          ? { tone: "error" as const, state: "Error" }
          : { tone: "warn" as const, state: "Ready to adopt" }),
    headline: ap.enabled ? `${paired.length} camera${paired.length === 1 ? "" : "s"} paired` : undefined,
    headlineSub: ap.enabled ? str(ap.model) || undefined : undefined,
    chips: ap.enabled ? apChips : [],
    rows: ap.enabled ? [{ label: "MAC", value: str(ap.mac) || "—" }] : [],
    stats: ap.enabled ? apStats : undefined,
    disabledHint: ap.enabled ? undefined : "aiport.enabled: true",
    error: errorText(ap.lastError),
    raw: (({ pairedCameras: _omit, ...rest }) => rest)(ap),
  }

  // Vision captions (VLM)
  const vProvider = str(vis.provider) || "disabled"
  const vModel = str(vis.model) || "disabled"
  const vOn = vProvider.toLowerCase() !== "disabled" && vModel.toLowerCase() !== "disabled"
  const wActive = Math.trunc(num(wrk.liveActive ?? wrk.active))
  const wQueued = Math.trunc(num(wrk.liveQueued ?? wrk.queued))
  const wDone = Math.trunc(num(wrk.completed))
  const wFailed = Math.trunc(num(wrk.failed))
  const lat = captionLatencies(wrk, events)
  const layout = str(vis.frameLayout || vis.layout) || (num(vis.maxFrames) > 0 ? `${num(vis.maxFrames)}-frame` : "")
  const streak = captionFailureStreak(wrk)
  const authError = errorText(vis.lastError)
  const local = vis.local ? obj<VisionLocalStatus>(vis.local) : undefined
  const localState = str(local?.state)
  // The built-in model downloading or compiling is progress, not a failure.
  const localStarting = Boolean(local) && ["idle", "downloading", "loading"].includes(localState)
  // A failed caption leaves the model idle until the next one reloads it, so a streak still counts.
  const visionFailing = (!localStarting && vis.ready === false) || streak >= JOB_FAILING_AFTER
  const legacyProtect = isPre74Protect(ctrl.protectVersion)
  const protectAiSummaryOff =
    vOn && (vis.protectAiSummary === false || ctrl.protectAiSettings?.aiSummary === false)
  const localDevice = str(local?.device).toUpperCase()
  const localFellBack = Boolean(local?.fallbackReason) && localDevice === "CPU"
  const localProvider = localDevice ? `OpenVINOExecutionProvider(${localDevice})` : "OpenVINO"
  const localChip: Chip = {
    label: providerLabel(localProvider),
    tone: localFellBack ? "warn" : providerIsHardware(localProvider) ? "info" : "neutral",
    ...(local?.fallbackReason
      ? { title: `Requested ${str(local.requestedDevice)}: ${str(local.fallbackReason)}` }
      : {}),
  }
  const localSub =
    localState === "ready"
      ? local?.repo ? `int4 · ${fmtBytes(local.sizeBytes)}` : "Local folder"
      : localState === "downloading"
        ? "Downloading model"
        : localState === "loading"
          ? "Compiling for the device"
          : localState === "failed"
            ? "Failed to load"
            : "Loads on first caption"
  const localRows: Row[] = local
    ? [
        ...(local.loadSeconds != null
          ? [{ label: "Load time", value: fmtLatency(num(local.loadSeconds) * 1000) }]
          : []),
        ...(local.revision ? [{ label: "Revision", value: str(local.revision), title: str(local.repo) }] : []),
      ]
    : []
  const localProgress: ServiceView["progress"] =
    localState === "downloading" && num(local?.sizeBytes) > 0
      ? {
          label: "Downloading caption model",
          detail: `${fmtBytes(local?.downloadedBytes ?? 0)} of ${fmtBytes(local?.sizeBytes)}`,
          pct: Math.min(100, Math.round((num(local?.downloadedBytes) / num(local?.sizeBytes)) * 100)),
        }
      : undefined
  const vision: ServiceView = {
    id: "vision",
    title: "Vision captions",
    ...(!vOn
      ? { tone: "off" as const, state: "Disabled" }
      : visionFailing
        ? { tone: "error" as const, state: "Failing" }
        : localState === "downloading" || localState === "loading"
          ? { tone: "info" as const, state: localState === "downloading" ? "Downloading" : "Loading" }
          : wActive > 0
          ? { tone: "info" as const, state: "Running" }
          : { tone: "ok" as const, state: "Ready" }),
    ...(vOn && authError
      ? { error: authError, errorLabel: local ? "Caption model error" : "Vision backend error" }
      : vOn && streak > 0 && str(wrk.captionLastError)
        ? {
            error: str(wrk.captionLastError),
            errorLabel: visionFailing ? `${streak} caption jobs failed in a row` : "Last caption job failed",
          }
        : {}),
    headline: vOn ? (local ? str(local.label) || vModel : vModel) : undefined,
    headlineSub: vOn && local ? localSub : undefined,
    headlineMono: !local,
    chips: vOn
      ? [
          local ? localChip : { label: vProvider, tone: "neutral" as const },
          ...(layout ? [{ label: layout, tone: "info" as const }] : []),
          ...(protectAiSummaryOff
            ? [
                {
                  label: "Protect AI Summary off",
                  tone: "neutral" as const,
                  title: legacyProtect
                    ? "Protect sent postVLM=false (AI Summary is off in Protect → Settings → Intelligence). Keystone still uploads captions; click the NeXT AI Summary icon in Protect's event player to view them, or enable AI Summary in Protect."
                    : "Protect sent postVLM=false (AI Summary is off under Settings → Intelligence → Basic Understanding). Keystone still uploads captions; click the NeXT AI Summary icon in Protect's event player to view them, or toggle Basic Understanding Off then On and click Apply Changes.",
                },
              ]
            : []),
        ]
      : [],
    rows: vOn
      ? [{ label: "Latency", value: `${fmtLatency(lat.avg)} avg · ${fmtLatency(lat.last)} last` }, ...localRows]
      : [],
    progress: vOn ? localProgress : undefined,
    stats: vOn
      ? [
          { label: "Active", value: fmtInt(wActive), tone: wActive > 0 ? "info" : undefined },
          { label: "Queued", value: fmtInt(wQueued) },
          { label: "Done", value: fmtInt(wDone) },
          { label: "Failed", value: fmtInt(wFailed), tone: wFailed > 0 ? "error" : undefined },
        ]
      : undefined,
    disabledHint: vOn ? undefined : "vision.provider, base_url, model (or provider: openvino)",
    raw: { ...vis, worker: wrk },
  }

  // Find Anything (:7443)
  const embOn = emb.enabled !== false
  const provider = str(emb.provider) || "ready"
  const device = str(emb.device || emb.openvinoDevice)
  const exec = execLabel(provider, device)
  const sChips: Chip[] = []
  if (emb.quantization) sChips.push({ label: str(emb.quantization), tone: "info" })
  if ("textModelLoaded" in emb) {
    sChips.push({
      label: `text ${emb.textModelLoaded ? "loaded" : "lazy"}`,
      tone: emb.textModelLoaded ? "ok" : "neutral",
      title: emb.textModelLoaded ? "Text encoder resident in memory" : "Text encoder loads on the first search",
    })
  }
  if (device && !exec.toUpperCase().includes(device.toUpperCase())) sChips.push({ label: device.toUpperCase(), tone: "info" })
  const rDone = Math.trunc(num(wrk.retroactiveCompleted))
  const rQueued = Math.trunc(num(wrk.retroactiveQueued))
  const rFailed = Math.trunc(num(wrk.retroactiveFailed))
  const rImages = Math.trunc(num(wrk.retroactiveImagesIndexed))
  const rTotal = rDone + rQueued
  const sRows: Row[] = [
    { label: "Port", value: "7443", title: "Find Anything search channel (WSS)" },
    { label: "Queries", value: `${fmtInt(srch.queriesServed)} text · ${fmtInt(srch.imageQueriesServed)} image` },
  ]
  let progress: ServiceView["progress"]
  if (rTotal > 0 || rImages > 0) {
    const pct = rDone > 0 && rQueued === 0 ? 100 : rTotal > 0 ? Math.round((rDone / rTotal) * 100) : 0
    const bits = [`${fmtInt(rDone)} events`, `${fmtInt(rImages)} images`]
    if (rQueued) bits.push(`${fmtInt(rQueued)} queued`)
    if (rFailed) bits.push(`${fmtInt(rFailed)} failed`)
    progress = { label: "Retroactive backfill", detail: bits.join(" · "), pct }
  } else if (emb.retroactiveProcessing) {
    sRows.push({ label: "Retroactive backfill", value: "Idle" })
  }
  const search: ServiceView = {
    id: "search",
    title: "Find Anything",
    port: ":7443",
    ...(!embOn
      ? { tone: "off" as const, state: "Disabled" }
      : srch.connected
        ? { tone: "ok" as const, state: "Online" }
        : srch.lastError
          ? { tone: "error" as const, state: "Error" }
          : { tone: "warn" as const, state: "Waiting" }),
    headline: embOn ? str(emb.backend || "clip").toUpperCase() : undefined,
    headlineSub: embOn ? exec : undefined,
    chips: embOn ? sChips : [],
    rows: embOn ? sRows : [],
    progress: embOn ? progress : undefined,
    disabledHint: embOn ? undefined : "embeddings.enabled: true",
    error: errorText(srch.lastError),
    raw: { ...emb, search: srch },
  }

  // Face recognition
  const gallery = obj<NonNullable<NonNullable<KeystoneStatus["faces"]>["gallery"]>>(fc.gallery)
  const rejections = collectFaceRejections(status, feed)
  const showAiKeyFaceSetting = ctrlEnabled && fc.nativeProtect === true
  const protectFace = ctrl.protectAiSettings?.faceRecognition
  const protectFaceReportedAt = ctrl.protectFaceRecognitionUpdatedAtMs
  const faceRows = [
    { label: "Matched", value: `${fmtInt(fc.facesMatched)} of ${fmtInt(fc.eventsScanned)} scans` },
  ]
  if (showAiKeyFaceSetting) {
    faceRows.push({
      label: "AI Key setting in Protect",
      value: protectFace === undefined ? "Not reported" : protectFace ? "On" : "Off",
    })
    if (protectFaceReportedAt) {
      faceRows.push({ label: "Last reported", value: new Date(protectFaceReportedAt).toLocaleString() })
    }
  }
  const faces: ServiceView = {
    id: "faces",
    title: "Face recognition",
    ...(!fc.enabled
      ? { tone: "off" as const, state: "Off" }
      : fc.ready
        ? { tone: "ok" as const, state: "Ready" }
        : fc.lastError
          ? { tone: "error" as const, state: "Error" }
          : { tone: "warn" as const, state: "Loading" }),
    headline: fc.enabled ? `${fmtInt(gallery.people)} ${num(gallery.people) === 1 ? "person" : "people"} enrolled` : undefined,
    headlineSub: fc.enabled ? `${fmtInt(gallery.templates)} refs` : undefined,
    chips: fc.enabled
      ? [
          ...(fc.nativeProtect ? [{ label: "Native Protect", tone: "info" as const, title: "Names flow into Protect's face library" }] : []),
          ...(fc.detector ? [{ label: [fc.detector, fc.recognizer].filter(Boolean).join(" + "), tone: "neutral" as const }] : []),
        ]
      : [],
    rows: fc.enabled ? faceRows : [],
    ...(fc.enabled && showAiKeyFaceSetting && protectFace === false
      ? {
          noticeLabel: "Protect last reported AI Key Face Recognition off",
          notice: "If AI Key Face Recognition is already enabled in Protect, turn Face Recognition off, apply the change, then turn it on and apply again.",
        }
      : {}),
    people: fc.enabled
      ? Object.entries(obj<Record<string, number>>(gallery.perPerson)).map(([name, refs]) => ({ name, refs: num(refs) }))
      : undefined,
    rejections: Object.entries(rejections)
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, 6)
      .map(([k, v]) => ({ label: `${k} ${v}`, tone: "warn" as const, title: FACE_REJECT_HINTS[k] ?? `Face rejected: ${k}` })),
    disabledHint: fc.enabled ? undefined : "faces.enabled: true",
    error: errorText(fc.lastError),
    raw: status.faces ?? {},
  }

  // License plates
  const [detShort, detFull] = shortModel(lpr.detector)
  const [ocrShort, ocrFull] = shortModel(lpr.ocr)
  const platesRead = num(lpr.platesRecognized, num(lpr.aiKeyPlates))
  const lprOffInProtect =
    Boolean(lpr.enabled) && ctrlEnabled && lpr.nativeProtect === true && ctrl.protectAiSettings?.lpr === false
  const plates: ServiceView = {
    id: "lpr",
    title: "License plates",
    ...(!lpr.enabled
      ? { tone: "off" as const, state: "Off" }
      : lpr.ready
        ? lprOffInProtect
          ? { tone: "warn" as const, state: "Off in Protect" }
          : { tone: "ok" as const, state: "Ready" }
        : lpr.lastError
          ? { tone: "error" as const, state: "Error" }
          : { tone: "warn" as const, state: "Loading" }),
    headline: lpr.enabled ? `${fmtInt(platesRead)} plate${platesRead === 1 ? "" : "s"} read` : undefined,
    chips: lpr.enabled
      ? [
          ...(lpr.nativeProtect ? [{ label: "Native Protect", tone: "info" as const }] : []),
          ...(detShort || ocrShort
            ? [{ label: [detShort, ocrShort].filter(Boolean).join(" + "), tone: "neutral" as const, title: [detFull, ocrFull].filter(Boolean).join(" / ") }]
            : []),
        ]
      : [],
    rows: lpr.enabled
      ? [
          { label: "AI Key uploads", value: fmtInt(lpr.aiKeyUploads) },
          { label: "Last inference", value: fmtLatency(lpr.lastInferMs) },
        ]
      : [],
    disabledHint: lpr.enabled ? undefined : "lpr.enabled: true",
    ...(lpr.ready && lprOffInProtect
      ? {
          noticeLabel: "Disabled in UniFi Protect",
          notice: "Protect reports License Plate Recognition off for the AI Key, so plates Keystone reads won't appear in Protect. On G4/G5 cameras, enable Legacy Camera Enhancement → License Plate Recognition. On Protect 7.4, also turn on All Motion for at least one camera under Legacy Camera Enhancement.",
        }
      : {}),
    error: errorText(lpr.lastError),
    raw: status.lpr ?? {},
  }

  // Speech to text
  const sttDone = num(stt.completed || stt.transcriptions)
  const sttOffInProtect =
    Boolean(stt.enabled) && (stt.protectEnabled === false || ctrl.protectAiSettings?.stt === false)
  const speech: ServiceView = {
    id: "stt",
    title: "Speech to text",
    ...(!stt.enabled
      ? { tone: "off" as const, state: "Off" }
      : stt.ready
        ? sttOffInProtect
          ? { tone: "warn" as const, state: "Off in Protect" }
          : { tone: "ok" as const, state: "Ready" }
        : stt.lastError
          ? { tone: "error" as const, state: "Error" }
          : { tone: "warn" as const, state: "Loading" }),
    headline: stt.enabled ? str(stt.model) || "whisper" : undefined,
    headlineMono: true,
    chips: stt.enabled && stt.quantization ? [{ label: str(stt.quantization), tone: "info" }] : [],
    rows: stt.enabled
      ? [
          { label: "Transcripts", value: `${fmtInt(sttDone)} · ${fmtInt(stt.segments)} segments` },
          { label: "Latency", value: `${fmtLatency(stt.avgElapsedMs || stt.lastElapsedMs)} avg` },
        ]
      : [],
    disabledHint: stt.enabled ? undefined : "stt.enabled: true",
    ...(sttOffInProtect
      ? {
          noticeLabel: "Disabled in UniFi Protect",
          notice: legacyProtect
            ? "Protect is not sending Speech-to-Text jobs. Enable Speech-to-Text under Protect → Settings → Intelligence."
            : "Protect is not sending Speech-to-Text jobs. In Protect → Settings → Intelligence → Basic Understanding, toggle it Off then On and click Apply Changes (or choose Selected Only to enable Speech to Text per camera).",
        }
      : {}),
    error: errorText(stt.lastError),
    raw: status.stt ?? {},
  }

  // Face enhance
  const enhanced = num(enh.enhanced || wrk.enhanceCompleted)
  const enhance: ServiceView = {
    id: "enhance",
    title: "Face enhance",
    ...(!enh.enabled
      ? { tone: "off" as const, state: "Off" }
      : enh.lastError
        ? { tone: "error" as const, state: "Error" }
        : { tone: "ok" as const, state: "Ready" }),
    headline: enh.enabled ? str(enh.backend || "gfpgan").toUpperCase() : undefined,
    headlineSub: enh.enabled ? (enh.modelLoaded ? "Loaded" : "Loads on demand") : undefined,
    chips: enh.enabled && enh.model ? [{ label: shortModel(enh.model)[0], tone: "neutral", title: str(enh.model) }] : [],
    rows: enh.enabled
      ? [
          { label: "Faces restored", value: fmtInt(enhanced) },
          { label: "Last run", value: fmtLatency(enh.lastElapsedMs) },
        ]
      : [],
    disabledHint: enh.enabled ? undefined : "enhance.enabled: true",
    error: errorText(enh.lastError),
    raw: status.enhance ?? {},
  }

  const services = [control, aiport, vision, search, faces, plates, speech, enhance]
  return services.map((svc) => applyModelHealth(svc, status.inference))
}

/** Which ONNX session labels (by prefix) belong to each service. */
export const SERVICE_MODELS: Partial<Record<ServiceId, string[]>> = {
  aiport: ["aiport:"],
  vision: ["vlm:"],
  search: ["clip:"],
  faces: ["face:"],
  lpr: ["lpr"],
  stt: ["stt:"],
  enhance: ["enhance:"],
}

export function modelsFor(id: ServiceId, inference: KeystoneStatus["inference"]): [string, InferenceHealth][] {
  const prefixes = SERVICE_MODELS[id] ?? []
  return Object.entries(obj<Record<string, InferenceHealth>>(inference)).filter(([label]) =>
    prefixes.some((p) => label.startsWith(p)),
  )
}

/**
 * Overlay live model health on a service. "Ready" only means a model loaded;
 * if its runs keep failing (e.g. after the GPU resets) the service is Failing,
 * and a failure since its last success makes it Degraded.
 */
export function applyModelHealth(svc: ServiceView, inference: KeystoneStatus["inference"]): ServiceView {
  if (svc.tone === "off") return svc
  const models = modelsFor(svc.id, inference)
  const failing = models.filter(([, h]) => h.failing)
  const erroring = models.filter(([, h]) => num(h.consecutiveFailures) > 0)
  const worst = (failing.length ? failing : erroring).sort(
    (a, b) => num(b[1].lastErrorAt) - num(a[1].lastErrorAt),
  )[0]
  if (!worst) return svc
  const [label, health] = worst
  const streak = num(health.consecutiveFailures)
  return {
    ...svc,
    ...(failing.length
      ? { tone: "error" as const, state: "Failing" }
      : svc.tone === "error"
        ? {}
        : { tone: "warn" as const, state: "Degraded" }),
    error: str(health.lastError) || svc.error,
    errorLabel: `${label} · ${streak} failed run${streak === 1 ? "" : "s"} in a row`,
  }
}

export interface HealthView {
  tone: Tone
  title: string
  detail: string
  attention: ServiceView[]
}

export function overviewSummary(status: KeystoneStatus): { subtitle: string; adoption: string } {
  const ctrl = status.control ?? {}
  if (ctrl.enabled === false) {
    return {
      subtitle: "Standalone Virtual AI Port for UniFi Protect",
      adoption: status.aiport?.adopted ? "AI Port adopted" : "Waiting for AI Port adoption in UniFi Protect",
    }
  }
  const consoleName = str(ctrl.consoleName)
  return {
    subtitle: "Local AI Key for UniFi Protect",
    adoption: ctrl.adopted
      ? consoleName
        ? `Adopted by ${consoleName}`
        : "Adopted"
      : "Waiting for adoption in UniFi Protect",
  }
}

export function overallHealth(services: ServiceView[]): HealthView {
  const active = services.filter((s) => s.tone !== "off")
  const failing = active.filter((s) => s.tone === "error")
  const warning = active.filter((s) => s.tone === "warn")
  const attention = [...failing, ...warning]
  const detail = `${active.length - attention.length} of ${active.length} services healthy`
  if (failing.length) {
    return {
      tone: "error",
      title: failing.length === 1 ? `${failing[0].title} is failing` : `${failing.length} services are failing`,
      detail,
      attention,
    }
  }
  if (warning.length) {
    return {
      tone: "warn",
      title: warning.length === 1 ? `${warning[0].title} needs attention` : `${warning.length} services need attention`,
      detail,
      attention,
    }
  }
  return { tone: "ok", title: "All systems operational", detail, attention }
}

// ---------------------------------------------------------------------------
// Cameras
// ---------------------------------------------------------------------------

export type DetectionKey = "person" | "vehicle" | "animal" | "face" | "licensePlate" | "package"

export interface CameraView {
  id: string
  name: string
  showId: boolean
  resolution: string
  fps: number
  state: "live" | "partial" | "idle"
  channels: { name: string; connected: boolean; bytes: number; stream: string; resolution: string; fps: number; fallback: boolean }[]
  bytes: number
  hwaccelLabel: string | null
  detections: { key: DetectionKey; count: number }[]
  audio: string[]
  frames: number
  events: number
  audioEvents: number
}

const DETECTION_ORDER: DetectionKey[] = ["person", "vehicle", "animal", "face", "licensePlate", "package"]

export function deriveCameras(status: KeystoneStatus): CameraView[] {
  const ap = obj<AiPortStatus>(status.aiport)
  if (!ap.enabled) return []
  const paired: PairedCamera[] = Array.isArray(ap.pairedCameras) ? ap.pairedCameras : []
  return paired
    .filter((c) => c && typeof c === "object")
    .map((cam) => {
      const id = str(cam.deviceId)
      const name = resolveCameraName(id, cam.name, status.cameras)
      const channelMap = obj<Record<string, ChannelInfo>>(cam.channels)
      const channels = Object.keys(channelMap)
        .sort((a, b) => Number(!a.startsWith("video")) - Number(!b.startsWith("video")) || a.localeCompare(b))
        .map((k) => ({
          name: k,
          connected: Boolean(channelMap[k]?.connected),
          bytes: num(channelMap[k]?.bytesSent),
          stream: str(channelMap[k]?.streamName) || k,
          resolution: num(channelMap[k]?.width) && num(channelMap[k]?.height)
            ? `${num(channelMap[k]?.width)}×${num(channelMap[k]?.height)}`
            : "",
          fps: num(channelMap[k]?.fps),
          fallback: channelMap[k]?.sourceKind === "fallback",
        }))
      if (!channels.length) {
        channels.push({ name: "relay", connected: Boolean(cam.relayRunning), bytes: num(cam.bytesSent), stream: "relay", resolution: "", fps: 0, fallback: false })
      }
      const live = channels.filter((c) => c.connected).length
      const types = new Set((Array.isArray(cam.enabledTypes) ? cam.enabledTypes : []).map((t) => String(t)))
      const lowered = new Set([...types].map((t) => t.toLowerCase()))
      const has = (key: DetectionKey) => types.has(key) || lowered.has(key.toLowerCase())
      const counts: Partial<Record<DetectionKey, number>> = {
        face: num(cam.facesDetected),
        licensePlate: num(cam.platesRecognized),
        package: num(cam.packagesDetected),
      }
      const enabled: Partial<Record<DetectionKey, boolean>> = {
        licensePlate: Boolean(cam.licensePlateEnabled),
        package: Boolean(cam.packageEnabled),
      }
      const detections = DETECTION_ORDER.filter((k) => has(k) || enabled[k] || (counts[k] ?? 0) > 0).map((key) => ({
        key,
        count: counts[key] ?? 0,
      }))
      const audio: string[] = []
      if (cam.audioSpeakEnabled || cam.audioVadRunning) audio.push("Speech")
      for (const t of cam.audioTypes ?? cam.enabledAudioTypes ?? cam.smartDetectAudioTypes ?? []) {
        const label = audioLabel(t)
        if (!audio.includes(label)) audio.push(label)
      }
      const width = num(cam.width)
      const height = num(cam.height)
      return {
        id,
        name,
        showId: Boolean(id) && name !== id,
        resolution: width && height ? `${width}×${height}` : "—",
        fps: num(cam.fps),
        state: live === channels.length ? "live" : live > 0 ? "partial" : "idle",
        channels,
        bytes: num(cam.bytesSent, channels.reduce((a, c) => a + c.bytes, 0)),
        hwaccelLabel: decodeLabel(cam),
        detections,
        audio,
        frames: num(cam.framesAnalyzed),
        events: num(cam.eventsEmitted),
        audioEvents: num(cam.audioEventsEmitted),
      } satisfies CameraView
    })
}

function decodeLabel(cam: PairedCamera): string | null {
  if (cam.hwaccelBackend === "videotoolbox") return "VideoToolbox"
  if (cam.hwaccelBackend === "vaapi" || (cam.hwaccelBackend === undefined && cam.vaapiActive)) {
    return "VA-API"
  }
  return null
}

export function cameraTotals(cameras: CameraView[]) {
  return {
    count: cameras.length,
    streaming: cameras.filter((c) => c.state !== "idle").length,
    bytes: cameras.reduce((a, c) => a + c.bytes, 0),
    frames: cameras.reduce((a, c) => a + c.frames, 0),
    events: cameras.reduce((a, c) => a + c.events + c.audioEvents, 0),
    bytesLabel: fmtBytes(cameras.reduce((a, c) => a + c.bytes, 0)),
  }
}
