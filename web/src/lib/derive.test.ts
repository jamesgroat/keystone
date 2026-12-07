import { describe, expect, it } from "vitest"

import demo from "@/test/fixtures/demo.json"
import {
  cameraTotals,
  captionLatencies,
  countCategories,
  deriveCameras,
  deriveServices,
  detectAcceleration,
  itemCategories,
  itemKind,
  matchesSearch,
  mergeFeed,
  overallHealth,
  overviewSummary,
  providerLabel,
  resolveCameraName,
  safeThumb,
  uniquePlates,
  audioChip,
  modelsFor,
} from "@/lib/derive"
import { fmtBytes, fmtLatency, fmtRelative } from "@/lib/format"
import type { FeedEvent, KeystoneStatus } from "@/lib/types"

const status = demo.status as KeystoneStatus
const events = demo.events as FeedEvent[]
const activity = demo.activity as FeedEvent[]

function service(id: string, s: KeystoneStatus = status, ev: FeedEvent[] = events) {
  const feed = mergeFeed(ev, activity, s.cameras)
  const svc = deriveServices(s, ev, feed).find((x) => x.id === id)
  if (!svc) throw new Error(`missing service ${id}`)
  return svc
}

describe("formatters", () => {
  it("formats bytes, latency and relative time", () => {
    expect(fmtBytes(0)).toBe("0 B")
    expect(fmtBytes(1_782_000_000)).toBe("1.66 GB")
    expect(fmtBytes(5_242_880)).toBe("5.0 MB")
    expect(fmtLatency(0)).toBe("—")
    expect(fmtLatency(840)).toBe("840 ms")
    expect(fmtLatency(4210)).toBe("4.2s")
    expect(fmtRelative(1000, 19_000)).toBe("18s ago")
    expect(fmtRelative(0, 1)).toBe("—")
  })
})

describe("captionLatencies", () => {
  it("ignores events whose caption Keystone skipped", () => {
    const feed: FeedEvent[] = [
      { kind: "caption", elapsedMs: 300, captionSkipped: "object_type" },
      { kind: "caption", elapsedMs: 9000 },
      { kind: "speechToText", elapsedMs: 5000 },
    ]
    expect(captionLatencies({}, feed)).toEqual({ avg: 9000, last: 9000 })
    expect(captionLatencies({}, [feed[0]])).toEqual({ avg: 0, last: 0 })
  })
})

describe("acceleration", () => {
  it("shows Core AI without assuming which compute unit is active", () => {
    expect(detectAcceleration({
      acceleration: { activeProviders: { embeddingsVision: "CoreAI" } },
    })).toMatchObject({ label: "Core AI", hardware: false, models: [{ provider: "Core AI", hardware: false }] })
  })

  it("reports loaded CUDA sessions, CPU fallback and idle models", () => {
    const view = (activeProviders: Record<string, string>) => detectAcceleration({
      acceleration: { provider: "cuda", precision: "FP16", activeProviders },
    })
    const lazy = { faceEnhancer: "unloaded" }
    const cuda = { ...lazy, faceDetector: "CUDAExecutionProvider" }
    expect(view(cuda)).toMatchObject({
      label: "CUDA · GPU", detail: "CUDAExecutionProvider on 1/1 loaded models", hardware: true,
      models: [{ provider: "Unloaded", loaded: false }, { provider: "CUDA", hardware: true }],
    })
    const cpu = { ...lazy, faceRecognizer: "CPUExecutionProvider" }
    expect(view({ ...cuda, ...cpu })).toMatchObject({ label: "CUDA + CPU", detail: "CUDAExecutionProvider on 1/2 loaded models" })
    expect(view(cpu)).toMatchObject({ label: "CPU", hardware: false })
    expect(view(lazy)).toMatchObject({ label: "Idle", hardware: false })
    for (const providers of [cuda, cpu, lazy]) expect(view(providers).precision).toBeUndefined()
  })

  it("reports loaded MIGraphX sessions, CPU fallback and idle models", () => {
    const view = (activeProviders: Record<string, string>) => detectAcceleration({
      acceleration: { provider: "migraphx", precision: "FP16", activeProviders },
    })
    const lazy = { embeddingsText: "unloaded" }
    const mgx = { ...lazy, embeddingsVision: "MIGraphXExecutionProvider" }
    expect(view(mgx)).toMatchObject({
      label: "MIGraphX · GPU", detail: "MIGraphXExecutionProvider on 1/1 loaded models", hardware: true,
      models: [{ provider: "Unloaded", loaded: false }, { provider: "MIGraphX", hardware: true }],
    })
    const cpu = { ...lazy, aiportDetector: "CPUExecutionProvider" }
    expect(view({ ...mgx, ...cpu })).toMatchObject({ label: "MIGraphX + CPU", detail: "MIGraphXExecutionProvider on 1/2 loaded models" })
    expect(view(cpu)).toMatchObject({ label: "CPU", hardware: false })
    expect(view(lazy)).toMatchObject({ label: "Idle", detail: "No MIGraphX sessions loaded", hardware: false })
  })

  it("shows active CoreML compute units and reflects CPU fallback", () => {
    const acceleration = {
      provider: "auto",
      openvinoDevice: "AUTO:GPU,CPU",
      coremlAvailable: true,
      coremlComputeUnits: "CPUAndNeuralEngine",
      coremlModelFormat: "MLProgram",
      activeProviders: { faceDetector: "CoreMLExecutionProvider" },
    }
    expect(detectAcceleration({ acceleration })).toMatchObject({
      label: "CoreML · ANE",
      detail: "CoreML (CPUAndNeuralEngine)",
      precision: "MLProgram",
      hardware: true,
      models: [{ key: "faceDetector", provider: "CoreML", hardware: true }],
    })
    expect(detectAcceleration({ acceleration: { ...acceleration, coremlComputeUnits: "CPUOnly" } }))
      .toMatchObject({ label: "CoreML · CPU", hardware: false, models: [{ hardware: false }] })
    expect(detectAcceleration({
      acceleration: { ...acceleration, provider: "coreml", activeProviders: { faceDetector: "CPUExecutionProvider" } },
    })).toMatchObject({ label: "CPU", hardware: false })
    expect(detectAcceleration({
      acceleration: {
        provider: "auto",
        openvinoDevice: "AUTO:GPU,CPU",
        precision: "FP16",
        activeProviders: { embeddingsVision: "OpenVINOExecutionProvider(AUTO:GPU,CPU)" },
      },
    })).toMatchObject({ label: "OpenVINO · AUTO:GPU,CPU", detail: "OpenVINO automatic device selection (AUTO:GPU,CPU)", precision: "FP16", hardware: false })
    expect(detectAcceleration({
      acceleration: {
        provider: "auto",
        openvinoDevice: "AUTO:GPU,CPU",
        activeProviders: { embeddingsVision: "CPUExecutionProvider" },
      },
    })).toMatchObject({ label: "CPU", hardware: false })
    expect(detectAcceleration({
      acceleration: {
        enabled: false,
        provider: "openvino",
        openvinoDevice: "GPU",
        precision: "FP16",
        ffmpegHwaccel: "auto",
        activeProviders: { embeddingsVision: "CPUExecutionProvider" },
        hardware: {
          renderNodes: [],
          gpuDeviceFiles: [],
          videoDecode: { ready: false, backend: "software", device: null },
        },
      },
    })).toMatchObject({
      label: "CPU",
      detail: "Hardware acceleration disabled",
      videoDecode: "Software · hardware decode disabled",
      hardware: false,
    })
  })

  it("reports OpenVINO CPU fallback, device names, and diagnostics", () => {
    const reason = "OpenVINO found CPU and no accelerator matching AUTO:GPU,CPU."
    const view = detectAcceleration({
      acceleration: {
        provider: "openvino",
        openvinoDevice: "AUTO:GPU,CPU",
        openvinoDevices: [{ id: "CPU", name: "Intel CPU" }],
        diagnostics: ["Check intel-opencl-icd."],
        activeProviders: { aiportDetector: "OpenVINOExecutionProvider(CPU)" },
        fallbacks: { "aiport:yolox_tiny": { requestedProvider: "OpenVINOExecutionProvider(AUTO:GPU,CPU)", reason } },
        hardware: {
          renderNodes: [{ path: "/dev/dri/renderD129", gid: 104, accessible: true, vendor: "Intel", vendorId: "0x8086", deviceId: "0x4680" }],
          gpuDeviceFiles: [],
          videoDecode: { ready: true, backend: "vaapi", device: "/dev/dri/renderD129" },
        },
      },
      aiport: { pairedCameras: [{ hwaccelBackend: "vaapi" }] },
    })
    expect(view).toMatchObject({
      label: "OpenVINO · CPU",
      hardware: false,
      models: [{ provider: "OpenVINO · CPU", hardware: false }],
      devices: ["Intel 0x4680"],
      videoDecode: "VA-API · active on 1 camera",
      fallbacks: [{ model: "aiport:yolox_tiny", requestedProvider: "OpenVINO · AUTO:GPU,CPU", reason }],
      diagnostics: ["Check intel-opencl-icd."],
    })
  })

  it("shows verified OpenVINO devices and does not infer acceleration from settings", () => {
    const activeProviders = { faceDetector: "OpenVINOExecutionProvider(GPU)" }
    const openvinoDevices = [{ id: "GPU.0", name: "Intel UHD Graphics 770" }]
    expect(detectAcceleration({ acceleration: { activeProviders, openvinoDevices } })).toMatchObject({
      devices: ["Intel UHD Graphics 770"], hardware: true,
    })
    expect(detectAcceleration({
      acceleration: {
        activeProviders,
        openvinoDevices,
        hardware: {
          renderNodes: [
            { path: "/dev/dri/renderD128", accessible: true, gid: 109, vendor: "Intel", vendorId: "0x8086", deviceId: "0x4680" },
          ],
          gpuDeviceFiles: [],
          videoDecode: { ready: false, backend: "software", device: null },
        },
      },
    }).devices).toEqual(["Intel UHD Graphics 770"])
    expect(detectAcceleration({
      acceleration: {
        activeProviders,
        openvinoDevices,
        hardware: {
          renderNodes: [
            { path: "/dev/dri/renderD128", accessible: true, gid: 109, vendor: "Intel", vendorId: "0x8086", deviceId: "0x4680" },
            { path: "/dev/dri/renderD129", accessible: true, gid: 109, vendor: "Intel", vendorId: "0x8086", deviceId: "0x56a0" },
          ],
          gpuDeviceFiles: [],
          videoDecode: { ready: false, backend: "software", device: null },
        },
      },
    }).devices).toEqual(["Intel UHD Graphics 770", "Intel 0x4680", "Intel 0x56a0"])
    expect(detectAcceleration({ acceleration: { activeProviders, openvinoDevices: [] } })).toMatchObject({
      hardware: false, detail: "OpenVINO execution device unverified",
    })
    expect(detectAcceleration({
      acceleration: { provider: "openvino", openvinoDevice: "GPU", activeProviders: { faceDetector: "CPUExecutionProvider" } },
    })).toMatchObject({ label: "CPU", hardware: false })
  })

  it("prefers the explicit label and lists per-model providers", () => {
    expect(detectAcceleration(status).label).toBe("OpenVINO · GPU")
    const live = detectAcceleration({
      acceleration: {
        provider: "openvino",
        openvinoDevice: "GPU",
        precision: "FP16",
        activeProviders: {
          embeddingsVision: "OpenVINOExecutionProvider(GPU)",
          embeddingsText: "unloaded",
          sttEncoder: "CPUExecutionProvider",
        },
      },
    })
    expect(live.label).toBe("OpenVINO · GPU")
    expect(live.detail).toBe("OpenVINO on GPU")
    expect(live.hardware).toBe(true)
    expect(live.precision).toBe("FP16")
    expect(live.models).toEqual([
      { key: "embeddingsVision", label: "CLIP vision", provider: "OpenVINO · GPU", hardware: true, loaded: true },
      { key: "embeddingsText", label: "CLIP text", provider: "Unloaded", hardware: false, loaded: false },
      { key: "sttEncoder", label: "Whisper encoder", provider: "CPU", hardware: false, loaded: true },
    ])
  })

  it("covers backend/device variants", () => {
    expect(detectAcceleration({ acceleration: { backend: "openvino", device: "NPU" } })).toMatchObject({
      label: "OpenVINO · NPU",
      hardware: true,
    })
    expect(
      detectAcceleration({ embeddings: { provider: "OpenVINOExecutionProvider", device: "GPU" } }),
    ).toMatchObject({ label: "OpenVINO · GPU", hardware: true })
    expect(detectAcceleration({ embeddings: { provider: "CPUExecutionProvider" } })).toMatchObject({
      label: "CPU",
      hardware: false,
    })
    expect(detectAcceleration({})).toMatchObject({ label: "CPU", hardware: false })
    expect(providerLabel("CUDAExecutionProvider")).toBe("CUDA")
  })
})

describe("activity feed", () => {
  const feed = mergeFeed(events, activity, status.cameras)

  it("merges events with activity, de-duplicated and newest first", () => {
    // 6 events + 9 activity entries, 6 of which repeat an event id with the same kind.
    expect(feed).toHaveLength(9)
    const ts = feed.map((f) => f.timestamp ?? 0)
    expect([...ts].sort((a, b) => b - a)).toEqual(ts)
    expect(new Set(feed.map((f) => f.key)).size).toBe(feed.length)
  })

  it("categorises items for the filter bar", () => {
    expect(countCategories(feed)).toEqual({ all: 9, detection: 0, caption: 5, face: 4, lpr: 2, audio: 2, package: 2 })
    expect(itemCategories({ kind: "lpr" })).toEqual(["lpr"])
    expect(itemCategories({ tags: ["Parcel"] })).toEqual(["caption", "package"])
    expect(itemCategories({ kind: "stt", transcript: "hi" })).toEqual(["audio"])
    expect(
      itemCategories({
        kind: "caption",
        identities: [{ name: "Colin's white Tesla Model 3", source: "propagated", kind: "vehicle", plate: "8ABC123" }],
      }),
    ).toEqual(["caption", "lpr"])
    expect(
      itemCategories({
        kind: "caption",
        identities: [{ name: "Colin", source: "propagated", kind: "person", viaClass: "vehicle" }],
      }),
    ).toEqual(["caption", "face"])
  })

  it("labels kinds", () => {
    expect(itemKind({ type: "speechToText" })).toEqual({ label: "Speech", tone: "audio" })
    expect(itemKind({ kind: "caption", subtype: "on_demand" })).toEqual({ label: "Summary", tone: "caption" })
    expect(itemKind({})).toEqual({ label: "Caption", tone: "caption" })
  })

  it("extracts plates, audio chips and searches every visible field", () => {
    const suv = feed.find((f) => f.eventId === "evt-demo-01")!
    expect(uniquePlates(suv)).toEqual([{ plate: "7ABC123", confidence: 0.982 }])
    const bark = feed.find((f) => f.eventId === "aud-demo-01")!
    expect(audioChip(bark)).toBe("Dog bark · 92%")
    expect(matchesSearch(suv, "7abc")).toBe(true)
    expect(matchesSearch(suv, "alex's suv")).toBe(true)
    expect(matchesSearch(bark, "dog bark")).toBe(true)
    expect(matchesSearch(bark, "planter")).toBe(false)
    expect(feed.filter((f) => matchesSearch(f, "front porch"))).toHaveLength(5)
  })

  it("drops unsafe thumbnails", () => {
    expect(safeThumb("javascript:alert(1)")).toBeNull()
    expect(safeThumb("data:image/svg+xml;base64,PHN2Zy8+")).toBeNull()
    expect(safeThumb("data:image/jpeg;base64,AAAA")).toBe("data:image/jpeg;base64,AAAA")
    const merged = mergeFeed([{ eventId: "x", thumbnail: "javascript:alert(1)" }], [], {})
    expect(merged[0].thumbnail).toBeUndefined()
  })

  it("resolves camera names by MAC regardless of separators", () => {
    expect(resolveCameraName("021122334499", undefined, { "02:11:22:33:44:99": "North Driveway" })).toBe(
      "North Driveway",
    )
    expect(resolveCameraName("", "", {})).toBe("Unknown camera")
  })
})

describe("services", () => {
  it("shows a vision authentication error before a caption failure streak", () => {
    const error = "OpenAI-compatible HTTP 401: check vision.api_key and backend permissions"
    expect(service("vision", { ...status, vision: { ...status.vision, ready: false, lastError: error } }))
      .toMatchObject({ tone: "error", state: "Failing", error })
  })

  it("summarises every subsystem from the demo payload", () => {
    const control = service("control")
    expect(control).toMatchObject({ tone: "ok", state: "Online", headline: "Home NVR" })
    expect(control.rows.find((r) => r.label === "UCP4 commands")?.value).toBe("1,482")

    const search = service("search")
    expect(search.chips.map((c) => c.label)).toEqual(["int8", "text loaded"])
    expect(search.progress).toMatchObject({ label: "Retroactive backfill", pct: 89 })

    const vision = service("vision")
    expect(vision).toMatchObject({ tone: "ok", state: "Ready", headline: "qwen3.5:9b" })
    expect(vision.chips.map((c) => c.label)).toContain("3-frame strip")
    expect(vision.rows[0].value).toBe("4.2s avg · 3.8s last")

    const faces = service("faces")
    expect(faces.rejections?.map((c) => c.label)).toEqual(["blurry 14", "small 9", "low_score 4", "yaw 3"])
    expect(faces.chips.map((c) => c.label)).toEqual(["Native Protect", "scrfd_2.5g + w600k_r50"])

    expect(service("lpr").chips.map((c) => c.label)).toContain("yolox_tiny + cct_s_v2")
    expect(service("stt").headline).toBe("whisper-base")
    expect(service("enhance")).toMatchObject({ headline: "GFPGAN", headlineSub: "Loaded" })

    const aiport = service("aiport")
    expect(aiport.chips.map((c) => c.label)).toEqual(["Silero VAD", "YAMNet", "D-FINE packages"])
    expect(aiport.stats?.map((s) => `${s.label}=${s.value}`)).toEqual([
      "Smart=312",
      "Audio=24",
      "Faces=19",
      "Plates=14",
      "Packages=8",
    ])
  })

  it("reads the live runtime's packageDetection key", () => {
    const ap = service("aiport", {
      aiport: {
        enabled: true,
        connected: true,
        packageDetection: { enabled: true, ready: false, model: "onnx-community/dfine_s_obj365-ONNX", totalPackages: 3 },
      },
    })
    expect(ap.chips.find((c) => c.label === "D-FINE packages")?.tone).toBe("neutral")
    expect(ap.stats?.find((s) => s.label === "Packages")?.value).toBe("3")
  })

  it("flags captions as failing only after a streak of failed jobs", () => {
    const vis = { provider: "ollama", model: "m" }
    const media404 = "recognizeKeyFrames (camera=cam1): MediaFetchError: Protect media GET /internal/aiprocessors/video/export returned HTTP 404"

    // One failed job right after a restart: shown, but not an alarm.
    const one = service("vision", { vision: vis, worker: { completed: 0, failed: 1, captionConsecutiveFailed: 1, captionLastError: media404 } }, [])
    expect(one).toMatchObject({ tone: "ok", state: "Ready", error: media404, errorLabel: "Last caption job failed" })

    const streak = service("vision", { vision: vis, worker: { completed: 4, failed: 7, captionConsecutiveFailed: 3, captionLastError: media404 } }, [])
    expect(streak).toMatchObject({ tone: "error", state: "Failing", errorLabel: "3 caption jobs failed in a row" })

    // Old failures followed by a success: healthy, and the stale error is hidden.
    const recovered = service("vision", { vision: vis, worker: { completed: 2, failed: 9, captionConsecutiveFailed: 0, captionLastError: media404 } }, [])
    expect(recovered).toMatchObject({ tone: "ok", state: "Ready" })
    expect(recovered.error).toBeUndefined()

    // Older runtimes without a streak: lifetime totals with no success at all.
    expect(service("vision", { vision: vis, worker: { completed: 0, failed: 9 } }, [])).toMatchObject({ state: "Failing" })
    expect(service("vision", { vision: vis, worker: { completed: 0, failed: 1 } }, [])).toMatchObject({ state: "Ready" })
    expect(service("vision", { vision: vis, worker: { completed: 2, failed: 9 } }, [])).toMatchObject({ state: "Ready" })

    expect(service("vision", {}, [])).toMatchObject({
      tone: "off",
      state: "Disabled",
      disabledHint: "vision.provider, base_url, model (or provider: openvino)",
    })
  })

  it("shows the built-in OpenVINO caption model, its device and download progress", () => {
    const base = { provider: "openvino", model: "qwen3-vl-4b", baseUrl: "", frameLayout: "strip" }
    const local = {
      model: "qwen3-vl-4b",
      label: "Qwen3-VL 4B",
      requestedDevice: "AUTO:GPU,CPU",
      sizeBytes: 3_110_000_000,
      repo: "OpenVINO/Qwen3-VL-4B-Instruct-int4-ov",
      revision: "3ffb805d1a2b",
    }
    const downloading = service("vision", {
      vision: { ...base, ready: false, local: { ...local, state: "downloading", downloadedBytes: 1_555_000_000 } },
      worker: {},
    }, [])
    expect(downloading).toMatchObject({ tone: "info", state: "Downloading", headline: "Qwen3-VL 4B" })
    expect(downloading.progress).toMatchObject({ label: "Downloading caption model", pct: 50 })
    expect(downloading.error).toBeUndefined()

    const ready = service("vision", {
      vision: { ...base, ready: true, local: { ...local, state: "ready", device: "GPU", loadSeconds: 41.2 } },
      worker: {},
    }, [])
    expect(ready).toMatchObject({ tone: "ok", state: "Ready", headlineMono: false })
    expect(ready.headlineSub).toMatch(/^int4 · /)
    expect(ready.chips[0]).toMatchObject({ label: "OpenVINO · GPU", tone: "info" })
    expect(ready.rows.map((r) => r.label)).toEqual(["Latency", "Load time", "Revision"])
    expect(ready.progress).toBeUndefined()

    const cpu = service("vision", {
      vision: {
        ...base,
        ready: true,
        local: { ...local, state: "ready", device: "CPU", fallbackReason: "GPU: RuntimeError: out of memory" },
      },
      worker: {},
    }, [])
    expect(cpu.chips[0]).toMatchObject({ label: "OpenVINO · CPU", tone: "warn" })
    expect(cpu.chips[0].title).toContain("Requested AUTO:GPU,CPU: GPU: RuntimeError")

    const error = "RuntimeError: qwen3-vl-4b: config.json is missing and vision.auto_download is off"
    const failed = service("vision", {
      vision: { ...base, ready: false, lastError: error, local: { ...local, state: "failed", lastError: error } },
      worker: {},
    }, [])
    expect(failed).toMatchObject({ tone: "error", state: "Failing", error, errorLabel: "Caption model error" })

    // Each failed caption leaves the model idle until the next one reloads it: a streak is still Failing.
    const reloading = service("vision", {
      vision: { ...base, ready: false, local: { ...local, state: "idle" } },
      worker: { completed: 1, failed: 3, captionConsecutiveFailed: 3, captionLastError: "RuntimeError: decoder exploded" },
    }, [])
    expect(reloading).toMatchObject({ tone: "error", state: "Failing", errorLabel: "3 caption jobs failed in a row" })
  })

  it("puts the caption model's run health on the vision card", () => {
    const inference = {
      "vlm:qwen3-vl-2b": { runs: 4, failures: 0 },
      "clip:vision": { runs: 9, failures: 0 },
    } as unknown as KeystoneStatus["inference"]
    expect(modelsFor("vision", inference).map(([label]) => label)).toEqual(["vlm:qwen3-vl-2b"])
  })

  it("shows the last Protect Face Recognition setting separately from model readiness", () => {
    const faces = { enabled: true, ready: true, nativeProtect: true }
    const reportedAt = Date.UTC(2025, 0, 1, 12)
    const off = service("faces", {
      faces,
      aiport: { enabled: true, connected: true, totalFaces: 2 },
      control: { protectAiSettings: { faceRecognition: false }, protectFaceRecognitionUpdatedAtMs: reportedAt },
    })
    expect(off.state).toBe("Ready")
    expect(off.noticeLabel).toBe("Protect last reported AI Key Face Recognition off")
    expect(off.rows).toContainEqual({ label: "AI Key setting in Protect", value: "Off" })
    expect(off.rows).toContainEqual({ label: "Last reported", value: new Date(reportedAt).toLocaleString() })

    const on = service("faces", { faces, control: { protectAiSettings: { faceRecognition: true } } })
    expect(on.rows).toContainEqual({ label: "AI Key setting in Protect", value: "On" })
    expect(on.rows.some((row) => row.label === "Last reported")).toBe(false)
    expect(on.notice).toBeUndefined()

    const unknown = service("faces", { faces })
    expect(unknown.rows).toContainEqual({ label: "AI Key setting in Protect", value: "Not reported" })
    expect(unknown.notice).toBeUndefined()
  })

  it("hides the AI Key Face Recognition diagnostic for a standalone AI Port", () => {
    const status: KeystoneStatus = {
      faces: { enabled: true, ready: true, nativeProtect: true },
      aiport: { enabled: true, connected: true, totalFaces: 2 },
      control: { enabled: false },
    }
    const standalone = service("faces", status)
    const withOldSetting = service("faces", {
      ...status,
      control: {
        enabled: false,
        protectAiSettings: { faceRecognition: false },
        protectFaceRecognitionUpdatedAtMs: Date.UTC(2025, 0, 1, 12),
      },
    })
    for (const face of [standalone, withOldSetting]) {
      expect(face.state).toBe("Ready")
      expect(face.rows.map((row) => row.label)).toEqual(["Matched"])
      expect(face.noticeLabel).toBeUndefined()
    }
  })

  describe("License plates", () => {
    const lpr = { ...status.lpr, enabled: true, ready: true, nativeProtect: true }
    const control = { enabled: true, protectVersion: "7.4.114", protectAiSettings: { lpr: false } }
    const controlOn = { ...control, protectAiSettings: { lpr: true } }

    it("warns when Protect reports License Plate Recognition off for a ready AI Key", () => {
      const off = service("lpr", { lpr, control })
      const on = service("lpr", { lpr, control: controlOn })

      expect(off).toMatchObject({
        title: "License plates",
        tone: "warn",
        state: "Off in Protect",
        headline: on.headline,
        chips: on.chips,
        rows: on.rows,
        noticeLabel: "Disabled in UniFi Protect",
      })
      expect(off.notice).toContain("Legacy Camera Enhancement → License Plate Recognition")
      expect(off.notice).toContain("All Motion")
    })

    it("shows Ready without a notice when Protect enables License Plate Recognition", () => {
      const on = service("lpr", { lpr, control: controlOn })
      expect(on).toMatchObject({ tone: "ok", state: "Ready" })
      expect(on.noticeLabel).toBeUndefined()
      expect(on.notice).toBeUndefined()
    })

    it.each([
      ["setting unreported", { control: { ...control, protectAiSettings: {} } }, "Ready"],
      ["control disabled", { control: { ...control, enabled: false } }, "Ready"],
      ["native Protect disabled", { lpr: { ...lpr, nativeProtect: false } }, "Ready"],
      ["LPR disabled", { lpr: { ...lpr, enabled: false } }, "Off"],
      ["model loading", { lpr: { ...lpr, ready: false } }, "Loading"],
      ["model load error", { lpr: { ...lpr, ready: false, lastError: "Model load failed" } }, "Error"],
    ] satisfies [string, KeystoneStatus, string][])("preserves the card with %s", (_case, overrides, state) => {
      const card = service("lpr", { lpr, control, ...overrides })
      expect(card.state).toBe(state)
      expect(card.notice).toBeUndefined()
    })

    it.each([
      ["Degraded", { failing: false, consecutiveFailures: 1 }],
      ["Failing", { failing: true, consecutiveFailures: 3 }],
    ] as const)("keeps the Protect notice when inference is %s", (state, health) => {
      const card = service("lpr", { lpr, control, inference: { "lpr:detector": health } })
      expect(card.state).toBe(state)
      expect(card.noticeLabel).toBe("Disabled in UniFi Protect")
      expect(card.notice).toContain("All Motion")
    })
  })

  it("flags Speech to text when Protect disables enableSTT and notes postVLM=false on Vision", () => {
    const sttOff: KeystoneStatus = {
      ...status,
      control: { ...status.control, protectAiSettings: { ram: true, stt: false, aiSummary: false } },
      stt: { ...status.stt, enabled: true, ready: true, protectEnabled: false },
      vision: { ...status.vision, protectAiSummary: false },
    }
    const speech = service("stt", sttOff)
    expect(speech).toMatchObject({
      tone: "warn",
      state: "Off in Protect",
      noticeLabel: "Disabled in UniFi Protect",
    })
    expect(speech.notice).toContain("Basic Understanding")

    const vision = service("vision", sttOff)
    expect(vision).toMatchObject({ tone: "ok", state: "Ready" })
    expect(vision.chips.map((c) => c.label)).toContain("Protect AI Summary off")

    const feed = mergeFeed(events, activity, sttOff.cameras)
    const health = overallHealth(deriveServices(sttOff, events, feed))
    expect(health).toMatchObject({ tone: "warn", title: "Speech to text needs attention" })
    expect(health.attention.map((s) => s.id)).toEqual(["stt"])

    const sttOn: KeystoneStatus = {
      ...status,
      control: { ...status.control, protectAiSettings: { ram: true, stt: true, aiSummary: true } },
      stt: { ...status.stt, enabled: true, ready: true, protectEnabled: true },
      vision: { ...status.vision, protectAiSummary: true },
    }
    const speechOn = service("stt", sttOn)
    expect(speechOn).toMatchObject({ tone: "ok", state: "Ready" })
    expect(speechOn.notice).toBeUndefined()
    expect(service("vision", sttOn).chips.map((c) => c.label)).not.toContain("Protect AI Summary off")

    // Protect 7.3 consoles have separate AI Summary / Speech-to-Text toggles, not Basic Understanding.
    const legacyOff: KeystoneStatus = {
      ...sttOff,
      control: { ...sttOff.control, protectVersion: "7.3.74" },
    }
    const legacySpeech = service("stt", legacyOff)
    expect(legacySpeech.notice).toContain("Settings → Intelligence")
    expect(legacySpeech.notice).not.toContain("Basic Understanding")
    const legacyChip = service("vision", legacyOff).chips.find((c) => c.label === "Protect AI Summary off")
    expect(legacyChip?.title).toContain("Settings → Intelligence")
    expect(legacyChip?.title).not.toContain("Basic Understanding")
  })

  it("rolls subsystem tones up into one headline", () => {
    const feed = mergeFeed(events, activity, status.cameras)
    expect(overallHealth(deriveServices(status, events, feed))).toMatchObject({
      tone: "ok",
      title: "All systems operational",
      detail: "8 of 8 services healthy",
    })
    const broken = { ...status, control: { ...status.control, connected: false, lastError: "TLS handshake failed" } }
    const health = overallHealth(deriveServices(broken, events, feed))
    expect(health).toMatchObject({ tone: "error", title: "Protect control is failing" })
    expect(health.attention.map((s) => s.id)).toEqual(["control"])
  })

  it("renders an empty status without throwing", () => {
    const services = deriveServices({}, [], [])
    expect(services).toHaveLength(8)
    expect(services.find((s) => s.id === "aiport")).toMatchObject({ state: "Off" })
    expect(overallHealth(services).tone).not.toBe("ok")
  })

  it("treats AI-Port-only mode (control disabled) as operational when AI Port is online", () => {
    const standalone: KeystoneStatus = {
      control: { enabled: false, adopted: false, connected: false },
      embeddings: { enabled: false },
      vision: { provider: "disabled", model: "" },
      aiport: { enabled: true, connected: true, adopted: true, model: "UP AI PORT X", pairedCameras: [] },
    }
    const services = deriveServices(standalone, [], [])
    expect(services.find((s) => s.id === "control")).toMatchObject({
      tone: "off",
      state: "Off",
      disabledHint: "device.enabled: true",
    })
    expect(overallHealth(services)).toMatchObject({
      tone: "ok",
      title: "All systems operational",
      detail: "1 of 1 services healthy",
    })
    expect(overviewSummary(standalone)).toEqual({
      subtitle: "Standalone Virtual AI Port for UniFi Protect",
      adoption: "AI Port adopted",
    })
    expect(overviewSummary({ ...standalone, aiport: { ...standalone.aiport, adopted: false } })).toEqual({
      subtitle: "Standalone Virtual AI Port for UniFi Protect",
      adoption: "Waiting for AI Port adoption in UniFi Protect",
    })
  })
})

describe("cameras", () => {
  it("shows the paired camera name alongside its MAC and falls back to the MAC alone", () => {
    const cameras = deriveCameras({
      aiport: {
        enabled: true,
        pairedCameras: [
          { deviceId: "021122334401", name: "Front Porch" },
          { deviceId: "021122334402" },
        ],
      },
    })
    expect(cameras).toMatchObject([
      { id: "021122334401", name: "Front Porch", showId: true },
      { id: "021122334402", name: "021122334402", showId: false },
    ])
  })

  it("labels VideoToolbox and VA-API with support for older status payloads", () => {
    const cameras = deriveCameras({
      aiport: {
        enabled: true,
        pairedCameras: [
          { deviceId: "a", hwaccelBackend: "videotoolbox", vaapiActive: false },
          { deviceId: "b", hwaccelBackend: "vaapi" },
          { deviceId: "c", vaapiActive: true },
          { deviceId: "d", hwaccelBackend: null, vaapiActive: true },
        ],
      },
    })
    expect(cameras.map((cam) => cam.hwaccelLabel)).toEqual(["VideoToolbox", "VA-API", "VA-API", null])
  })

  const cams = deriveCameras(status)

  it("derives streaming state, channels and detections", () => {
    expect(cams).toHaveLength(7)
    const porch = cams.find((c) => c.name === "Front Porch")!
    expect(porch).toMatchObject({ resolution: "1920×1080", fps: 25, state: "live" })
    expect(porch.channels.map((c) => c.name)).toEqual(["video1", "video2", "video3"])
    expect(porch.detections.map((d) => d.key)).toEqual(["person", "vehicle", "animal", "face", "package"])
    expect(porch.audio).toEqual(["Speech", "Glass break"])

    const driveway = cams.find((c) => c.name === "Driveway East")!
    expect(driveway.state).toBe("partial")
    expect(driveway.detections.find((d) => d.key === "licensePlate")?.count).toBe(10)
  })

  it("labels channels with the size of the source each relay carries", () => {
    const [cam] = deriveCameras({ aiport: { enabled: true, pairedCameras: [{ deviceId: "AABBCC001122", channels: {
      video1: { connected: true, width: 2048, height: 1152, fps: 20 },
      video3: { connected: true, width: 640, height: 360, fps: 20, sourceKind: "fallback" },
      video2: { connected: false },
    } }] } })
    expect(cam.channels.map((c) => c.fallback)).toEqual([false, false, true])
    expect(cam.channels.map((c) => [c.name, c.resolution, c.fps])).toEqual([
      ["video1", "2048×1152", 20], ["video2", "", 0], ["video3", "640×360", 20],
    ])
  })

  it("totals the relay", () => {
    expect(cameraTotals(cams)).toMatchObject({ count: 7, streaming: 7, bytesLabel: "7.19 GB" })
    expect(deriveCameras({ aiport: { enabled: false, pairedCameras: [{ deviceId: "x" }] } })).toEqual([])
  })
})

describe("model health", () => {
  const gpuLost =
    "RuntimeException: [ONNXRuntimeError] : 1 : FAIL : Non-zero status code returned while running OpenVINO-EP-subgraph_2 node.\n[GPU] CL_OUT_OF_RESOURCES exception."
  const withInference = (inference: KeystoneStatus["inference"]): KeystoneStatus => ({ ...status, inference })

  it("leaves services alone while their models are healthy", () => {
    const s = withInference({
      "face:scrfd_2.5g": { runs: 40, consecutiveFailures: 0, failing: false },
      "aiport:yolox_m": { runs: 9000, consecutiveFailures: 0, failing: false },
    })
    expect(service("faces", s)).toMatchObject({ tone: "ok", state: "Ready", error: undefined })
    expect(service("aiport", s)).toMatchObject({ tone: "ok", state: "Online" })
  })

  it("marks a service Failing when its models keep erroring, with the current error", () => {
    const s = withInference({
      "face:scrfd_2.5g": { consecutiveFailures: 7, failing: true, lastError: gpuLost, lastErrorAt: 2000 },
      "face:w600k_r50": { consecutiveFailures: 0, failing: false },
      "aiport:yolox_m": { consecutiveFailures: 2032, failing: true, lastError: gpuLost, lastErrorAt: 3000 },
      "aiport:vad": { consecutiveFailures: 0, failing: false },
    })
    const faces = service("faces", s)
    expect(faces).toMatchObject({ tone: "error", state: "Failing", error: gpuLost })
    expect(faces.errorLabel).toBe("face:scrfd_2.5g · 7 failed runs in a row")
    expect(service("aiport", s)).toMatchObject({ tone: "error", state: "Failing" })
    expect(service("lpr", s)).toMatchObject({ tone: "ok", state: "Ready" })

    const feed = mergeFeed(events, activity, s.cameras)
    const health = overallHealth(deriveServices(s, events, feed))
    expect(health.tone).toBe("error")
    expect(health.attention.map((x) => x.id)).toEqual(["aiport", "faces"])
  })

  it("shows Degraded after a failure that hasn't repeated yet", () => {
    const s = withInference({ "lpr:yolox_s": { consecutiveFailures: 1, failing: false, lastError: "boom", lastErrorAt: 5 } })
    expect(service("lpr", s)).toMatchObject({ tone: "warn", state: "Degraded", error: "boom" })
    expect(service("lpr", s).errorLabel).toBe("lpr:yolox_s · 1 failed run in a row")
  })

  it("ignores disabled services and maps models by label prefix", () => {
    const s: KeystoneStatus = { faces: { enabled: false }, inference: { "face:scrfd_2.5g": { failing: true, consecutiveFailures: 9 } } }
    expect(service("faces", s, [])).toMatchObject({ tone: "off", state: "Off" })
    const inference = { "clip:vision": {}, "clip:text": {}, "stt:whisper-small.en:encoder": {}, "aiport:package": {} }
    expect(modelsFor("search", inference).map(([k]) => k)).toEqual(["clip:vision", "clip:text"])
    expect(modelsFor("aiport", inference).map(([k]) => k)).toEqual(["aiport:package"])
    expect(modelsFor("control", inference)).toEqual([])
  })
})

describe("GPU watchdog", () => {
  const accel = (gpuWatchdog: NonNullable<KeystoneStatus["acceleration"]>["gpuWatchdog"]) =>
    detectAcceleration({ acceleration: { provider: "openvino", openvinoDevice: "GPU", gpuWatchdog } })

  it("stays quiet while the GPU is healthy", () => {
    const view = accel({ restartOnLoss: true, suspended: false, recentRestarts: 0 })
    expect(view).toMatchObject({ label: "OpenVINO · GPU", hardware: true })
    expect(view.warning).toBeUndefined()
    expect(view.note).toBeUndefined()
  })

  it("notes recent recovery restarts", () => {
    expect(accel({ restartOnLoss: true, recentRestarts: 1, windowMinutes: 30 }).note).toBe(
      "Restarted 1 time in the last 30 min to recover a lost GPU.",
    )
  })

  it("warns and relabels when the GPU is suspended", () => {
    const view = accel({ restartOnLoss: true, suspended: true, suspendedAfterRestarts: 3, recentRestarts: 3, windowMinutes: 30 })
    expect(view).toMatchObject({ label: "CPU · GPU suspended", detail: "Running on CPU", hardware: false })
    expect(view.warning).toContain("lost 3 times within 30 min")
    // Still explains the suspension after those restarts age out of the rolling window.
    const later = accel({ restartOnLoss: true, suspended: true, suspendedAfterRestarts: 3, recentRestarts: 0, windowMinutes: 30 })
    expect(later.warning).toContain("lost 3 times within 30 min")
  })

  it("warns when the GPU was lost with automatic restart off", () => {
    const view = accel({ restartOnLoss: false, lossDetectedAt: 1, lossModel: "face:scrfd_2.5g" })
    expect(view.warning).toContain("first seen in face:scrfd_2.5g")
    expect(view.warning).toContain("acceleration.restart_on_gpu_loss")
  })
})
