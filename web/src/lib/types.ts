// Shapes returned by /api/status, /api/events and /api/activity.
// Every field is optional: the dashboard must render against older runtimes,
// partially-initialised subsystems and sanitized demo payloads alike.

export type Dict = Record<string, unknown>

export interface ProtectAiSettings {
  ram?: boolean
  stt?: boolean
  faceRecognition?: boolean
  lpr?: boolean
  faceEnhance?: boolean
  aiSummary?: boolean
}

export interface ControlStatus {
  enabled?: boolean
  adopted?: boolean
  connected?: boolean
  connections?: number
  lastError?: string | null
  consoleName?: string
  protectVersion?: string
  protectAiSettings?: ProtectAiSettings
  protectFaceRecognitionUpdatedAtMs?: number | null
  commands?: Record<string, number>
}

export interface SearchStatus {
  connected?: boolean
  lastError?: string | null
  queriesServed?: number
  imageQueriesServed?: number
}

export interface WorkerStatus {
  queued?: number
  active?: number
  liveQueued?: number
  liveActive?: number
  completed?: number
  failed?: number
  /** Caption jobs failed in a row since the last caption success (absent on older runtimes). */
  captionConsecutiveFailed?: number
  captionLastError?: string | null
  captionLastErrorAt?: number | null
  captionLastSuccessAt?: number | null
  avgLatencyMs?: number
  lastLatencyMs?: number
  retroactiveQueued?: number
  retroactiveActive?: number
  retroactiveCompleted?: number
  retroactiveFailed?: number
  retroactiveImagesIndexed?: number
  enhanceCompleted?: number
  [key: string]: unknown
}

export interface VisionStatus {
  ready?: boolean
  lastError?: string | null
  provider?: string
  model?: string
  baseUrl?: string
  maxFrames?: number
  frameLayout?: string
  layout?: string
  protectAiSummary?: boolean
  /** vision.provider openvino: the built-in caption model. */
  local?: VisionLocalStatus
}

export interface VisionLocalStatus {
  model?: string
  label?: string
  state?: string // idle | downloading | loading | ready | failed
  device?: string | null
  requestedDevice?: string
  fallbackReason?: string | null
  lastError?: string | null
  loadSeconds?: number | null
  sizeBytes?: number
  downloadedBytes?: number
  repo?: string
  revision?: string
}

export interface EmbeddingsStatus {
  enabled?: boolean
  backend?: string
  provider?: string
  device?: string
  openvinoDevice?: string
  quantization?: string
  textModelLoaded?: boolean
  retroactiveProcessing?: boolean
  [key: string]: unknown
}

export interface AccelerationFallback {
  requestedProvider: string
  reason: string
}

export interface AccelerationStatus {
  enabled?: boolean
  label?: string
  active?: string
  backend?: string
  provider?: string
  executionProvider?: string
  device?: string
  openvinoDevice?: string
  openvinoDevices?: { id: string; name: string }[]
  openvino?: boolean
  cudaAvailable?: boolean
  ffmpegHwaccel?: string
  hardware?: {
    renderNodes: {
      path: string
      accessible: boolean
      gid: number
      vendor: string | null
      vendorId: string | null
      deviceId: string | null
    }[]
    gpuDeviceFiles: string[]
    videoDecode: { ready: boolean; backend: "vaapi" | "videotoolbox" | "software"; device: string | null }
  }
  fallbacks?: Record<string, AccelerationFallback>
  diagnostics?: string[]
  precision?: string
  coremlAvailable?: boolean
  coremlComputeUnits?: string
  coremlModelFormat?: string
  coremlCacheDir?: string
  activeProviders?: Record<string, string>
  gpuWatchdog?: {
    restartOnLoss?: boolean
    suspended?: boolean
    suspendedAfterRestarts?: number
    recentRestarts?: number
    maxRestarts?: number
    windowMinutes?: number
    lossDetectedAt?: number | null
    lossModel?: string | null
    lossError?: string | null
  }
  [key: string]: unknown
}

export interface FacesStatus {
  enabled?: boolean
  ready?: boolean
  detector?: string
  recognizer?: string
  nativeProtect?: boolean
  eventsScanned?: number
  facesMatched?: number
  rejectedReasons?: Record<string, number>
  lastError?: string | null
  gallery?: { people?: number; templates?: number; perPerson?: Record<string, number> }
}

export interface LprStatus {
  enabled?: boolean
  ready?: boolean
  nativeProtect?: boolean
  detector?: string
  ocr?: string
  platesRecognized?: number
  aiKeyPlates?: number
  aiKeyUploads?: number
  lastInferMs?: number
  lastError?: string | null
}

export interface SttStatus {
  enabled?: boolean
  ready?: boolean
  protectEnabled?: boolean
  model?: string
  quantization?: string
  completed?: number
  transcriptions?: number
  segments?: number
  avgElapsedMs?: number
  lastElapsedMs?: number
  lastError?: string | null
}

export interface EnhanceStatus {
  enabled?: boolean
  backend?: string
  model?: string
  modelLoaded?: boolean
  enhanced?: number
  lastElapsedMs?: number
  lastError?: string | null
}

export interface DetectorInfo {
  enabled?: boolean
  ready?: boolean
  model?: string
  detections?: number
  eventsEmitted?: number
  totalPackages?: number
  quantization?: string
  lastError?: string | null
  [key: string]: unknown
}

export interface ChannelInfo {
  sourceKind?: "paired" | "profile" | "fallback"
  streamName?: string
  connected?: boolean
  bytesSent?: number
  width?: number
  height?: number
  fps?: number
}

export interface PairedCamera {
  deviceId?: string
  name?: string
  width?: number
  height?: number
  fps?: number
  relayRunning?: boolean
  bytesSent?: number
  channels?: Record<string, ChannelInfo>
  enabledTypes?: string[]
  licensePlateEnabled?: boolean
  packageEnabled?: boolean
  audioSpeakEnabled?: boolean
  audioVadRunning?: boolean
  audioTypes?: string[]
  enabledAudioTypes?: string[]
  smartDetectAudioTypes?: string[]
  framesAnalyzed?: number
  eventsEmitted?: number
  audioEventsEmitted?: number
  facesDetected?: number
  platesRecognized?: number
  packagesDetected?: number
  vaapiActive?: boolean
  hwaccelBackend?: "vaapi" | "videotoolbox" | null
}

export interface AiPortStatus {
  enabled?: boolean
  connected?: boolean
  adopted?: boolean
  model?: string
  mac?: string
  lastError?: string | null
  totalSmartEvents?: number
  totalAudioEvents?: number
  totalFaces?: number
  totalPlates?: number
  totalPackages?: number
  detectorProvider?: string
  audioVadEnabled?: boolean
  audioVad?: DetectorInfo
  audioClassifier?: DetectorInfo
  yamnet?: DetectorInfo
  packageDetector?: DetectorInfo
  packageDetection?: DetectorInfo
  packages?: DetectorInfo
  pairedCameras?: PairedCamera[]
}

/** Run health of one ONNX model, keyed by session label (e.g. "face:scrfd_2.5g"). */
export interface InferenceHealth {
  provider?: string
  requestedProvider?: string
  fellBack?: boolean
  fallbackReason?: string | null
  runs?: number
  failures?: number
  consecutiveFailures?: number
  failing?: boolean
  lastError?: string | null
  lastErrorAt?: number | null
  lastSuccessAt?: number | null
}

export interface KeystoneStatus {
  app?: string
  version?: string
  mac?: string
  advertiseIp?: string
  controllerHost?: string
  cameras?: Record<string, string | { name?: string }>
  acceleration?: AccelerationStatus
  control?: ControlStatus
  search?: SearchStatus
  worker?: WorkerStatus
  vision?: VisionStatus
  embeddings?: EmbeddingsStatus
  faces?: FacesStatus
  lpr?: LprStatus
  stt?: SttStatus
  enhance?: EnhanceStatus
  aiport?: AiPortStatus
  inference?: Record<string, InferenceHealth>
}

export interface Identity {
  name?: string
  source?: string
  kind?: string
  plate?: string
  viaClass?: string
  similarity?: number
  margin?: number
  fromCamera?: string
  secondsAgo?: number
}

export interface PlateRead {
  plate?: string
  text?: string
  confidence?: number
  detScore?: number
}

export interface FaceScan {
  framesScanned?: number
  detections?: number
  qualityFaces?: number
  rejectedReasons?: Record<string, number>
  matches?: { name?: string; similarity?: number; margin?: number }[]
  elapsedMs?: number
}

export interface FeedEvent {
  historyId?: number
  timestamp?: number
  kind?: string
  type?: string
  subtype?: string
  source?: string
  cameraId?: string
  cameraName?: string
  eventId?: string
  description?: string
  transcript?: string
  sttSegments?: number
  audioSeconds?: number
  audioType?: string
  audioAlarm?: string
  audioConfidence?: number
  leveldB?: number
  tags?: string[]
  identities?: Identity[]
  plates?: { plates?: PlateRead[]; elapsedMs?: number } | PlateRead[]
  faces?: FaceScan
  packageCount?: number
  indexedObjects?: number
  elapsedMs?: number
  captionSkipped?: string
  thumbnail?: string
  backend?: string
  [key: string]: unknown
}

export interface InitialPayload {
  generatedAt?: number
  demo?: { link?: string | null; queue?: FeedEvent[] } | null
  status?: KeystoneStatus
  events?: FeedEvent[]
  activity?: FeedEvent[]
}
