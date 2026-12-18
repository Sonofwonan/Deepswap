export interface LocalBridgeOptions {
  restoreFace: boolean;
  parseOcclusion: boolean;
  colorMatch: boolean;
  enhance: boolean;
}

export const LOCAL_GPU_WORKER_SCRIPT = `"""
PersonaLab Pro GPU Worker (NVIDIA RTX CUDA / Apple Silicon CoreML)
Supports InSwapper 128 + HyperSwap 256 + GFPGAN v1.4 Restoration + BiSeNet Face Parsing + LAB Color Match
over ws://localhost:8765 (dual-stack IPv4/IPv6).

Install dependencies (Windows / CUDA):
  py -m pip install --no-cache-dir websockets opencv-python numpy insightface
  py -m pip uninstall -y onnxruntime
  py -m pip install --no-cache-dir --force-reinstall "onnxruntime-gpu[cuda,cudnn]==1.24.4" nvidia-cublas-cu12

Run standard (InSwapper 128):
  py persona_gpu_worker.py --model ./inswapper_128.onnx

Run full Ultra Studio Mode (auto-fetches free open GFPGAN 1.4 + BiSeNet Face Parser into ./models/):
  py persona_gpu_worker.py --model ./inswapper_128.onnx --restore --parse --color-match
"""
import argparse, asyncio, base64, glob, json, os, sysconfig, urllib.request
import cv2, insightface, numpy as np, onnxruntime as ort, websockets

GFPGAN_URL = "https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx"
FACEPARSER_URL = "https://huggingface.co/bluefoxcreation/Face_parsing_onnx/resolve/main/faceparser.onnx"

ARCFACE_DST_112 = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)

app_face = None
swapper = None
swapper_sess = None
is_hyperswap = False
providers = ["CPUExecutionProvider"]
gfpgan_sess = None
parser_sess = None

runtime_opts = {
    "restoreFace": False,
    "parseOcclusion": False,
    "colorMatch": True,
    "enhance": False,
}

def _register_windows_cuda_dlls():
    if os.name != "nt":
        return
    nvidia_root = os.path.join(sysconfig.get_path("purelib"), "nvidia")
    if os.path.isdir(nvidia_root):
        bin_dirs = glob.glob(os.path.join(nvidia_root, "*", "bin"))
        if bin_dirs:
            os.environ["PATH"] = os.pathsep.join(bin_dirs) + os.pathsep + os.environ.get("PATH", "")
            for d in bin_dirs:
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as err:
            print(f"Note: preload_dlls skipped ({err})")

def _ensure_model_file(filename: str, url: str) -> str:
    os.makedirs("models", exist_ok=True)
    path = os.path.join("models", filename)
    if not os.path.isfile(path) or os.path.getsize(path) < 1024 * 1024:
        print(f"Downloading {filename} from Hugging Face...")
        urllib.request.urlretrieve(url, path)
        print(f"Saved {path}")
    return path

def _get_gfpgan():
    global gfpgan_sess
    if gfpgan_sess is None:
        path = _ensure_model_file("gfpgan_1.4.onnx", GFPGAN_URL)
        gfpgan_sess = ort.InferenceSession(path, providers=providers)
    return gfpgan_sess

def _get_faceparser():
    global parser_sess
    if parser_sess is None:
        path = _ensure_model_file("faceparser.onnx", FACEPARSER_URL)
        parser_sess = ort.InferenceSession(path, providers=providers)
    return parser_sess

def _lab_color_match(swapped_crop: np.ndarray, orig_crop: np.ndarray, strength: float = 0.75) -> np.ndarray:
    s_lab = cv2.cvtColor(swapped_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    t_lab = cv2.cvtColor(orig_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = swapped_crop.shape[:2]
    y0, y1 = int(h * 0.2), int(h * 0.8)
    x0, x1 = int(w * 0.2), int(w * 0.8)
    s_roi, t_roi = s_lab[y0:y1, x0:x1], t_lab[y0:y1, x0:x1]
    for c in range(3):
        sm, ss = np.mean(s_roi[:, :, c]), np.std(s_roi[:, :, c]) + 1e-5
        tm, ts = np.mean(t_roi[:, :, c]), np.std(t_roi[:, :, c]) + 1e-5
        gain = np.clip(ts / ss, 0.72, 1.38)
        matched = (s_lab[:, :, c] - sm) * gain + tm
        s_lab[:, :, c] = s_lab[:, :, c] * (1.0 - strength) + matched * strength
    return cv2.cvtColor(np.clip(s_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

def _run_gfpgan_crop(bgr_crop: np.ndarray) -> np.ndarray:
    sess = _get_gfpgan()
    inp = cv2.resize(bgr_crop, (512, 512), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    tensor = np.expand_dims(np.transpose(rgb, (2, 0, 1)), 0)
    out = sess.run(None, {sess.get_inputs()[0].name: tensor})[0][0]
    out = (np.transpose(out, (1, 2, 0)) + 1.0) * 127.5
    out_bgr = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    return cv2.resize(out_bgr, (bgr_crop.shape[1], bgr_crop.shape[0]), interpolation=cv2.INTER_AREA)

def _bisenet_mask(orig_crop: np.ndarray) -> np.ndarray:
    sess = _get_faceparser()
    inp = cv2.resize(orig_crop, (512, 512), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb = (rgb - mean) / std
    tensor = np.expand_dims(np.transpose(rgb, (2, 0, 1)), 0)
    logits = sess.run(None, {sess.get_inputs()[0].name: tensor})[0][0]
    classes = np.argmax(logits, axis=0)
    # Keep skin(1), eyebrows(2,3), eyes(4,5), nose(10), mouth/lips(11,12,13); preserve hair/glasses/hands
    keep = np.isin(classes, [1, 2, 3, 4, 5, 10, 11, 12, 13]).astype(np.float32)
    keep = cv2.resize(keep, (orig_crop.shape[1], orig_crop.shape[0]), interpolation=cv2.INTER_LINEAR)
    keep = cv2.GaussianBlur(keep, (15, 15), 0)
    return np.clip(keep, 0.0, 1.0)

def _swap_and_polish(frame: np.ndarray, target, source_face) -> np.ndarray:
    if is_hyperswap:
        dst_256 = ARCFACE_DST_112 * (256.0 / 112.0)
        M, _ = cv2.estimateAffinePartial2D(target.kps.astype(np.float32), dst_256, method=cv2.LMEDS)
        orig_crop = cv2.warpAffine(frame, M, (256, 256), borderMode=cv2.BORDER_REPLICATE)
        rgb = cv2.cvtColor(orig_crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
        tgt_tensor = np.expand_dims(np.transpose(rgb, (2, 0, 1)), 0)
        emb = np.expand_dims(source_face.normed_embedding.astype(np.float32), 0)
        feeds = {}
        for inp in swapper_sess.get_inputs():
            if "source" in inp.name.lower() or "emb" in inp.name.lower():
                feeds[inp.name] = emb
            else:
                feeds[inp.name] = tgt_tensor
        out = swapper_sess.run(None, feeds)[0][0]
        swapped = (np.transpose(out, (1, 2, 0)) * 0.5 + 0.5) * 255.0
        swapped_crop = cv2.cvtColor(np.clip(swapped, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    else:
        swapped_full = swapper.get(frame, target, source_face, paste_back=True)
        if not (runtime_opts["restoreFace"] or runtime_opts["parseOcclusion"] or runtime_opts["colorMatch"]):
            return swapped_full
        dst_256 = ARCFACE_DST_112 * (256.0 / 112.0)
        M, _ = cv2.estimateAffinePartial2D(target.kps.astype(np.float32), dst_256, method=cv2.LMEDS)
        orig_crop = cv2.warpAffine(frame, M, (256, 256), borderMode=cv2.BORDER_REPLICATE)
        swapped_crop = cv2.warpAffine(swapped_full, M, (256, 256), borderMode=cv2.BORDER_REPLICATE)

    if runtime_opts["colorMatch"]:
        swapped_crop = _lab_color_match(swapped_crop, orig_crop, 0.72)

    if runtime_opts["restoreFace"]:
        try:
            swapped_crop = _run_gfpgan_crop(swapped_crop)
        except Exception as err:
            print(f"GFPGAN skipped: {err}")

    if runtime_opts["parseOcclusion"]:
        try:
            alpha = _bisenet_mask(orig_crop)[:, :, None]
        except Exception as err:
            print(f"BiSeNet skipped: {err}")
            alpha = np.ones((256, 256, 1), dtype=np.float32)
    else:
        mask = np.zeros((256, 256), dtype=np.float32)
        cv2.ellipse(mask, (128, 134), (96, 114), 0, 0, 360, 1.0, -1)
        alpha = cv2.GaussianBlur(mask, (25, 25), 0)[:, :, None]

    blended_crop = (swapped_crop.astype(np.float32) * alpha + orig_crop.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
    inv_M = cv2.invertAffineTransform(M)
    h, w = frame.shape[:2]
    warped_back = cv2.warpAffine(blended_crop, inv_M, (w, h))
    mask_full = cv2.warpAffine(alpha[:, :, 0], inv_M, (w, h))[:, :, None]
    out = (warped_back.astype(np.float32) * mask_full + frame.astype(np.float32) * (1.0 - mask_full)).astype(np.uint8)
    return out

async def handle_stream(websocket):
    print("PersonaLab Studio connected.")
    source_face = None
    async for message in websocket:
        data = json.loads(message)
        msg_type = data.get("type")
        if msg_type == "set_options":
            for k in ("restoreFace", "parseOcclusion", "colorMatch", "enhance"):
                if k in data:
                    runtime_opts[k] = bool(data[k])
            await websocket.send(json.dumps({"type": "options_ack", "options": runtime_opts}))
        elif msg_type == "set_source":
            raw = base64.b64decode(data["image"].split(",")[-1])
            arr = np.frombuffer(raw, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            faces = app_face.get(img)
            if faces:
                source_face = sorted(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)[0]
                await websocket.send(json.dumps({"type": "source_ready"}))
            else:
                await websocket.send(json.dumps({"type": "error", "message": "No face found in target portrait."}))
        elif msg_type == "frame":
            raw = base64.b64decode(data["image"].split(",")[-1])
            arr = np.frombuffer(raw, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            out = frame
            if source_face is not None and frame is not None:
                targets = app_face.get(frame)
                if targets:
                    target = sorted(targets, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)[0]
                    out = _swap_and_polish(frame, target, source_face)
                    if runtime_opts["enhance"]:
                        blurred = cv2.GaussianBlur(out, (0, 0), 1.3)
                        out = cv2.addWeighted(out, 1.16, blurred, -0.16, 0)
            _, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            b64 = "data:image/jpeg;base64," + base64.b64encode(enc).decode()
            await websocket.send(json.dumps({"type": "swapped_frame", "image": b64}))

async def main(port: int, model_path: str, restore: bool, parse: bool, color_match: bool, enhance: bool):
    global app_face, swapper, swapper_sess, is_hyperswap, providers
    runtime_opts["restoreFace"] = restore
    runtime_opts["parseOcclusion"] = parse
    runtime_opts["colorMatch"] = color_match
    runtime_opts["enhance"] = enhance
    _register_windows_cuda_dlls()
    available = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider") if p in available] or ["CPUExecutionProvider"]
    app_face = insightface.app.FaceAnalysis(name="buffalo_l", providers=providers)
    app_face.prepare(ctx_id=0, det_size=(640, 640))
    if "hyperswap" in os.path.basename(model_path).lower():
        is_hyperswap = True
        swapper_sess = ort.InferenceSession(model_path, providers=providers)
        print(f"HyperSwap 256 loaded on {swapper_sess.get_providers()}")
    else:
        swapper = insightface.model_zoo.get_model(model_path, providers=providers)
        print(f"Active ONNX providers: {swapper.session.get_providers() if hasattr(swapper, 'session') else providers}")
    if restore:
        _get_gfpgan()
    if parse:
        _get_faceparser()
    async with websockets.serve(handle_stream, None, port, max_size=8 * 1024 * 1024):
        print(f"PersonaLab Pro GPU Worker listening on ws://localhost:{port} (and ws://127.0.0.1:{port})")
        await asyncio.Future()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", type=str, default="inswapper_128.onnx")
    parser.add_argument("--restore", action="store_true", help="Enable GFPGAN 1.4 512px face restoration")
    parser.add_argument("--parse", action="store_true", help="Enable BiSeNet hair/glasses/hand occlusion parser")
    parser.add_argument("--no-color-match", action="store_true", help="Disable LAB skin color transfer")
    parser.add_argument("--enhance", action="store_true", help="Apply crisp unsharp skin detail polish")
    args = parser.parse_args()
    asyncio.run(main(args.port, args.model, args.restore, args.parse, not args.no_color_match, args.enhance))
`;

export class LocalBridgeClient {
  private ws: WebSocket | null = null;
  private latestSwappedImage: HTMLImageElement | null = null;
  private pending = false;
  private connectAttemptId = 0;
  private captureCanvas = document.createElement('canvas');
  private captureCtx = this.captureCanvas.getContext('2d')!;

  isConnected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }

  connect(
    url: string,
    onStatusChange: (connected: boolean, error?: string, connecting?: boolean) => void
  ): void {
    this.disconnect();
    const attemptId = ++this.connectAttemptId;
    const trimmed = url.trim() || 'ws://localhost:8765';

    const tryConnect = (targetUrl: string, allowIpv4Fallback: boolean) => {
      if (attemptId !== this.connectAttemptId) return;
      onStatusChange(false, undefined, true);
      let opened = false;
      let reportedError: string | undefined;

      try {
        const ws = new WebSocket(targetUrl);
        this.ws = ws;

        const timer = window.setTimeout(() => {
          if (!opened && attemptId === this.connectAttemptId && ws.readyState !== WebSocket.OPEN) {
            reportedError = `Timed out connecting to ${targetUrl}. Make sure persona_gpu_worker.py is running.`;
            try {
              ws.close();
            } catch {
              // ignore
            }
          }
        }, 4000);

        ws.onopen = () => {
          window.clearTimeout(timer);
          if (attemptId !== this.connectAttemptId) {
            ws.close();
            return;
          }
          opened = true;
          onStatusChange(true, undefined, false);
        };

        ws.onerror = () => {
          reportedError =
            'Unable to reach local GPU worker at ' +
            targetUrl +
            '. If running inside an embedded preview iframe, open the app directly in a browser tab or select HyperSwap 1C / InSwapper 128 FP16 (WebGPU ONNX) above.';
        };

        ws.onclose = (evt) => {
          window.clearTimeout(timer);
          if (attemptId !== this.connectAttemptId) return;
          this.ws = null;
          this.pending = false;

          if (!opened && allowIpv4Fallback && targetUrl.includes('localhost')) {
            const ipv4Url = targetUrl.replace('localhost', '127.0.0.1');
            tryConnect(ipv4Url, false);
            return;
          }

          const finalError =
            reportedError ??
            (!opened
              ? `Connection closed (code ${evt.code || 1006}). Ensure persona_gpu_worker.py is running, or use HyperSwap 1C / InSwapper 128 FP16 (WebGPU ONNX).`
              : undefined);
          onStatusChange(false, finalError, false);
        };

        ws.onmessage = (evt) => {
          try {
            const msg = JSON.parse(evt.data);
            if (msg.type === 'swapped_frame' && typeof msg.image === 'string') {
              const img = new Image();
              img.onload = () => {
                this.latestSwappedImage = img;
                this.pending = false;
              };
              img.src = msg.image;
            }
          } catch {
            this.pending = false;
          }
        };
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'WebSocket blocked by browser security policy.';
        onStatusChange(
          false,
          `${msg} Open the app directly in its own browser tab to allow ws://localhost, or select HyperSwap 1C / InSwapper 128 FP16 (WebGPU ONNX) above.`,
          false
        );
      }
    };

    tryConnect(trimmed, trimmed.includes('localhost'));
  }

  disconnect(): void {
    this.connectAttemptId++;
    if (this.ws) {
      try {
        this.ws.close();
      } catch {
        // ignore
      }
      this.ws = null;
    }
    this.pending = false;
  }

  sendSourcePersona(imageDataUrl: string): void {
    if (!this.isConnected()) return;
    this.ws!.send(JSON.stringify({ type: 'set_source', image: imageDataUrl }));
  }

  sendOptions(opts: LocalBridgeOptions): void {
    if (!this.isConnected()) return;
    this.ws!.send(JSON.stringify({ type: 'set_options', ...opts }));
  }

  pushFrameAndGetLatest(source: HTMLVideoElement | HTMLCanvasElement): HTMLImageElement | null {
    if (this.isConnected() && !this.pending) {
      this.captureCanvas.width = 640;
      this.captureCanvas.height = 360;
      this.captureCtx.drawImage(source, 0, 0, 640, 360);
      const dataUrl = this.captureCanvas.toDataURL('image/jpeg', 0.85);
      this.pending = true;
      this.ws!.send(JSON.stringify({ type: 'frame', image: dataUrl }));
    }
    return this.latestSwappedImage;
  }
}

export const localBridge = new LocalBridgeClient();
