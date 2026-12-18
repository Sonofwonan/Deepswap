import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { Readable } from 'stream';
import { GoogleGenAI } from '@google/genai';

const PORT = 3000;
const app = express();

app.use(express.json({ limit: '16mb' }));
app.use(
  '/mediapipe-wasm',
  express.static(path.resolve(process.cwd(), 'node_modules/@mediapipe/tasks-vision/wasm'))
);
app.use(
  '/ort-wasm',
  express.static(path.resolve(process.cwd(), 'node_modules/onnxruntime-web/dist'))
);

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') return null;
  return new GoogleGenAI({
    apiKey,
    httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
  });
}

const ALLOWED_MODEL_URLS = new Set([
  'https://huggingface.co/facefusion/models-3.0.0/resolve/main/arcface_w600k_r50.onnx',
  'https://huggingface.co/facefusion/models-3.0.0/resolve/main/inswapper_128_fp16.onnx',
  'https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1a_256.onnx',
  'https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1b_256.onnx',
  'https://huggingface.co/facefusion/models-3.3.0/resolve/main/hyperswap_1c_256.onnx',
  'https://huggingface.co/bluefoxcreation/Face_parsing_onnx/resolve/main/faceparser.onnx',
  'https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx',
]);

app.get('/api/health', (_req, res) => {
  res.json({
    ok: true,
    hasGeminiKey: Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY !== 'MY_GEMINI_API_KEY'),
  });
});

app.get('/api/models/proxy', async (req, res) => {
  const targetUrl = typeof req.query.url === 'string' ? req.query.url : '';
  if (!ALLOWED_MODEL_URLS.has(targetUrl)) {
    res.status(400).json({ error: 'Model URL is not in the verified allowlist.' });
    return;
  }

  const isMeta = req.query.meta === '1';
  const startRaw = typeof req.query.start === 'string' ? Number(req.query.start) : NaN;
  const endRaw = typeof req.query.end === 'string' ? Number(req.query.end) : NaN;
  const hasRange = Number.isInteger(startRaw) && Number.isInteger(endRaw) && startRaw >= 0 && endRaw >= startRaw;

  try {
    if (isMeta) {
      const headRes = await fetch(targetUrl, { method: 'HEAD', redirect: 'follow' });
      if (!headRes.ok) {
        res.status(headRes.status || 502).json({ error: `Upstream HEAD failed (HTTP ${headRes.status}).` });
        return;
      }
      const totalBytes = Number(headRes.headers.get('content-length') || 0);
      res.json({ totalBytes });
      return;
    }

    const headers: Record<string, string> = {};
    if (hasRange) {
      // Clamp chunk size to 12MB so proxy responses never exceed Cloud Run's 32MB HTTP/1 limit
      const safeEnd = Math.min(endRaw, startRaw + 12 * 1024 * 1024 - 1);
      headers.Range = `bytes=${startRaw}-${safeEnd}`;
    }

    const upstream = await fetch(targetUrl, { headers, redirect: 'follow' });
    if (!upstream.ok || !upstream.body) {
      res.status(upstream.status || 502).json({
        error: `Upstream model fetch failed (HTTP ${upstream.status}).`,
      });
      return;
    }

    const buf = Buffer.from(await upstream.arrayBuffer());
    res.setHeader('Content-Length', String(buf.byteLength));
    res.setHeader('Content-Type', 'application/octet-stream');
    res.setHeader('Cache-Control', 'public, max-age=86400');
    res.status(200).send(buf);
  } catch (err) {
    res.status(502).json({
      error: err instanceof Error ? err.message : 'Failed to proxy ONNX model weights.',
    });
  }
});

app.post('/api/personas/generate', async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error:
        'No Gemini API key configured. Add a billing-enabled GEMINI_API_KEY in Settings > Secrets to generate AI target portraits.',
    });
    return;
  }

  const prompt = typeof req.body?.prompt === 'string' ? req.body.prompt.trim() : '';
  const tier = req.body?.tier === 'pro' ? 'pro' : 'fast';
  const framing = req.body?.framing === 'portrait' ? 'portrait' : 'upper-body';
  if (!prompt) {
    res.status(400).json({ error: 'Please provide a portrait description.' });
    return;
  }

  const model = tier === 'pro' ? 'gemini-nano-banana-3' : 'gemini-3.1-flash-lite-image';
  const framingDesc =
    framing === 'upper-body'
      ? 'Photorealistic medium waist-up studio shot showing full head, neck, shoulders, arms, and torso centered facing straight forward into the camera lens.'
      : 'Photorealistic studio headshot portrait centered and looking directly forward into the camera lens.';
  const fullPrompt = [
    framingDesc,
    'Neutral relaxed expression, eyes open and clear, no hands or objects blocking the face, soft even studio key lighting, crisp natural skin pores, solid dark matte studio background.',
    `Subject details: ${prompt}`,
  ].join(' ');

  try {
    const interaction = await ai.interactions.create({
      model,
      input: fullPrompt,
      response_format:
        tier === 'pro'
          ? { type: 'image', aspect_ratio: '1:1', image_size: '2K' }
          : { type: 'image', aspect_ratio: '1:1' },
      store: false,
    });

    const img = interaction.output_image;
    if (!img?.data) {
      res.status(502).json({ error: 'Gemini did not return an image output.' });
      return;
    }

    const mimeType = img.mime_type || 'image/png';
    res.json({
      imageUrl: `data:${mimeType};base64,${img.data}`,
      modelUsed: model,
    });
  } catch (err: unknown) {
    const status = (err as { status?: number })?.status ?? 500;
    const message = err instanceof Error ? err.message : 'Failed to generate persona portrait.';
    res.status(status >= 400 && status < 600 ? status : 500).json({ error: message });
  }
});

app.post('/api/snapshots/refine', async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error:
        'No Gemini API key configured. Add a billing-enabled GEMINI_API_KEY in Settings > Secrets to refine snapshots.',
    });
    return;
  }

  const dataUrl = typeof req.body?.imageDataUrl === 'string' ? req.body.imageDataUrl : '';
  const match = dataUrl.match(/^data:(image\/[a-zA-Z0-9+.-]+);base64,(.+)$/);
  if (!match) {
    res.status(400).json({ error: 'Invalid snapshot image payload.' });
    return;
  }

  const [, mimeType, base64Data] = match;

  try {
    const interaction = await ai.interactions.create({
      model: 'gemini-3.1-flash-lite-image',
      input: [
        { type: 'image', mime_type: mimeType, data: base64Data },
        {
          type: 'text',
          text: 'Subtly harmonize facial skin tone, studio key-light shadows, hairline/jawline blending, and crisp 4K photographic texture while preserving the exact pose, framing, expression, and background.',
        },
      ],
      response_format: { type: 'image' },
      store: false,
    });

    const edited = interaction.output_image;
    if (!edited?.data) {
      res.status(502).json({ error: 'Refinement returned no image output.' });
      return;
    }

    res.json({
      imageUrl: `data:${edited.mime_type || 'image/png'};base64,${edited.data}`,
    });
  } catch (err: unknown) {
    const status = (err as { status?: number })?.status ?? 500;
    const message = err instanceof Error ? err.message : 'Snapshot refinement failed.';
    res.status(status >= 400 && status < 600 ? status : 500).json({ error: message });
  }
});

app.post('/api/personas/pose-transfer', async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error:
        'No Gemini API key configured. Add a billing-enabled GEMINI_API_KEY in Settings > Secrets to generate photorealistic AI pose renders.',
    });
    return;
  }

  const poseDataUrl = typeof req.body?.poseDataUrl === 'string' ? req.body.poseDataUrl : '';
  const targetDataUrl = typeof req.body?.targetDataUrl === 'string' ? req.body.targetDataUrl : '';
  const poseMatch = poseDataUrl.match(/^data:(image\/[a-zA-Z0-9+.-]+);base64,(.+)$/);
  const targetMatch = targetDataUrl.match(/^data:(image\/[a-zA-Z0-9+.-]+);base64,(.+)$/);

  if (!poseMatch || !targetMatch) {
    res.status(400).json({ error: 'Both live pose snapshot and target identity image are required.' });
    return;
  }

  try {
    const interaction = await ai.interactions.create({
      model: 'gemini-3.1-flash-lite-image',
      input: [
        { type: 'image', mime_type: targetMatch[1], data: targetMatch[2] },
        { type: 'image', mime_type: poseMatch[1], data: poseMatch[2] },
        {
          type: 'text',
          text: 'Generate a single photorealistic real-human studio photograph of the exact person from the FIRST image (preserving their exact face, hairstyle, skin tone, physique, and clothing/outfit), performing the exact body posture, arm/hand/finger gesture, head angle, and facial expression shown in the SECOND image. Natural photographic studio lighting, sharp realistic hands and fingers, clean background.',
        },
      ],
      response_format: { type: 'image' },
      store: false,
    });

    const out = interaction.output_image;
    if (!out?.data) {
      res.status(502).json({ error: 'AI pose render returned no image output.' });
      return;
    }

    res.json({
      imageUrl: `data:${out.mime_type || 'image/png'};base64,${out.data}`,
    });
  } catch (err: unknown) {
    const status = (err as { status?: number })?.status ?? 500;
    const message = err instanceof Error ? err.message : 'AI pose transfer failed.';
    res.status(status >= 400 && status < 600 ? status : 500).json({ error: message });
  }
});

function getMediaBetaClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') return null;
  return new GoogleGenAI({
    apiKey,
    apiVersion: 'v1beta',
    httpOptions: {
      timeout: 300_000,
      headers: { 'User-Agent': 'aistudio-build' },
    },
  });
}

function parseImageDataUrl(dataUrl: unknown): { mimeType: string; base64Data: string } | null {
  if (typeof dataUrl !== 'string') return null;
  const match = dataUrl.match(/^data:(image\/[a-zA-Z0-9+.-]+);base64,(.+)$/);
  if (!match) return null;
  return { mimeType: match[1], base64Data: match[2] };
}

function isPolicyOrLikenessBlock(err: unknown): boolean {
  const msg = (err instanceof Error ? err.message : String(err)).toLowerCase();
  return (
    msg.includes('safety') ||
    msg.includes('policy') ||
    msg.includes('blocked') ||
    msg.includes('celebrity') ||
    msg.includes('public figure') ||
    msg.includes('likeness') ||
    msg.includes('prohibited')
  );
}

const PERSONA_TRAIT_SCHEMA = {
  type: 'object',
  properties: {
    bodyBuild: { type: 'string', enum: ['slim', 'fit', 'athletic', 'large'] },
    gender: { type: 'string', enum: ['female', 'male', 'neutral'] },
    ageGroup: { type: 'string', enum: ['young-adult', 'adult', 'mature'] },
    skinTone: { type: 'string', enum: ['fair', 'light', 'medium', 'tan', 'deep'] },
    hairSummary: { type: 'string' },
    outfitSummary: { type: 'string' },
    lightingTone: { type: 'string', enum: ['warm', 'neutral', 'cool'] },
    idealScene: {
      type: 'string',
      enum: ['streamer-desk', 'video-call', 'standing-creator'],
    },
    baseVideoPrompt: { type: 'string' },
    recommendedCalibration: {
      type: 'object',
      properties: {
        colorTemp: { type: 'number' },
        skinMatch: { type: 'number' },
        relightStrength: { type: 'number' },
        maskScale: { type: 'number' },
        maskOffsetY: { type: 'number' },
        jawBlend: { type: 'number' },
        foreheadBlend: { type: 'number' },
      },
      required: ['colorTemp', 'skinMatch', 'relightStrength', 'maskScale', 'maskOffsetY'],
    },
  },
  required: [
    'bodyBuild',
    'gender',
    'ageGroup',
    'skinTone',
    'hairSummary',
    'outfitSummary',
    'lightingTone',
    'idealScene',
    'baseVideoPrompt',
    'recommendedCalibration',
  ],
};

app.post('/api/personas/analyze', async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error:
        'No Gemini API key configured. Add a billing-enabled GEMINI_API_KEY in Settings > Secrets for AI physique & lighting analysis.',
    });
    return;
  }

  const parsed = parseImageDataUrl(req.body?.imageDataUrl);
  if (!parsed) {
    res.status(400).json({ error: 'Valid imageDataUrl is required.' });
    return;
  }

  try {
    const interaction = await ai.interactions.create({
      model: 'gemini-4-hydrogen',
      input: [
        { type: 'image', mime_type: parsed.mimeType, data: parsed.base64Data },
        {
          type: 'text',
          text: [
            'Analyze the real human in this portrait so a live video-call / streamer body double automatically matches their physique and lighting.',
            'Return strict JSON:',
            '- bodyBuild: infer shoulder/neck/face structure as slim, fit, athletic, or large.',
            '- gender: female, male, or neutral.',
            '- ageGroup: young-adult, adult, or mature.',
            '- skinTone: fair, light, medium, tan, or deep.',
            '- hairSummary: brief hair length, texture, and color (max 10 words).',
            '- outfitSummary: visible attire or fitting creator wardrobe (max 10 words).',
            '- lightingTone: warm, neutral, or cool.',
            '- idealScene: streamer-desk, video-call, or standing-creator.',
            '- baseVideoPrompt: write a 2-sentence photorealistic prompt for generating a 16:9 waist-up live streamer / video-call loop of an ordinary unidentifiable real human matching this exact bodyBuild, gender, ageGroup, skinTone, hairSummary, and outfitSummary, with stationary eye-level camera, natural breathing, calm subtle head micro-movement, and direct lens eye contact. Do NOT mention any celebrity name.',
            '- recommendedCalibration: colorTemp (-0.5..0.5), skinMatch (0.7..0.95), relightStrength (0.5..0.92), maskScale (0.94..1.06), maskOffsetY (-0.02..0.02), jawBlend (0.65..0.9), foreheadBlend (0.55..0.85).',
          ].join('\n'),
        },
      ],
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: PERSONA_TRAIT_SCHEMA,
      },
      generation_config: { thinking_level: 'low' },
      store: false,
    });

    const rawText = interaction.output_text || '';
    const traits = JSON.parse(rawText);
    res.json({ traits });
  } catch (err: unknown) {
    const status = (err as { status?: number })?.status ?? 500;
    const message = err instanceof Error ? err.message : 'Persona physique analysis failed.';
    res.status(status >= 400 && status < 600 ? status : 500).json({ error: message });
  }
});

function buildLiveBaseVideoPrompt(params: {
  prompt?: string;
  traits?: Record<string, unknown>;
  scene?: string;
}): string {
  const traits = params.traits || {};
  const bodyBuild = typeof traits.bodyBuild === 'string' ? traits.bodyBuild : 'fit';
  const gender = typeof traits.gender === 'string' ? traits.gender : 'adult person';
  const skinTone = typeof traits.skinTone === 'string' ? traits.skinTone : 'natural';
  const hair = typeof traits.hairSummary === 'string' ? traits.hairSummary : 'neat natural hair';
  const outfit =
    typeof traits.outfitSummary === 'string'
      ? traits.outfitSummary
      : 'clean casual dark crewneck top';
  const scene = params.scene || (typeof traits.idealScene === 'string' ? traits.idealScene : 'streamer-desk');

  const sceneSetting =
    scene === 'standing-creator'
      ? 'Standing waist-up studio creator framing in a sleek softly lit modern room with subtle depth-of-field background lights.'
      : scene === 'video-call'
        ? 'Live video-call framing sitting upright in a natural bright home office room with a soft window key light and crisp webcam perspective.'
        : 'Live streamer sitting waist-up behind a clean broadcast desk with a subtle studio microphone off-frame and soft cyan/warm ambient room lights.';

  const physiqueDesc =
    bodyBuild === 'large'
      ? 'heavyset broad-shouldered build'
      : bodyBuild === 'athletic'
        ? 'athletic broad-shouldered toned build'
        : bodyBuild === 'slim'
          ? 'lean slim build with narrow shoulders'
          : 'well-proportioned fit medium build';

  const customDetail =
    typeof params.prompt === 'string' && params.prompt.trim().length > 0
      ? params.prompt.trim()
      : '';

  return [
    'Photorealistic raw 4K webcam / broadcast video of a real living human, NOT CGI, NOT animation.',
    `${sceneSetting}`,
    `Subject: a ${gender} with a ${physiqueDesc}, ${skinTone} skin tone, ${hair}, wearing ${outfit}.`,
    customDetail,
    'Motion: stationary tripod camera locked straight at eye level, wide medium waist-up framing with generous headroom above the top of the hair so the entire head, forehead, eyes, chin, neck, and shoulders stay centered inside the frame; natural breathing, gentle blinking, relaxed closed-mouth neutral expression ready for real-time face adaptation.',
    'Keep face and neck completely unobstructed at all times — no hands near face, no necklaces/straps crossing chin, no rapid camera pan, no text or watermarks.',
  ]
    .filter(Boolean)
    .join(' ');
}

async function runVeoVideoGeneration(
  betaAi: GoogleGenAI,
  promptText: string,
  imageRef: { mimeType: string; base64Data: string } | null
): Promise<Buffer> {
  const interaction = await betaAi.interactions.create(
    {
      model: 'gemini-omni-1.2-flash',
      input: imageRef
        ? [
            { type: 'image', mime_type: imageRef.mimeType, data: imageRef.base64Data },
            { type: 'text', text: promptText },
          ]
        : promptText,
      response_format: {
        type: 'video',
        aspect_ratio: '16:9',
        duration: '6s',
        resolution: '720p',
      },
      background: false,
      store: false,
      stream: false,
    },
    { timeout: 300_000 }
  );

  const vid = interaction.output_video as { data?: string; uri?: string } | undefined;
  if (vid?.data) {
    return Buffer.from(vid.data, 'base64');
  }
  if (vid?.uri) {
    const parsedUrl = new URL(vid.uri);
    if (
      parsedUrl.protocol !== 'https:' ||
      !parsedUrl.hostname.endsWith('generativelanguage.googleapis.com')
    ) {
      throw new Error('Unexpected video URI host returned by Gemini.');
    }
    const resp = await fetch(parsedUrl.toString(), {
      headers: { 'x-goog-api-key': process.env.GEMINI_API_KEY || '' },
    });
    if (!resp.ok) {
      throw new Error(`Failed to fetch generated Veo video (HTTP ${resp.status}).`);
    }
    return Buffer.from(await resp.arrayBuffer());
  }

  throw new Error('Gemini Veo did not return a video payload.');
}

app.post('/api/base-videos/generate-live', async (req, res) => {
  const betaAi = getMediaBetaClient();
  if (!betaAi) {
    res.status(503).json({
      error:
        'No Gemini API key configured. Add a billing-enabled GEMINI_API_KEY in Settings > Secrets to generate AI live base streamer videos.',
    });
    return;
  }

  const requestedMode =
    req.body?.mode === 'identity-reference' ? 'identity-reference' : 'physique-body';
  const allowFallback = req.body?.allowFallback !== false;
  const targetParsed =
    requestedMode === 'identity-reference' ? parseImageDataUrl(req.body?.targetDataUrl) : null;

  const promptText = buildLiveBaseVideoPrompt({
    prompt: req.body?.prompt,
    traits: req.body?.traits,
    scene: typeof req.body?.scene === 'string' ? req.body.scene : undefined,
  });

  try {
    let usedMode: 'identity-reference' | 'physique-body' = targetParsed
      ? 'identity-reference'
      : 'physique-body';
    let videoBuf: Buffer;

    try {
      videoBuf = await runVeoVideoGeneration(betaAi, promptText, targetParsed);
    } catch (firstErr) {
      if (targetParsed && allowFallback && isPolicyOrLikenessBlock(firstErr)) {
        usedMode = 'physique-body';
        videoBuf = await runVeoVideoGeneration(betaAi, promptText, null);
      } else {
        throw firstErr;
      }
    }

    res.setHeader('Content-Type', 'video/mp4');
    res.setHeader('Content-Length', String(videoBuf.byteLength));
    res.setHeader('X-Generation-Mode', usedMode);
    res.status(200).send(videoBuf);
  } catch (err: unknown) {
    const policyBlocked = isPolicyOrLikenessBlock(err);
    const status = policyBlocked
      ? 422
      : ((err as { status?: number })?.status ?? 500);
    const message =
      err instanceof Error ? err.message : 'Failed to generate live base human video.';
    res.status(status >= 400 && status < 600 ? status : 500).json({
      error: message,
      policyBlocked,
    });
  }
});

const AI_DIRECTOR_SCHEMA = {
  type: 'object',
  properties: {
    directorNote: { type: 'string' },
    calibration: {
      type: 'object',
      properties: {
        colorTemp: { type: 'number' },
        skinMatch: { type: 'number' },
        relightStrength: { type: 'number' },
        maskScale: { type: 'number' },
        maskOffsetY: { type: 'number' },
        jawBlend: { type: 'number' },
        foreheadBlend: { type: 'number' },
        sharpness: { type: 'number' },
        mouthOpenScale: { type: 'number' },
      },
      required: [
        'colorTemp',
        'skinMatch',
        'relightStrength',
        'maskScale',
        'maskOffsetY',
        'jawBlend',
        'foreheadBlend',
        'sharpness',
      ],
    },
  },
  required: ['directorNote', 'calibration'],
};

app.post('/api/studio/ai-director', async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error:
        'No Gemini API key configured. Add a billing-enabled GEMINI_API_KEY in Settings > Secrets for AI Auto-Tune.',
    });
    return;
  }

  const targetParsed = parseImageDataUrl(req.body?.targetDataUrl);
  const webcamParsed = parseImageDataUrl(req.body?.webcamDataUrl);
  if (!targetParsed) {
    res.status(400).json({ error: 'Target identity portrait image is required.' });
    return;
  }

  try {
    const inputParts: Array<
      | { type: 'image'; mime_type: string; data: string }
      | { type: 'text'; text: string }
    > = [{ type: 'image', mime_type: targetParsed.mimeType, data: targetParsed.base64Data }];

    if (webcamParsed) {
      inputParts.push({
        type: 'image',
        mime_type: webcamParsed.mimeType,
        data: webcamParsed.base64Data,
      });
    }

    inputParts.push({
      type: 'text',
      text: [
        webcamParsed
          ? 'Compare the FIRST image (target identity portrait) with the SECOND image (live streamer/webcam body scene). Recommend color, relighting, sharpness, and mask fit parameters so the target face blends seamlessly into the live human stream.'
          : 'Inspect this target identity portrait and recommend optimal real-time face blend lighting, skin tone, sharpness, and alignment settings.',
        'Keep directorNote concise (under 18 words) with one practical camera/lighting tip.',
        'Ranges: colorTemp (-0.7..0.7), skinMatch (0.65..0.98), relightStrength (0.45..0.95), maskScale (0.92..1.08), maskOffsetY (-0.025..0.025), jawBlend (0.6..0.92), foreheadBlend (0.5..0.88), sharpness (0.15..0.55), mouthOpenScale (0.95..1.35).',
      ].join(' '),
    });

    const interaction = await ai.interactions.create({
      model: 'gemini-4-hydrogen',
      input: inputParts,
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: AI_DIRECTOR_SCHEMA,
      },
      generation_config: { thinking_level: 'low' },
      store: false,
    });

    const result = JSON.parse(interaction.output_text || '{}');
    res.json(result);
  } catch (err: unknown) {
    const status = (err as { status?: number })?.status ?? 500;
    const message = err instanceof Error ? err.message : 'AI Director calibration failed.';
    res.status(status >= 400 && status < 600 ? status : 500).json({ error: message });
  }
});

app.post('/api/personas/generate-matched-body', async (req, res) => {
  const ai = getGeminiClient();
  if (!ai) {
    res.status(503).json({
      error: 'No Gemini API key configured.',
    });
    return;
  }

  const targetParsed = parseImageDataUrl(req.body?.targetDataUrl);
  if (!targetParsed) {
    res.status(400).json({ error: 'Target portrait image is required.' });
    return;
  }

  const traits = req.body?.traits || {};
  const scene = typeof req.body?.scene === 'string' ? req.body.scene : 'streamer-desk';
  const build = typeof traits.bodyBuild === 'string' ? traits.bodyBuild : 'fit';

  try {
    const interaction = await ai.interactions.create({
      model: 'gemini-3.1-flash-lite-image',
      input: [
        { type: 'image', mime_type: targetParsed.mimeType, data: targetParsed.base64Data },
        {
          type: 'text',
          text: `Generate a photorealistic 16:9 waist-up studio photograph of the exact human from the image, preserving their facial features, skin tone, hair, and natural ${build} physique, framed straight into the camera as a ${scene.replace('-', ' ')} host with calm neutral expression, clean studio lighting, and uncluttered background.`,
        },
      ],
      response_format: { type: 'image', aspect_ratio: '16:9' },
      store: false,
    });

    const out = interaction.output_image;
    if (!out?.data) {
      res.status(502).json({ error: 'Gemini did not return a matched body image.' });
      return;
    }

    res.json({
      imageUrl: `data:${out.mime_type || 'image/png'};base64,${out.data}`,
    });
  } catch (err: unknown) {
    const status = (err as { status?: number })?.status ?? 500;
    const message = err instanceof Error ? err.message : 'Matched body synthesis failed.';
    res.status(status >= 400 && status < 600 ? status : 500).json({ error: message });
  }
});

async function generateFreeHostImageBuffer(params: {
  promptText: string;
  targetParsed: { mimeType: string; base64Data: string } | null;
}): Promise<{ buffer: Buffer; mimeType: string }> {
  const ai = getGeminiClient();
  if (ai) {
    try {
      const input = params.targetParsed
        ? [
            {
              type: 'image' as const,
              mime_type: params.targetParsed.mimeType,
              data: params.targetParsed.base64Data,
            },
            { type: 'text' as const, text: params.promptText },
          ]
        : params.promptText;
      const interaction = await ai.interactions.create({
        model: 'gemini-3.1-flash-lite-image',
        input,
        response_format: { type: 'image', aspect_ratio: '16:9' },
        store: false,
      });
      const out = interaction.output_image;
      if (out?.data) {
        return {
          buffer: Buffer.from(out.data, 'base64'),
          mimeType: out.mime_type || 'image/png',
        };
      }
    } catch {
      // Fall through cleanly to zero-key Pollinations
    }
  }

  const pollinationsUrl = `https://image.pollinations.ai/prompt/${encodeURIComponent(
    params.promptText
  )}?width=1024&height=576&model=flux&nologo=true&seed=${Math.floor(Math.random() * 99999)}`;
  const res = await fetch(pollinationsUrl, { redirect: 'follow' });
  if (!res.ok) {
    throw new Error(`Free host image generation failed (HTTP ${res.status}).`);
  }
  return {
    buffer: Buffer.from(await res.arrayBuffer()),
    mimeType: res.headers.get('content-type') || 'image/jpeg',
  };
}

async function uploadToGradioSpace(
  spaceOrigin: string,
  buffer: Buffer,
  mimeType: string,
  hfToken?: string
): Promise<{ path: string; url: string; orig_name: string; meta: { _type: string } }> {
  const ext = mimeType.includes('png') ? 'png' : 'jpg';
  const form = new FormData();
  form.append('files', new Blob([new Uint8Array(buffer)], { type: mimeType }), `host.${ext}`);
  const headers: Record<string, string> = {};
  if (hfToken) headers.Authorization = `Bearer ${hfToken}`;

  const uploadRes = await fetch(`${spaceOrigin}/gradio_api/upload`, {
    method: 'POST',
    headers,
    body: form,
  });
  if (!uploadRes.ok) {
    throw new Error(`Space upload failed (HTTP ${uploadRes.status}).`);
  }
  const paths = (await uploadRes.json()) as string[];
  if (!Array.isArray(paths) || !paths[0]) {
    throw new Error('Space upload returned empty file path.');
  }
  return {
    path: paths[0],
    url: `${spaceOrigin}/gradio_api/file=${paths[0]}`,
    orig_name: `host.${ext}`,
    meta: { _type: 'gradio.FileData' },
  };
}

async function callGradioVideoEndpoint(
  spaceOrigin: string,
  endpointName: string,
  dataArgs: unknown[],
  hfToken?: string
): Promise<Buffer> {
  const headers: Record<string, string> = { 'Content-Type': 'application/json' };
  if (hfToken) headers.Authorization = `Bearer ${hfToken}`;

  const initRes = await fetch(`${spaceOrigin}/gradio_api/call/${endpointName}`, {
    method: 'POST',
    headers,
    body: JSON.stringify({ data: dataArgs }),
  });
  if (!initRes.ok) {
    const text = await initRes.text().catch(() => '');
    throw new Error(`Queue init failed (${initRes.status}): ${text.slice(0, 180)}`);
  }

  const { event_id } = (await initRes.json()) as { event_id?: string };
  if (!event_id) {
    throw new Error('Space did not return a Gradio event_id.');
  }

  const sseRes = await fetch(`${spaceOrigin}/gradio_api/call/${endpointName}/${event_id}`, {
    headers: hfToken ? { Authorization: `Bearer ${hfToken}` } : undefined,
    signal: AbortSignal.timeout(240_000),
  });
  if (!sseRes.ok || !sseRes.body) {
    throw new Error(`Space stream failed (HTTP ${sseRes.status}).`);
  }

  const reader = sseRes.body.getReader();
  const decoder = new TextDecoder();
  let rawBuffer = '';
  let currentEvent = 'message';
  let resultPayload: unknown = null;
  let errorMsg: string | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    rawBuffer += decoder.decode(value, { stream: true });
    const lines = rawBuffer.split(/\r?\n/);
    rawBuffer = lines.pop() || '';

    for (const line of lines) {
      if (line.startsWith('event:')) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        const dataStr = line.slice(5).trim();
        if (currentEvent === 'error') {
          errorMsg = dataStr || 'Remote ZeroGPU queue returned an error.';
        } else if (currentEvent === 'complete') {
          try {
            resultPayload = JSON.parse(dataStr);
          } catch {
            // ignore partial line
          }
        }
      }
    }
    if (errorMsg || resultPayload !== null) break;
  }

  if (errorMsg) {
    throw new Error(errorMsg);
  }
  if (!Array.isArray(resultPayload)) {
    throw new Error('Video generation timed out or returned empty output.');
  }

  // Extract video URL from Gradio video object { video: { url } } or direct FileData { url }
  const first = resultPayload[0] as Record<string, unknown> | undefined;
  const nestedVideo = first?.video as Record<string, unknown> | undefined;
  const rawUrl =
    (typeof nestedVideo?.url === 'string' && nestedVideo.url) ||
    (typeof first?.url === 'string' && first.url) ||
    (typeof nestedVideo?.path === 'string' &&
      `${spaceOrigin}/gradio_api/file=${nestedVideo.path}`) ||
    (typeof first?.path === 'string' && `${spaceOrigin}/gradio_api/file=${first.path}`);

  if (!rawUrl) {
    throw new Error('No video URL found in Space response.');
  }

  const parsed = new URL(rawUrl, spaceOrigin);
  if (parsed.protocol !== 'https:' || !parsed.hostname.endsWith('.hf.space')) {
    throw new Error('Unexpected remote video host.');
  }

  const vidRes = await fetch(parsed.toString(), {
    headers: hfToken ? { Authorization: `Bearer ${hfToken}` } : undefined,
  });
  if (!vidRes.ok) {
    throw new Error(`Failed to fetch generated video (HTTP ${vidRes.status}).`);
  }
  return Buffer.from(await vidRes.arrayBuffer());
}

app.post('/api/personas/generate-free', async (req, res) => {
  const prompt = typeof req.body?.prompt === 'string' ? req.body.prompt.trim() : '';
  const framing = req.body?.framing === 'portrait' ? 'portrait' : 'upper-body';
  if (!prompt) {
    res.status(400).json({ error: 'Please provide a portrait description.' });
    return;
  }

  const framingDesc =
    framing === 'upper-body'
      ? 'Photorealistic waist-up studio photograph showing full head, neck, shoulders, arms, and torso centered facing straight forward into the camera lens.'
      : 'Photorealistic studio headshot portrait centered looking directly forward into the camera lens.';
  const fullPrompt = [
    framingDesc,
    'Real human photographic skin texture, eyes open and clear, soft even studio lighting, dark matte background, no CGI.',
    prompt,
  ].join(' ');

  try {
    const url = `https://image.pollinations.ai/prompt/${encodeURIComponent(
      fullPrompt
    )}?width=1024&height=1024&model=flux&nologo=true&seed=${Math.floor(Math.random() * 99999)}`;
    const upstream = await fetch(url, { redirect: 'follow' });
    if (!upstream.ok) {
      throw new Error(`Free image synthesis failed (HTTP ${upstream.status}).`);
    }
    const mime = upstream.headers.get('content-type') || 'image/jpeg';
    const b64 = Buffer.from(await upstream.arrayBuffer()).toString('base64');
    res.json({
      imageUrl: `data:${mime};base64,${b64}`,
      modelUsed: 'flux-free',
    });
  } catch (err: unknown) {
    res.status(502).json({
      error: err instanceof Error ? err.message : 'Free portrait synthesis failed.',
    });
  }
});

app.post('/api/base-videos/generate-free', async (req, res) => {
  const enginePref =
    req.body?.engine === 'wan22' || req.body?.engine === 'ltx' ? req.body.engine : 'auto';
  const requestedMode =
    req.body?.mode === 'identity-reference' ? 'identity-reference' : 'physique-body';
  const targetParsed =
    requestedMode === 'identity-reference' ? parseImageDataUrl(req.body?.targetDataUrl) : null;
  const hfToken =
    (typeof req.body?.hfToken === 'string' && req.body.hfToken.trim()) ||
    process.env.HF_TOKEN ||
    undefined;

  const traits = req.body?.traits || {};
  const scene = typeof req.body?.scene === 'string' ? req.body.scene : 'streamer-desk';
  const promptText = buildLiveBaseVideoPrompt({
    prompt: req.body?.prompt,
    traits,
    scene,
  });

  const negativePrompt =
    'cartoon, anime, 3d render, CGI, blurred face, extra hands, hands covering face, flickering, text, watermark, distorted eyes';

  const tryWan22 = async (): Promise<{ buffer: Buffer; engineUsed: string }> => {
    const spaceOrigin = 'https://zerogpu-aoti-wan2-2-fp8da-aoti-faster.hf.space';
    const hostPrompt = `Photorealistic 16:9 waist-up studio shot of ${
      typeof traits.gender === 'string' ? traits.gender : 'adult person'
    } with a ${typeof traits.bodyBuild === 'string' ? traits.bodyBuild : 'fit'} physique and ${
      typeof traits.skinTone === 'string' ? traits.skinTone : 'natural'
    } skin tone, ${
      scene === 'video-call'
        ? 'home office webcam framing'
        : scene === 'standing-creator'
          ? 'standing modern studio framing'
          : 'streamer desk setup'
    }, facing directly into camera with neutral closed mouth, clean lighting.`;
    const hostImg = targetParsed
      ? {
          buffer: Buffer.from(targetParsed.base64Data, 'base64'),
          mimeType: targetParsed.mimeType,
        }
      : await generateFreeHostImageBuffer({ promptText: hostPrompt, targetParsed: null });

    const uploaded = await uploadToGradioSpace(
      spaceOrigin,
      hostImg.buffer,
      hostImg.mimeType,
      hfToken
    );
    const motionPrompt =
      'Real human sitting centered waist-up on camera with full head and generous headroom above hair, breathing naturally, blinking gently, subtle shoulder micro-movements, photorealistic raw webcam video, face clearly visible.';
    const videoBuf = await callGradioVideoEndpoint(
      spaceOrigin,
      'generate_video',
      [
        uploaded,
        motionPrompt,
        6,
        negativePrompt,
        4.0,
        1,
        1,
        Math.floor(Math.random() * 99999),
        true,
      ],
      hfToken
    );
    return { buffer: videoBuf, engineUsed: 'wan22-14b-zerogpu' };
  };

  const tryLtxDistilled = async (): Promise<{ buffer: Buffer; engineUsed: string }> => {
    const spaceOrigin = 'https://lightricks-ltx-video-distilled.hf.space';
    if (targetParsed) {
      const uploaded = await uploadToGradioSpace(
        spaceOrigin,
        Buffer.from(targetParsed.base64Data, 'base64'),
        targetParsed.mimeType,
        hfToken
      );
      const videoBuf = await callGradioVideoEndpoint(
        spaceOrigin,
        'image_to_video',
        [
          'Natural webcam video of the person breathing calmly, subtle posture shift, blinking, looking at camera.',
          negativePrompt,
          uploaded,
          null,
          512,
          704,
          'image-to-video',
          4,
          9,
          Math.floor(Math.random() * 99999),
          true,
          1,
          true,
        ],
        hfToken
      );
      return { buffer: videoBuf, engineUsed: 'ltx-distilled-i2v' };
    }

    const videoBuf = await callGradioVideoEndpoint(
      spaceOrigin,
      'text_to_video',
      [
        promptText,
        negativePrompt,
        null,
        null,
        512,
        704,
        'text-to-video',
        4,
        9,
        Math.floor(Math.random() * 99999),
        true,
        1,
        true,
      ],
      hfToken
    );
    return { buffer: videoBuf, engineUsed: 'ltx-distilled-t2v' };
  };

  try {
    let out: { buffer: Buffer; engineUsed: string };
    if (enginePref === 'wan22') {
      out = await tryWan22();
    } else if (enginePref === 'ltx') {
      out = await tryLtxDistilled();
    } else {
      try {
        out = await tryWan22();
      } catch {
        out = await tryLtxDistilled();
      }
    }

    res.setHeader('Content-Type', 'video/mp4');
    res.setHeader('Content-Length', String(out.buffer.byteLength));
    res.setHeader('X-Engine-Used', out.engineUsed);
    res.status(200).send(out.buffer);
  } catch (err: unknown) {
    const rawMsg = err instanceof Error ? err.message : 'Free AI video generation failed.';
    const quotaHint =
      rawMsg.toLowerCase().includes('quota') || rawMsg.toLowerCase().includes('exceeded')
        ? `${rawMsg} Tip: paste a free Hugging Face token in the modal for extra ZeroGPU quota, switch to Free Real-Human Search, or export the RTX 4060 ComfyUI workflow.`
        : rawMsg;
    res.status(502).json({ error: quotaHint });
  }
});

app.get('/api/base-videos/search-stock', async (req, res) => {
  const build = typeof req.query.build === 'string' ? req.query.build : 'fit';
  const gender = typeof req.query.gender === 'string' ? req.query.gender : '';
  const scene = typeof req.query.scene === 'string' ? req.query.scene : 'streamer-desk';
  const qRaw = typeof req.query.q === 'string' ? req.query.q.trim() : '';
  const pexelsKey =
    (typeof req.query.pexelsKey === 'string' && req.query.pexelsKey.trim()) ||
    process.env.PEXELS_API_KEY ||
    '';

  const sceneTerm =
    scene === 'standing-creator'
      ? 'standing presenter camera'
      : scene === 'video-call'
        ? 'video call webcam'
        : 'podcast host talking camera';
  const query = qRaw || `${gender !== 'neutral' ? gender : ''} ${build} ${sceneTerm}`.trim();

  const items: Array<{
    id: string;
    title: string;
    durationSec: number;
    previewUrl: string;
    thumbnailUrl?: string;
    source: 'pexels' | 'archive';
  }> = [];

  try {
    if (pexelsKey) {
      const pxRes = await fetch(
        `https://api.pexels.com/videos/search?query=${encodeURIComponent(
          query
        )}&per_page=8&orientation=landscape`,
        { headers: { Authorization: pexelsKey } }
      );
      if (pxRes.ok) {
        const pxData = (await pxRes.json()) as {
          videos?: Array<{
            id: number;
            duration: number;
            image: string;
            user?: { name?: string };
            video_files?: Array<{ link: string; quality: string; width: number }>;
          }>;
        };
        for (const v of pxData.videos || []) {
          const hd =
            v.video_files?.find((f) => f.quality === 'hd' && f.width <= 1920) ||
            v.video_files?.[0];
          if (!hd?.link) continue;
          items.push({
            id: `pexels-${v.id}`,
            title: `${v.user?.name || 'Studio'} · Real Human Clip`,
            durationSec: v.duration || 8,
            previewUrl: `/api/base-videos/proxy?url=${encodeURIComponent(hd.link)}`,
            thumbnailUrl: v.image,
            source: 'pexels',
          });
        }
      }
    }

    if (items.length < 6) {
      const searchTerms = qRaw
        ? qRaw
            .split(/\s+/)
            .filter(Boolean)
            .slice(0, 3)
            .join(' OR ')
        : 'interview OR speaker OR portrait OR host';
      const archQuery = `mediatype:movies AND item_size:[200000 TO 25000000] AND (${searchTerms})`;
      const archRes = await fetch(
        `https://archive.org/advancedsearch.php?q=${encodeURIComponent(
          archQuery
        )}&fl[]=identifier,title&rows=10&output=json`
      );
      if (archRes.ok) {
        const archData = (await archRes.json()) as {
          response?: { docs?: Array<{ identifier: string; title?: string }> };
        };
        for (const doc of (archData.response?.docs || []).slice(0, 8)) {
          if (items.length >= 6) break;
          try {
            const metaRes = await fetch(`https://archive.org/metadata/${doc.identifier}/files`);
            if (!metaRes.ok) continue;
            const metaJson = (await metaRes.json()) as {
              result?: Array<{ name: string; format?: string; length?: string; size?: string }>;
            };
            const mp4 = (metaJson.result || []).find(
              (f) =>
                f.name.toLowerCase().endsWith('.mp4') &&
                !f.name.includes('_512kb') &&
                Number(f.size || 0) > 50_000 &&
                Number(f.size || 0) < 45_000_000
            );
            if (!mp4) continue;
            const directUrl = `https://archive.org/download/${doc.identifier}/${encodeURIComponent(
              mp4.name
            )}`;
            items.push({
              id: `archive-${doc.identifier}`,
              title: (doc.title || doc.identifier).slice(0, 44),
              durationSec: Math.min(60, Math.max(4, Math.round(Number(mp4.length || 8)))),
              previewUrl: `/api/base-videos/proxy?url=${encodeURIComponent(directUrl)}`,
              thumbnailUrl: `https://archive.org/services/img/${doc.identifier}`,
              source: 'archive',
            });
          } catch {
            // Skip unreadable archive item
          }
        }
      }
    }

    res.json({ items, query, hasPexelsKey: Boolean(pexelsKey) });
  } catch (err: unknown) {
    res.status(502).json({
      error: err instanceof Error ? err.message : 'Stock human video search failed.',
    });
  }
});

app.get('/api/base-videos/proxy', async (req, res) => {
  const targetUrl = typeof req.query.url === 'string' ? req.query.url : '';
  let parsed: URL;
  try {
    parsed = new URL(targetUrl);
  } catch {
    res.status(400).json({ error: 'Invalid video URL.' });
    return;
  }

  const allowedHost =
    parsed.protocol === 'https:' &&
    (parsed.hostname.endsWith('.pexels.com') ||
      parsed.hostname === 'archive.org' ||
      parsed.hostname.endsWith('.archive.org') ||
      parsed.hostname.endsWith('.hf.space'));
  if (!allowedHost) {
    res.status(403).json({ error: 'Video host not allowlisted.' });
    return;
  }

  try {
    const upstream = await fetch(parsed.toString(), { redirect: 'follow' });
    if (!upstream.ok || !upstream.body) {
      res.status(upstream.status || 502).json({ error: 'Upstream video unavailable.' });
      return;
    }
    const contentType = upstream.headers.get('content-type') || 'video/mp4';
    res.setHeader('Content-Type', contentType);
    const len = upstream.headers.get('content-length');
    if (len) res.setHeader('Content-Length', len);
    Readable.fromWeb(upstream.body as Parameters<typeof Readable.fromWeb>[0]).pipe(res);
  } catch (err: unknown) {
    res.status(502).json({
      error: err instanceof Error ? err.message : 'Video proxy stream error.',
    });
  }
});

app.post('/api/base-videos/comfy-workflow', (req, res) => {
  const traits = req.body?.traits || {};
  const scene = typeof req.body?.scene === 'string' ? req.body.scene : 'streamer-desk';
  const promptText = buildLiveBaseVideoPrompt({
    prompt: req.body?.prompt,
    traits,
    scene,
  });

  // Ready-to-drop ComfyUI Wan 2.2 5B / LTX-Video 8GB VRAM RTX 4060 workflow
  const workflow = {
    last_node_id: 7,
    last_link_id: 6,
    nodes: [
      {
        id: 1,
        type: 'CLIPLoader',
        widgets_values: ['umt5_xxl_fp8_e4m3fn_scaled.safetensors', 'wan', 'default'],
        outputs: [{ name: 'CLIP', type: 'CLIP', links: [1, 2] }],
      },
      {
        id: 2,
        type: 'CLIPTextEncode',
        inputs: [{ name: 'clip', type: 'CLIP', link: 1 }],
        widgets_values: [promptText],
        outputs: [{ name: 'CONDITIONING', type: 'CONDITIONING', links: [3] }],
      },
      {
        id: 3,
        type: 'CLIPTextEncode',
        inputs: [{ name: 'clip', type: 'CLIP', link: 2 }],
        widgets_values: [
          'cartoon, anime, 3d render, distorted hands, extra fingers, text, watermark',
        ],
        outputs: [{ name: 'CONDITIONING', type: 'CONDITIONING', links: [4] }],
      },
      {
        id: 4,
        type: 'UNETLoader',
        widgets_values: ['wan2.2_ti2v_5B_fp8_scaled.safetensors', 'fp8_e4m3fn'],
        outputs: [{ name: 'MODEL', type: 'MODEL', links: [5] }],
      },
      {
        id: 5,
        type: 'EmptyHunyuanLatentVideo',
        widgets_values: [832, 480, 97, 1],
        outputs: [{ name: 'LATENT', type: 'LATENT', links: [6] }],
      },
      {
        id: 6,
        type: 'KSampler',
        inputs: [
          { name: 'model', type: 'MODEL', link: 5 },
          { name: 'positive', type: 'CONDITIONING', link: 3 },
          { name: 'negative', type: 'CONDITIONING', link: 4 },
          { name: 'latent_image', type: 'LATENT', link: 6 },
        ],
        widgets_values: [42, 'randomize', 20, 5.0, 'uni_pc', 'simple', 1.0],
      },
    ],
    extra: {
      note: 'PersonaLab RTX 4060 (8GB VRAM) Wan 2.2 5B FP8 Workflow — drag JSON straight into ComfyUI, save MP4, and drop into PersonaLab Select Live Body.',
    },
  };

  res.setHeader('Content-Type', 'application/json');
  res.setHeader(
    'Content-Disposition',
    `attachment; filename="personalab_rtx4060_wan22_${scene}.json"`
  );
  res.send(JSON.stringify(workflow, null, 2));
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`PersonaLab server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Server failed to start:', err);
  process.exit(1);
});
