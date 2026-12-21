package com.qpixelai.app;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RadialGradient;
import android.graphics.RectF;
import android.graphics.Shader;
import android.view.View;

import java.util.Random;

/**
 * Cute, minimalist OLED AI companion face inspired by modern robot-eye interfaces.
 *
 * States:
 *   - IDLE      : Two glowing rounded eyes that softly breathe, drift gaze, and blink naturally.
 *   - LISTENING : Wide attentive cyan eyes that subtly pulse with live microphone volume.
 *   - THINKING  : Smoothly morphs the eyes into a flowing multi-harmonic thinking wave.
 *   - SPEAKING  : Happy curved smiling eyes with a gentle pulsing sound wave underneath.
 *   - LOADING   : Sleepy gently pulsing eyes with a soft loading wave below.
 */
public class QaiFaceView extends View {
    public static final int STATE_IDLE      = 0;
    public static final int STATE_LISTENING = 1;
    public static final int STATE_THINKING  = 2;
    public static final int STATE_SPEAKING  = 3;
    public static final int STATE_LOADING   = 4;

    private final Paint eyePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint glowPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint wavePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint smilePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Path wavePath = new Path();
    private final RectF eyeRect = new RectF();
    private final Random rng = new Random();

    private int state = STATE_IDLE;
    private float phase = 0f;
    private float waveMorph = 0f;      /* 0 = cute eyes, 1 = flowing thinking wave */
    private float rmsLevel = 0f;
    private float smoothRms = 0f;

    /* Natural blinking & gaze drift */
    private float blinkAmount = 0f;    /* 0 = open, 1 = closed */
    private float blinkTimer = 2.6f;
    private boolean blinking = false;
    private boolean blinkClosing = true;

    private float gazeX = 0f, gazeY = 0f;
    private float targetGazeX = 0f, targetGazeY = 0f;
    private float gazeTimer = 2.2f;

    public QaiFaceView(Context context) {
        super(context);
        eyePaint.setStyle(Paint.Style.FILL);
        wavePaint.setStyle(Paint.Style.STROKE);
        wavePaint.setStrokeCap(Paint.Cap.ROUND);
        wavePaint.setStrokeJoin(Paint.Join.ROUND);
        smilePaint.setStyle(Paint.Style.STROKE);
        smilePaint.setStrokeCap(Paint.Cap.ROUND);
    }

    public void setState(int newState) {
        this.state = newState;
        invalidate();
    }

    public int getState() {
        return state;
    }

    public void setRmsLevel(float rmsDb) {
        float norm = (rmsDb + 2f) / 14f;
        if (norm < 0f) norm = 0f;
        if (norm > 1f) norm = 1f;
        this.rmsLevel = norm;
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        float w = getWidth();
        float h = getHeight();
        if (w <= 0 || h <= 0) return;

        float cx = w * 0.5f;
        float cy = h * 0.5f;
        float minDim = Math.min(w, h);

        float dt = 0.016f;
        float speed = (state == STATE_THINKING) ? 0.10f
                : (state == STATE_SPEAKING) ? 0.08f
                : (state == STATE_LISTENING) ? 0.06f
                : (state == STATE_LOADING) ? 0.05f : 0.028f;
        phase += speed;
        smoothRms += (rmsLevel - smoothRms) * 0.24f;

        /* Smoothly morph between cute eyes (0) and thinking wave (1) */
        float targetMorph = (state == STATE_THINKING) ? 1f : 0f;
        waveMorph += (targetMorph - waveMorph) * 0.11f;

        /* Natural blinking in eye modes */
        if (waveMorph < 0.3f) {
            blinkTimer -= dt;
            if (blinkTimer <= 0f && !blinking) {
                blinking = true;
                blinkClosing = true;
            }
            if (blinking) {
                if (blinkClosing) {
                    blinkAmount += 0.24f;
                    if (blinkAmount >= 1f) { blinkAmount = 1f; blinkClosing = false; }
                } else {
                    blinkAmount -= 0.20f;
                    if (blinkAmount <= 0f) {
                        blinkAmount = 0f;
                        blinking = false;
                        blinkTimer = 2.0f + rng.nextFloat() * 3.8f;
                    }
                }
            }
        }

        /* Gentle curious gaze drift when idle */
        if (state == STATE_IDLE) {
            gazeTimer -= dt;
            if (gazeTimer <= 0f) {
                targetGazeX = (rng.nextFloat() * 2f - 1f) * minDim * 0.045f;
                targetGazeY = (rng.nextFloat() * 2f - 1f) * minDim * 0.025f;
                gazeTimer = 1.8f + rng.nextFloat() * 2.8f;
            }
        } else {
            targetGazeX = 0f;
            targetGazeY = 0f;
        }
        gazeX += (targetGazeX - gazeX) * 0.05f;
        gazeY += (targetGazeY - gazeY) * 0.05f;

        int c1, c2, glowCol;
        switch (state) {
            case STATE_LISTENING:
                c1 = 0xFF22D3EE; c2 = 0xFF3B82F6; glowCol = 0x4022D3EE;
                break;
            case STATE_THINKING:
                c1 = 0xFF3B82F6; c2 = 0xFFA78BFA; glowCol = 0x458B5CF6;
                break;
            case STATE_SPEAKING:
                c1 = 0xFF34D399; c2 = 0xFF22D3EE; glowCol = 0x3D34D399;
                break;
            case STATE_LOADING:
                c1 = 0xFF60A5FA; c2 = 0xFF818CF8; glowCol = 0x3260A5FA;
                break;
            default:
                c1 = 0xFF38BDF8; c2 = 0xFF60A5FA; glowCol = 0x3238BDF8;
                break;
        }

        /* Soft ambient halo */
        float haloR = minDim * (0.48f + (float) Math.sin(phase * 0.7f) * 0.025f);
        glowPaint.setShader(new RadialGradient(cx, cy, haloR,
                new int[] { glowCol, 0x00000000 }, null, Shader.TileMode.CLAMP));
        canvas.drawCircle(cx, cy, haloR, glowPaint);

        /* 1. Draw Cute Expressive Eyes (fades out cleanly as waveMorph -> 1) */
        if (waveMorph < 0.98f) {
            int eyeAlpha = (int) ((1f - waveMorph) * 255f);
            float eyeW = minDim * 0.21f;
            float baseEyeH = (state == STATE_LOADING) ? (minDim * 0.10f)
                    : (state == STATE_LISTENING) ? (minDim * 0.34f + smoothRms * minDim * 0.05f)
                    : (minDim * 0.29f);
            float breatheH = (float) Math.sin(phase) * (minDim * 0.012f);
            float eyeH = (baseEyeH + breatheH) * (1f - blinkAmount * 0.88f);
            eyeH = Math.max(minDim * 0.03f, eyeH);

            float sep = minDim * 0.19f;
            float corner = eyeW * 0.48f;

            float lx = cx - sep + gazeX;
            float rx = cx + sep + gazeX;
            float ey = cy - minDim * 0.02f + gazeY;

            if (state == STATE_SPEAKING && waveMorph < 0.2f) {
                /* Cute happy curved ^ ^ eyes when speaking */
                smilePaint.setStrokeWidth(minDim * 0.055f);
                smilePaint.setShader(new LinearGradient(lx - eyeW, ey, rx + eyeW, ey, c1, c2, Shader.TileMode.CLAMP));
                smilePaint.setAlpha(eyeAlpha);
                float arcW = eyeW * 0.95f;
                float arcH = minDim * 0.13f + (float) Math.abs(Math.sin(phase * 1.9f)) * minDim * 0.02f;
                eyeRect.set(lx - arcW * 0.5f, ey - arcH * 0.5f, lx + arcW * 0.5f, ey + arcH * 0.8f);
                canvas.drawArc(eyeRect, 200f, 140f, false, smilePaint);
                eyeRect.set(rx - arcW * 0.5f, ey - arcH * 0.5f, rx + arcW * 0.5f, ey + arcH * 0.8f);
                canvas.drawArc(eyeRect, 200f, 140f, false, smilePaint);
                smilePaint.setShader(null);
            } else {
                eyePaint.setShader(new LinearGradient(lx - eyeW, ey - eyeH, rx + eyeW, ey + eyeH,
                        c1, c2, Shader.TileMode.CLAMP));
                eyePaint.setAlpha(eyeAlpha);

                /* Left Eye */
                eyeRect.set(lx - eyeW * 0.5f, ey - eyeH * 0.5f, lx + eyeW * 0.5f, ey + eyeH * 0.5f);
                canvas.drawRoundRect(eyeRect, corner, corner, eyePaint);

                /* Right Eye */
                eyeRect.set(rx - eyeW * 0.5f, ey - eyeH * 0.5f, rx + eyeW * 0.5f, ey + eyeH * 0.5f);
                canvas.drawRoundRect(eyeRect, corner, corner, eyePaint);

                /* Tiny sparkling eye catchlights when eyes are open */
                if (blinkAmount < 0.45f && state != STATE_LOADING) {
                    eyePaint.setShader(null);
                    eyePaint.setColor(0xFFFFFFFF);
                    eyePaint.setAlpha((int) (eyeAlpha * 0.85f));
                    float dotR = minDim * 0.026f;
                    canvas.drawCircle(lx - eyeW * 0.16f, ey - eyeH * 0.18f, dotR, eyePaint);
                    canvas.drawCircle(rx - eyeW * 0.16f, ey - eyeH * 0.18f, dotR, eyePaint);
                }
            }
        }

        /* 2. Draw Flowing Thinking / Speaking Wave */
        float showWave = (state == STATE_THINKING) ? waveMorph
                : (state == STATE_SPEAKING) ? 0.85f
                : (state == STATE_LOADING) ? 0.45f : 0f;

        if (showWave > 0.02f) {
            float waveSpan = w * 0.68f;
            float startX = cx - waveSpan * 0.5f;
            float baseY = (state == STATE_THINKING) ? cy : (cy + minDim * 0.24f);
            float baseAmp = (state == STATE_THINKING) ? (minDim * 0.16f * waveMorph)
                    : (state == STATE_SPEAKING) ? (minDim * 0.055f)
                    : (minDim * 0.025f);

            int strands = (state == STATE_THINKING) ? 3 : 1;
            for (int s = 0; s < strands; s++) {
                wavePath.reset();
                float strandFreq = 2.6f + s * 0.9f;
                float strandPhase = phase * (1.5f + s * 0.45f) + s * 1.4f;
                float strandAmp = baseAmp * (1f - s * 0.25f);
                int alpha = (int) (showWave * (255 - s * 75));

                int steps = 64;
                for (int i = 0; i <= steps; i++) {
                    float t = (float) i / steps;
                    float x = startX + t * waveSpan;
                    /* Smooth bell-curve taper at both ends so the wave floats cleanly */
                    float env = (float) Math.sin(t * Math.PI);
                    env = env * env;
                    float y = baseY + (float) Math.sin(t * Math.PI * strandFreq - strandPhase) * strandAmp * env;
                    if (i == 0) wavePath.moveTo(x, y);
                    else wavePath.lineTo(x, y);
                }

                wavePaint.setStrokeWidth(minDim * (s == 0 ? 0.030f : 0.016f));
                wavePaint.setShader(new LinearGradient(startX, baseY, startX + waveSpan, baseY,
                        c1, c2, Shader.TileMode.CLAMP));
                wavePaint.setAlpha(alpha);
                canvas.drawPath(wavePath, wavePaint);
            }
            wavePaint.setShader(null);
        }

        postInvalidateOnAnimation();
    }
}
