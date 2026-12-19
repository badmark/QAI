package com.qpixelai.app;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.RadialGradient;
import android.graphics.Shader;
import android.view.View;

/**
 * Animated neural orb & waveform view representing Q AI's live voice/inference state.
 * States:
 *   - IDLE      : calm breathing electric blue/violet glow
 *   - LISTENING : responsive cyan rings driven by live microphone RMS amplitude
 *   - THINKING  : rotating dual neural arcs
 *   - SPEAKING  : rhythmic pulsing harmonic waves
 */
public class QaiOrbView extends View {
    public static final int STATE_IDLE      = 0;
    public static final int STATE_LISTENING = 1;
    public static final int STATE_THINKING  = 2;
    public static final int STATE_SPEAKING  = 3;

    private final Paint glowPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint ringPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint corePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint sparkPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    private int state = STATE_IDLE;
    private float phase = 0f;
    private float rmsLevel = 0f;
    private float smoothRms = 0f;

    public QaiOrbView(Context context) {
        super(context);
        ringPaint.setStyle(Paint.Style.STROKE);
        ringPaint.setStrokeCap(Paint.Cap.ROUND);
        sparkPaint.setStyle(Paint.Style.FILL);
    }

    public void setState(int newState) {
        this.state = newState;
        invalidate();
    }

    public void setRmsLevel(float rmsDb) {
        /* Map Android SpeechRecognizer RMS (-2..12 dB) into 0..1 */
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
        float cx = w * 0.5f;
        float cy = h * 0.5f;
        float minDim = Math.min(w, h);
        float baseR = minDim * 0.25f;

        smoothRms += (rmsLevel - smoothRms) * 0.22f;
        float speed = (state == STATE_THINKING) ? 0.085f
                : (state == STATE_LISTENING) ? 0.06f
                : (state == STATE_SPEAKING) ? 0.07f : 0.025f;
        phase += speed;

        float breathe = (float) Math.sin(phase) * (minDim * 0.018f);
        float boost = (state == STATE_LISTENING) ? smoothRms * minDim * 0.08f
                : (state == STATE_SPEAKING) ? ((float) Math.abs(Math.sin(phase * 2.2f)) * minDim * 0.045f)
                : 0f;
        float r = baseR + breathe + boost;

        int c1, c2, glowColor;
        switch (state) {
            case STATE_LISTENING:
                c1 = 0xFF06B6D4; c2 = 0xFF3B82F6; glowColor = 0x5506B6D4;
                break;
            case STATE_THINKING:
                c1 = 0xFF8B5CF6; c2 = 0xFF06B6D4; glowColor = 0x558B5CF6;
                break;
            case STATE_SPEAKING:
                c1 = 0xFF10B981; c2 = 0xFF06B6D4; glowColor = 0x5510B981;
                break;
            default:
                c1 = 0xFF3B82F6; c2 = 0xFF8B5CF6; glowColor = 0x443B82F6;
                break;
        }

        /* Outer ambient radial glow */
        float glowR = r * 1.95f;
        glowPaint.setShader(new RadialGradient(cx, cy, glowR,
                new int[] { glowColor, 0x00000000 }, null, Shader.TileMode.CLAMP));
        canvas.drawCircle(cx, cy, glowR, glowPaint);

        /* Concentric harmonic pulse rings */
        for (int i = 0; i < 3; i++) {
            float wave = (float) ((phase * 0.45f + i * 0.33f) % 1.0f);
            float rr = r * (1.08f + wave * 0.65f);
            int alpha = (int) ((1f - wave) * (state == STATE_IDLE ? 70 : 140));
            ringPaint.setColor((alpha << 24) | (c1 & 0x00FFFFFF));
            ringPaint.setStrokeWidth(Math.max(2f, minDim * 0.008f));
            canvas.drawCircle(cx, cy, rr, ringPaint);
        }

        /* Rotating neural arcs */
        float arcR = r * 1.18f;
        float deg = (float) Math.toDegrees(phase * (state == STATE_THINKING ? 1.8f : 0.7f));
        ringPaint.setStrokeWidth(Math.max(3.5f, minDim * 0.022f));
        ringPaint.setShader(new LinearGradient(cx - arcR, cy - arcR, cx + arcR, cy + arcR, c1, c2, Shader.TileMode.CLAMP));
        canvas.drawArc(cx - arcR, cy - arcR, cx + arcR, cy + arcR, deg, 110f, false, ringPaint);
        canvas.drawArc(cx - arcR, cy - arcR, cx + arcR, cy + arcR, deg + 180f, 90f, false, ringPaint);
        ringPaint.setShader(null);

        /* Luminous dark core with Q-ring emblem */
        corePaint.setShader(new LinearGradient(cx - r, cy - r, cx + r, cy + r, c1, c2, Shader.TileMode.CLAMP));
        canvas.drawCircle(cx, cy, r, corePaint);

        float innerR = r * 0.76f;
        corePaint.setShader(null);
        corePaint.setColor(0xFF0A0F1A);
        canvas.drawCircle(cx, cy, innerR, corePaint);

        /* Stylized diagonal Q spark tail inside the orb */
        sparkPaint.setShader(new LinearGradient(cx, cy, cx + r, cy + r, c1, c2, Shader.TileMode.CLAMP));
        float sw = r * 0.22f;
        canvas.save();
        canvas.rotate(45f, cx, cy);
        canvas.drawRoundRect(cx + r * 0.15f, cy - sw * 0.5f, cx + r * 0.92f, cy + sw * 0.5f, sw * 0.5f, sw * 0.5f, sparkPaint);
        canvas.restore();
        sparkPaint.setShader(null);

        postInvalidateOnAnimation();
    }
}
