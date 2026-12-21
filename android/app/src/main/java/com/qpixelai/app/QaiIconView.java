package com.qpixelai.app;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.view.View;

/**
 * Crisp zero-dependency geometric vector icons drawn with Android Canvas.
 * Replaces all emojis across QAI-P11 and QAI-S25.
 */
public class QaiIconView extends View {
    public enum Icon {
        MENU, MIC, STOP, SEND, CAMERA, SPEAKER_ON, SPEAKER_OFF, PLUS, CLOSE,
        CHAT, TOOLS, SETTINGS, WATCH, IMAGE, EXPORT, API, POWER, DOWNLOAD,
        CHECK, FOLDER, FLASH, CLOCK, VOLUME, APPS, BATTERY, SEARCH, NOTE, PHONE, SMS
    }

    private final Paint p = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Path path = new Path();
    private final RectF rect = new RectF();
    private Icon icon = Icon.MENU;
    private int tint = 0xFFF8FAFC;
    private float strokeDp = 2.0f;

    public QaiIconView(Context ctx, Icon icon, int tint) {
        super(ctx);
        this.icon = icon;
        this.tint = tint;
        p.setStyle(Paint.Style.STROKE);
        p.setStrokeCap(Paint.Cap.ROUND);
        p.setStrokeJoin(Paint.Join.ROUND);
    }

    public void setIcon(Icon icon) {
        this.icon = icon;
        invalidate();
    }

    public void setTint(int tint) {
        this.tint = tint;
        invalidate();
    }

    @Override
    protected void onDraw(Canvas c) {
        super.onDraw(c);
        float w = getWidth(), h = getHeight();
        float s = Math.min(w, h);
        if (s <= 0) return;

        float ox = (w - s) * 0.5f;
        float oy = (h - s) * 0.5f;
        float sw = Math.max(2f, s * 0.085f);
        p.setStrokeWidth(sw);
        p.setColor(tint);
        p.setStyle(Paint.Style.STROKE);
        path.reset();

        float pad = s * 0.18f;
        float l = ox + pad, r = ox + s - pad, t = oy + pad, b = oy + s - pad;
        float cx = ox + s * 0.5f, cy = oy + s * 0.5f;

        switch (icon) {
            case MENU:
                c.drawLine(l, oy + s * 0.30f, r, oy + s * 0.30f, p);
                c.drawLine(l, cy, ox + s * 0.72f, cy, p);
                c.drawLine(l, oy + s * 0.70f, r, oy + s * 0.70f, p);
                break;

            case MIC:
                rect.set(cx - s * 0.13f, t, cx + s * 0.13f, oy + s * 0.56f);
                c.drawRoundRect(rect, s * 0.13f, s * 0.13f, p);
                rect.set(cx - s * 0.24f, oy + s * 0.34f, cx + s * 0.24f, oy + s * 0.67f);
                c.drawArc(rect, 0, 180, false, p);
                c.drawLine(cx, oy + s * 0.67f, cx, b, p);
                c.drawLine(cx - s * 0.14f, b, cx + s * 0.14f, b, p);
                break;

            case STOP:
                p.setStyle(Paint.Style.FILL);
                rect.set(ox + s * 0.30f, oy + s * 0.30f, ox + s * 0.70f, oy + s * 0.70f);
                c.drawRoundRect(rect, s * 0.08f, s * 0.08f, p);
                break;

            case SEND:
                c.drawLine(cx, b, cx, t + sw * 0.4f, p);
                path.moveTo(ox + s * 0.29f, oy + s * 0.42f);
                path.lineTo(cx, t + sw * 0.2f);
                path.lineTo(ox + s * 0.71f, oy + s * 0.42f);
                c.drawPath(path, p);
                break;

            case CAMERA:
                rect.set(l, oy + s * 0.31f, r, oy + s * 0.77f);
                c.drawRoundRect(rect, s * 0.10f, s * 0.10f, p);
                path.moveTo(ox + s * 0.36f, oy + s * 0.31f);
                path.lineTo(ox + s * 0.42f, oy + s * 0.21f);
                path.lineTo(ox + s * 0.58f, oy + s * 0.21f);
                path.lineTo(ox + s * 0.64f, oy + s * 0.31f);
                c.drawPath(path, p);
                c.drawCircle(cx, oy + s * 0.54f, s * 0.12f, p);
                break;

            case SPEAKER_ON:
            case SPEAKER_OFF:
                path.moveTo(l, oy + s * 0.41f);
                path.lineTo(ox + s * 0.33f, oy + s * 0.41f);
                path.lineTo(ox + s * 0.50f, t + s * 0.05f);
                path.lineTo(ox + s * 0.50f, b - s * 0.05f);
                path.lineTo(ox + s * 0.33f, oy + s * 0.59f);
                path.lineTo(l, oy + s * 0.59f);
                path.close();
                c.drawPath(path, p);
                if (icon == Icon.SPEAKER_ON) {
                    rect.set(ox + s * 0.48f, oy + s * 0.37f, ox + s * 0.68f, oy + s * 0.63f);
                    c.drawArc(rect, -50, 100, false, p);
                    rect.set(ox + s * 0.46f, oy + s * 0.25f, ox + s * 0.82f, oy + s * 0.75f);
                    c.drawArc(rect, -50, 100, false, p);
                } else {
                    c.drawLine(ox + s * 0.62f, oy + s * 0.40f, ox + s * 0.82f, oy + s * 0.60f, p);
                    c.drawLine(ox + s * 0.82f, oy + s * 0.40f, ox + s * 0.62f, oy + s * 0.60f, p);
                }
                break;

            case PLUS:
                c.drawLine(cx, t, cx, b, p);
                c.drawLine(l, cy, r, cy, p);
                break;

            case CLOSE:
                c.drawLine(l + s * 0.04f, t + s * 0.04f, r - s * 0.04f, b - s * 0.04f, p);
                c.drawLine(r - s * 0.04f, t + s * 0.04f, l + s * 0.04f, b - s * 0.04f, p);
                break;

            case CHAT:
                rect.set(l, t + s * 0.04f, r, oy + s * 0.68f);
                c.drawRoundRect(rect, s * 0.14f, s * 0.14f, p);
                path.moveTo(ox + s * 0.32f, oy + s * 0.68f);
                path.lineTo(ox + s * 0.26f, b);
                path.lineTo(ox + s * 0.46f, oy + s * 0.68f);
                c.drawPath(path, p);
                break;

            case TOOLS:
            case FLASH:
                path.moveTo(cx + s * 0.06f, t);
                path.lineTo(ox + s * 0.26f, cy + s * 0.04f);
                path.lineTo(cx + s * 0.02f, cy + s * 0.04f);
                path.lineTo(cx - s * 0.06f, b);
                path.lineTo(ox + s * 0.74f, cy - s * 0.04f);
                path.lineTo(cx - s * 0.02f, cy - s * 0.04f);
                path.close();
                c.drawPath(path, p);
                break;

            case SETTINGS:
                c.drawCircle(cx, cy, s * 0.14f, p);
                for (int i = 0; i < 6; i++) {
                    double a = Math.toRadians(i * 60);
                    float x1 = cx + (float) Math.cos(a) * s * 0.22f;
                    float y1 = cy + (float) Math.sin(a) * s * 0.22f;
                    float x2 = cx + (float) Math.cos(a) * s * 0.31f;
                    float y2 = cy + (float) Math.sin(a) * s * 0.31f;
                    c.drawLine(x1, y1, x2, y2, p);
                }
                break;

            case WATCH:
                rect.set(cx - s * 0.20f, oy + s * 0.29f, cx + s * 0.20f, oy + s * 0.71f);
                c.drawRoundRect(rect, s * 0.09f, s * 0.09f, p);
                c.drawLine(cx - s * 0.10f, t, cx + s * 0.10f, t, p);
                c.drawLine(cx - s * 0.10f, b, cx + s * 0.10f, b, p);
                c.drawLine(cx - s * 0.10f, t, cx - s * 0.10f, oy + s * 0.29f, p);
                c.drawLine(cx + s * 0.10f, t, cx + s * 0.10f, oy + s * 0.29f, p);
                c.drawLine(cx - s * 0.10f, oy + s * 0.71f, cx - s * 0.10f, b, p);
                c.drawLine(cx + s * 0.10f, oy + s * 0.71f, cx + s * 0.10f, b, p);
                break;

            case IMAGE:
                rect.set(l, t + s * 0.04f, r, b - s * 0.04f);
                c.drawRoundRect(rect, s * 0.10f, s * 0.10f, p);
                path.moveTo(l + s * 0.04f, b - s * 0.14f);
                path.lineTo(ox + s * 0.42f, oy + s * 0.48f);
                path.lineTo(ox + s * 0.56f, oy + s * 0.62f);
                path.lineTo(ox + s * 0.68f, oy + s * 0.52f);
                path.lineTo(r - s * 0.04f, b - s * 0.14f);
                c.drawPath(path, p);
                p.setStyle(Paint.Style.FILL);
                c.drawCircle(ox + s * 0.36f, oy + s * 0.38f, s * 0.055f, p);
                break;

            case EXPORT:
            case DOWNLOAD:
                c.drawLine(cx, t, cx, oy + s * 0.62f, p);
                path.moveTo(ox + s * 0.33f, oy + s * 0.46f);
                path.lineTo(cx, oy + s * 0.63f);
                path.lineTo(ox + s * 0.67f, oy + s * 0.46f);
                c.drawPath(path, p);
                path.reset();
                path.moveTo(l, oy + s * 0.68f);
                path.lineTo(l, b);
                path.lineTo(r, b);
                path.lineTo(r, oy + s * 0.68f);
                c.drawPath(path, p);
                break;

            case API:
                c.drawCircle(cx, cy, s * 0.28f, p);
                c.drawLine(cx - s * 0.28f, cy, cx + s * 0.28f, cy, p);
                rect.set(cx - s * 0.13f, cy - s * 0.28f, cx + s * 0.13f, cy + s * 0.28f);
                c.drawOval(rect, p);
                break;

            case POWER:
                rect.set(cx - s * 0.25f, oy + s * 0.27f, cx + s * 0.25f, oy + s * 0.77f);
                c.drawArc(rect, -55, 290, false, p);
                c.drawLine(cx, t, cx, cy, p);
                break;

            case CHECK:
                path.moveTo(l + s * 0.04f, cy + s * 0.02f);
                path.lineTo(ox + s * 0.42f, b - s * 0.08f);
                path.lineTo(r - s * 0.02f, t + s * 0.08f);
                c.drawPath(path, p);
                break;

            case FOLDER:
                path.moveTo(l, t + s * 0.08f);
                path.lineTo(ox + s * 0.42f, t + s * 0.08f);
                path.lineTo(ox + s * 0.50f, t + s * 0.18f);
                path.lineTo(r, t + s * 0.18f);
                path.lineTo(r, b - s * 0.04f);
                path.lineTo(l, b - s * 0.04f);
                path.close();
                c.drawPath(path, p);
                break;

            case CLOCK:
                c.drawCircle(cx, cy, s * 0.28f, p);
                c.drawLine(cx, cy, cx, cy - s * 0.16f, p);
                c.drawLine(cx, cy, cx + s * 0.12f, cy + s * 0.06f, p);
                break;

            case BATTERY:
                rect.set(l, oy + s * 0.34f, r - s * 0.06f, oy + s * 0.66f);
                c.drawRoundRect(rect, s * 0.06f, s * 0.06f, p);
                c.drawLine(r - s * 0.01f, oy + s * 0.44f, r - s * 0.01f, oy + s * 0.56f, p);
                p.setStyle(Paint.Style.FILL);
                rect.set(l + s * 0.08f, oy + s * 0.42f, ox + s * 0.56f, oy + s * 0.58f);
                c.drawRoundRect(rect, s * 0.03f, s * 0.03f, p);
                break;

            case SEARCH:
                c.drawCircle(ox + s * 0.44f, oy + s * 0.44f, s * 0.20f, p);
                c.drawLine(ox + s * 0.59f, oy + s * 0.59f, r, b, p);
                break;

            case NOTE:
                rect.set(l + s * 0.04f, t, r - s * 0.04f, b);
                c.drawRoundRect(rect, s * 0.08f, s * 0.08f, p);
                c.drawLine(ox + s * 0.34f, oy + s * 0.36f, ox + s * 0.66f, oy + s * 0.36f, p);
                c.drawLine(ox + s * 0.34f, cy, ox + s * 0.66f, cy, p);
                c.drawLine(ox + s * 0.34f, oy + s * 0.64f, ox + s * 0.54f, oy + s * 0.64f, p);
                break;

            case VOLUME:
                c.drawLine(l, oy + s * 0.50f, ox + s * 0.35f, oy + s * 0.50f, p);
                c.drawLine(ox + s * 0.48f, oy + s * 0.34f, ox + s * 0.48f, oy + s * 0.66f, p);
                c.drawLine(ox + s * 0.64f, oy + s * 0.26f, ox + s * 0.64f, oy + s * 0.74f, p);
                c.drawLine(ox + s * 0.80f, oy + s * 0.40f, ox + s * 0.80f, oy + s * 0.60f, p);
                break;

            case APPS:
                float d = s * 0.16f;
                rect.set(l, t, l + d * 1.4f, t + d * 1.4f); c.drawRoundRect(rect, s * 0.04f, s * 0.04f, p);
                rect.set(r - d * 1.4f, t, r, t + d * 1.4f); c.drawRoundRect(rect, s * 0.04f, s * 0.04f, p);
                rect.set(l, b - d * 1.4f, l + d * 1.4f, b); c.drawRoundRect(rect, s * 0.04f, s * 0.04f, p);
                rect.set(r - d * 1.4f, b - d * 1.4f, r, b); c.drawRoundRect(rect, s * 0.04f, s * 0.04f, p);
                break;

            case PHONE:
                path.moveTo(ox + s * 0.30f, t + s * 0.04f);
                path.quadTo(ox + s * 0.22f, oy + s * 0.45f, ox + s * 0.55f, oy + s * 0.78f);
                path.quadTo(ox + s * 0.74f, oy + s * 0.82f, r - s * 0.04f, oy + s * 0.68f);
                c.drawPath(path, p);
                break;

            case SMS:
                rect.set(l, t + s * 0.08f, r, b - s * 0.10f);
                c.drawRoundRect(rect, s * 0.12f, s * 0.12f, p);
                c.drawLine(ox + s * 0.32f, cy - s * 0.02f, ox + s * 0.68f, cy - s * 0.02f, p);
                break;
        }
    }
}
