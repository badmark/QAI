package com.qpixelai.app;

import android.content.Context;
import android.content.res.ColorStateList;
import android.graphics.Color;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
import android.util.TypedValue;
import android.widget.Button;
import android.widget.TextView;

/**
 * Studio-grade design system for QAI (OLED Obsidian + Electric Cyan/Blue/Violet palette).
 */
public final class QaiTheme {
    private QaiTheme() {}

    /* Surface Hierarchy */
    public static final int BG_ABYSS      = 0xFF06090F;
    public static final int BG_SURFACE    = 0xFF0D121D;
    public static final int BG_CARD       = 0xFF131B2B;
    public static final int BG_CARD_ALT   = 0xFF192338;
    public static final int BORDER        = 0xFF23304A;
    public static final int BORDER_STRONG = 0xFF33476B;
    public static final int DIVIDER       = 0xFF161F30;

    /* Brand & Semantic Accents */
    public static final int BLUE          = 0xFF3B82F6;
    public static final int BLUE_DEEP     = 0xFF1E40AF;
    public static final int CYAN          = 0xFF06B6D4;
    public static final int VIOLET        = 0xFF8B5CF6;
    public static final int GREEN         = 0xFF10B981;
    public static final int GREEN_BG      = 0xFF0D2820;
    public static final int AMBER         = 0xFFF59E0B;
    public static final int AMBER_BG      = 0xFF29200F;
    public static final int RED           = 0xFFEF4444;
    public static final int RED_BG        = 0xFF2C1216;
    public static final int RIPPLE        = 0x3360A5FA;

    /* Typography Colors */
    public static final int TEXT_PRIMARY  = 0xFFF8FAFC;
    public static final int TEXT_SECOND   = 0xFFCBD5E1;
    public static final int TEXT_MUTED    = 0xFF8596B0;
    public static final int TEXT_DIM      = 0xFF5A6B86;

    public static int dp(Context ctx, float v) {
        return Math.round(v * ctx.getResources().getDisplayMetrics().density);
    }

    public static GradientDrawable card(Context ctx, int fill, int stroke, float radiusDp) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(dp(ctx, radiusDp));
        d.setStroke(Math.max(1, dp(ctx, 1f)), stroke);
        return d;
    }

    public static GradientDrawable gradientBox(Context ctx, int cStart, int cEnd, float radiusDp, int strokeColor) {
        GradientDrawable d = new GradientDrawable(
                GradientDrawable.Orientation.TL_BR, new int[] { cStart, cEnd });
        d.setCornerRadius(dp(ctx, radiusDp));
        if (strokeColor != 0) d.setStroke(Math.max(1, dp(ctx, 1f)), strokeColor);
        return d;
    }

    public static RippleDrawable rippleCard(Context ctx, int fill, int stroke, float radiusDp) {
        GradientDrawable content = card(ctx, fill, stroke, radiusDp);
        return new RippleDrawable(ColorStateList.valueOf(RIPPLE), content, content);
    }

    public static RippleDrawable rippleGradient(Context ctx, int cStart, int cEnd, float radiusDp) {
        GradientDrawable content = gradientBox(ctx, cStart, cEnd, radiusDp, 0);
        return new RippleDrawable(ColorStateList.valueOf(0x44FFFFFF), content, content);
    }

    public static Button primaryButton(Context ctx, String text) {
        Button b = new Button(ctx);
        b.setText(text);
        b.setAllCaps(false);
        b.setTextColor(Color.WHITE);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f);
        b.setTypeface(null, android.graphics.Typeface.BOLD);
        b.setBackground(rippleGradient(ctx, BLUE, VIOLET, 14));
        b.setPadding(dp(ctx, 18), dp(ctx, 11), dp(ctx, 18), dp(ctx, 11));
        b.setMinHeight(0);
        b.setMinimumHeight(0);
        b.setStateListAnimator(null);
        return b;
    }

    public static Button secondaryButton(Context ctx, String text, int strokeColor, int textColor) {
        Button b = new Button(ctx);
        b.setText(text);
        b.setAllCaps(false);
        b.setTextColor(textColor);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        b.setTypeface(null, android.graphics.Typeface.BOLD);
        b.setBackground(rippleCard(ctx, BG_CARD_ALT, strokeColor, 12));
        b.setPadding(dp(ctx, 14), dp(ctx, 9), dp(ctx, 14), dp(ctx, 9));
        b.setMinHeight(0);
        b.setMinimumHeight(0);
        b.setStateListAnimator(null);
        return b;
    }

    public static TextView badge(Context ctx, String text, int fg, int bg, int border) {
        TextView tv = new TextView(ctx);
        tv.setText(text);
        tv.setTextColor(fg);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        tv.setTypeface(null, android.graphics.Typeface.BOLD);
        tv.setBackground(card(ctx, bg, border, 20));
        tv.setPadding(dp(ctx, 10), dp(ctx, 4), dp(ctx, 10), dp(ctx, 4));
        return tv;
    }

    public static TextView sectionTitle(Context ctx, String text) {
        TextView tv = new TextView(ctx);
        tv.setText(text.toUpperCase());
        tv.setTextColor(CYAN);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        tv.setTypeface(null, android.graphics.Typeface.BOLD);
        tv.setLetterSpacing(0.10f);
        return tv;
    }
}
