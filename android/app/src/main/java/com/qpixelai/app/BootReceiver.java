package com.qpixelai.app;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.os.Build;

/**
 * Optionally launches QAI at device startup (disabled or enabled from the side menu).
 */
public class BootReceiver extends BroadcastReceiver {
    @Override
    public void onReceive(Context context, Intent intent) {
        if (intent == null) return;
        String action = intent.getAction();
        if (!Intent.ACTION_BOOT_COMPLETED.equals(action)
                && !"android.intent.action.QUICKBOOT_POWERON".equals(action)) {
            return;
        }
        SharedPreferences prefs = context.getSharedPreferences("qai_prefs", Context.MODE_PRIVATE);
        boolean launchAtBoot = prefs.getBoolean("launch_at_startup", false);
        if (!launchAtBoot) return;

        Intent launch = new Intent(context, MainActivity.class);
        launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        launch.putExtra("from_boot", true);
        if (Build.VERSION.SDK_INT >= 29) {
            try {
                context.startActivity(launch);
            } catch (Exception ignored) {
                Intent fg = new Intent(context, QaiForegroundService.class)
                        .setAction(QaiForegroundService.ACTION_START)
                        .putExtra(QaiForegroundService.EXTRA_PORT, prefs.getInt("api_port", 8080));
                if (Build.VERSION.SDK_INT >= 26) context.startForegroundService(fg);
                else context.startService(fg);
            }
        } else {
            context.startActivity(launch);
        }
    }
}
